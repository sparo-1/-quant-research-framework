#!/usr/bin/env python3
"""
R4: 交易成本分析 — 对比毛收益 vs 净收益（多档成本假设）

回答基金经理的核心问题：+331.9% 扣除真实交易成本后还剩多少？

A股真实成本结构（2024-2026）：
  - 佣金: 万2.5 (0.025%) 双向
  - 印花税: 万5 (0.05%) 仅卖出
  - 冲击成本: 取决于 成交额/日均成交量 比例
    - 大盘股 (日成交>5亿): 0.05%
    - 中盘股 (日成交1-5亿): 0.10%
    - 小盘股 (日成交<1亿): 0.20-0.50%

用法:
  python scripts/run_cost_analysis.py
"""

import sys, io, json, time, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.stock_selector import (
    compute_regime_modulation, score_trend_continuation,
    score_bottom_reversal, classify_state, compute_holding_profile,
)
from src.regime_classifier import RegimeClassifier
from src.cache_manager import CacheManager
from src.config import DATA_DIR
from loguru import logger

ROOT = Path(__file__).parent.parent

# ═══════════════════════════════════════════════
# 成本模型
# ═══════════════════════════════════════════════

# A股真实费率和冲击成本
COMMISSION_BPS = 0.25       # 万2.5 佣金 (bps)
STAMP_DUTY_BPS = 0.5        # 万5 印花税，仅卖出 (bps)

# 冲击成本：取决于成交金额占日均成交量的比例 (participation rate)
# 按市值/流动性分档
def estimate_impact_bps(daily_volume_yuan: float, trade_amount: float) -> float:
    """估算冲击成本 (bps)

    基于 Almgren-Chriss 简化模型:
    impact ≈ σ * (trade_amount / daily_volume)^0.5 * 10000

    保守估计:
    - 大盘股 (日均成交 >5亿): participation <1% → 3-5 bps
    - 中盘股 (日均成交 1-5亿): participation 1-5% → 10-20 bps
    - 小盘股 (日均成交 <1亿): participation >5% → 30-80 bps
    """
    if daily_volume_yuan <= 0:
        return 50  # 默认保守估计
    participation = trade_amount / daily_volume_yuan
    if participation < 0.005:
        return 5
    elif participation < 0.02:
        return 10
    elif participation < 0.05:
        return 20
    elif participation < 0.10:
        return 40
    else:
        return 80


# ═══════════════════════════════════════════════
# 组合管理器（带成本核算）
# ═══════════════════════════════════════════════

class CostPortfolioManager:
    """带详细成本追踪的组合管理器"""

    def __init__(self, capital: float, max_positions: int = 15,
                 cost_model: str = "realistic"):  # "none" | "simple" | "realistic"
        self.initial_capital = capital
        self.cash = capital
        self.max_positions = max_positions
        self.positions: dict[str, dict] = {}
        self.equity_curve: list[dict] = []
        self.trade_log: list[dict] = []
        self.cost_model = cost_model

        # 成本统计
        self.total_commission = 0.0
        self.total_stamp_duty = 0.0
        self.total_impact = 0.0
        self.total_friction = 0.0

        # State Machine 阈值
        self.d10_winner = 0.10
        self.d20_upgrade = 0.20

    @property
    def total_value(self) -> float:
        pos_value = sum(p.get("market_value", 0) for p in self.positions.values())
        return self.cash + pos_value

    @property
    def position_count(self) -> int:
        return len(self.positions)

    def get_price(self, code: str, daily_data: dict, date) -> float | None:
        df = daily_data.get(code)
        if df is None or date not in df.index:
            return None
        return float(df.loc[date, "close"])

    def get_daily_volume(self, code: str, daily_data: dict, date) -> float:
        """获取近20日均成交额（元）"""
        df = daily_data.get(code)
        if df is None:
            return 0
        idx = df.index.get_loc(date)
        if idx < 20:
            return 0
        recent = df.iloc[max(0, idx-20):idx]
        if 'amount' in recent.columns:
            return float(recent['amount'].mean())
        # fallback: volume * close
        if 'volume' in recent.columns:
            return float((recent['volume'] * recent['close']).mean())
        return 0

    def compute_cost(self, trade_amount: float, is_sell: bool,
                     daily_volume: float = 0) -> tuple[float, dict]:
        """计算交易成本，返回 (总成本金额, 成本明细)"""
        if self.cost_model == "none":
            return 0.0, {}

        if self.cost_model == "simple":
            # 简单模型：统一 0.25% 单边
            rate = 0.0025
            return trade_amount * rate, {"commission": trade_amount * 0.0015,
                                          "stamp": trade_amount * 0.0005 if is_sell else 0,
                                          "impact": trade_amount * 0.0005}

        # Realistic 模型
        commission = trade_amount * COMMISSION_BPS / 10000
        stamp = trade_amount * STAMP_DUTY_BPS / 10000 if is_sell else 0
        impact_bps = estimate_impact_bps(daily_volume, trade_amount)
        impact = trade_amount * impact_bps / 10000

        total = commission + stamp + impact
        detail = {
            "commission": commission,
            "stamp": stamp,
            "impact": impact,
            "impact_bps": impact_bps,
        }
        return total, detail

    def mark_to_market(self, daily_data: dict, date):
        for code, pos in self.positions.items():
            price = self.get_price(code, daily_data, date)
            if price is not None:
                pos["current_price"] = price
                pos["market_value"] = pos["shares"] * price
                pos["unrealized_pnl"] = pos["market_value"] - pos["cost"]

    def check_exits(self, daily_data: dict, signal_date, regime_mod: dict,
                    daily_data_full: dict, industry_map: dict,
                    execute_date=None, min_hold_override=None,
                    winner_mode: bool = False) -> list[str]:
        if execute_date is None:
            execute_date = signal_date
        exit_codes = []

        for code, pos in list(self.positions.items()):
            df = daily_data.get(code)
            if df is None or signal_date not in df.index:
                continue

            hold_until = pos.get("hold_until")
            days_held = pos.get("days_held", 0)
            effective_min_hold = min_hold_override if min_hold_override is not None else pos.get("min_holding", 10)

            # Stop loss
            stop_price = self.get_price(code, daily_data, signal_date)
            if stop_price and stop_price > 0:
                drawdown = stop_price / pos["entry_price"] - 1
                if drawdown <= -0.15:
                    exit_codes.append(code)
                    continue

            # Re-score on expiry
            d10_ret = pos.get("d10_return", None)
            exit_tolerance = -5

            if winner_mode and d10_ret is not None:
                sm_downgraded = pos.get("state") == "probable_loser"
                if d10_ret < -0.05:
                    effective_min_hold = min(effective_min_hold, 10)
                elif d10_ret > self.d10_winner and not sm_downgraded:
                    exit_tolerance = -15

            if days_held >= effective_min_hold:
                df_latest = df.loc[:signal_date]
                model_type = classify_state(code, df_latest, None)
                if model_type == "trend":
                    score, _ = score_trend_continuation(df_latest, regime_mod=regime_mod)
                    threshold = 55 + int(12 * (1 - regime_mod["blend_factor"]))
                else:
                    score, _ = score_bottom_reversal(df_latest, regime_mod=regime_mod)
                    threshold = 50 + int(12 * (1 - regime_mod["blend_factor"]))
                if score < threshold + exit_tolerance:
                    exit_codes.append(code)

        return exit_codes

    def sell(self, code: str, daily_data: dict, date, reason: str = ""):
        pos = self.positions.pop(code, None)
        if pos is None:
            return

        price = pos.get("current_price", 0)
        if price <= 0:
            price = self.get_price(code, daily_data, date) or pos["entry_price"]

        gross_proceeds = pos["shares"] * price
        daily_vol = self.get_daily_volume(code, daily_data, date)
        cost, detail = self.compute_cost(gross_proceeds, is_sell=True, daily_volume=daily_vol)

        self.total_friction += cost
        self.total_commission += detail.get("commission", 0)
        self.total_stamp_duty += detail.get("stamp", 0)
        self.total_impact += detail.get("impact", 0)

        proceeds = gross_proceeds - cost
        pnl = proceeds - pos["cost"]
        self.cash += proceeds

        self.trade_log.append({
            "date": str(date.date()), "code": code, "action": "SELL",
            "price": round(price, 2), "shares": pos["shares"],
            "gross_proceeds": round(gross_proceeds, 2),
            "friction_cost": round(cost, 2),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl / pos["cost"] * 100, 2) if pos["cost"] > 0 else 0,
            "days_held": pos.get("days_held", 0), "reason": reason,
            "entry_date": pos.get("entry_date", ""),
            "entry_score": pos.get("entry_score", 0),
            "d10_return": pos.get("d10_return", None),
            "d20_return": pos.get("d20_return", None),
        })

    def buy(self, code: str, daily_data: dict, date,
            regime_mod: dict, score: float = 0) -> bool:
        price = self.get_price(code, daily_data, date)
        if price is None or price <= 0:
            return False

        max_single = self.initial_capital * 0.08
        equal_share = self.cash / max(self.max_positions - self.position_count, 1)
        allocation = min(max_single, equal_share, self.cash * 0.95)

        shares = int(allocation / price / 100) * 100
        if shares < 100:
            return False

        gross_cost = shares * price
        daily_vol = self.get_daily_volume(code, daily_data, date)
        friction, detail = self.compute_cost(gross_cost, is_sell=False, daily_volume=daily_vol)
        total_cost = gross_cost + friction

        if total_cost > self.cash:
            # Scale down to fit cash
            max_gross = self.cash / (1 + friction / gross_cost if gross_cost > 0 else 1.0025)
            shares = int(max_gross / price / 100) * 100
            if shares < 100:
                return False
            gross_cost = shares * price
            friction, detail = self.compute_cost(gross_cost, is_sell=False, daily_volume=daily_vol)
            total_cost = gross_cost + friction

        self.cash -= total_cost
        self.total_friction += friction
        self.total_commission += detail.get("commission", 0)
        self.total_impact += detail.get("impact", 0)

        profile = compute_holding_profile(regime_mod, score=score)
        current_date = date.date() if hasattr(date, 'date') else date

        self.positions[code] = {
            "code": code, "shares": shares,
            "entry_price": price, "cost": total_cost,
            "current_price": price, "market_value": shares * price,
            "unrealized_pnl": 0,
            "entry_date": str(current_date), "entry_score": score,
            "min_holding": profile["min_holding"],
            "optimal_holding": profile["optimal_holding"],
            "max_holding": profile["max_holding"],
            "hold_until": str(pd.Timestamp(current_date) + pd.Timedelta(days=profile["optimal_holding"])),
            "days_held": 0,
        }

        self.trade_log.append({
            "date": str(current_date), "code": code, "action": "BUY",
            "price": round(price, 2), "shares": shares,
            "cost": round(total_cost, 2),
            "friction_cost": round(friction, 2),
        })
        return True

    def update_holding_days(self, daily_data=None, date=None):
        for code, pos in self.positions.items():
            pos["days_held"] = pos.get("days_held", 0) + 1
            if pos["days_held"] == 10 and daily_data and date:
                df = daily_data.get(code)
                if df is not None and date in df.index:
                    entry_price = pos.get("entry_price", 0)
                    if entry_price > 0:
                        current_price = self.get_price(code, daily_data, date)
                        if current_price:
                            pos["d10_return"] = current_price / entry_price - 1
            if pos["days_held"] == 20 and daily_data and date:
                df = daily_data.get(code)
                if df is not None and date in df.index:
                    entry_price = pos.get("entry_price", 0)
                    if entry_price > 0:
                        current_price = self.get_price(code, daily_data, date)
                        if current_price:
                            pos["d20_return"] = current_price / entry_price - 1

    def rebalance_winners(self, daily_data: dict, date,
                          multiplier: float = 1.5, max_single_pct: float = 0.12,
                          bucket_sizing: bool = False):
        if multiplier <= 1.0:
            return

        for code, pos in list(self.positions.items()):
            if pos.get("days_held", 0) != 10:
                continue
            d10_ret = pos.get("d10_return", None)
            if d10_ret is None or d10_ret <= self.d10_winner:
                continue

            price = self.get_price(code, daily_data, date)
            if price is None or price <= 0:
                continue

            tier_cap = max_single_pct
            if bucket_sizing:
                if d10_ret > 0.35:
                    tier_cap = 0.20
                elif d10_ret > 0.20:
                    tier_cap = 0.15
                elif d10_ret > self.d10_winner:
                    tier_cap = 0.12

            current_mv = pos.get("market_value", pos["shares"] * price)
            additional = current_mv * (multiplier - 1.0)
            max_allowed = self.initial_capital * tier_cap - current_mv
            additional = min(additional, max_allowed, self.cash * 0.95)

            if additional <= 0:
                continue

            shares_to_add = int(additional / price / 100) * 100
            if shares_to_add < 100:
                continue

            gross_cost = shares_to_add * price
            daily_vol = self.get_daily_volume(code, daily_data, date)
            friction, detail = self.compute_cost(gross_cost, is_sell=False, daily_volume=daily_vol)
            add_cost = gross_cost + friction

            if add_cost > self.cash:
                continue

            self.cash -= add_cost
            self.total_friction += friction
            self.total_commission += detail.get("commission", 0)
            self.total_impact += detail.get("impact", 0)

            pos["shares"] += shares_to_add
            pos["cost"] += add_cost
            pos["market_value"] = pos["shares"] * price
            pos["entry_price"] = pos["cost"] / pos["shares"]
            pos["pyramid_added"] = True

            self.trade_log.append({
                "date": str(date.date()), "code": code, "action": "ADD",
                "price": round(price, 2), "shares": shares_to_add,
                "cost": round(add_cost, 2),
                "friction_cost": round(friction, 2),
                "d10_return": round(d10_ret, 4), "multiplier": multiplier,
            })

    def check_day20_state(self, daily_data: dict, date,
                          winner_max_pct: float = 0.15):
        for code, pos in list(self.positions.items()):
            if pos.get("days_held", 0) != 20:
                continue
            d10_ret = pos.get("d10_return", None)
            d20_ret = pos.get("d20_return", None)
            if d10_ret is None or d20_ret is None:
                continue

            band_upper = self.d10_winner + 0.05
            if self.d10_winner <= d10_ret < band_upper:
                pos["state"] = "potential_winner"
                if d20_ret > self.d20_upgrade:
                    pos["state"] = "super_winner"
                    price = self.get_price(code, daily_data, date)
                    if price and price > 0:
                        current_mv = pos.get("market_value", pos["shares"] * price)
                        target_mv = self.initial_capital * winner_max_pct
                        additional = target_mv - current_mv
                        additional = min(additional, self.cash * 0.95)
                        if additional > 0:
                            shares_add = int(additional / price / 100) * 100
                            if shares_add >= 100:
                                gross_cost = shares_add * price
                                daily_vol = self.get_daily_volume(code, daily_data, date)
                                friction, detail = self.compute_cost(gross_cost, is_sell=False, daily_volume=daily_vol)
                                cost_add = gross_cost + friction
                                if cost_add <= self.cash:
                                    self.cash -= cost_add
                                    self.total_friction += friction
                                    self.total_commission += detail.get("commission", 0)
                                    self.total_impact += detail.get("impact", 0)
                                    pos["shares"] += shares_add
                                    pos["cost"] += cost_add
                                    pos["market_value"] = pos["shares"] * price
                                    pos["entry_price"] = pos["cost"] / pos["shares"]
                                    self.trade_log.append({
                                        "date": str(date.date()), "code": code,
                                        "action": "ADD_SM", "price": round(price, 2),
                                        "shares": shares_add, "cost": round(cost_add, 2),
                                        "friction_cost": round(friction, 2),
                                        "d10_return": round(d10_ret, 4),
                                        "d20_return": round(d20_ret, 4),
                                        "state": "super_winner",
                                    })
                elif d20_ret < 0.05:
                    pos["state"] = "probable_loser"
                    pos["winner_protection"] = False
            elif d10_ret >= band_upper:
                pos["state"] = "confirmed_winner" if d20_ret <= 0.30 else "super_winner"
            elif d10_ret < -0.05:
                pos["state"] = "confirmed_loser"

    def record_equity(self, date):
        total = self.total_value
        ret = (total / self.initial_capital - 1) * 100
        self.equity_curve.append({
            "date": str(date.date()),
            "total_value": round(total, 2),
            "cash": round(self.cash, 2),
            "return_pct": round(ret, 4),
            "positions": self.position_count,
        })


# ═══════════════════════════════════════════════
# 数据加载和选股（复用原有逻辑）
# ═══════════════════════════════════════════════

def load_universe() -> tuple[dict, dict]:
    cm = CacheManager(DATA_DIR)
    daily_root = DATA_DIR / "daily"

    all_codes = set()
    for subdir in daily_root.iterdir():
        if not subdir.is_dir() or subdir.name == "idx":
            continue
        for f in subdir.iterdir():
            code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
            if code.isdigit() and len(code) == 6:
                all_codes.add(code)

    daily_data = {}
    for code in all_codes:
        df = cm.read_daily(code)
        if df is not None and not df.empty and len(df) > 60:
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            daily_data[code] = df

    from src.data_fetcher import get_industry_mapping
    try:
        industry_map = get_industry_mapping()
    except Exception:
        industry_map = {}

    return daily_data, industry_map


def daily_select(daily_data: dict, industry_map: dict, date,
                 regime_mod: dict, exclude_codes: set, top_n: int = 30) -> list[dict]:
    from collections import defaultdict
    candidates = []

    for code, df in daily_data.items():
        if code in exclude_codes:
            continue
        if date not in df.index:
            continue
        idx = df.index.get_loc(date)
        if idx < 20:
            continue
        if idx >= 20 and df.iloc[idx-20:idx]['volume'].mean() == 0:
            continue

        df_latest = df.loc[:date]
        model_type = classify_state(code, df_latest, None)
        if model_type == "trend":
            score, _ = score_trend_continuation(df_latest, regime_mod=regime_mod)
        else:
            score, _ = score_bottom_reversal(df_latest, regime_mod=regime_mod)

        if score >= 55:
            candidates.append({
                "code": code,
                "industry": industry_map.get(code, ""),
                "score": round(score, 1),
                "model": model_type,
            })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    seen_industries = defaultdict(int)
    diversified = []
    for c in candidates:
        ind = c["industry"]
        if seen_industries[ind] < 5:
            diversified.append(c)
            seen_industries[ind] += 1
        if len(diversified) >= top_n:
            break

    return diversified


# ═══════════════════════════════════════════════
# 回测主循环
# ═══════════════════════════════════════════════

def run_cost_backtest(daily_data, industry_map, capital=1_000_000,
                      start_date="2019-01-02", end_date=None,
                      max_positions=15, fixed_positions=None,
                      winner_mode=False, winner_multiplier=None,
                      winner_max_pct=0.12, state_machine=False,
                      d10_winner=0.10, d20_upgrade=0.20,
                      bucket_sizing=False, trend_tilt=False,
                      cost_model="none") -> dict:
    """回测（支持不同成本模型）"""

    all_dates = set()
    for df in daily_data.values():
        all_dates.update(df.index)
    trading_dates = sorted(d for d in all_dates
                           if str(d.date()) >= start_date
                           and (end_date is None or str(d.date()) <= end_date))

    pm = CostPortfolioManager(capital, max_positions, cost_model=cost_model)
    pm.d10_winner = d10_winner
    pm.d20_upgrade = d20_upgrade
    classifier = RegimeClassifier()

    for day_idx, date in enumerate(trading_dates):
        pm.mark_to_market(daily_data, date)
        pm.update_holding_days(daily_data, date)

        # Trend Tilt
        effective_winner_cap = winner_max_pct
        if trend_tilt and day_idx > 0 and day_idx % 20 == 0:
            mkt_rets = []
            for code, df in daily_data.items():
                if date in df.index:
                    idx = df.index.get_loc(date)
                    if idx >= 60:
                        ret60 = df.iloc[idx]['close'] / df.iloc[idx - 60]['close'] - 1
                        mkt_rets.append(ret60)
            if len(mkt_rets) > 100:
                mkt_avg_ret60 = sum(mkt_rets) / len(mkt_rets)
                if mkt_avg_ret60 > 0.015:
                    effective_winner_cap = min(winner_max_pct * 1.33, 0.25)

        # Winner Sizing
        if winner_multiplier is not None and winner_multiplier > 1.0:
            pm.rebalance_winners(daily_data, date,
                                 multiplier=winner_multiplier,
                                 max_single_pct=effective_winner_cap,
                                 bucket_sizing=bucket_sizing)

        # State Machine
        if state_machine:
            pm.check_day20_state(daily_data, date, winner_max_pct=effective_winner_cap)

        signal_date = trading_dates[day_idx - 1] if day_idx > 0 else date

        # Regime
        daily_snapshot = {}
        for code, df in daily_data.items():
            if signal_date in df.index:
                daily_snapshot[code] = df.loc[:signal_date]

        regime_result = classifier.classify(daily_snapshot, industry_map, signal_date)
        regime_mod = compute_regime_modulation(
            trendiness=regime_result.trendiness_score,
            drift_velocity=getattr(regime_result, 'drift_velocity', 0.0),
            drift_direction=getattr(regime_result, 'drift_direction', 'stable'),
            drift_confidence=getattr(regime_result, 'drift_confidence', 'low'),
        )

        # Exits
        exit_codes = pm.check_exits(daily_data, signal_date, regime_mod,
                                     daily_data, industry_map, execute_date=date,
                                     winner_mode=winner_mode)
        for code in exit_codes:
            pm.sell(code, daily_data, date, reason="exit_signal")

        # Target positions
        if fixed_positions is not None:
            target_positions = fixed_positions
        else:
            target_positions = int(max_positions * 0.5)
            target_positions = max(3, min(target_positions, max_positions))

        # Fill slots
        slots_to_fill = target_positions - pm.position_count
        if slots_to_fill > 0:
            exclude = set(pm.positions.keys())
            candidates = daily_select(daily_data, industry_map, signal_date,
                                       regime_mod, exclude_codes=exclude,
                                       top_n=slots_to_fill * 3)
            bought = 0
            for c in candidates:
                if bought >= slots_to_fill:
                    break
                if c["code"] in pm.positions:
                    continue
                if pm.buy(c["code"], daily_data, date, regime_mod, score=c["score"]):
                    bought += 1

        pm.record_equity(date)

        if (day_idx + 1) % 400 == 0:
            total = pm.total_value
            ret = (total / capital - 1) * 100
            logger.info(f"  [{day_idx+1}/{len(trading_dates)}] {date.date()} "
                       f"equity={total:,.0f} ({ret:+.2f}%) "
                       f"cost={pm.total_friction:,.0f}")

    return _compute_summary(pm, capital, trading_dates)


def _compute_summary(pm: CostPortfolioManager, capital, trading_dates) -> dict:
    equity = pd.DataFrame(pm.equity_curve)
    if equity.empty:
        return {"error": "no trades"}

    equity["date"] = pd.to_datetime(equity["date"])
    equity = equity.set_index("date")
    equity["daily_return"] = equity["total_value"].pct_change()

    final_value = equity["total_value"].iloc[-1]
    total_return = (final_value / capital - 1) * 100
    n_days = len(equity)
    n_years = n_days / 252

    ann_return = ((final_value / capital) ** (1 / n_years) - 1) * 100 if n_years > 0 else 0

    peak = equity["total_value"].cummax()
    drawdown = (equity["total_value"] / peak - 1) * 100
    max_dd = drawdown.min()

    daily_ret = equity["daily_return"].dropna()
    sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252) if len(daily_ret) > 0 and daily_ret.std() > 0 else 0
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

    trades = pd.DataFrame(pm.trade_log)
    if not trades.empty:
        buys = trades[trades["action"] == "BUY"]
        sells = trades[trades["action"] == "SELL"]
        adds = trades[trades["action"].isin(["ADD", "ADD_SM"])]
        total_trades = len(buys) + len(sells) + len(adds)
        avg_daily_turnover = total_trades / n_days if n_days > 0 else 0

        if not sells.empty and "pnl" in sells.columns:
            win_rate = (sells["pnl"] > 0).mean() * 100
            avg_win = sells[sells["pnl"] > 0]["pnl_pct"].mean() if (sells["pnl"] > 0).any() else 0
            avg_loss = sells[sells["pnl"] < 0]["pnl_pct"].mean() if (sells["pnl"] < 0).any() else 0
            avg_hold = sells["days_held"].mean() if "days_held" in sells.columns else 0
        else:
            win_rate = avg_win = avg_loss = avg_hold = 0

        n_buys = len(buys)
        n_sells = len(sells)
        n_adds = len(adds)
    else:
        win_rate = avg_win = avg_loss = avg_hold = 0
        avg_daily_turnover = 0
        n_buys = n_sells = n_adds = 0

    # 成本分解
    cost_breakdown = {
        "total_friction": round(pm.total_friction, 2),
        "total_commission": round(pm.total_commission, 2),
        "total_stamp_duty": round(pm.total_stamp_duty, 2),
        "total_impact": round(pm.total_impact, 2),
        "friction_pct_of_final": round(pm.total_friction / final_value * 100, 2) if final_value > 0 else 0,
        "friction_pct_of_return": round(pm.total_friction / (final_value - capital) * 100, 2) if final_value > capital else 0,
    }

    return {
        "capital": capital,
        "final_value": round(final_value, 2),
        "total_return_pct": round(total_return, 2),
        "ann_return_pct": round(ann_return, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "sharpe": round(sharpe, 3),
        "calmar": round(calmar, 3),
        "n_days": n_days,
        "n_years": round(n_years, 2),
        "avg_positions": round(equity["positions"].mean(), 1),
        "total_trades": total_trades,
        "n_buys": n_buys,
        "n_sells": n_sells,
        "n_adds": n_adds,
        "win_rate_pct": round(win_rate, 1),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "avg_hold_days": round(avg_hold, 1),
        "cost_breakdown": cost_breakdown,
        "cost_model": pm.cost_model,
    }


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

def main():
    t0 = time.time()

    logger.info("Loading universe...")
    daily_data, industry_map = load_universe()

    # 三组模型 × 三种成本假设
    configs = [
        # (name, kwargs)
        ("1_Baseline_WM", dict(winner_mode=True, fixed_positions=15)),
        ("2_WM_Limit15", dict(winner_mode=True, fixed_positions=15,
                               winner_multiplier=1.5, winner_max_pct=0.15)),
        ("3_Full_SM", dict(winner_mode=True, fixed_positions=15,
                            winner_multiplier=1.5, winner_max_pct=0.15,
                            state_machine=True)),
    ]

    cost_models = ["none", "simple", "realistic"]

    results = []
    for cfg_name, kwargs in configs:
        for cm in cost_models:
            logger.info(f"\n{'='*60}")
            logger.info(f"  {cfg_name} | cost={cm}")
            logger.info(f"{'='*60}")

            r = run_cost_backtest(daily_data, industry_map,
                                   cost_model=cm, **kwargs)
            r["config"] = cfg_name
            r["cost_model"] = cm
            results.append(r)

    # ═══════════════════════════════════════════════
    # 输出对比表
    # ═══════════════════════════════════════════════

    print()
    print("=" * 120)
    print("  R4: 交易成本分析 — 毛收益 vs 净收益")
    print("=" * 120)

    print()
    print(f"  {'模型':<20} {'成本':<10} {'总收益':>10} {'年化':>8} {'Sharpe':>8} "
          f"{'MDD':>8} {'成本总额':>12} {'成本/利润':>10} {'换手(买/卖/加)':>18}")
    print("  " + "-" * 110)

    prev_cfg = ""
    for r in results:
        cfg = r["config"]
        cm = r["cost_model"]
        cb = r.get("cost_breakdown", {})

        if cfg != prev_cfg and prev_cfg:
            # Gross vs net comparison for previous config
            pass

        label = cfg if cfg != prev_cfg else ""
        prev_cfg = cfg

        turnover = f"{r.get('n_buys',0)}/{r.get('n_sells',0)}/{r.get('n_adds',0)}"

        print(f"  {label:<20} {cm:<10} {r['total_return_pct']:>+9.1f}% "
              f"{r['ann_return_pct']:>+7.1f}% {r['sharpe']:>8.3f} "
              f"{r['max_drawdown_pct']:>+7.1f}% "
              f"{cb.get('total_friction', 0):>11,.0f} "
              f"{cb.get('friction_pct_of_return', 0):>9.1f}% "
              f"{turnover:>18}")

    # 关键对比：Full SM 的三种成本
    print()
    print("  ── 关键对比: Full State Machine ──")
    sm_results = [r for r in results if r["config"] == "3_Full_SM"]
    if len(sm_results) >= 2:
        gross = [r for r in sm_results if r["cost_model"] == "none"][0]
        net = [r for r in sm_results if r["cost_model"] == "realistic"][0]
        cb = net.get("cost_breakdown", {})

        print(f"  毛收益:    {gross['total_return_pct']:+.1f}%  "
              f"年化{gross['ann_return_pct']:+.1f}%  Sharpe {gross['sharpe']:.3f}")
        print(f"  净收益:    {net['total_return_pct']:+.1f}%  "
              f"年化{net['ann_return_pct']:+.1f}%  Sharpe {net['sharpe']:.3f}")
        print(f"  成本侵蚀:  {gross['total_return_pct'] - net['total_return_pct']:.1f}pp")
        print(f"  成本明细:  佣金 ¥{cb.get('total_commission',0):,.0f}  "
              f"印花税 ¥{cb.get('total_stamp_duty',0):,.0f}  "
              f"冲击 ¥{cb.get('total_impact',0):,.0f}")
        print(f"  总成本:    ¥{cb.get('total_friction',0):,.0f}  "
              f"(占终值 {cb.get('friction_pct_of_final',0):.1f}%, "
              f"占利润 {cb.get('friction_pct_of_return',0):.1f}%)")

    # 模型间成本对比（realistic）
    print()
    print("  ── Realistic 成本下三模型对比 ──")
    realistic = [r for r in results if r["cost_model"] == "realistic"]
    for r in realistic:
        cb = r.get("cost_breakdown", {})
        print(f"  {r['config']:<20} 净收益{r['total_return_pct']:+.1f}%  "
              f"Sharpe {r['sharpe']:.3f}  "
              f"换手 {r.get('n_buys',0)}/{r.get('n_sells',0)}/{r.get('n_adds',0)}  "
              f"成本¥{cb.get('total_friction',0):,.0f}")

    elapsed = time.time() - t0
    logger.info(f"\nCost analysis completed in {elapsed:.1f}s")

    # 保存结果
    out_path = ROOT / "output" / "cost_analysis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Convert results for JSON serialization
    json_results = []
    for r in results:
        jr = {k: v for k, v in r.items() if k != "equity_curve"}
        json_results.append(jr)
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(json_results, f, indent=2, ensure_ascii=False, default=str)
    logger.info(f"Results saved: {out_path}")


if __name__ == "__main__":
    main()
