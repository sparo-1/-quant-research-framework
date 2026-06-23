#!/usr/bin/env python3
"""
Portfolio-level backtest — 组合级回测，真正模拟每日持仓管理。

不同于信号级 replay（每只股票独立跟踪 forward return），这个脚本模拟：
  - 每日扫描全市场 → 选股漏斗 → 买入
  - 持有期内锁仓（regime-aware holding period）
  - 到期/止损 → 卖出 → 从候选池补入
  - 摩擦成本（0.15% 手续费）
  - 风险预算约束（单票≤8%）

用法:
  python scripts/run_portfolio_replay.py                    # 默认参数
  python scripts/run_portfolio_replay.py --capital 1000000  # 自定义本金
  python scripts/run_portfolio_replay.py --start 2020-01-01 # 指定起始日
  python scripts/run_portfolio_replay.py --save             # 保存净值曲线 CSV
"""

import sys, io, json, time, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime, date
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.stock_selector import (
    compute_regime_modulation, score_trend_continuation,
    score_bottom_reversal, classify_state, compute_holding_profile,
    compute_exit_tolerance, run_selection_funnel,
)

# ── Persistence Top 30 (pre-computed, loaded once at module level) ──
_TOP30_DF = None
_TOP30_DICT = {}
def _load_top30():
    global _TOP30_DF, _TOP30_DICT
    if _TOP30_DICT:
        return
    try:
        import pandas as _pd
        p = Path(__file__).parent.parent / "data" / "daily_top30_full.parquet"
        if p.exists():
            _TOP30_DF = _pd.read_parquet(p)
            for d, group in _TOP30_DF.groupby('date'):
                _TOP30_DICT[_pd.Timestamp(d)] = set(group['code'].values)
    except Exception:
        pass
from src.regime_classifier import RegimeClassifier
from src.cache_manager import CacheManager
from src.config import DATA_DIR
from loguru import logger

ROOT = Path(__file__).parent.parent

# ═══════════════════════════════════════════════
# 默认参数
# ═══════════════════════════════════════════════

DEFAULT_CAPITAL = 1_000_000    # 初始资金
MAX_POSITIONS = 15             # 最大持仓数

# 退出宽容度覆盖 (用于同进程内对比实验)
# None = 使用默认逻辑 (-15 或 -25 或 -999)
EXIT_TOLERANCE_OVERRIDE = None  # 设为 int 值覆盖 15-20d winner 的 exit_tolerance

# A股真实交易成本 (可调参数)
# 佣金: 万2.5，双向
# 印花税: 万5，仅卖出 (2024年8月起从万10降至万5)
# 冲击成本: 简化估算为交易金额的0.10%，双向
COMMISSION_RATE = 0.00025      # 万2.5 佣金 (双向)
STAMP_DUTY_RATE = 0.0005       # 万5 印花税 (仅卖出)
IMPACT_RATE = 0.0010           # 0.10% 冲击成本 (双向，简化估算)

# 单边综合成本
BUY_COST_RATE = COMMISSION_RATE + IMPACT_RATE           # 0.125% 买入
SELL_COST_RATE = COMMISSION_RATE + STAMP_DUTY_RATE + IMPACT_RATE  # 0.175% 卖出

# 兼容旧代码的默认摩擦率 (用于--no-friction判断)
TOTAL_FRICTION = BUY_COST_RATE  # 保持兼容，实际使用 buy/sell 分计

# ═══════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════

def load_universe() -> tuple[dict, dict]:
    """加载全市场日线数据 + 行业映射"""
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
    for code in sorted(all_codes):
        df = cm.read_daily(code)
        if df is not None and not df.empty and len(df) > 60:
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            daily_data[code] = df

    # 行业映射
    from src.data_fetcher import get_industry_mapping
    try:
        industry_map = get_industry_mapping()
    except Exception:
        industry_map = {}

    logger.info(f"Loaded {len(daily_data)} stocks")
    return daily_data, industry_map


# ═══════════════════════════════════════════════
# 组合管理核心
# ═══════════════════════════════════════════════

class PortfolioManager:
    def __init__(self, capital: float, max_positions: int = MAX_POSITIONS,
                 friction_rate: float = None):
        self.initial_capital = capital
        self.cash = capital
        self.max_positions = max_positions
        self.positions: dict[str, dict] = {}  # code → {shares, cost, entry_date, hold_until, ...}
        self.equity_curve: list[dict] = []
        self.trade_log: list[dict] = []
        self.position_snapshots: list[dict] = []  # Stage 0: daily position registry
        self.friction_rate = friction_rate if friction_rate is not None else TOTAL_FRICTION
        # Configurable thresholds (for Monte Carlo robustness)
        self.d10_winner = 0.10      # Day10 return > this = winner
        self.d20_upgrade = 0.20     # Day20 return > this = super winner
        # 成本追踪
        self.total_cost_commission = 0.0
        self.total_cost_stamp = 0.0
        self.total_cost_impact = 0.0
        self.total_cost_all = 0.0
        # 环境层追踪
        self.env_d10_outcomes: list[dict] = []  # {date, d10_return, days_held_so_far}
        self.env_quality = "normal"  # normal / caution / defense
        self.env_winner_freq = 0.20  # rolling Day10>10% ratio
        self.env_avg_winner_pnl = 0.20  # rolling avg PnL of winners

    @property
    def total_value(self) -> float:
        """当前总市值 = 现金 + 持仓市值"""
        pos_value = sum(p.get("market_value", 0) for p in self.positions.values())
        return self.cash + pos_value

    @property
    def position_count(self) -> int:
        return len(self.positions)

    def get_price(self, code: str, daily_data: dict, date: pd.Timestamp) -> float | None:
        """获取某只股票在某日的收盘价"""
        df = daily_data.get(code)
        if df is None or date not in df.index:
            return None
        return float(df.loc[date, "close"])

    def mark_to_market(self, daily_data: dict, date: pd.Timestamp):
        """按当日收盘价更新所有持仓市值"""
        for code, pos in self.positions.items():
            price = self.get_price(code, daily_data, date)
            if price is not None:
                pos["current_price"] = price
                pos["market_value"] = pos["shares"] * price
                pos["unrealized_pnl"] = pos["market_value"] - pos["cost"]

    def check_exits(self, daily_data: dict, signal_date: pd.Timestamp, regime_mod: dict,
                    daily_data_full: dict, industry_map: dict,
                    execute_date: pd.Timestamp = None,
                    min_hold_override: int = None,
                    winner_mode: bool = False) -> list[str]:
        """检查持仓是否触发退出条件。signal_date=信号截止日, execute_date=执行日"""
        if execute_date is None:
            execute_date = signal_date
        exit_codes = []

        for code, pos in list(self.positions.items()):
            df = daily_data.get(code)
            if df is None or signal_date not in df.index:
                continue

            # 1. 持有期到期（最短持有期过后才允许退出）
            hold_until = pos.get("hold_until")
            days_held = pos.get("days_held", 0)
            effective_min_hold = min_hold_override if min_hold_override is not None else pos.get("min_holding", 10)

            # 2. 止损检查 — 用 signal_date 收盘价（避免 look-ahead）
            stop_price = self.get_price(code, daily_data, signal_date)
            if stop_price and stop_price > 0:
                drawdown = (stop_price / pos["entry_price"] - 1)
                if drawdown <= -0.15:  # -15% hard stop
                    exit_codes.append(code)
                    logger.debug(f"  STOP LOSS: {code} {drawdown:.1%} (signal={signal_date.date()})")
                    continue

            # 3. 持有到期 + 重新评分低于阈值 → 退出（用 signal_date 数据）
            d10_ret = pos.get("d10_return", None)
            exit_tolerance = -5  # default score threshold offset

            if winner_mode and d10_ret is not None:
                # State Machine: 被降级的持仓不再享受赢家保护
                sm_downgraded = pos.get("state") == "probable_loser"
                if d10_ret < -0.05:
                    effective_min_hold = min(effective_min_hold, 10)
                elif d10_ret > self.d10_winner and not sm_downgraded:
                    # Alpha maturation protection: harder to exit at 15-20d
                    if 15 <= days_held < 20:
                        if EXIT_TOLERANCE_OVERRIDE is not None:
                            exit_tolerance = EXIT_TOLERANCE_OVERRIDE
                        else:
                            exit_tolerance = -15  # default
                    else:
                        exit_tolerance = -15

            if days_held >= effective_min_hold:
                # 重新评分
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
                    logger.debug(f"  EXIT: {code} score={score:.1f} < {threshold}{f' (WM d10={d10_ret:.1%})' if winner_mode and d10_ret else ''}")

        return exit_codes

    def _calc_costs(self, trade_amount: float, is_sell: bool) -> dict:
        """计算交易成本明细。返回 {commission, stamp, impact, total}"""
        if self.friction_rate == 0.0:
            return {"commission": 0, "stamp": 0, "impact": 0, "total": 0}
        commission = trade_amount * COMMISSION_RATE
        stamp = trade_amount * STAMP_DUTY_RATE if is_sell else 0
        impact = trade_amount * IMPACT_RATE
        return {
            "commission": commission, "stamp": stamp, "impact": impact,
            "total": commission + stamp + impact,
        }

    def sell(self, code: str, daily_data: dict, date: pd.Timestamp, reason: str = ""):
        """卖出持仓"""
        pos = self.positions.pop(code, None)
        if pos is None:
            return

        price = pos.get("current_price", 0)
        if price <= 0:
            price = self.get_price(code, daily_data, date) or pos["entry_price"]

        gross_proceeds = pos["shares"] * price
        costs = self._calc_costs(gross_proceeds, is_sell=True)
        proceeds = gross_proceeds - costs["total"]
        pnl = proceeds - pos["cost"]
        self.cash += proceeds

        self.total_cost_commission += costs["commission"]
        self.total_cost_stamp += costs["stamp"]
        self.total_cost_impact += costs["impact"]
        self.total_cost_all += costs["total"]

        self.trade_log.append({
            "date": str(date.date()),
            "code": code,
            "action": "SELL",
            "price": round(price, 2),
            "shares": pos["shares"],
            "gross_amount": round(gross_proceeds, 2),
            "cost_commission": round(costs["commission"], 2),
            "cost_stamp": round(costs["stamp"], 2),
            "cost_impact": round(costs["impact"], 2),
            "cost_total": round(costs["total"], 2),
            "pnl": round(pnl, 2),
            "pnl_pct": round(pnl / pos["cost"] * 100, 2) if pos["cost"] > 0 else 0,
            "days_held": pos.get("days_held", 0),
            "reason": reason,
            "entry_date": pos.get("entry_date", ""),
            "entry_score": pos.get("entry_score", 0),
            "d10_return": pos.get("d10_return", None),
            "d20_return": pos.get("d20_return", None),
        })

    def buy(self, code: str, daily_data: dict, date: pd.Timestamp,
            regime_mod: dict, score: float = 0):
        """买入。仓位 = min(单票上限 8%, 均分剩余仓位)"""
        price = self.get_price(code, daily_data, date)
        if price is None or price <= 0:
            return False

        max_single = self.initial_capital * 0.08  # 单票上限
        equal_share = self.cash / max(self.max_positions - self.position_count, 1)
        allocation = min(max_single, equal_share, self.cash * 0.95)

        shares = int(allocation / price / 100) * 100  # 整手
        if shares < 100:
            return False

        gross_cost = shares * price
        costs = self._calc_costs(gross_cost, is_sell=False)
        total_cost = gross_cost + costs["total"]

        if total_cost > self.cash:
            # Scale down to fit cash
            affordable = self.cash / (1 + BUY_COST_RATE)
            shares = int(affordable / price / 100) * 100
            if shares < 100:
                return False
            gross_cost = shares * price
            costs = self._calc_costs(gross_cost, is_sell=False)
            total_cost = gross_cost + costs["total"]

        self.cash -= total_cost
        self.total_cost_commission += costs["commission"]
        self.total_cost_impact += costs["impact"]
        self.total_cost_all += costs["total"]

        # 持有期参数
        profile = compute_holding_profile(regime_mod, score=score)
        current_date = date.date() if hasattr(date, 'date') else date

        self.positions[code] = {
            "code": code,
            "shares": shares,
            "entry_price": price,
            "cost": total_cost,
            "current_price": price,
            "market_value": shares * price,
            "unrealized_pnl": 0,
            "entry_date": str(current_date),
            "entry_score": score,
            "min_holding": profile["min_holding"],
            "optimal_holding": profile["optimal_holding"],
            "max_holding": profile["max_holding"],
            "hold_until": str(pd.Timestamp(current_date) + pd.Timedelta(days=profile["optimal_holding"])),
            "days_held": 0,
        }

        self.trade_log.append({
            "date": str(current_date),
            "code": code,
            "action": "BUY",
            "price": round(price, 2),
            "shares": shares,
            "gross_amount": round(gross_cost, 2),
            "cost_commission": round(costs["commission"], 2),
            "cost_stamp": round(costs["stamp"], 2),
            "cost_impact": round(costs["impact"], 2),
            "cost_total": round(costs["total"], 2),
            "total_cost": round(total_cost, 2),
        })
        return True

    def update_holding_days(self, daily_data: dict = None, date: pd.Timestamp = None):
        """持仓天数+1，并在Day10/Day20记录入场后收益"""
        for code, pos in self.positions.items():
            pos["days_held"] = pos.get("days_held", 0) + 1
            # Record Day10 return for Winner Mode + Environment Layer
            if pos["days_held"] == 10 and daily_data and date:
                df = daily_data.get(code)
                if df is not None and date in df.index:
                    entry_price = pos.get("entry_price", 0)
                    if entry_price > 0:
                        d10 = (self.get_price(code, daily_data, date) / entry_price - 1) if self.get_price(code, daily_data, date) else 0
                        pos["d10_return"] = d10
                        # Record for environment layer
                        self.env_d10_outcomes.append({
                            "date": date, "code": code, "d10_return": d10,
                        })
            # Record Day20 return for persistence analysis
            if pos["days_held"] == 20 and daily_data and date:
                df = daily_data.get(code)
                if df is not None and date in df.index:
                    entry_price = pos.get("entry_price", 0)
                    if entry_price > 0:
                        pos["d20_return"] = (self.get_price(code, daily_data, date) / entry_price - 1) if self.get_price(code, daily_data, date) else 0

    def update_environment(self, date: pd.Timestamp, lookback_days: int = 40):
        """基于过去 N 个交易日的 Day10 结果，更新环境质量评级。

        trend_boost: winner_freq>=25% AND avg_winner_pnl>=25% → 趋势加仓 15%→20%
        normal:      winner_freq >= 15% → 全仓 15%
        caution:     winner_freq 10-15% → 降仓 12%
        defense:     winner_freq < 10% → 最低仓 10%
        """
        if len(self.env_d10_outcomes) == 0:
            return

        recent = [o for o in self.env_d10_outcomes
                  if (date - o["date"]).days <= lookback_days]
        if len(recent) < 10:
            return

        n = len(recent)
        winners = [o for o in recent if o["d10_return"] > self.d10_winner]
        avg_winner_pnl = sum(o["d10_return"] for o in winners) / len(winners) if winners else 0
        winner_freq = len(winners) / n

        self.env_winner_freq = winner_freq
        self.env_avg_winner_pnl = avg_winner_pnl

        if winner_freq >= 0.25 and avg_winner_pnl >= 0.25:
            self.env_quality = "trend_boost"
        elif winner_freq >= 0.15:
            self.env_quality = "normal"
        elif winner_freq >= 0.10:
            self.env_quality = "caution"
        else:
            self.env_quality = "defense"

    def rebalance_winners(self, daily_data: dict, date: pd.Timestamp,
                          multiplier: float = 1.5, max_single_pct: float = 0.12,
                          bucket_sizing: bool = False):
        """Day10 赢家追加资本 — Capital Allocation 核心机制。

        当持仓到达 Day10 且 d10_return > d10_winner 时，按 multiplier 追加投资。
        例如 multiplier=2.0 表示将仓位翻倍（追加等额于当前市值的资金）。
        multiplier=1.0 表示不加仓（no-op）。

        约束：
        - 单票总市值不超过 initial_capital * max_single_pct
        - 单次追加不超过可用现金的 95%
        - 必须整手买入（100 股为单位）

        bucket_sizing: True 时使用 4 档 Bucket Sizing
          Tier 2 (10-20%): 12%
          Tier 3 (20-35%): 15%
          Tier 4 (>35%):   20%
        """
        if multiplier <= 1.0:
            return  # 不加仓

        for code, pos in list(self.positions.items()):
            # 只在 Day10 当天执行一次
            if pos.get("days_held", 0) != 10:
                continue

            d10_ret = pos.get("d10_return", None)
            if d10_ret is None or d10_ret <= self.d10_winner:
                continue  # 不是赢家，不加仓

            price = self.get_price(code, daily_data, date)
            if price is None or price <= 0:
                continue

            # Bucket Sizing: 根据 D10 强度决定仓位上限
            tier_cap = max_single_pct
            tier_label = ""
            if bucket_sizing:
                if d10_ret > 0.35:
                    tier_cap = 0.20
                    tier_label = "T4"
                elif d10_ret > 0.20:
                    tier_cap = 0.15
                    tier_label = "T3"
                elif d10_ret > self.d10_winner:
                    tier_cap = 0.12
                    tier_label = "T2"

            # 计算追加金额：当前市值 × (multiplier - 1)
            current_mv = pos.get("market_value", pos["shares"] * price)
            additional = current_mv * (multiplier - 1.0)

            # 使用 tier_cap 约束
            max_allowed = self.initial_capital * tier_cap - current_mv
            additional = min(additional, max_allowed)

            # 现金约束
            additional = min(additional, self.cash * 0.95)

            if additional <= 0:
                continue

            # 整手买入
            shares_to_add = int(additional / price / 100) * 100
            if shares_to_add < 100:
                continue

            gross_cost = shares_to_add * price
            costs = self._calc_costs(gross_cost, is_sell=False)
            add_cost = gross_cost + costs["total"]
            if add_cost > self.cash:
                continue

            # 执行追加
            self.cash -= add_cost
            self.total_cost_commission += costs["commission"]
            self.total_cost_impact += costs["impact"]
            self.total_cost_all += costs["total"]
            old_shares = pos["shares"]
            old_cost = pos["cost"]
            pos["shares"] += shares_to_add
            pos["cost"] += add_cost
            pos["market_value"] = pos["shares"] * price
            pos["entry_price"] = pos["cost"] / pos["shares"]  # 摊薄成本
            pos["pyramid_added"] = True

            self.trade_log.append({
                "date": str(date.date()),
                "code": code,
                "action": "ADD",
                "price": round(price, 2),
                "shares": shares_to_add,
                "gross_amount": round(gross_cost, 2),
                "cost_commission": round(costs["commission"], 2),
                "cost_stamp": round(costs["stamp"], 2),
                "cost_impact": round(costs["impact"], 2),
                "cost_total": round(costs["total"], 2),
                "total_cost": round(add_cost, 2),
                "d10_return": round(d10_ret, 4),
                "multiplier": multiplier,
                "old_shares": old_shares,
                "old_cost": round(old_cost, 2),
            })

            logger.debug(f"  ADD: {code} d10={d10_ret:.1%} "
                         f"+{shares_to_add}sh @ {price:.2f} "
                         f"(mult={multiplier:.1f}x, cap={tier_cap:.0%}{' '+tier_label if tier_label else ''}, cost={add_cost:,.0f})")

    def check_day20_state(self, daily_data: dict, date: pd.Timestamp,
                          winner_max_pct: float = 0.15):
        """Day20 状态确认 — State Machine 核心逻辑。

        对 Day10 10-15% 分歧带持仓，在 Day20 做第二轮确认：
        - d20 > 20%: 升级为 Super Winner → 追加到 winner_max_pct
        - d20 < 5%:  降级为 Probable Loser → 移除赢家保护
        - 中间: 维持 Potential Winner → 继续观察

        对 Day10 > 15% 明确赢家，Day20 不做额外操作（Day10 已加仓）。
        """
        for code, pos in list(self.positions.items()):
            if pos.get("days_held", 0) != 20:
                continue

            d10_ret = pos.get("d10_return", None)
            d20_ret = pos.get("d20_return", None)
            if d10_ret is None or d20_ret is None:
                continue

            # 分歧带 (d10_winner to d10_winner+5%): 需要 Day20 确认
            band_upper = self.d10_winner + 0.05
            if self.d10_winner <= d10_ret < band_upper:
                pos["state"] = "potential_winner"
                if d20_ret > self.d20_upgrade:
                    # 升级为 Super Winner — 追加资本
                    pos["state"] = "super_winner"
                    price = self.get_price(code, daily_data, date)
                    if price and price > 0:
                        current_mv = pos.get("market_value", pos["shares"] * price)
                        # 目标: winner_max_pct 仓位
                        target_mv = self.initial_capital * winner_max_pct
                        additional = target_mv - current_mv
                        additional = min(additional, self.cash * 0.95)
                        if additional > 0:
                            shares_add = int(additional / price / 100) * 100
                            if shares_add >= 100:
                                gross_sm = shares_add * price
                                costs_sm = self._calc_costs(gross_sm, is_sell=False)
                                cost_add = gross_sm + costs_sm["total"]
                                if cost_add <= self.cash:
                                    self.cash -= cost_add
                                    self.total_cost_commission += costs_sm["commission"]
                                    self.total_cost_impact += costs_sm["impact"]
                                    self.total_cost_all += costs_sm["total"]
                                    pos["shares"] += shares_add
                                    pos["cost"] += cost_add
                                    pos["market_value"] = pos["shares"] * price
                                    pos["entry_price"] = pos["cost"] / pos["shares"]
                                    self.trade_log.append({
                                        "date": str(date.date()), "code": code,
                                        "action": "ADD_SM", "price": round(price, 2),
                                        "shares": shares_add,
                                        "gross_amount": round(gross_sm, 2),
                                        "cost_commission": round(costs_sm["commission"], 2),
                                        "cost_stamp": round(costs_sm["stamp"], 2),
                                        "cost_impact": round(costs_sm["impact"], 2),
                                        "cost_total": round(costs_sm["total"], 2),
                                        "total_cost": round(cost_add, 2),
                                        "d10_return": round(d10_ret, 4),
                                        "d20_return": round(d20_ret, 4),
                                        "state": "super_winner",
                                    })
                                    logger.debug(f"  STATE: {code} SuperWinner "
                                                 f"d10={d10_ret:.1%} d20={d20_ret:.1%} "
                                                 f"+{shares_add}sh")
                elif d20_ret < 0.05:
                    # 降级 — 移除赢家保护标志
                    pos["state"] = "probable_loser"
                    pos["winner_protection"] = False
                    logger.debug(f"  STATE: {code} Downgraded "
                                 f"d10={d10_ret:.1%} d20={d20_ret:.1%}")

            # 明确赢家 (>15%): 记录状态
            elif d10_ret >= band_upper:
                if d20_ret > 0.30:
                    pos["state"] = "super_winner"
                else:
                    pos["state"] = "confirmed_winner"

            # 明确输家 (< -5%): 标记
            elif d10_ret < -0.05:
                pos["state"] = "confirmed_loser"

    def record_position_snapshot(self, date: pd.Timestamp):
        """Stage 0: Record daily position state for position_registry."""
        for code, pos in self.positions.items():
            entry_date = pos.get("entry_date")
            if isinstance(entry_date, pd.Timestamp):
                entry_date = entry_date.date()
            elif isinstance(entry_date, str):
                entry_date = pd.Timestamp(entry_date).date()

            d10r = pos.get("d10_return")
            cr = pos.get("unrealized_pnl", 0) / pos.get("cost", 1) if pos.get("cost", 0) > 0 else 0.0

            # Winner classification
            signal = d10r if d10r is not None else cr
            if signal > self.d10_winner:
                wf = "WINNER"
            elif signal < -0.05:
                wf = "LOSER"
            else:
                wf = "NEUTRAL"

            self.position_snapshots.append({
                "date": date,
                "code": code,
                "entry_date": entry_date,
                "entry_price": pos.get("entry_price", 0),
                "close": pos.get("current_price", 0),
                "holding_days": pos.get("holding_days", 0),
                "cum_return": cr,
                "position_size": pos.get("shares", 0),
                "day10_return": d10r,
                "winner_flag": wf,
                "market_value": pos.get("market_value", 0),
            })

    def record_equity(self, date: pd.Timestamp):
        """记录当日净值"""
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
# 选股（轻量版，用于回测中的每日扫描）
# ═══════════════════════════════════════════════

def daily_select(daily_data: dict, industry_map: dict, date: pd.Timestamp,
                 regime_mod: dict, exclude_codes: set, top_n: int = 30,
                 persistence_bonus: float = 0.0) -> list[dict]:
    """单日选股：扫描全市场 → 打分 → 去重(exclude已持仓) → top N"""
    candidates = []
    # Persistence: load Top 30 and compute prior appearances
    prior_dates = []
    if persistence_bonus > 0:
        _load_top30()
        pdate = pd.Timestamp(date)
        prior_dates = [pd for pd in _TOP30_DICT if pd < pdate and (pdate - pd).days <= 60]

    for code, df in daily_data.items():
        if code in exclude_codes:
            continue
        if date not in df.index:
            continue
        idx = df.index.get_loc(date)
        if idx < 20:
            continue  # 至少需要 20 天历史数据
        # PIT filter: 近 20 日无成交量 → 停牌，跳过
        if idx >= 20 and df.iloc[idx-20:idx]['volume'].mean() == 0:
            continue

        df_latest = df.loc[:date]
        model_type = classify_state(code, df_latest, None)

        if model_type == "trend":
            score, _ = score_trend_continuation(df_latest, regime_mod=regime_mod)
        else:
            score, _ = score_bottom_reversal(df_latest, regime_mod=regime_mod)

        # ── Persistence bonus (only when enabled) ──
        if persistence_bonus > 0:
            persistence = sum(1 for pd in prior_dates
                            if code in _TOP30_DICT.get(pd, set()))
            score += persistence * persistence_bonus

        if score >= 55:  # 基础阈值
            ind = industry_map.get(code, "")
            candidates.append({
                "code": code,
                "industry": ind,
                "score": round(score, 1),
                "model": model_type,
            })

    # 排序 + 行业分散（每行业最多 5 只）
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
# 主回测循环
# ═══════════════════════════════════════════════

def run_backtest(
    daily_data: dict,
    industry_map: dict,
    capital: float = DEFAULT_CAPITAL,
    start_date: str = "2019-01-02",
    end_date: str = None,
    max_positions: int = MAX_POSITIONS,
    fixed_positions: int = None,  # None=adaptive, N=fixed N positions always
    exposure_override: float = None,  # None=adaptive, 0.0-1.0 force exposure scale
    min_hold_override: int = None,  # None=use profile, N=force minimum holding days
    winner_mode: bool = False,  # True=Day10 classification: kill early or protect winners
    winner_multiplier: float = None,  # None/1.0=no pyramiding, 1.5/2.0/3.0=add to Day10 winners
    winner_max_pct: float = 0.12,  # Single-stock cap for winner pyramiding
    state_machine: bool = False,  # True=Day20 state confirmation for 10-15% band
    d10_winner: float = 0.10,  # Day10 return threshold for winner classification
    d20_upgrade: float = 0.20,  # Day20 return threshold for super winner upgrade
    bucket_sizing: bool = False,  # True=4-tier Bucket Sizing (T2:12%/T3:15%/T4:20%)
    trend_tilt: bool = False,  # True=strong trend months boost winner cap
    trend_tilt_threshold: float = 0.015,  # 60d market return > this = strong trend
    trend_tilt_mult: float = 1.33,  # Winner cap multiplier in strong trend (15%->20%)
    no_friction: bool = False,  # True=zero friction (for gross vs net comparison)
    winner_first: bool = False,  # True=exit cash goes to existing winners first, then new candidates
    environment_layer: bool = False,  # True=auto-adjust exposure based on market environment quality
    persistence_bonus: float = 0.0,  # Persistence加分: 每在Top30中出现1次加N分 (0=关闭)
) -> dict:
    """主回测循环"""
    # 获取所有交易日
    all_dates = set()
    for df in daily_data.values():
        all_dates.update(df.index)
    trading_dates = sorted(d for d in all_dates
                          if str(d.date()) >= start_date
                          and (end_date is None or str(d.date()) <= end_date))

    logger.info(f"Backtest: {len(trading_dates)} trading days, "
                f"{len(daily_data)} stocks, capital={capital:,.0f}")

    pm = PortfolioManager(capital, max_positions,
                           friction_rate=0.0 if no_friction else TOTAL_FRICTION)
    pm.d10_winner = d10_winner
    pm.d20_upgrade = d20_upgrade
    classifier = RegimeClassifier()

    diagnostics_log = []  # Deployment Stack 每层每日快照

    total_days = len(trading_dates)
    for day_idx, date in enumerate(trading_dates):
        # ── 每日 mark-to-market（用当日收盘价估值，不做决策）──
        pm.mark_to_market(daily_data, date)
        pm.update_holding_days(daily_data, date)

        # ── Environment Layer: 市场环境感知自动调整仓位 ──
        effective_winner_cap = winner_max_pct
        effective_multiplier = winner_multiplier
        if environment_layer and day_idx > 0 and day_idx % 20 == 0:
            pm.update_environment(date, lookback_days=40)
            q = pm.env_quality
            if q == "defense":
                effective_winner_cap = winner_max_pct * 0.67   # 15% → 10%
                effective_multiplier = 1.0
            elif q == "caution":
                effective_winner_cap = winner_max_pct * 0.80   # 15% → 12%
                effective_multiplier = max(1.0, (winner_multiplier or 1.5) * 0.87)
            elif q == "trend_boost":
                effective_winner_cap = min(winner_max_pct * 1.33, 0.25)  # 15% → 20%
                effective_multiplier = winner_multiplier  # 1.5x 不变
            # normal: keep defaults

        # ── Trend Tilt: 趋势强月份提升赢家仓位上限 ──
        if trend_tilt and day_idx > 0 and day_idx % 20 == 0:
            # Compute market-wide 60d average return
            mkt_rets = []
            for code, df in daily_data.items():
                if date in df.index:
                    idx = df.index.get_loc(date)
                    if idx >= 60:
                        ret60 = df.iloc[idx]['close'] / df.iloc[idx - 60]['close'] - 1
                        mkt_rets.append(ret60)
            if len(mkt_rets) > 100:
                mkt_avg_ret60 = sum(mkt_rets) / len(mkt_rets)
                if mkt_avg_ret60 > trend_tilt_threshold:
                    effective_winner_cap = min(winner_max_pct * trend_tilt_mult, 0.25)
                    logger.debug(f"  TrendTilt: mkt60d={mkt_avg_ret60:.1%} cap={effective_winner_cap:.0%}")

        # ── Winner Sizing: Day10 赢家追加资本 ──
        if winner_multiplier is not None and winner_multiplier > 1.0:
            pm.rebalance_winners(daily_data, date,
                                 multiplier=effective_multiplier or winner_multiplier,
                                 max_single_pct=effective_winner_cap,
                                 bucket_sizing=bucket_sizing)

        # ── State Machine: Day20 状态确认 ──
        if state_machine:
            pm.check_day20_state(daily_data, date, winner_max_pct=effective_winner_cap)

        # ── 信号计算使用前一日数据，避免 look-ahead ──
        #   昨天收盘 → 昨晚算信号 → 今天执行
        signal_date = trading_dates[day_idx - 1] if day_idx > 0 else date

        # ── Regime 分类（基于 signal_date 及之前的数据）──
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

        # ── 检查退出（用 signal_date 数据做重评分，当日价格做止损判断）──
        exit_codes = pm.check_exits(daily_data, signal_date, regime_mod,
                                     daily_data, industry_map, execute_date=date,
                                     min_hold_override=min_hold_override,
                                     winner_mode=winner_mode)
        for code in exit_codes:
            pm.sell(code, daily_data, date, reason="exit_signal")  # 以今日收盘价执行

        # ── 确定目标仓位数 ──
        if fixed_positions is not None:
            target_positions = fixed_positions
            effective_exposure = fixed_positions / max_positions if max_positions > 0 else 0.5
        else:
            effective_exposure = exposure_override if exposure_override is not None else regime_result.exposure_scale
            target_positions = int(max_positions * effective_exposure)
            target_positions = max(3, min(target_positions, max_positions))  # 至少 3 只

        # ── 补仓（用 signal_date 数据选股，今日收盘价买入）──
        slots_to_fill = target_positions - pm.position_count
        if slots_to_fill > 0 and winner_first and winner_mode:
            # ── Winner-First: 先给现有赢家加码 ──
            # 找出 D10>threshold 且未到 cap 的持仓，优先加仓
            for code, pos in list(pm.positions.items()):
                d10 = pos.get("d10_return", None)
                if d10 is None or d10 <= pm.d10_winner:
                    continue
                # 已在 Day10 执行过 ADD，不再重复
                if pos.get("pyramid_added"):
                    continue
                # 检查是否已在 cap
                price = pm.get_price(code, daily_data, date)
                if not price:
                    continue
                current_mv = pos.get("market_value", pos["shares"] * price)
                cap = pm.initial_capital * winner_max_pct
                if current_mv >= cap * 0.9:  # 已接近上限
                    continue
                # 追加到 cap
                additional = min(cap - current_mv, pm.cash * 0.95)
                if additional <= 0:
                    continue
                shares_add = int(additional / price / 100) * 100
                if shares_add < 100:
                    continue
                gross_cost = shares_add * price
                costs = pm._calc_costs(gross_cost, is_sell=False)
                add_cost = gross_cost + costs["total"]
                if add_cost > pm.cash:
                    continue
                pm.cash -= add_cost
                pm.total_cost_commission += costs["commission"]
                pm.total_cost_impact += costs["impact"]
                pm.total_cost_all += costs["total"]
                pos["shares"] += shares_add
                pos["cost"] += add_cost
                pos["market_value"] = pos["shares"] * price
                pos["entry_price"] = pos["cost"] / pos["shares"]
                pos["winner_first_add"] = True
                pm.trade_log.append({
                    "date": str(date.date()), "code": code,
                    "action": "ADD_WF",
                    "price": round(price, 2), "shares": shares_add,
                    "gross_amount": round(gross_cost, 2),
                    "cost_total": round(costs["total"], 2),
                    "d10_return": round(d10, 4),
                })

        if slots_to_fill > 0:
            exclude = set(pm.positions.keys())
            candidates = daily_select(
                daily_data, industry_map, signal_date, regime_mod,
                exclude_codes=exclude, top_n=slots_to_fill * 3,
                persistence_bonus=persistence_bonus,
            )

            bought = 0
            for c in candidates:
                if bought >= slots_to_fill:
                    break
                # 跳过已在持仓中的
                if c["code"] in pm.positions:
                    continue
                if pm.buy(c["code"], daily_data, date, regime_mod, score=c["score"]):
                    bought += 1

        # ── 记录净值和持仓快照 ──
        pm.record_equity(date)
        pm.record_position_snapshot(date)

        # ── Deployment Stack 诊断 ──
        total_val = pm.total_value
        pos_value = sum(p.get("market_value", 0) for p in pm.positions.values())
        actual_deployment = pos_value / total_val if total_val > 0 else 0
        drawdown_pct = (total_val / capital - 1) * 100

        # 模拟 Risk Veto：基于回撤的分级（与 state_manager 的 drawdown_status 逻辑一致）
        peak_equity = max(r["total_value"] for r in pm.equity_curve) if pm.equity_curve else capital
        dd_from_peak = (total_val / peak_equity - 1) * 100
        if dd_from_peak <= -25:
            dd_tier, dd_cap = "survival", 0.30
        elif dd_from_peak <= -15:
            dd_tier, dd_cap = "red", 0.50
        elif dd_from_peak <= -8:
            dd_tier, dd_cap = "yellow", 0.70
        else:
            dd_tier, dd_cap = "normal", 1.0

        regime_exposure = effective_exposure
        target_exposure = regime_exposure
        # Risk cap: 简化版 risk assessment（基于 actual_deployment 偏高时自动收紧）
        risk_cap = 1.0  # 当前 replay 未接入完整 risk 系统，用 1.0 表示无额外压制
        allowed_exposure = min(regime_exposure, risk_cap, dd_cap)
        veto_reason = []
        if dd_cap < regime_exposure:
            veto_reason.append(f"drawdown({dd_tier}={dd_cap})")
        if risk_cap < regime_exposure:
            veto_reason.append(f"risk({risk_cap})")

        diagnostics_log.append({
            "date": str(date.date()),
            "regime": regime_result.regime,
            "trendiness": round(regime_result.trendiness_score, 3),
            "regime_exposure": regime_exposure,
            "risk_cap": risk_cap,
            "dd_cap": dd_cap,
            "dd_tier": dd_tier,
            "dd_from_peak_pct": round(dd_from_peak, 1),
            "allowed_exposure": round(allowed_exposure, 3),
            "target_positions": target_positions,
            "actual_positions": pm.position_count,
            "actual_deployment_pct": round(actual_deployment * 100, 1),
            "veto_active": len(veto_reason) > 0,
            "veto_reason": " + ".join(veto_reason) if veto_reason else "",
            "env_quality": pm.env_quality if environment_layer else "off",
            "env_winner_freq": round(pm.env_winner_freq, 3) if environment_layer else 0,
        })

        # 进度
        if (day_idx + 1) % 200 == 0:
            total = pm.total_value
            ret = (total / capital - 1) * 100
            logger.info(f"  [{day_idx+1}/{total_days}] {date.date()} "
                       f"equity={total:,.0f} ({ret:+.2f}%) "
                       f"positions={pm.position_count} "
                       f"regime={regime_result.regime}")

    # ── Stage 0: Write position_registry and winner_registry ──
    if pm.position_snapshots:
        import pandas as _pd
        from pathlib import Path as _Path

        # Position Registry
        pos_df = _pd.DataFrame(pm.position_snapshots)
        pos_df["date"] = _pd.to_datetime(pos_df["date"])
        pos_df = pos_df.set_index("date").sort_index()
        reg_path = _Path(__file__).parent.parent / "data" / "position_registry_replay.parquet"
        pos_df.to_parquet(reg_path, index=True)
        logger.info(f"Position registry saved: {len(pos_df)} rows → {reg_path}")

        # Winner Registry (daily aggregation)
        winner_rows = []
        for d, group in pos_df.groupby(pos_df.index):
            total = len(group)
            winners = group[group["winner_flag"] == "WINNER"]
            losers = group[group["winner_flag"] == "LOSER"]
            wc = len(winners)
            wr = wc / total if total > 0 else 0
            wq = len(winners[winners["cum_return"] > 0.20]) / wc if wc > 0 else 0
            winner_rows.append({
                "date": d,
                "total_positions": total,
                "winner_count": wc,
                "winner_ratio": round(wr, 4),
                "winner_quality": round(wq, 4),
                "winner_avg_return": round(float(winners["cum_return"].mean()), 4) if wc > 0 else 0.0,
                "loser_count": len(losers),
                "neutral_count": total - wc - len(losers),
            })

        wr_df = _pd.DataFrame(winner_rows).set_index("date").sort_index()
        wr_path = _Path(__file__).parent.parent / "data" / "winner_registry_replay.parquet"
        wr_df.to_parquet(wr_path, index=True)
        logger.info(f"Winner registry saved: {len(wr_df)} rows → {wr_path}")

    return _compute_summary(pm, capital, trading_dates, diagnostics_log)


# ═══════════════════════════════════════════════
# 结果汇总
# ═══════════════════════════════════════════════

def _compute_summary(pm: PortfolioManager, capital: float,
                     trading_dates: list, diagnostics_log: list = None) -> dict:
    """计算回测统计"""
    equity = pd.DataFrame(pm.equity_curve)
    if equity.empty:
        return {"error": "no trades"}

    equity["date"] = pd.to_datetime(equity["date"])
    equity = equity.set_index("date")
    equity["daily_return"] = equity["total_value"].pct_change()

    # 基本指标
    final_value = equity["total_value"].iloc[-1]
    total_return = (final_value / capital - 1) * 100
    n_days = len(equity)
    n_years = n_days / 252

    # 年化收益
    ann_return = ((final_value / capital) ** (1 / n_years) - 1) * 100 if n_years > 0 else 0

    # 最大回撤
    peak = equity["total_value"].cummax()
    drawdown = (equity["total_value"] / peak - 1) * 100
    max_dd = drawdown.min()

    # Sharpe
    daily_ret = equity["daily_return"].dropna()
    if len(daily_ret) > 0 and daily_ret.std() > 0:
        sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252)
    else:
        sharpe = 0

    # Calmar
    calmar = ann_return / abs(max_dd) if max_dd != 0 else 0

    # Turnover
    trades = pd.DataFrame(pm.trade_log)
    # ── 成本分解 ──
    cost_breakdown = {}
    if not trades.empty and "cost_total" in trades.columns:
        total_cost = trades["cost_total"].sum()
        cost_by_action = trades.groupby("action")["cost_total"].sum().to_dict()
        cost_by_action_pct = trades.groupby("action")["cost_total"].sum()
        cost_by_action_pct = (cost_by_action_pct / total_cost * 100).to_dict() if total_cost > 0 else {}

        # Total turnover amount for cost ratio
        gross_amounts = 0
        if "gross_amount" in trades.columns:
            gross_amounts = trades["gross_amount"].sum()

        cost_breakdown = {
            "total_cost": round(total_cost, 2),
            "total_commission": round(pm.total_cost_commission, 2),
            "total_stamp_duty": round(pm.total_cost_stamp, 2),
            "total_impact": round(pm.total_cost_impact, 2),
            "cost_pct_final_value": round(total_cost / final_value * 100, 2) if final_value > 0 else 0,
            "cost_pct_return": round(total_cost / (final_value - capital) * 100, 2) if final_value > capital else 0,
            "total_gross_amount": round(gross_amounts, 2),
            "cost_pct_gross": round(total_cost / gross_amounts * 100, 2) if gross_amounts > 0 else 0,
            "cost_by_action": {k: round(v, 2) for k, v in cost_by_action.items()},
            "cost_pct_by_action": {k: round(v, 1) for k, v in cost_by_action_pct.items()},
        }

        # SM 阶段成本: ADD (Day10) vs ADD_SM (Day20)
        add_cost = cost_by_action.get("ADD", 0)
        add_sm_cost = cost_by_action.get("ADD_SM", 0)
        if add_cost or add_sm_cost:
            n_adds = len(trades[trades["action"] == "ADD"]) if "ADD" in cost_by_action else 0
            n_add_sm = len(trades[trades["action"] == "ADD_SM"]) if "ADD_SM" in cost_by_action else 0
            cost_breakdown["sm_stage_costs"] = {
                "day10_add": {"n": n_adds, "total_cost": round(add_cost, 2)},
                "day20_add_sm": {"n": n_add_sm, "total_cost": round(add_sm_cost, 2)},
            }

    if not trades.empty:
        buys = trades[trades["action"] == "BUY"]
        sells = trades[trades["action"] == "SELL"]
        total_turnover = len(buys) + len(sells)
        avg_daily_turnover = total_turnover / n_days if n_days > 0 else 0
        avg_trades_per_day = avg_daily_turnover
        # 胜率
        if not sells.empty and "pnl" in sells.columns:
            win_rate = (sells["pnl"] > 0).mean() * 100
            avg_win = sells[sells["pnl"] > 0]["pnl_pct"].mean() if (sells["pnl"] > 0).any() else 0
            avg_loss = sells[sells["pnl"] < 0]["pnl_pct"].mean() if (sells["pnl"] < 0).any() else 0
            avg_hold = sells["days_held"].mean() if "days_held" in sells.columns else 0
        else:
            win_rate = avg_win = avg_loss = avg_hold = 0
    else:
        win_rate = avg_win = avg_loss = avg_hold = 0
        avg_daily_turnover = 0

    # 按年统计
    equity["year"] = equity.index.year
    yearly = equity.groupby("year").agg(
        yearly_return=("total_value", lambda x: (x.iloc[-1] / x.iloc[0] - 1) * 100),
        max_drawdown=("total_value", lambda x: (x / x.cummax() - 1).min() * 100),
    ).round(2)

    # 按 regime 统计（需要 regime 信息，简化处理）
    # 采样每天的 regime（从 equity curve 和 backtest 日志中获取）

    # ── Deployment Stack 按 Regime 聚合 ──
    regime_diag = {}
    if diagnostics_log:
        diag_df = pd.DataFrame(diagnostics_log)
        for regime in ["趋势市", "轮动市", "混沌市"]:
            subset = diag_df[diag_df["regime"] == regime]
            if subset.empty:
                continue
            regime_diag[regime] = {
                "n_days": len(subset),
                "pct_of_total": round(len(subset) / len(diag_df) * 100, 1),
                "avg_trendiness": round(subset["trendiness"].mean(), 3),
                "target_exposure": round(subset["regime_exposure"].mean() * 100, 0),
                "target_positions": round(subset["target_positions"].mean(), 1),
                "actual_positions": round(subset["actual_positions"].mean(), 1),
                "actual_deployment_pct": round(subset["actual_deployment_pct"].mean(), 1),
                "avg_dd_from_peak": round(subset["dd_from_peak_pct"].mean(), 1),
                "veto_triggered_pct": round(subset["veto_active"].mean() * 100, 1),
                "avg_allowed_exposure": round(subset["allowed_exposure"].mean() * 100, 0),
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
        "avg_daily_turnover": round(avg_daily_turnover, 2),
        "total_trades": len(trades),
        "win_rate_pct": round(win_rate, 1),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "avg_hold_days": round(avg_hold, 1),
        "yearly": yearly.to_dict(),
        "equity_curve": equity.reset_index().to_dict("records"),
        "trade_log": pm.trade_log,
        "deployment_stack": regime_diag,
        "diagnostics_log": diagnostics_log if diagnostics_log else [],
        "cost_breakdown": cost_breakdown,
    }


# ═══════════════════════════════════════════════
# 输出
# ═══════════════════════════════════════════════

def print_report(result: dict):
    print()
    print("=" * 70)
    print("  组合级回测报告")
    print("=" * 70)
    print(f"  本金:         {result['capital']:,.0f}")
    print(f"  终值:         {result['final_value']:,.0f}")
    print(f"  总收益:       {result['total_return_pct']:+.2f}%")
    print(f"  年化收益:     {result['ann_return_pct']:+.2f}%")
    print(f"  最大回撤:     {result['max_drawdown_pct']:.2f}%")
    print(f"  Sharpe:       {result['sharpe']:.3f}")
    print(f"  Calmar:       {result['calmar']:.3f}")
    print(f"  回测天数:     {result['n_days']}")
    print(f"  回测年数:     {result['n_years']}")
    print(f"  平均持仓数:   {result['avg_positions']:.1f}")
    print(f"  总交易次数:   {result['total_trades']}")
    print(f"  日均换手:     {result['avg_daily_turnover']:.2f}")
    print(f"  胜率:         {result['win_rate_pct']:.1f}%")
    print(f"  平均盈利:     {result['avg_win_pct']:+.2f}%")
    print(f"  平均亏损:     {result['avg_loss_pct']:+.2f}%")
    print(f"  平均持有:     {result['avg_hold_days']:.1f} 天")
    print()
    print("  年度收益:")
    yearly = result.get("yearly", {})
    if "yearly_return" in yearly:
        years = sorted(yearly["yearly_return"].keys())
        for y in years:
            ret = yearly["yearly_return"][y]
            dd = yearly["max_drawdown"][y]
            print(f"    {int(y)}: {ret:+.2f}%  (maxDD: {dd:.2f}%)")
    # ── 交易成本明细 ──
    cb = result.get("cost_breakdown", {})
    if cb and cb.get("total_cost", 0) > 0:
        print()
        print("=" * 70)
        print("  交易成本明细 (A股真实费率)")
        print("=" * 70)
        print(f"  成本模型: 佣金万2.5 + 印花税万5(卖出) + 冲击0.10%")
        print(f"  总成本:     ¥{cb['total_cost']:,.0f}")
        print(f"    - 佣金:   ¥{cb['total_commission']:,.0f}")
        print(f"    - 印花税: ¥{cb['total_stamp_duty']:,.0f}")
        print(f"    - 冲击:   ¥{cb['total_impact']:,.0f}")
        print(f"  成本/终值:  {cb['cost_pct_final_value']:.2f}%")
        print(f"  成本/利润:  {cb['cost_pct_return']:.2f}%")
        print(f"  总成交金额: ¥{cb.get('total_gross_amount', 0):,.0f}")
        print(f"  成本/成交:  {cb.get('cost_pct_gross', 0):.2f}%")
        print()
        print("  按交易类型:")
        for action in ["BUY", "SELL", "ADD", "ADD_SM"]:
            act_cost = cb.get("cost_by_action", {}).get(action, 0)
            act_pct = cb.get("cost_pct_by_action", {}).get(action, 0)
            if act_cost > 0:
                print(f"    {action:<8} ¥{act_cost:>10,.0f}  ({act_pct:.1f}%)")

        # SM 阶段成本
        sm_stage = cb.get("sm_stage_costs", {})
        if sm_stage:
            print()
            print("  State Machine 阶段成本:")
            d10 = sm_stage.get("day10_add", {})
            d20 = sm_stage.get("day20_add_sm", {})
            if d10.get("n", 0) > 0:
                print(f"    Day10 ADD:  {d10['n']}笔  ¥{d10['total_cost']:,.0f}")
            if d20.get("n", 0) > 0:
                print(f"    Day20 ADD_SM: {d20['n']}笔  ¥{d20['total_cost']:,.0f}")
        print("=" * 70)

    # ── Deployment Stack 按 Regime 分解 ──
    stack = result.get("deployment_stack", {})
    if stack:
        print()
        print("=" * 80)
        print("  Deployment Stack 按 Regime 分解")
        print("  每一层对仓位的压缩效果")
        print("=" * 80)

        header = (f"  {'Regime':<8} {'天数':>6} {'占比':>6} "
                  f"{'目标仓位':>8} {'目标只数':>8} {'实际只数':>8} {'实际部署':>8} "
                  f"{'Veto%':>6}")
        print(header)
        print("  " + "-" * 72)

        for regime in ["趋势市", "轮动市", "混沌市"]:
            d = stack.get(regime)
            if d is None:
                continue
            row = (f"  {regime:<8} {d['n_days']:>6} {d['pct_of_total']:>5.1f}% "
                   f"{d['target_exposure']:>7.0f}% {d['target_positions']:>8.1f} "
                   f"{d['actual_positions']:>8.1f} {d['actual_deployment_pct']:>7.1f}% "
                   f"{d['veto_triggered_pct']:>5.1f}%")
            print(row)

        print()
        print("  ── 诊断 ──")
        # 找出压缩最严重的环节
        chaos = stack.get("混沌市", {})
        rotation = stack.get("轮动市", {})
        if chaos and rotation:
            chaos_compression = chaos.get("target_exposure", 20) - chaos.get("actual_deployment_pct", 10)
            rot_compression = rotation.get("target_exposure", 50) - rotation.get("actual_deployment_pct", 44)
            print(f"  混沌市: 目标 {chaos.get('target_exposure',0):.0f}% → 实际 {chaos.get('actual_deployment_pct',0):.1f}%  "
                  f"压缩 {chaos_compression:.0f}pp")
            print(f"  轮动市: 目标 {rotation.get('target_exposure',0):.0f}% → 实际 {rotation.get('actual_deployment_pct',0):.1f}%  "
                  f"压缩 {rot_compression:.0f}pp")
        print("=" * 80)


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="组合级回测")
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL, help="初始资金")
    parser.add_argument("--start", type=str, default="2019-01-02", help="起始日期")
    parser.add_argument("--end", type=str, default=None, help="结束日期")
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS, help="最大持仓数")
    parser.add_argument("--fixed-positions", type=int, default=None,
                        help="固定持仓数 (覆盖 adaptive exposure, 用于归因实验)")
    parser.add_argument("--exposure-override", type=float, default=None,
                        help="覆盖 exposure_scale (0.2=20%%, 用于弹性测试)")
    parser.add_argument("--min-hold", type=int, default=None,
                        help="强制最小持有天数 (覆盖 profile 的 min_holding)")
    parser.add_argument("--winner-mode", action="store_true",
                        help="Day10分类: <-5%允许早退, >10%保护赢家")
    parser.add_argument("--winner-multiplier", type=float, default=None,
                        help="Day10赢家加仓倍数 (1.5=加50%%, 2.0=翻倍, None=不加仓)")
    parser.add_argument("--winner-max-pct", type=float, default=0.12,
                        help="赢家加仓后单票上限 (默认 0.12=12%%)")
    parser.add_argument("--d10-winner", type=float, default=0.10,
                        help="Day10赢家阈值 (默认 0.10=10%%)")
    parser.add_argument("--d20-upgrade", type=float, default=0.20,
                        help="Day20升级阈值 (默认 0.20=20%%)")
    parser.add_argument("--state-machine", action="store_true",
                        help="启用持仓状态机: Day20确认分歧带(10-15%), 升级/降级")
    parser.add_argument("--bucket-sizing", action="store_true",
                        help="启用4档Bucket Sizing: T2(10-20%=12%) T3(20-35%=15%) T4(>35%=20%)")
    parser.add_argument("--trend-tilt", action="store_true",
                        help="趋势强月份提升赢家仓位上限 (15%%->20%%)")
    parser.add_argument("--trend-tilt-threshold", type=float, default=0.015,
                        help="60d市场均收益阈值 (默认 0.015=1.5%%)")
    parser.add_argument("--trend-tilt-mult", type=float, default=1.33,
                        help="趋势强时仓位乘数 (默认 1.33: 15%%->20%%)")
    parser.add_argument("--no-friction", action="store_true", help="零交易成本（用于对比毛/净收益）")
    parser.add_argument("--winner-first", action="store_true",
                        help="退出资金优先分配给现有赢家加码，剩余才买新候选")
    parser.add_argument("--environment-layer", action="store_true",
                        help="启用市场环境感知: Alpha稀缺时自动降仓")
    parser.add_argument("--save", action="store_true", help="保存净值曲线 CSV")
    parser.add_argument("--save-trades", action="store_true", help="保存交易记录 CSV")
    parser.add_argument("--persistence-bonus", type=float, default=0,
                        help="Persistence加分: 每在Top30中出现1次加N分 (0=关闭)")
    args = parser.parse_args()

    t0 = time.time()

    # 加载数据
    logger.info("Loading universe...")
    daily_data, industry_map = load_universe()

    # 跑回测
    result = run_backtest(
        daily_data, industry_map,
        capital=args.capital,
        start_date=args.start,
        end_date=args.end,
        max_positions=args.max_positions,
        fixed_positions=args.fixed_positions,
        exposure_override=args.exposure_override,
        min_hold_override=args.min_hold,
        winner_mode=args.winner_mode,
        winner_multiplier=args.winner_multiplier,
        winner_max_pct=args.winner_max_pct,
        state_machine=args.state_machine,
        d10_winner=args.d10_winner,
        d20_upgrade=args.d20_upgrade,
        bucket_sizing=args.bucket_sizing,
        trend_tilt=args.trend_tilt,
        trend_tilt_threshold=args.trend_tilt_threshold,
        trend_tilt_mult=args.trend_tilt_mult,
        no_friction=args.no_friction,
        winner_first=args.winner_first,
        environment_layer=args.environment_layer,
        persistence_bonus=args.persistence_bonus,
    )

    elapsed = time.time() - t0
    logger.info(f"Backtest completed in {elapsed:.1f}s")

    # 输出
    print_report(result)

    # 保存
    if args.save and "equity_curve" in result:
        curve_df = pd.DataFrame(result["equity_curve"])
        out_path = ROOT / "output" / "portfolio_equity.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        curve_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info(f"Equity curve saved: {out_path}")

    if args.save_trades and "trade_log" in result:
        trades_df = pd.DataFrame(result["trade_log"])
        out_path = ROOT / "output" / "portfolio_trades.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        trades_df.to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info(f"Trade log saved: {out_path}")

    return result


if __name__ == "__main__":
    main()
