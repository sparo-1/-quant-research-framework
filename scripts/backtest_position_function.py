#!/usr/bin/env python3
"""
Position Function Backtest — 工厂理论→仓位映射 全量验证

基于 Factory v3 框架, 用统一仓位函数替换原有的:
  - entry allocation (STAGE_ALLOC)
  - upgrade mechanism (UPGRADE_TIERS)
  - stop thresholds (get_stop_threshold)

核心: position = f(factory_stage, survival_days, d60_slope, slow_burn, power_law)
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time, argparse
import pandas as pd, numpy as np
from collections import defaultdict
from loguru import logger
from src.data_fetcher import get_industry_mapping
from src.factory_detector import build_pit_signal_maps, get_available_signal_month
from src.config import DAILY_DIR, DATA_DIR
from src.position_function import (
    compute_position, compute_slow_burn_score, compute_power_law_score,
    PositionDecision, STAGE_BASE, MAX_SINGLE_POSITION,
)

# ═══════════════════════════════════════════════
# Parameters (same base as v3)
# ═══════════════════════════════════════════════
INITIAL_CAPITAL = 1_000_000
MAX_POSITIONS = 10
CASH_RESERVE = 0.10
COMMISSION = 0.0015  # same as Factory v3

LOOKBACK_DAYS = 120
STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'ACTIVE': 0.7, 'IGNITION': 0.5, 'WARNING': 0.3}
MIN_HOLD_DAYS = 30
WINNER_HOLD_DAYS = 180
MAX_HOLD_DAYS = 540

PRIORITY_CODES = {'601012','002460','300014','600760','603799','300017','300601',
                  '300274','300308','300059','002261','002466','300033','000977',
                  '300347','300604','600460','002463','002371','601127',
                  '002821','300122','300661','600171'}

# ═══════════════════════════════════════════════
# Data loading (same as v3)
# ═══════════════════════════════════════════════

def load_stock_data(code):
    prefix = code[:3]
    frames = []
    for yr in range(2013, 2027):
        f = DAILY_DIR / prefix / f'{code}_{yr}.parquet'
        if f.exists():
            df = pd.read_parquet(f)
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.set_index('date')
            frames.append(df)
    if not frames: return None
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated()]

def get_trading_dates(start="2013-01-01", end="2026-06-26"):
    s = load_stock_data("000001")
    if s is None: return pd.date_range(start, end, freq="B").tolist()
    m = (s.index >= start) & (s.index <= end)
    return sorted(s.index[m].tolist())

def is_genuine_factory_fn(signals_df, industry, month_str):
    prior = signals_df[(signals_df['ind']==industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE','DEATH'])).sum() >= 2

# ═══════════════════════════════════════════════
# Scoring (original + position function params)
# ═══════════════════════════════════════════════

def compute_score_with_params(code: str, today: pd.Timestamp, stock_cache: dict,
                               ind: str, month_str: str, signals_df, factory_stage: str) -> dict | None:
    """计算选股评分 + 仓位函数输入参数"""
    if code not in stock_cache:
        stock_cache[code] = load_stock_data(code)
    df = stock_cache.get(code)
    if df is None: return None

    hist = df[df.index <= today]
    if len(hist) < LOOKBACK_DAYS: return None

    close = hist["close"]
    tc = float(close.iloc[-1])

    # 历史收益
    ret_30d = (tc / close.iloc[-min(31, len(close))] - 1) if len(close) >= 31 else 0
    ret_60d = (tc / close.iloc[-min(61, len(close))] - 1) if len(close) >= 61 else 0
    ret_90d = (tc / close.iloc[-min(91, len(close))] - 1) if len(close) >= 91 else 0

    # MA
    ma20 = close.rolling(20).mean().iloc[-1]
    ma60 = close.rolling(60).mean().iloc[-1]

    # 波动率
    daily_ret = close.pct_change().dropna()
    vol_60d = float(daily_ret.tail(60).std())

    # 量趋势
    vol_trend = 0
    if "volume" in hist.columns:
        vol = hist["volume"]
        v20_avg = vol.tail(20).mean() if len(vol) >= 20 else vol.mean()
        v60_avg = vol.tail(60).mean() if len(vol) >= 60 else vol.mean()
        vol_trend = (v20_avg / v60_avg - 1) if v60_avg > 0 else 0

    # ── 原版评分 (用于选股排序) ──
    score = 0
    if 0.02 <= ret_30d <= 0.20: score += 30
    elif ret_30d > 0.40: score -= 20
    elif ret_30d < -0.10: score -= 10
    if 0.05 <= ret_60d <= 0.40: score += 20
    elif ret_60d > 0.80: score -= 15
    if tc > ma20: score += 10
    if tc > ma60: score += 10
    if vol_60d < 0.025: score += 15
    elif vol_60d < 0.04: score += 5
    elif vol_60d > 0.06: score -= 10
    if -0.2 <= vol_trend <= 0.5: score += 5
    elif vol_trend > 1.0: score -= 10
    if code in PRIORITY_CODES: score += 50

    # ── 仓位函数参数 ──
    is_genuine = is_genuine_factory_fn(signals_df, ind, month_str)
    slow_burn = compute_slow_burn_score(hist, tc, ret_30d, vol_60d)

    # 受精卵判断: 股票在行业工厂信号前已处于上升趋势
    is_fertilized = False
    if len(close) >= 120:
        ret_120d = (tc / close.iloc[-min(121, len(close))] - 1) if len(close) >= 121 else 0
        if ret_120d > 0.15 and slow_burn > 0.5:
            is_fertilized = True

    return {
        'code': code, 'price': tc, 'score': score,
        'ret_30d': ret_30d, 'ret_60d': ret_60d, 'vol_60d': vol_60d,
        'above_ma20': tc > ma20, 'above_ma60': tc > ma60,
        'slow_burn_score': slow_burn,
        'is_genuine_factory': is_genuine,
        'is_fertilized_egg': is_fertilized,
    }

# ═══════════════════════════════════════════════
# Main Backtest
# ═══════════════════════════════════════════════

def run_position_backtest(start_date="2013-01-01", end_date="2026-06-26", use_filter=True):
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    im = get_industry_mapping(strict=True)
    lc['ind'] = lc['code'].map(im).fillna('?')

    state_map, signal_available, signals = build_pit_signal_maps(lc, im)

    dates = get_trading_dates(start=start_date, end=end_date)
    logger.info(f"Position Function Backtest: {len(dates)} days, filter={use_filter}")

    cash = INITIAL_CAPITAL
    positions = {}
    equity_log = []
    trade_log = []
    stock_cache = {}

    def get_price(code, d):
        if code not in stock_cache:
            stock_cache[code] = load_stock_data(code)
        df = stock_cache.get(code)
        if df is None: return None
        b = df[df.index <= d]
        return float(b["close"].iloc[-1]) if len(b) > 0 else None

    def current_equity():
        return cash + sum(p.get('market_value', 0) for p in positions.values())

    # ── Main loop ──
    for day_idx, today in enumerate(dates):
        month_str = today.strftime("%Y-%m")
        signal_month = get_available_signal_month(today, signal_available)
        signal_context_month = signal_month or month_str
        ind_stages = state_map.get(signal_month, {}) if signal_month else {}

        # ── Mark-to-market + 仓位函数重算 ──
        for code, pos in list(positions.items()):
            price = get_price(code, today)
            if price is None: continue
            pos['current_price'] = price
            pos['market_value'] = price * pos['shares']
            pos['cum_return'] = price / pos['entry_price'] - 1
            pos['holding_days'] = (today.date() - pos['entry_date']).days
            hd = pos['holding_days']; cr = pos['cum_return']

            # D60 数据: 记录 D60 时的状态
            if hd >= 50 and hd <= 70 and 'd60_return' not in pos:
                pos['d60_return'] = cr
                # 估算 D60 斜率: 用最近30天的趋势
                if hd >= 60:
                    df = stock_cache.get(code)
                    if df is not None and len(df) > 0:
                        b = df[df.index <= today]
                        if len(b) >= 30:
                            ret_recent = float(b['close'].iloc[-1] / b['close'].iloc[-30] - 1)
                            pos['d60_slope'] = ret_recent / 30  # 日均斜率

            d60_ret = pos.get('d60_return', cr if hd >= 60 else 0)
            d60_slope = pos.get('d60_slope', 0)

            # ── 仓位函数: 计算当前应有权重和止损 ──
            pd_decision = compute_position(
                factory_stage=pos.get('entry_stage', 'ACTIVE'),
                is_genuine_factory=pos.get('is_genuine_factory', False),
                survival_days=hd,
                d60_return=d60_ret,
                d60_slope=d60_slope,
                slow_burn_score=pos.get('slow_burn_score', 0),
                power_law_score=pos.get('power_law_score', 0),
                winner_score=0,
                is_fertilized_egg=pos.get('is_fertilized_egg', False),
            )
            pos['_target_weight'] = pd_decision.entry_weight * pd_decision.upgrade_multiplier
            pos['_stop_threshold'] = pd_decision.stop_threshold
            pos['_trust_zone'] = pd_decision.trust_zone_eligible

            # ── Exit check (使用仓位函数的动态止损) ──
            exit_reason = None
            stop = pos.get('_stop_threshold', -0.15)
            in_trust = pos.get('_trust_zone', False)

            if cr <= stop and hd >= MIN_HOLD_DAYS:
                if not (pos.get('slow_burn_score', 0) > 0.7 and hd < WINNER_HOLD_DAYS):
                    if not in_trust:
                        exit_reason = 'HARD_STOP'
            if hd >= MAX_HOLD_DAYS:
                exit_reason = 'MAX_HOLD'
            stage_now = ind_stages.get(pos.get('ind', '?'), '?')
            if stage_now in ('DECLINE','DEATH') and hd >= MIN_HOLD_DAYS:
                exit_reason = f'FACTORY_{stage_now}'
            if exit_reason:
                pos['exit_signal'] = exit_reason

        # Execute exits
        for code in [c for c, p in positions.items() if p.get('exit_signal')]:
            pos = positions[code]
            sell_amt = pos['market_value']
            cash += sell_amt * (1 - COMMISSION)
            trade_log.append({
                'date': today, 'code': code, 'action': 'SELL',
                'reason': pos['exit_signal'], 'return': pos['cum_return'],
                'hold_days': pos['holding_days'], 'amount': sell_amt,
                'ind': pos.get('ind','?'),
                'slow_burn': pos.get('slow_burn_score', 0),
                'was_genuine': pos.get('is_genuine_factory', False),
                'entry_stage': pos.get('entry_stage', '?'),
                'power_law_score': pos.get('power_law_score', 0),
                'target_weight': pos.get('_target_weight', 0),
                'stop_threshold': pos.get('_stop_threshold', 0),
                'upgraded': pos.get('upgraded', 0),
            })
            del positions[code]

        # ── Upgrade: 仓位函数驱动的非线性加仓 ──
        eq_val = current_equity()
        for code, pos in positions.items():
            hd = pos.get('holding_days', 0)
            target_wt = pos.get('_target_weight', 0.05)
            current_wt = pos.get('market_value', 0) / eq_val if eq_val > 0 else 0

            # 如果目标权重 > 当前权重 * 0.8 → 加仓
            if current_wt < target_wt * 0.80 and hd >= 60:
                needed = target_wt * eq_val - pos['market_value']
                price = pos.get('current_price', 0)
                if price > 0 and needed > 0 and cash > 0:
                    buy_amt = min(needed, cash * 0.3)
                    shares_to_add = int(buy_amt / price / 100) * 100
                    if shares_to_add >= 100:
                        cost = shares_to_add * price * (1 + COMMISSION)
                        if cost <= cash:
                            cash -= cost
                            pos['shares'] += shares_to_add
                            pos['market_value'] = pos['shares'] * price
                            pos['upgraded'] = pos.get('upgraded', 0) + 1

        # ── Fill slots ──
        n_pos = len(positions)
        total_slots = MAX_POSITIONS - n_pos
        if total_slots > 0 and ind_stages:
            trade_stages = {'EXPLOSION','ACTIVE','IGNITION','WARNING'}
            candidates = []

            for ind, stage in ind_stages.items():
                if stage not in trade_stages: continue
                if use_filter and stage == 'WARNING':
                    if not is_genuine_factory_fn(signals, ind, signal_context_month): continue

                recent = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90)) &
                           (lc['ind'] == ind)]
                recent = recent[(pd.Timestamp(today) - recent.index).days >= 14]
                recent = recent[recent['winner_flag'] == 'WINNER']

                for _, wrow in recent.iterrows():
                    code = wrow['code']
                    if code in positions: continue
                    score_data = compute_score_with_params(
                        code, today, stock_cache, ind, signal_context_month, signals, stage)
                    if score_data is None: continue
                    score_data['score'] += STAGE_WEIGHTS.get(stage, 0.3) * 30
                    if score_data['is_genuine_factory']: score_data['score'] += 40
                    score_data['ind'] = ind
                    score_data['stage'] = stage
                    candidates.append(score_data)

            seen = set()
            unique = []
            for c in sorted(candidates, key=lambda x: x['score'], reverse=True):
                if c['code'] not in seen:
                    seen.add(c['code'])
                    unique.append(c)

            # Buy — 使用仓位函数决定初始权重
            for c in unique:
                if total_slots <= 0: break

                # 仓位函数: 初始仓位
                power_law = compute_power_law_score(
                    c['is_genuine_factory'], c['stage'],
                    c['slow_burn_score'], c['ret_60d'], 0, c['is_fertilized_egg'])
                pd_entry = compute_position(
                    factory_stage=c['stage'],
                    is_genuine_factory=c['is_genuine_factory'],
                    survival_days=0, d60_return=0, d60_slope=0,
                    slow_burn_score=c['slow_burn_score'],
                    power_law_score=power_law,
                    winner_score=0,
                    is_fertilized_egg=c['is_fertilized_egg'],
                )

                target = eq_val * pd_entry.entry_weight
                available = cash * (1 - CASH_RESERVE) / max(total_slots, 1)
                amount = min(target, available)
                shares = int(amount / c['price'] / 100) * 100
                if shares < 100: continue
                cost = shares * c['price'] * (1 + COMMISSION)
                if cost > cash: continue

                cash -= cost
                positions[c['code']] = {
                    'shares': shares, 'entry_price': c['price'],
                    'entry_date': today.date(), 'current_price': c['price'],
                    'market_value': shares * c['price'], 'cum_return': 0,
                    'holding_days': 0, 'ind': c['ind'],
                    'entry_stage': c['stage'],
                    'slow_burn_score': c['slow_burn_score'],
                    'is_genuine_factory': c['is_genuine_factory'],
                    'is_fertilized_egg': c['is_fertilized_egg'],
                    'power_law_score': power_law,
                    '_target_weight': pd_entry.entry_weight,
                    '_stop_threshold': pd_entry.stop_threshold,
                    '_trust_zone': pd_entry.trust_zone_eligible,
                    'trust_zone': False, 'upgraded': 0,
                }
                total_slots -= 1

        # ── Log ──
        equity_log.append({'date': today, 'equity': current_equity()})
        if day_idx % 500 == 0:
            logger.debug(f"  {today.date()}  eq={current_equity():.0f}  pos={len(positions)}")

    # ── Stats ──
    eq_series = pd.DataFrame(equity_log).set_index('date')['equity']
    total_ret = eq_series.iloc[-1] / eq_series.iloc[0] - 1
    days = (eq_series.index[-1] - eq_series.index[0]).days
    ann_ret = (1 + total_ret) ** (365 / max(days, 1)) - 1
    daily_rets = eq_series.pct_change().dropna()
    sharpe = float(daily_rets.mean() / daily_rets.std() * np.sqrt(252)) if daily_rets.std() > 0 else 0
    cum_max = eq_series.cummax()
    dd = (eq_series - cum_max) / cum_max
    max_dd = float(dd.min())

    sells = [t for t in trade_log if t['action'] == 'SELL']
    win_rate = sum(1 for t in sells if t['return'] > 0) / len(sells) if sells else 0
    avg_hold = np.mean([t['hold_days'] for t in sells]) if sells else 0

    out = DATA_DIR.parent / "output"
    pd.DataFrame({'date': eq_series.index, 'equity': eq_series.values}).to_csv(
        out / "position_function_equity.csv", index=False
    )
    pd.DataFrame(trade_log).to_csv(out / "position_function_trades.csv", index=False)

    yearly = {}
    for yr in range(eq_series.index[0].year, eq_series.index[-1].year + 1):
        yr_data = eq_series[eq_series.index.year == yr]
        if len(yr_data) >= 2:
            yr_ret = yr_data.iloc[-1] / yr_data.iloc[0] - 1
            yr_cum = yr_data.cummax()
            yr_dd = (yr_data - yr_cum) / yr_cum
            yearly[yr] = {'ret': yr_ret, 'max_dd': float(yr_dd.min())}

    return {
        'total_return': total_ret, 'annual_return': ann_ret, 'sharpe': sharpe,
        'max_drawdown': max_dd, 'win_rate': win_rate,
        'trades': len(trade_log), 'sells': len(sells), 'avg_hold': avg_hold,
        'yearly': yearly, 'equity': eq_series, 'trade_log': trade_log,
    }


# ═══════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default="2026-06-26")
    parser.add_argument("--no-filter", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    result = run_position_backtest(args.start, args.end, use_filter=not args.no_filter)
    t1 = time.time()

    print(f'\n{"="*70}')
    print(f'  POSITION FUNCTION BACKTEST')
    print(f'  {args.start} ~ {args.end}  |  {t1-t0:.0f}s')
    print(f'{"="*70}')
    print(f'  Total Return: {result["total_return"]:+.1%}')
    print(f'  Annualized:   {result["annual_return"]:+.1%}')
    print(f'  Max DD:       {result["max_drawdown"]:.1%}')
    print(f'  Sharpe:       {result["sharpe"]:.3f}')
    print(f'  Win Rate:     {result["win_rate"]:.0%}')
    print(f'  Trades:       {result["trades"]} ({result["sells"]} sells)')
    print(f'  Avg Hold:     {result["avg_hold"]:.0f}d')
    print(f'\n  Annual:')
    for yr in sorted(result['yearly'].keys()):
        y = result['yearly'][yr]
        print(f'    {yr}: {y["ret"]:+.1%}  (maxDD: {y["max_dd"]:.1%})')
    print(f'{"="*70}\n')
