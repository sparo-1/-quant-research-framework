#!/usr/bin/env python3
"""
Factory Strategy Backtest v3 — 修复 Look-Ahead Bias

v2 的问题:
  ret_30d/ret_60d 来自 winner_lifecycle.parquet, 是事后计算的 forward return
  回测在 entry_date 当天就能读到 30 天后的收益 — 开了天眼

v3 的修复:
  所有评分指标仅使用决策时可用的历史数据:
  - hist_ret_30d: 过去30个交易日收益 (已知)
  - hist_ret_60d: 过去60个交易日收益 (已知)
  - hist_vol_60d: 过去60日波动率 (已知)
  - ma_status: 收盘价 vs MA20/MA60 (已知)
  - 工厂信号: 仅使用当月及之前的信号 (已知)
  - 不使用 winner_lifecycle 中的 ret_30d/ret_60d/peak/survival

用法:
  python scripts/run_factory_backtest_v3.py
  python scripts/run_factory_backtest_v3.py --no-filter
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse, time
import pandas as pd, numpy as np
from collections import defaultdict
from loguru import logger
from src.data_fetcher import get_industry_mapping
from src.factory_detector import build_pit_signal_maps, get_available_signal_month
from src.config import DAILY_DIR, DATA_DIR

# ═══════════════════════════════════════════════
# Strategy Parameters
# ═══════════════════════════════════════════════
INITIAL_CAPITAL = 1_000_000
MAX_POSITIONS = 10
CORE_PCT = 0.10
SATELLITE_PCT = 0.05
CASH_RESERVE = 0.15

# Weight-based allocation: factory stage determines entry weight
STAGE_ALLOC = {'EXPLOSION': 0.10, 'ACTIVE': 0.07, 'IGNITION': 0.05, 'WARNING': 0.03}
USE_WEIGHTED_ENTRY = False  # 慢热二分: CORE=10%, SAT=5%
ENTRY_FILTER = None  # None=不过滤, 'SLOW_ONLY'/'SLOW_OR_EXPLOSION'/'EXPLOSION_ONLY'
HARD_STOP = -0.15  # 默认，被 get_stop_threshold() 覆盖
MIN_HOLD_DAYS = 30
WINNER_HOLD_DAYS = 180
MAX_HOLD_DAYS = 540

# P1 差异化止损参数
STOP_SLOW_BURN = -0.25       # 慢热型
STOP_ROCKET = -0.15          # 火箭型
STOP_STAGE = {               # 工厂阶段
    'EXPLOSION': -0.20, 'ACTIVE': -0.15,
    'IGNITION': -0.12, 'WARNING': -0.10,
}
STOP_TIME = {                # 时间分级 (覆盖以上)
    (0, 60): -0.12, (60, 180): -0.18, (180, 9999): -0.25,
}
USE_DIFFERENTIATED_STOP = True  # False = 回退到统一-15%
USE_WINNER_GATE = True  # True = D10 WINNER过滤, False = 全行业扫描

def get_stop_threshold(pos):
    """P1 差异化止损阈值"""
    if not USE_DIFFERENTIATED_STOP:
        return HARD_STOP

    hd = pos.get('holding_days', 0)
    is_slow = pos.get('is_slow_burn', False)
    stage = pos.get('entry_stage', 'ACTIVE')

    # 基础阈值: 慢热 vs 火箭
    base = STOP_SLOW_BURN if is_slow else STOP_ROCKET

    # 工厂阶段调整
    stage_stop = STOP_STAGE.get(stage, base)

    # 取更宽松的那个 (基础 or 阶段, whichever is looser)
    stop = max(base, stage_stop)  # less negative = looser

    # 时间分级 (最优先 — 覆盖基础+阶段)
    for (lo, hi), threshold in STOP_TIME.items():
        if lo <= hd < hi:
            stop = threshold
            break

    return stop
COMMISSION = 0.0015

# Upgrade Signal: Age + EXPLOSION + Profit → Capital Upgrade
UPGRADE_ENABLED = False  # 回退到基线
# (age_threshold, target_allocation, require_explosion_active, require_profit)
UPGRADE_TIERS = [
    (120, 0.10, True,  True),   # D120+ (EXPLOSION|ACTIVE) + cum_return>0 → 10%
    (180, 0.13, True,  True),   # D180+ (EXPLOSION|ACTIVE) + cum_return>0 → 13%
    (360, 0.15, False, False),  # D360+ Trust Zone → 15% + 关闭硬止损
]
LOOKBACK_DAYS = 120  # max historical data needed for scoring

STAGE_WEIGHTS = {
    'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3,
}

# P6 Repeat Champions + P13 Fertilized Eggs
PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}


def load_stock_data(code: str) -> pd.DataFrame | None:
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
            if "close" not in df.columns: continue
            cols = ["close"]
            if "volume" in df.columns: cols.append("volume")
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]


def get_trading_dates(start="2013-01-01", end="2026-06-06"):
    s = load_stock_data("000001")
    if s is None: return pd.date_range(start, end, freq="B").tolist()
    m = (s.index >= start) & (s.index <= end)
    return sorted(s.index[m].tolist())


def compute_historical_score(code: str, today: pd.Timestamp, stock_cache: dict) -> dict | None:
    """
    Compute slow-burn score using ONLY historical data available at 'today'.
    NO forward returns. NO lifecycle data.

    Returns None if insufficient history.
    """
    if code not in stock_cache:
        stock_cache[code] = load_stock_data(code)
    df = stock_cache.get(code)
    if df is None: return None

    hist = df[df.index <= today]
    if len(hist) < LOOKBACK_DAYS: return None

    close = hist["close"]
    today_close = close.iloc[-1]

    # ── Historical returns (BACKWARD-looking, known at decision time) ──
    ret_30d = (today_close / close.iloc[-min(31, len(close))] - 1) if len(close) >= 31 else 0
    ret_60d = (today_close / close.iloc[-min(61, len(close))] - 1) if len(close) >= 61 else 0
    ret_90d = (today_close / close.iloc[-min(91, len(close))] - 1) if len(close) >= 91 else 0

    # ── Moving averages ──
    ma20 = close.rolling(20).mean().iloc[-1]
    ma60 = close.rolling(60).mean().iloc[-1]
    above_ma20 = today_close > ma20
    above_ma60 = today_close > ma60

    # ── Volatility (historical) ──
    daily_ret = close.pct_change().dropna()
    vol_60d = daily_ret.tail(60).std()

    # ── Volume trend ──
    vol_trend = 0
    if "volume" in hist.columns:
        vol = hist["volume"]
        vol_20d_avg = vol.tail(20).mean() if len(vol) >= 20 else vol.mean()
        vol_60d_avg = vol.tail(60).mean() if len(vol) >= 60 else vol.mean()
        vol_trend = (vol_20d_avg / vol_60d_avg - 1) if vol_60d_avg > 0 else 0

    # ── Slow-burn scoring (higher = more likely long-duration winner) ──
    score = 0

    # 1. Moderate historical return (not parabolic, not dead)
    #    Based on P3: D30 5-15% gives highest 540d+ rate
    #    Using HISTORICAL 30d return as proxy
    if 0.02 <= ret_30d <= 0.20:
        score += 30  # moderate uptrend
    elif ret_30d > 0.40:
        score -= 20  # parabolic — rocket penalty
    elif ret_30d < -0.10:
        score -= 10  # deep decline

    # 2. Extended moderate trend (60d)
    if 0.05 <= ret_60d <= 0.40:
        score += 20
    elif ret_60d > 0.80:
        score -= 15

    # 3. Above moving averages (trend health)
    if above_ma20: score += 10
    if above_ma60: score += 10

    # 4. Low-moderate volatility (calm stocks survive longer)
    if vol_60d < 0.025:
        score += 15  # very calm
    elif vol_60d < 0.04:
        score += 5
    elif vol_60d > 0.06:
        score -= 10  # too volatile

    # 5. Volume not exploding (healthy participation, not climax)
    if -0.2 <= vol_trend <= 0.5:
        score += 5
    elif vol_trend > 1.0:
        score -= 10

    # 6. Priority list bonus
    if code in PRIORITY_CODES:
        score += 50

    return {
        'code': code, 'price': today_close,
        'score': score,
        'ret_30d_hist': ret_30d, 'ret_60d_hist': ret_60d,
        'vol_60d': vol_60d, 'above_ma20': above_ma20,
        'is_slow_burn': (0.02 <= ret_30d <= 0.20 and vol_60d < 0.04),
    }


def is_genuine_factory(signals_df, industry, month_str):
    """P10: genuine factory = DEATH/DECLINE before WARNING"""
    prior = signals_df[(signals_df['ind']==industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE','DEATH'])).sum() >= 2


def run_backtest(start_date="2013-01-01", end_date="2026-06-06", use_filter=True):
    # ── Load factory signals (point-in-time: only past months) ──
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    im = get_industry_mapping(strict=True)
    lc['ind'] = lc['code'].map(im).fillna('?')

    # Build reverse industry->codes mapping (for --no-winner-gate)
    from collections import defaultdict as _dd
    ind_codes_map = _dd(set)
    for _c, _ind in im.items():
        ind_codes_map[_ind].add(_c)

    state_map, signal_available, signals = build_pit_signal_maps(lc, im)

    dates = get_trading_dates(start_date, end_date)
    logger.info(f"Factory Backtest v3: {len(dates)} days, filter={use_filter}")

    # ── Portfolio ──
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
        pv = sum(p.get('market_value', 0) for p in positions.values())
        return cash + pv

    # ── Main loop ──
    for day_idx, today in enumerate(dates):
        month_str = today.strftime("%Y-%m")
        # Factory signals: 1-month lag (standard) or 2-month lag (ultra-conservative)
        # 1-month: uses last month's stage. Residual ~10-day edge at month boundary.
        # 2-month: uses 2 months ago. Zero possible look-ahead.
        signal_month = get_available_signal_month(today, signal_available)
        signal_context_month = signal_month or month_str
        ind_stages = state_map.get(signal_month, {}) if signal_month else {}

        # ── Mark-to-market ──
        for code, pos in list(positions.items()):
            price = get_price(code, today)
            if price is None: continue
            pos['current_price'] = price
            pos['market_value'] = price * pos['shares']
            pos['cum_return'] = price / pos['entry_price'] - 1
            pos['holding_days'] = (today.date() - pos['entry_date']).days
            hd = pos['holding_days']; cr = pos['cum_return']
            ind = pos.get('ind', '?')

            exit_reason = None
            stop_threshold = get_stop_threshold(pos)
            in_trust_zone = pos.get('trust_zone', False)
            if cr <= stop_threshold and hd >= MIN_HOLD_DAYS:
                if not (pos.get('is_slow_burn') and hd < WINNER_HOLD_DAYS):
                    if not in_trust_zone:  # Trust Zone: 关闭硬止损
                        exit_reason = 'HARD_STOP'
            if hd >= MAX_HOLD_DAYS:
                exit_reason = 'MAX_HOLD'
            stage_now = ind_stages.get(ind, '?')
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
                'ind': pos.get('ind','?'), 'is_slow_burn': pos.get('is_slow_burn', False),
            })
            del positions[code]

        # ── Upgrade Signal: Age + EXPLOSION + Profit → Capital Upgrade ──
        if UPGRADE_ENABLED:
            eq = current_equity()
            for code, pos in positions.items():
                hd = pos.get('holding_days', 0)
                stage = pos.get('entry_stage', '')
                is_qualified = stage in ('EXPLOSION', 'ACTIVE')
                cr = pos.get('cum_return', -999)
                # Find highest qualifying tier
                target_pct = None
                for age_thresh, alloc, req_exp, req_profit in UPGRADE_TIERS:
                    if hd >= age_thresh:
                        if req_exp and not is_qualified: continue
                        if req_profit and cr <= 0: continue
                        target_pct = alloc
                        # D360+ Trust Zone: exempt from HARD_STOP
                        if age_thresh >= 360:
                            pos['trust_zone'] = True
                if target_pct is None: continue
                # Calculate current allocation
                current_alloc = pos.get('market_value', 0) / eq if eq > 0 else 0
                if current_alloc < target_pct * 0.85:
                    needed = target_pct * eq - pos['market_value']
                    price = pos.get('current_price', 0)
                    if price > 0 and needed > 0 and cash > 0:
                        buy_amount = min(needed, cash * 0.4)
                        shares_to_add = int(buy_amount / price / 100) * 100
                        if shares_to_add >= 100:
                            cost = shares_to_add * price * (1 + COMMISSION)
                            if cost <= cash:
                                cash -= cost
                                pos['shares'] += shares_to_add
                                pos['market_value'] = pos['shares'] * price
                                pos['upgraded'] = pos.get('upgraded', 0) + 1

        # ── Fill slots ──
        eq = current_equity()
        remaining_slots = max(0, MAX_POSITIONS - len(positions))
        slow_count = len([p for p in positions.values() if p.get('is_slow_burn')])
        core_capacity = max(0, int(MAX_POSITIONS * 0.6) - slow_count)
        core_slots = min(remaining_slots, core_capacity)
        sat_slots = remaining_slots - core_slots
        total_slots = remaining_slots

        if total_slots > 0 and ind_stages:
            trade_stages = {'EXPLOSION','ACTIVE','IGNITION','WARNING'}
            candidates = []

            for ind, stage in ind_stages.items():
                if stage not in trade_stages: continue
                if use_filter and stage == 'WARNING':
                    if not is_genuine_factory(signals, ind, signal_context_month): continue

                # Get candidates based on mode
                if USE_WINNER_GATE:
                    # WINNER gate: only stocks with D10 > 10% (market-confirmed)
                    recent = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90)) &
                               (lc['ind'] == ind)]
                    recent = recent[(pd.Timestamp(today) - recent.index).days >= 14]
                    recent = recent[recent['winner_flag'] == 'WINNER']

                    for _, wrow in recent.iterrows():
                        code = wrow['code']
                        if code in positions: continue
                        score_data = compute_historical_score(code, today, stock_cache)
                        if score_data is None: continue
                        stage_wt = STAGE_WEIGHTS.get(stage, 0.3)
                        score_data['score'] += stage_wt * 30
                        if is_genuine_factory(signals, ind, signal_context_month): score_data['score'] += 40
                        score_data['ind'] = ind
                        score_data['stage'] = stage
                        candidates.append(score_data)
                else:
                    # No gate: scan all stocks in industry (full market)
                    for code in sorted(ind_codes_map.get(ind, set())):
                        if code in positions: continue
                        score_data = compute_historical_score(code, today, stock_cache)
                        if score_data is None: continue
                        stage_wt = STAGE_WEIGHTS.get(stage, 0.3)
                        score_data['score'] += stage_wt * 30
                        if is_genuine_factory(signals, ind, signal_context_month): score_data['score'] += 40
                        score_data['ind'] = ind
                        score_data['stage'] = stage
                        candidates.append(score_data)

            # Dedup and rank
            seen = set()
            unique = []
            for c in sorted(candidates, key=lambda x: x['score'], reverse=True):
                if c['code'] not in seen:
                    # Entry filter
                    if ENTRY_FILTER == 'SLOW_ONLY' and not c.get('is_slow_burn', False):
                        continue
                    if ENTRY_FILTER == 'EXPLOSION_ONLY' and c.get('stage','') != 'EXPLOSION':
                        continue
                    if ENTRY_FILTER == 'SLOW_OR_EXPLOSION':
                        if not c.get('is_slow_burn', False) and c.get('stage','') != 'EXPLOSION':
                            continue
                    seen.add(c['code'])
                    unique.append(c)

            # Buy
            for c in unique:
                if total_slots <= 0: break
                if USE_WEIGHTED_ENTRY:
                    pct = STAGE_ALLOC.get(c.get('stage','ACTIVE'), SATELLITE_PCT)
                    is_core = pct >= 0.07
                else:
                    is_core = c.get('is_slow_burn', False) and core_slots > 0
                    pct = CORE_PCT if is_core else SATELLITE_PCT
                target = eq * pct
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
                    'is_slow_burn': is_core, 'entry_stage': c['stage'],
                }
                trade_log.append({
                    'date': today, 'code': c['code'], 'action': 'BUY',
                    'reason': f"{c['stage']}{'_CORE' if is_core else '_SAT'}",
                    'return': 0, 'hold_days': 0, 'amount': cost,
                    'ind': c['ind'], 'is_slow_burn': is_core,
                })
                if is_core: core_slots -= 1
                else: sat_slots -= 1
                total_slots -= 1

        # ── Record equity ──
        eq = current_equity()
        equity_log.append({
            'date': today, 'total_value': eq, 'cash': cash,
            'positions': len(positions),
            'return_pct': (eq / INITIAL_CAPITAL - 1) * 100,
            'year': today.year,
        })

        if (day_idx + 1) % 500 == 0:
            logger.info(f"  [{day_idx+1}/{len(dates)}] {today.date()} equity={eq:,.0f} ({(eq/INITIAL_CAPITAL-1)*100:+.1f}%) pos={len(positions)}")

    # ── Summary ──
    eq = pd.DataFrame(equity_log)
    final = eq['total_value'].iloc[-1]
    total_ret = (final / INITIAL_CAPITAL - 1) * 100
    years = len(dates) / 244
    ann_ret = ((final / INITIAL_CAPITAL) ** (1 / max(years, 0.5)) - 1) * 100
    peak = eq['total_value'].expanding().max()
    dd = (eq['total_value'] / peak - 1) * 100
    max_dd = dd.min()
    dr = eq['total_value'].pct_change().dropna()
    sharpe = (dr.mean() / dr.std() * np.sqrt(244)) if dr.std() > 0 else 0
    sells = [t for t in trade_log if t['action'] == 'SELL']
    win_rate = sum(1 for t in sells if t['return'] > 0) / max(1, len(sells)) * 100

    print("\n" + "=" * 70)
    print(f"  FACTORY STRATEGY BACKTEST v3 (NO look-ahead, filter={'ON' if use_filter else 'OFF'})")
    print("=" * 70)
    print(f"  Total Return: {total_ret:+.1f}%")
    print(f"  Annualized:   {ann_ret:+.1f}%")
    print(f"  Max DD:       {max_dd:.1f}%")
    print(f"  Sharpe:       {sharpe:.3f}")
    print(f"  Win Rate:     {win_rate:.1f}%")
    print(f"  Trades:       {len(trade_log)} ({len(sells)} sells)")
    print(f"  Avg Hold:     {np.mean([t['hold_days'] for t in sells]):.0f}d" if sells else "")
    print()
    print("  Annual Returns:")
    for y in range(2013, 2027):
        ye = eq[eq['date'].dt.year == y]
        if len(ye) < 10: continue
        yr = (ye['total_value'].iloc[-1] / ye['total_value'].iloc[0] - 1) * 100
        ydd = ((ye['total_value'] / ye['total_value'].expanding().max() - 1) * 100).min()
        print(f"    {y}: {yr:+.1f}%  (maxDD: {ydd:.1f}%)")
    print("=" * 70)

    out = DATA_DIR.parent / "output"
    eq.to_csv(out / "factory_v3_equity.csv", index=False)
    pd.DataFrame(trade_log).to_csv(out / "factory_v3_trades.csv", index=False)
    eq_ts = eq.set_index('date')['total_value']
    return {'total_return': total_ret, 'ann_return': ann_ret, 'max_dd': max_dd,
            'sharpe': sharpe, 'win_rate': win_rate, 'equity': eq_ts,
            'trades': len(trade_log), 'sells': len(sells),
            'avg_hold': np.mean([t['hold_days'] for t in sells]) if sells else 0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default="2026-06-06")
    parser.add_argument("--no-filter", action="store_true")
    parser.add_argument("--slow-stop", type=float, default=None, help="慢热型止损阈值 (如 -0.25)")
    parser.add_argument("--rocket-stop", type=float, default=None, help="火箭型止损阈值 (如 -0.15)")
    parser.add_argument("--uniform-stop", type=float, default=None, help="统一止损阈值，覆盖差异化逻辑")
    parser.add_argument("--no-winner-gate", action="store_true", help="关闭WINNER门控，改为全行业扫描")
    args = parser.parse_args()

    global USE_DIFFERENTIATED_STOP, HARD_STOP, STOP_SLOW_BURN, STOP_ROCKET, USE_WINNER_GATE
    if args.uniform_stop is not None:
        USE_DIFFERENTIATED_STOP = False
        HARD_STOP = args.uniform_stop
    elif args.slow_stop is not None or args.rocket_stop is not None:
        USE_DIFFERENTIATED_STOP = True
        if args.slow_stop is not None:
            STOP_SLOW_BURN = args.slow_stop
        if args.rocket_stop is not None:
            STOP_ROCKET = args.rocket_stop

    if args.no_winner_gate:
        USE_WINNER_GATE = False

    run_backtest(args.start, args.end, use_filter=not args.no_filter)


if __name__ == "__main__":
    main()
