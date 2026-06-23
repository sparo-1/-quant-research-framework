#!/usr/bin/env python3
"""
日模拟回测：从指定日期逐日滚动，只使用当日已知数据
生产配置：时间梯度止损 + 慢热豁免 + Trust Zone + WINNER门控

用法:
  python scripts/run_day_simulation.py --start 2024-09-24 --end 2026-06-13
"""
import sys, os, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

# Force UTF-8 for Windows console
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

import argparse
import pandas as pd
import numpy as np
from collections import defaultdict
from src.data_fetcher import get_industry_mapping
from src.factory_detector import compute_monthly_metrics, detect_signals
from src.dsm_table import get_p_legend
from src.config import DAILY_DIR, DATA_DIR

# ═══════════════════════════════════════════════
# 生产配置 (与 architecture-final 一致)
# ═══════════════════════════════════════════════
INITIAL_CAPITAL = 1_000_000
MAX_POSITIONS = 10
CORE_PCT = 0.10
SATELLITE_PCT = 0.05
CASH_RESERVE = 0.15
COMMISSION = 0.0015
MIN_HOLD_DAYS = 30
MAX_HOLD_DAYS = 540
LOOKBACK_DAYS = 120

USE_WEIGHTED_ENTRY = False       # 慢热二分: CORE=10%, SAT=5%
ENTRY_FILTER = None              # 不过滤入口
UPGRADE_ENABLED = False          # 不做在位加仓
USE_DIFFERENTIATED_STOP = True   # 时间梯度+阶段+豁免

STOP_SLOW_BURN = -0.25
STOP_ROCKET = -0.15
STOP_STAGE = {'EXPLOSION': -0.20, 'ACTIVE': -0.15, 'IGNITION': -0.12, 'WARNING': -0.10}
STOP_TIME = {(0, 60): -0.12, (60, 180): -0.18, (180, 9999): -0.25}
TRUST_ZONE_DAYS = 360
SLOW_BURN_PROTECT_DAYS = 180  # 慢热型 <180d 豁免 HARD_STOP

STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}

PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}

POSITION_STATES = [
    ("Seed", 0, 60), ("Sprout", 60, 120), ("Growth", 120, 180),
    ("Winner", 180, 360), ("Trust", 360, 540), ("Legend", 540, 9999),
]


def get_position_stage(hd):
    for name, lo, hi in POSITION_STATES:
        if lo <= hd < hi: return name
    return "Legend"


def get_stop_threshold(pos):
    """P1 差异化止损阈值"""
    if not USE_DIFFERENTIATED_STOP:
        return -0.15
    hd = pos.get('holding_days', 0)
    is_slow = pos.get('is_slow_burn', False)
    stage = pos.get('entry_stage', 'ACTIVE')
    in_trust = pos.get('trust_zone', False)

    # Trust Zone: 关闭硬止损
    if in_trust:
        return -0.99  # effectively no hard stop

    # 慢热型 <180d 豁免，使用宽松的时间梯度
    if is_slow and hd < SLOW_BURN_PROTECT_DAYS:
        for (lo, hi), threshold in STOP_TIME.items():
            if lo <= hd < hi:
                return threshold
        return STOP_ROCKET

    # 时间分级 (最优先)
    for (lo, hi), threshold in STOP_TIME.items():
        if lo <= hd < hi:
            return threshold

    return STOP_ROCKET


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


def get_trading_dates(start="2024-09-24", end="2026-06-13"):
    """获取实际交易日"""
    s = load_stock_data("000001")
    if s is None: return pd.date_range(start, end, freq="B").tolist()
    m = (s.index >= start) & (s.index <= end)
    return sorted(s.index[m].tolist())


def compute_historical_score(code: str, today: pd.Timestamp, stock_cache: dict) -> dict | None:
    if code not in stock_cache:
        stock_cache[code] = load_stock_data(code)
    df = stock_cache.get(code)
    if df is None: return None
    hist = df[df.index <= today]
    if len(hist) < LOOKBACK_DAYS: return None
    close = hist["close"]
    tc = float(close.iloc[-1])
    r30 = (tc / float(close.iloc[-min(31, len(close))]) - 1) if len(close) >= 31 else 0
    r60 = (tc / float(close.iloc[-min(61, len(close))]) - 1) if len(close) >= 61 else 0
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    dr = close.pct_change().dropna()
    v60 = float(dr.tail(60).std())
    vol_trend = 0
    if "volume" in hist.columns:
        vol = hist["volume"]
        v20a = float(vol.tail(20).mean()) if len(vol) >= 20 else float(vol.mean())
        v60a = float(vol.tail(60).mean()) if len(vol) >= 60 else float(vol.mean())
        vol_trend = (v20a / v60a - 1) if v60a > 0 else 0

    score = 0
    if 0.02 <= r30 <= 0.20: score += 30
    elif r30 > 0.40: score -= 20
    elif r30 < -0.10: score -= 10
    if 0.05 <= r60 <= 0.40: score += 20
    elif r60 > 0.80: score -= 15
    if tc > ma20: score += 10
    if tc > ma60: score += 10
    if v60 < 0.025: score += 15
    elif v60 < 0.04: score += 5
    elif v60 > 0.06: score -= 10
    if -0.2 <= vol_trend <= 0.5: score += 5
    elif vol_trend > 1.0: score -= 10
    if code in PRIORITY_CODES: score += 50

    return {'code': code, 'price': tc, 'score': score, 'ret_30d': r30, 'ret_60d': r60,
            'vol_60d': v60, 'is_slow_burn': (0.02 <= r30 <= 0.20 and v60 < 0.04)}


def is_genuine_factory(signals_df, industry, month_str):
    prior = signals_df[(signals_df['ind']==industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE','DEATH'])).sum() >= 2


def run_simulation(start_date="2024-09-24", end_date="2026-06-13"):
    print(f"\n{'='*90}")
    print(f"  DAY SIMULATION — Production Config")
    print(f"  Period: {start_date} -> {end_date}")
    print(f"  Params: Time Gradient Stop | Slow-Burn Exempt<180d | Trust Zone D360+ | WINNER Gate")
    print(f"{'='*90}\n")

    # ── Load data ──
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    im = get_industry_mapping()
    lc['ind'] = lc['code'].map(im).fillna('?')

    monthly = compute_monthly_metrics(lc, im)
    signals = detect_signals(monthly)

    state_map = {}
    for _, row in signals.iterrows():
        state_map.setdefault(row['month'], {})[row['ind']] = row['signal_stage']

    dates = get_trading_dates(start_date, end_date)
    print(f"  Trading days: {len(dates)}")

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

    # ── Print header ──
    print(f"{'Date':<12} {'Act':<6} {'Code':<8} {'Reason':<32} {'Ret':>8} {'Hold':>7} {'Equity':>12}")
    print("-" * 90)

    for day_idx, today in enumerate(dates):
        month_str = today.strftime("%Y-%m")
        prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")
        ind_stages = state_map.get(prev_month, {})

        # ── Mark-to-market + Exit check ──
        for code, pos in list(positions.items()):
            price = get_price(code, today)
            if price is None: continue
            pos['current_price'] = price
            pos['market_value'] = price * pos['shares']
            pos['cum_return'] = price / pos['entry_price'] - 1
            pos['holding_days'] = (today.date() - pos['entry_date']).days
            hd = pos['holding_days']; cr = pos['cum_return']
            ind = pos.get('ind', '?')

            # Trust Zone
            if hd >= TRUST_ZONE_DAYS:
                pos['trust_zone'] = True

            exit_reason = None
            stop_threshold = get_stop_threshold(pos)

            if cr <= stop_threshold and hd >= MIN_HOLD_DAYS:
                in_trust = pos.get('trust_zone', False)
                is_slow = pos.get('is_slow_burn', False)
                if not (is_slow and hd < SLOW_BURN_PROTECT_DAYS):
                    if not in_trust:
                        exit_reason = f'HARD_STOP({stop_threshold:+.0%})'

            if hd >= MAX_HOLD_DAYS:
                exit_reason = 'MAX_HOLD(540d)'

            stage_now = ind_stages.get(ind, '?')
            if stage_now in ('DECLINE', 'DEATH') and hd >= MIN_HOLD_DAYS:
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
                'entry_stage': pos.get('entry_stage','?'),
            })
            eq = current_equity()
            ret_str = f"{pos['cum_return']:+.1%}"
            print(f"{str(today.date()):<12} {'SELL':<6} {code:<8} {pos['exit_signal']:<32} {ret_str:>8} {pos['holding_days']:>5}d  {eq:>12,.0f}")
            del positions[code]

        # ── Fill slots ──
        eq = current_equity()
        core_slots = max(0, int(MAX_POSITIONS * 0.6) - len([p for p in positions.values() if p.get('is_slow_burn')]))
        sat_slots = max(0, MAX_POSITIONS - len(positions) - core_slots)
        total_slots = core_slots + sat_slots

        if total_slots > 0 and ind_stages:
            trade_stages = {'EXPLOSION','ACTIVE','IGNITION','WARNING'}
            candidates = []

            for ind, stage in ind_stages.items():
                if stage not in trade_stages: continue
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
                    score_data['score'] += stage_wt * 40
                    if is_genuine_factory(signals, ind, month_str): score_data['score'] += 40
                    score_data['ind'] = ind
                    score_data['stage'] = stage
                    candidates.append(score_data)

            # Dedup and rank
            seen = set()
            unique = []
            for c in sorted(candidates, key=lambda x: x['score'], reverse=True):
                if c['code'] not in seen:
                    seen.add(c['code'])
                    unique.append(c)

            # Buy
            for c in unique:
                if total_slots <= 0: break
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
                    'reason': f"{c['stage']}{'_CORE' if is_core else '_SAT'} s={c['score']}",
                    'return': 0, 'hold_days': 0, 'amount': cost,
                    'ind': c['ind'], 'is_slow_burn': is_core,
                    'entry_stage': c['stage'],
                })
                eq_now = current_equity()
                label = "SLOW_CORE" if is_core else "ROCKET_SAT"
                print(f"{str(today.date()):<12} {'BUY':<6} {c['code']:<8} {c['stage']}_{label:<28} {'-':>8} {'-':>7}  {eq_now:>12,.0f}")
                if is_core: core_slots -= 1
                else: sat_slots -= 1
                total_slots -= 1

        # ── Record equity ──
        eq = current_equity()
        equity_log.append({
            'date': today, 'total_value': eq, 'cash': cash,
            'positions': len(positions),
            'return_pct': (eq / INITIAL_CAPITAL - 1) * 100,
        })

        # Progress
        if (day_idx + 1) % 100 == 0:
            pos_list = [(c, f"{p.get('cum_return',0):+.1%}", p.get('holding_days',0))
                       for c, p in positions.items()]
            print(f"  [{day_idx+1}/{len(dates)}] {today.date()} eq={eq:,.0f} ({(eq/INITIAL_CAPITAL-1)*100:+.1f}%) "
                  f"pos={len(positions)}: {pos_list}")

    # ── Final summary ──
    eq_df = pd.DataFrame(equity_log)
    final = eq_df['total_value'].iloc[-1]
    total_ret = (final / INITIAL_CAPITAL - 1) * 100
    years = len(dates) / 244
    ann_ret = ((final / INITIAL_CAPITAL) ** (1 / max(years, 0.25)) - 1) * 100
    peak = eq_df['total_value'].expanding().max()
    dd = (eq_df['total_value'] / peak - 1) * 100
    max_dd = dd.min()
    dr = eq_df['total_value'].pct_change().dropna()
    sharpe = (dr.mean() / dr.std() * np.sqrt(244)) if dr.std() > 0 else 0
    sells = [t for t in trade_log if t['action'] == 'SELL']
    win_rate = sum(1 for t in sells if t['return'] > 0) / max(1, len(sells)) * 100
    buys = [t for t in trade_log if t['action'] == 'BUY']

    print(f"\n{'='*90}")
    print(f"  DAY SIMULATION — Final Report")
    print(f"{'='*90}")
    print(f"  Period:      {start_date} -> {end_date}")
    print(f"  TradingDays: {len(dates)} ({years:.1f}yr)")
    print(f"  Init Capital: {INITIAL_CAPITAL:,.0f}")
    print(f"  Final Equity: {final:,.0f}")
    print(f"  Total Return: {total_ret:+.1f}%")
    print(f"  Annualized:   {ann_ret:+.1f}%")
    print(f"  Max DD:       {max_dd:.1f}%")
    print(f"  Sharpe:       {sharpe:.3f}")
    print(f"  Win Rate:     {win_rate:.1f}%")
    print(f"  Total Trades: {len(trade_log)} ({len(buys)} buys/{len(sells)} sells)")
    if sells:
        print(f"  Avg Hold:     {np.mean([t['hold_days'] for t in sells]):.0f}d")
    print(f"{'='*90}")

    # ── Trade-by-trade detail ──
    print(f"\n{'='*120}")
    print(f"  COMPLETE TRADE LOG ({len(trade_log)} trades)")
    print(f"{'='*120}")
    print(f"{'Date':<12} {'Act':<5} {'Code':<8} {'Ind':<9} {'Reason':<40} {'Ret':>8} {'Hold':>6} {'Type':>6}")
    print("-" * 120)

    for t in trade_log:
        ret_str = f"{t['return']:+.1%}" if t['action'] == 'SELL' else '-'
        hd_str = f"{t['hold_days']}d" if t['action'] == 'SELL' else '-'
        sl_str = 'SLOW' if t.get('is_slow_burn') else 'ROCKET'
        print(f"{str(t['date'].date()) if hasattr(t['date'], 'date') else str(t['date'])[:10]:<12} "
              f"{t['action']:<5} {t['code']:<8} {t.get('ind','?'):<9} "
              f"{t['reason']:<40} {ret_str:>8} {hd_str:>6} {sl_str:>6}")

    print("-" * 120)

    # ── Annual breakdown ──
    print(f"\n  Annual Returns:")
    for y in range(2024, 2027):
        ye = eq_df[eq_df['date'].dt.year == y]
        if len(ye) < 5: continue
        yr = (ye['total_value'].iloc[-1] / ye['total_value'].iloc[0] - 1) * 100
        ydd = ((ye['total_value'] / ye['total_value'].expanding().max() - 1) * 100).min()
        print(f"    {y}: {yr:+.1f}%  (maxDD: {ydd:.1f}%)")

    # ── Open positions ──
    if positions:
        print(f"\n  Open Positions ({len(positions)}):")
        for code, pos in positions.items():
            hd = pos.get('holding_days', 0)
            cr = pos.get('cum_return', 0)
            ps = get_position_stage(hd)
            fs = pos.get('entry_stage', '?')
            ind = pos.get('ind', '?')
            sl = 'SLOW' if pos.get('is_slow_burn') else 'ROCKET'
            pl = get_p_legend(fs, ps)
            print(f"    {code} {sl} | {ind} {fs} | SSM:{ps} | {hd}d | {cr:+.1%} | P(Legend)={pl:.1%}" if pl else f"    {code} {sl} | {ind} {fs} | SSM:{ps} | {hd}d | {cr:+.1%}")

        pv = sum(p.get('market_value', 0) for p in positions.values())
        print(f"    MV: {pv:,.0f} | Cash: {cash:,.0f} | Equity: {cash+pv:,.0f}")

    # ── Save ──
    out = DATA_DIR.parent / "output"
    eq_df.to_csv(out / "day_sim_equity.csv", index=False)
    pd.DataFrame(trade_log).to_csv(out / "day_sim_trades.csv", index=False)
    print(f"\n  Saved: output/day_sim_equity.csv, output/day_sim_trades.csv")

    return {'total_return': total_ret, 'ann_return': ann_ret, 'max_dd': max_dd,
            'sharpe': sharpe, 'win_rate': win_rate, 'trades': len(trade_log)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-09-24")
    parser.add_argument("--end", default="2026-06-13")
    args = parser.parse_args()
    run_simulation(args.start, args.end)


if __name__ == "__main__":
    main()
