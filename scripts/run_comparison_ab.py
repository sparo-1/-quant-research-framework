#!/usr/bin/env python3
"""Compare Method A (no WINNER gate) vs Method B (WINNER gate) from 924 to now."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
import pandas as pd, numpy as np
from collections import defaultdict
from src.data_fetcher import get_industry_mapping
from src.config import DAILY_DIR, DATA_DIR

im = get_industry_mapping()
signals = pd.read_parquet(DATA_DIR.parent / 'output' / 'factory_signals.parquet')
lc = pd.read_parquet(DATA_DIR / 'winner_lifecycle.parquet')
lc.index = pd.to_datetime(lc.index)
lc['ind'] = lc['code'].map(im).fillna('?')  # add industry column

# Build reverse industry mapping
ind_codes = defaultdict(set)
for code, ind in im.items():
    ind_codes[ind].add(code)

# Build factory state map
state_map = {}
for _, row in signals.iterrows():
    state_map.setdefault(row['month'], {})[row['ind']] = row['signal_stage']

# Trading dates from 924 — load all years for 000001
ref_parts = []
for y in [2024, 2025, 2026]:
    f = DAILY_DIR / '000' / f'000001_{y}.parquet'
    if f.exists():
        df = pd.read_parquet(f)
        if 'date' in df.columns:
            df['date'] = pd.to_datetime(df['date'])
            df.set_index('date', inplace=True)
        if 'close' in df.columns:
            ref_parts.append(df[['close']].copy())
ref = pd.concat(ref_parts).sort_index()
dates = sorted(ref.index[ref.index >= '2024-09-24'].tolist())
print(f'Trading days from 924: {len(dates)}')

# Pre-load stock data
print('Loading stock data...')
stock_data = {}
all_codes = set()
for codes in ind_codes.values():
    all_codes.update(codes)
for code in sorted(all_codes):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f'{code}_{y}.parquet'
        if f.exists():
            df = pd.read_parquet(f)
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df.set_index('date', inplace=True)
            if 'close' in df.columns:
                parts.append(df[['close']].copy())
    if parts:
        d = pd.concat(parts).sort_index()
        stock_data[code] = d[~d.index.duplicated(keep='last')]
print(f'Loaded {len(stock_data)} stocks')

# Score function
def score_stock(code, today):
    df = stock_data.get(code)
    if df is None:
        return None
    hist = df[df.index <= today]
    if len(hist) < 120:
        return None
    c = hist['close']
    tc = float(c.iloc[-1])
    r30 = (tc / c.iloc[-31] - 1) if len(c) >= 31 else 0
    r60 = (tc / c.iloc[-61] - 1) if len(c) >= 61 else 0
    v60 = float(c.pct_change().dropna().tail(60).std())
    s = 0
    if 0.02 <= r30 <= 0.20:
        s += 30
    elif r30 > 0.40:
        s -= 20
    elif r30 < -0.10:
        s -= 10
    if 0.05 <= r60 <= 0.40:
        s += 20
    elif r60 > 0.80:
        s -= 15
    if tc > float(c.rolling(20).mean().iloc[-1]):
        s += 10
    if tc > float(c.rolling(60).mean().iloc[-1]):
        s += 10
    if v60 < 0.025:
        s += 15
    elif v60 < 0.04:
        s += 5
    elif v60 > 0.06:
        s -= 10
    return {'code': code, 'score': s, 'is_slow': (0.02 <= r30 <= 0.20 and v60 < 0.04), 'price': tc,
            'r30': r30, 'v60': v60, 'tc': tc}

# Stop rules
STOP_TIME = {(0, 60): -0.12, (60, 180): -0.18, (180, 9999): -0.25}
MAX_POSITIONS = 10
CORE_PCT = 0.10
SAT_PCT = 0.05
CASH_RESERVE = 0.15
INIT_CAP = 1_000_000
COMMISSION = 0.0015
MAX_HOLD = 540
MIN_HOLD = 30

def get_stop(holding_days, is_slow):
    for (lo, hi), t in STOP_TIME.items():
        if lo <= holding_days < hi:
            return t
    return -0.15

def run_one(method, use_winner_gate):
    """Run backtest simulation"""
    cash = INIT_CAP
    positions = {}
    eq_log = []
    trade_log = []

    for day_i, today in enumerate(dates):
        prev_month = (today - pd.DateOffset(months=1)).strftime('%Y-%m')
        ind_stages = state_map.get(prev_month, {})

        # Mark to market
        for code, pos in list(positions.items()):
            df = stock_data.get(code)
            if df is None:
                continue
            hist = df[df.index <= today]
            if len(hist) == 0:
                continue
            price = float(hist['close'].iloc[-1])
            pos['price'] = price
            pos['mv'] = price * pos['shares']
            pos['cr'] = price / pos['entry_price'] - 1
            pos['hd'] = (today.date() - pos['entry_date']).days

            # Exit check
            hd = pos['hd']
            cr = pos['cr']
            stop = get_stop(hd, pos.get('is_slow', False))
            in_trust = hd >= 360

            exit_reason = None
            if cr <= stop and hd >= MIN_HOLD and not in_trust:
                if not (pos.get('is_slow') and hd < 180):
                    exit_reason = 'STOP'
            if hd >= MAX_HOLD:
                exit_reason = 'MAX_HOLD'
            stage_now = ind_stages.get(pos.get('ind', '?'), '?')
            if stage_now in ('DECLINE', 'DEATH') and hd >= MIN_HOLD:
                exit_reason = 'FACTORY_DECLINE'

            if exit_reason:
                cash += pos['mv'] * (1 - COMMISSION)
                trade_log.append({'date': today, 'code': code, 'action': 'SELL',
                                  'reason': exit_reason, 'return': cr, 'hold_days': hd})
                del positions[code]

        # Fill slots
        active_codes = set(positions.keys())
        eq = cash + sum(p['mv'] for p in positions.values())
        total_slots = MAX_POSITIONS - len(positions)

        if total_slots > 0:
            candidates = []

            if use_winner_gate:
                # Method B: WINNER gate
                for ind, stage in ind_stages.items():
                    if stage not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'):
                        continue
                    recent = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
                    recent = recent[(pd.Timestamp(today) - recent.index).days >= 14]
                    recent = recent[recent['winner_flag'] == 'WINNER']
                    recent = recent[recent['ind'] == ind]
                    for _, wrow in recent.iterrows():
                        code = wrow['code']
                        if code in active_codes:
                            continue
                        sd = score_stock(code, today)
                        if sd is None:
                            continue
                        sd['ind'] = ind
                        sd['stage'] = stage
                        candidates.append(sd)
            else:
                # Method A: No gate — scan all stocks in active industries
                for ind, stage in ind_stages.items():
                    if stage not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'):
                        continue
                    for code in ind_codes.get(ind, set()):
                        if code in active_codes:
                            continue
                        sd = score_stock(code, today)
                        if sd is None:
                            continue
                        sd['ind'] = ind
                        sd['stage'] = stage
                        candidates.append(sd)

            # Rank and buy
            candidates.sort(key=lambda x: (x['is_slow'], x['score']), reverse=True)
            seen = set()
            bought = 0
            for c in candidates:
                if c['code'] in seen:
                    continue
                seen.add(c['code'])
                if bought >= total_slots:
                    break
                if len([p for p in positions.values() if p.get('ind') == c['ind']]) >= 4:
                    continue

                is_slow = c['is_slow']
                pct = CORE_PCT if is_slow else SAT_PCT
                target = eq * pct
                available = cash * (1 - CASH_RESERVE) / max(total_slots, 1)
                amount = min(target, available)
                shares = int(amount / c['price'] / 100) * 100
                if shares < 100:
                    continue
                cost = shares * c['price'] * (1 + COMMISSION)
                if cost > cash:
                    continue

                cash -= cost
                positions[c['code']] = {
                    'shares': shares, 'entry_price': c['price'],
                    'entry_date': today.date(), 'is_slow': is_slow,
                    'ind': c['ind'], 'stage': c['stage'],
                    'price': c['price'], 'mv': shares * c['price'], 'cr': 0, 'hd': 0,
                }
                bought += 1

        # Record
        eq = cash + sum(p['mv'] for p in positions.values())
        eq_log.append({'date': today, 'equity': eq, 'positions': len(positions)})

        if (day_i + 1) % 100 == 0:
            ret = (eq / INIT_CAP - 1) * 100
            print(f'  [{method}] day {day_i+1}/{len(dates)} {today.date()} eq={eq:,.0f} ({ret:+.1f}%) pos={len(positions)}')

    # Summary
    eq_df = pd.DataFrame(eq_log)
    final = eq_df['equity'].iloc[-1]
    total_ret = (final / INIT_CAP - 1) * 100
    years = len(dates) / 244
    ann_ret = ((final / INIT_CAP) ** (1 / max(years, 0.5)) - 1) * 100
    peak = eq_df['equity'].expanding().max()
    dd = (eq_df['equity'] / peak - 1) * 100
    max_dd = dd.min()
    dr = eq_df['equity'].pct_change().dropna()
    sharpe = (dr.mean() / dr.std() * np.sqrt(244)) if dr.std() > 0 else 0
    sells = [t for t in trade_log if t['action'] == 'SELL']
    win_rate = sum(1 for t in sells if t['return'] > 0) / max(1, len(sells)) * 100

    return {
        'method': method, 'total_ret': total_ret, 'ann_ret': ann_ret,
        'max_dd': max_dd, 'sharpe': sharpe, 'win_rate': win_rate,
        'trades': len(trade_log), 'sells': len(sells), 'equity': eq_df,
    }


print()
print('=' * 60)
print('Running Method B: WINNER gate (backtest actual)...')
print('=' * 60)
res_b = run_one('B', use_winner_gate=True)

print()
print('=' * 60)
print('Running Method A: No gate (full scan)...')
print('=' * 60)
res_a = run_one('A', use_winner_gate=False)

print()
print('=' * 70)
print('  COMPARISON: 924 Rally to Now')
print('=' * 70)
for r in [res_a, res_b]:
    print(f'  [{r["method"]}] Total: {r["total_ret"]:+.1f}% | Ann: {r["ann_ret"]:+.1f}% | '
          f'MaxDD: {r["max_dd"]:.1f}% | Sharpe: {r["sharpe"]:.3f} | '
          f'Win: {r["win_rate"]:.0f}% | Trades: {r["trades"]} ({r["sells"]} sells)')
print('=' * 70)

# Save equity curves
pd.DataFrame({
    'date': res_a['equity']['date'],
    'A_no_gate': res_a['equity']['equity'],
    'B_winner_gate': res_b['equity']['equity'],
}).to_csv(DATA_DIR.parent / 'output' / 'comparison_ab_equity.csv', index=False)
print('\nEquity curves saved to output/comparison_ab_equity.csv')
