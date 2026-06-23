#!/usr/bin/env python3
"""Compare 924 cold start vs today cold start"""
import sys, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd, numpy as np
from collections import Counter
from src.data_fetcher import get_industry_mapping
from src.factory_detector import compute_monthly_metrics, detect_signals
from src.config import DAILY_DIR, DATA_DIR

LOOKBACK = 120
STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}
PRIORITY = {'601012','002460','300014','600760','603799','300017','300601','300274','300308','300059','002261','002466','300033','000977','300347','300604','600460','002463','002371','601127','002821','300122','300661','600171'}

def load_df(code):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if 'close' in df.columns:
                parts.append(df[['close']].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep='last')]

def score_stock(code, today, cache):
    if code not in cache:
        cache[code] = load_df(code)
    df = cache.get(code)
    if df is None or len(df) < LOOKBACK: return None
    hist = df[df.index <= today]
    close = hist['close']
    tc = float(close.iloc[-1])
    r30 = (tc / float(close.iloc[-min(31, len(close))]) - 1) if len(close) >= 31 else 0
    r60 = (tc / float(close.iloc[-min(61, len(close))]) - 1) if len(close) >= 61 else 0
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    dr = close.pct_change().dropna()
    v60 = float(dr.tail(60).std())
    s = 0
    if 0.02 <= r30 <= 0.20: s += 30
    elif r30 > 0.40: s -= 20
    elif r30 < -0.10: s -= 10
    if 0.05 <= r60 <= 0.40: s += 20
    elif r60 > 0.80: s -= 15
    if tc > ma20: s += 10
    if tc > ma60: s += 10
    if v60 < 0.025: s += 15
    elif v60 < 0.04: s += 5
    elif v60 > 0.06: s -= 10
    if code in PRIORITY: s += 50
    is_slow = (0.02 <= r30 <= 0.20 and v60 < 0.04)
    return {'code': code, 'price': tc, 'score': s, 'ret_30d': r30,
            'ret_60d': r60, 'vol_60d': v60, 'is_slow_burn': is_slow,
            'above_ma20': tc > ma20}

def is_genuine_factory(signals_df, industry, month_str):
    prior = signals_df[(signals_df['ind'] == industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE', 'DEATH'])).sum() >= 2

def cold_start_scan(date_str, label, lc, signals, state_map, im):
    today = pd.Timestamp(date_str)
    month_str = today.strftime('%Y-%m')
    prev_month = (today - pd.DateOffset(months=1)).strftime('%Y-%m')
    ind_stages = state_map.get(prev_month, {})

    recent_w = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
    recent_w = recent_w[(pd.Timestamp(today) - recent_w.index).days >= 14]
    recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
    winner_codes = set(recent_w['code'].unique())

    all_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    all_codes.add(code)

    cache = {}
    candidates = []
    for code in sorted(all_codes):
        if code not in winner_codes: continue
        sd = score_stock(code, today, cache)
        if sd is None: continue
        ind = im.get(code, '?')
        fs = ind_stages.get(ind, '?')
        if fs not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'): continue
        stage_wt = STAGE_WEIGHTS.get(fs, 0.3)
        sd['score'] += stage_wt * 40
        if is_genuine_factory(signals, ind, prev_month): sd['score'] += 40
        sd['ind'] = ind
        sd['factory'] = fs
        candidates.append(sd)

    candidates.sort(key=lambda x: (x['is_slow_burn'], x['score']), reverse=True)

    ind_cnt = {}
    picks = []
    for c in candidates:
        ind = c['ind']
        if ind_cnt.get(ind, 0) >= 4: continue
        picks.append(c)
        ind_cnt[ind] = ind_cnt.get(ind, 0) + 1

    print(f"\n=== {label} ({date_str}) ===")
    print(f"WINNER gate: {len(winner_codes)} | Candidates: {len(candidates)} | Diverse: {len(picks)}")
    print(f"{'#':<3} {'Code':<8} {'Slow':<5} {'Score':<5} {'30d':>8} {'60d':>8} {'Vol':>6} {'Price':>8} {'Ind':<10} {'Factory':<10} {'>MA20':<6}")
    print("-" * 100)
    slow_n = 0
    for i, c in enumerate(picks[:15]):
        sl = "Y" if c['is_slow_burn'] else "-"
        if c['is_slow_burn']: slow_n += 1
        ma = "Y" if c.get('above_ma20') else "-"
        print(f"{i+1:<3} {c['code']:<8} {sl:<5} {c['score']:<5} {c['ret_30d']:>+7.1%}  {c['ret_60d']:>+7.1%}  {c['vol_60d']:>5.1%}  {c['price']:>8.2f}  {c['ind']:<10} {c['factory']:<10} {ma:<6}")
    print(f"  Slow-burn: {slow_n}/{min(15, len(picks))}")
    return picks[:15]


if __name__ == '__main__':
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    im = get_industry_mapping()
    lc['ind'] = lc['code'].map(im).fillna('?')
    monthly = compute_monthly_metrics(lc, im)
    signals = detect_signals(monthly)
    state_map = {}
    for _, row in signals.iterrows():
        state_map.setdefault(row['month'], {})[row['ind']] = row['signal_stage']

    p924 = cold_start_scan('2024-09-24', '924 COLD START', lc, signals, state_map, im)
    p613 = cold_start_scan('2026-06-13', 'TODAY COLD START', lc, signals, state_map, im)

    codes_924 = {c['code'] for c in p924}
    codes_613 = {c['code'] for c in p613}

    print(f"\n{'='*60}")
    print(f"COMPARISON")
    print(f"{'='*60}")
    print(f"924-only:  {len(codes_924 - codes_613)} unique")
    print(f"613-only:  {len(codes_613 - codes_924)} unique")
    print(f"Overlap:   {len(codes_924 & codes_613)} shared")

    print(f"\nIndustry mix:")
    print(f"  924:  {Counter(c['ind'] for c in p924).most_common()}")
    print(f"  613:  {Counter(c['ind'] for c in p613).most_common()}")

    print(f"\nScore stats:")
    s924 = [c['score'] for c in p924]
    s613 = [c['score'] for c in p613]
    print(f"  924:  mean={np.mean(s924):.0f}  median={np.median(s924):.0f}  range=[{min(s924)},{max(s924)}]")
    print(f"  613:  mean={np.mean(s613):.0f}  median={np.median(s613):.0f}  range=[{min(s613)},{max(s613)}]")

    print(f"\nQuality flags:")
    slow_924 = sum(1 for c in p924 if c['is_slow_burn'])
    slow_613 = sum(1 for c in p613 if c['is_slow_burn'])
    neg_924 = sum(1 for c in p924 if c['ret_30d'] < 0)
    neg_613 = sum(1 for c in p613 if c['ret_30d'] < 0)
    above_ma_924 = sum(1 for c in p924 if c.get('above_ma20'))
    above_ma_613 = sum(1 for c in p613 if c.get('above_ma20'))
    print(f"  Slow-burn:     924={slow_924}/{len(p924)}  vs  613={slow_613}/{len(p613)}")
    print(f"  Negative 30d:  924={neg_924}  vs  613={neg_613}")
    print(f"  Above MA20:    924={above_ma_924}/{len(p924)}  vs  613={above_ma_613}/{len(p613)}")
    print(f"  Worst 30d:     924={min(c['ret_30d'] for c in p924):+.1%}  vs  613={min(c['ret_30d'] for c in p613):+.1%}")
