#!/usr/bin/env python3
"""6/15工厂扫描 — 用Sprint启动前一天的数据，不含未来信息"""
import sys, io
from pathlib import Path
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
DAILY_DIR = Path('data/daily')
DATA_DIR = Path('data')
scan_date = pd.Timestamp('2026-06-15')
today = pd.Timestamp('2026-06-25')

# WINNER as of 6/15
lc = pd.read_parquet(DATA_DIR / 'winner_lifecycle.parquet')
recent_w = lc[(lc.index <= scan_date) & (lc.index >= scan_date - pd.Timedelta(days=90))]
recent_w = recent_w[(pd.Timestamp(scan_date) - recent_w.index).days >= 14]
recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
winner_set = set(recent_w['code'].unique())
print(f'WINNER Gate (as of 6/15): {len(winner_set)} 只')

# Factory May signals
sig_path = Path('output/factory_signals.parquet')
signals_df = pd.read_parquet(sig_path)
may_sig = signals_df[signals_df['month'] == '2026-05']
active_inds = may_sig[may_sig['signal_stage'].isin(['ACTIVE','IGNITION','EXPLOSION'])]
active_ind_names = set(active_inds['ind'].tolist())

from src.data_fetcher import get_industry_mapping
im = get_industry_mapping()

# Candidates
candidates = []
for code in winner_set:
    ind = im.get(code, '?')
    if ind in active_ind_names:
        candidates.append(code)
print(f'WINNER + ACTIVE: {len(candidates)} 只')

# Score each
STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}
PRIORITY = {'601012','002460','300014','600760','603799','300017','300601',
            '300274','300308','300059','002261','002466','300033','000977',
            '300347','300604','600460','002463','002371','601127',
            '002821','300122','300661','600171'}

results = []
for code in candidates:
    f = DAILY_DIR / code[:3] / f'{code}_2026.parquet'
    if not f.exists():
        continue
    df = pd.read_parquet(f)
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date'])
        df = df.set_index('date')
    df = df.sort_index()

    before_mask = df.index <= scan_date
    if before_mask.sum() < 20:
        continue
    hist = df.loc[before_mask]
    close_hist = hist['close']
    tc = float(close_hist.iloc[-1])
    prev = float(close_hist.iloc[-2])

    r5 = (tc / float(close_hist.iloc[-6]) - 1) * 100 if len(close_hist) >= 6 else 0
    r10 = (tc / float(close_hist.iloc[-11]) - 1) * 100 if len(close_hist) >= 11 else 0

    diffs = close_hist.diff()
    gains = diffs.clip(lower=0); losses = -diffs.clip(upper=0)
    avg_g = float(gains.tail(6).mean()); avg_l = float(losses.tail(6).mean())
    rsi6 = 100 - 100/(1 + avg_g/avg_l) if avg_l > 0 else 100

    ma20 = float(close_hist.tail(20).mean())
    ma20_dist = (tc/ma20 - 1) * 100
    chg = (tc / prev - 1) * 100

    vol_hist = hist['volume'] if 'volume' in hist.columns else None
    if vol_hist is not None:
        v5 = float(vol_hist.tail(5).mean()); v20 = float(vol_hist.tail(20).mean())
        vol_ratio = v5/v20 if v20 > 0 else 1
        amount = float(vol_hist.iloc[-1]) * tc
    else:
        vol_ratio = 1; amount = 0

    ind = im.get(code, '?')
    fs_row = may_sig[may_sig['ind'] == ind]
    fs = fs_row.iloc[0]['signal_stage'] if len(fs_row) > 0 else '?'
    factory_bonus = STAGE_WEIGHTS.get(fs, 0) * 30

    score = r5 * 90 + r10 * 40
    score += (vol_ratio - 1) * 15 if vol_ratio > 1 else 0
    score += 5 if tc > ma20 else -10
    score += chg * 50
    if 'high' in hist.columns and 'low' in hist.columns:
        amp = (float(hist['high'].iloc[-1]) - float(hist['low'].iloc[-1])) / prev
        score += 5 if 0.05 <= amp <= 0.12 else (3 if amp > 0.12 else 0)
    score += 15 if chg >= 9.5 else (5 if chg >= 5 else 0)
    score += 8 if amount > 5e8 else (5 if amount > 2e8 else (3 if amount > 1e8 else 0))
    if code.startswith('688') or code.startswith('30'): score += 5
    score += factory_bonus
    if code in PRIORITY: score += 15

    # Forward return 6/15 -> 6/25
    end_mask = df.index <= today
    p_end = float(df.loc[end_mask]['close'].iloc[-1]) if end_mask.sum() > 0 else tc
    fwd_ret = (p_end / tc - 1) * 100

    results.append({'code': code, 'score': round(score,1), 'close_615': tc,
                    'r5': r5, 'r10': r10, 'rsi6': rsi6, 'ma20_dist': ma20_dist,
                    'vol_ratio': vol_ratio, 'chg': chg, 'ind': ind, 'factory': fs,
                    'fwd_ret': fwd_ret})

results.sort(key=lambda x: -x['score'])

# Get names
from src.data_sources import SinaDirectSource
sina = SinaDirectSource()
top_codes = [r['code'] for r in results]
dfn = sina.fetch_realtime(top_codes)

# Sprint 6/16 actual buys
actual_bought = {'002371','603688','603259','688041','688037','002384','300604'}

print(f'\n{"="*130}')
print(f'  6/15 工厂扫描 TOP 30 — 如果 Sprint 启动时照这个买')
print(f'{"="*130}')
print(f'{"Rk":<4} {"Code":<10} {"Name":<10} {"Score":>7} {"r5":>7} {"r10":>7} {"RSI":>4} {"MA20":>6} {"615":>8} {"→625":>8} {"买?":<4}')
print(f'{"─"*130}')
for i, r in enumerate(results[:30]):
    name = str(dfn.loc[r['code'], 'name']) if dfn is not None and r['code'] in dfn.index else '?'
    emoji = '🔴' if r['rsi6']>85 else '🟡' if r['rsi6']>70 else '🟢'
    bought = '✅' if r['code'] in actual_bought else ''
    print(f'{i+1:<4} {r["code"]:<10} {name:<10} {r["score"]:>7.0f} {r["r5"]:>+6.1f}% {r["r10"]:>+6.1f}% {emoji}{r["rsi6"]:>4.0f} {r["ma20_dist"]:>+5.1f}% {r["close_615"]:>8.2f} {r["fwd_ret"]:>+7.1f}% {bought:<4}')

# Stats
top10_fwd = [r['fwd_ret'] for r in results[:10] if r['fwd_ret'] is not None]
top20_fwd = [r['fwd_ret'] for r in results[:20] if r['fwd_ret'] is not None]
all_fwd = [r['fwd_ret'] for r in results if r['fwd_ret'] is not None]
print(f'\n{"─"*130}')
print(f'📊 躺平收益 (6/15买入→持有到6/25):')
print(f'  Top10等权: {np.mean(top10_fwd):+.2f}%  →  100万→{1000000*(1+np.mean(top10_fwd)/100):,.0f}元')
print(f'  Top20等权: {np.mean(top20_fwd):+.2f}%  →  100万→{1000000*(1+np.mean(top20_fwd)/100):,.0f}元')
rsi_top20 = [r['rsi6'] for r in results[:20]]
print(f'  Top20 RSI范围: {min(rsi_top20):.0f}-{max(rsi_top20):.0f}, 中位{np.median(rsi_top20):.0f}')
hot = sum(1 for r in results[:20] if r['rsi6']>85)
print(f'  Top20中RSI>85: {hot}/20')

top10_codes = {r['code'] for r in results[:10]}
top20_codes = {r['code'] for r in results[:20]}
sprint_overlap_10 = top10_codes & actual_bought
sprint_overlap_20 = top20_codes & actual_bought
print(f'\n  你6/16实际买入 vs 扫描Top10: 重叠{len(sprint_overlap_10)}只 {sprint_overlap_10}')
print(f'  你6/16实际买入 vs 扫描Top20: 重叠{len(sprint_overlap_20)}只 {sprint_overlap_20}')
print()
