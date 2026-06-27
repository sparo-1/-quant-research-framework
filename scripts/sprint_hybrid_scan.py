#!/usr/bin/env python3
"""
70/30混合扫描：A层(Factory底仓) + S层(Sprint冲锋)
只扫WINNER+ACTIVE行业的61只候选，不做全A扫描
"""
import sys, io
from pathlib import Path
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

DAILY_DIR = Path('data/daily')
DATA_DIR = Path('data')
today = pd.Timestamp('2026-06-25')

# ===== WINNER =====
lc = pd.read_parquet(DATA_DIR / 'winner_lifecycle.parquet')
recent_w = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
recent_w = recent_w[(pd.Timestamp(today) - recent_w.index).days >= 14]
recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
winner_set = set(recent_w['code'].unique())

# ===== Factory =====
sig_path = Path('output/factory_signals.parquet')
signals_df = pd.read_parquet(sig_path)
may_sig = signals_df[signals_df['month'] == '2026-05']
active_inds = may_sig[may_sig['signal_stage'].isin(['ACTIVE','IGNITION','EXPLOSION'])]
active_ind_names = set(active_inds['ind'].tolist())

# ===== Industry mapping =====
from src.data_fetcher import get_industry_mapping
im = get_industry_mapping()

# ===== Candidates =====
candidates = [c for c in winner_set if im.get(c, '?') in active_ind_names]
print(f'WINNER+ACTIVE: {len(candidates)}只\n')

STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}
PRIORITY = {'601012','002460','300014','600760','603799','300017','300601',
            '300274','300308','300059','002261','002466','300033','000977',
            '300347','300604','600460','002463','002371','601127',
            '002821','300122','300661','600171'}

df_cache = {}
results = []
for code in candidates:
    f = DAILY_DIR / code[:3] / f'{code}_2026.parquet'
    if not f.exists():
        continue
    df = pd.read_parquet(f)
    if 'date' in df.columns:
        df['date'] = pd.to_datetime(df['date']); df = df.set_index('date')
    df = df.sort_index()
    if len(df) < 20:
        continue

    close = df['close']
    tc = float(close.iloc[-1])
    prev = float(close.iloc[-2])

    r5 = (tc/float(close.iloc[-6])-1)*100 if len(close)>=6 else 0
    r10 = (tc/float(close.iloc[-11])-1)*100 if len(close)>=11 else 0
    r30 = (tc/float(close.iloc[-31])-1)*100 if len(close)>=31 else 0
    ma20 = float(close.tail(20).mean())
    chg = (tc/prev-1)*100

    vol = df['volume']
    v5 = float(vol.tail(5).mean()); v20 = float(vol.tail(20).mean())
    vol_ratio = v5/v20 if v20>0 else 1
    amount = float(vol.iloc[-1])*tc

    # RSI
    diffs = close.diff(); g = diffs.clip(lower=0); l = -diffs.clip(upper=0)
    rsi6 = 100-100/(1+float(g.tail(6).mean())/float(l.tail(6).mean())) if float(l.tail(6).mean())>0 else 100

    # 20日新高
    if 'high' in df.columns:
        h20 = float(df['high'].iloc[-20:].max())
        hit_20d = tc >= h20*0.99
    else:
        hit_20d = False

    # === 三层判断 ===
    ind = im.get(code, '?')
    fs_row = may_sig[may_sig['ind']==ind]
    fs = fs_row.iloc[0]['signal_stage'] if len(fs_row)>0 else '?'

    is_winner = code in winner_set
    has_factory = fs in ('EXPLOSION','ACTIVE','IGNITION','WARNING')

    accel_flags = 0
    if r5 > 15: accel_flags += 1
    if r10 > 20: accel_flags += 1
    if vol_ratio > 2.0: accel_flags += 1
    if hit_20d and chg>0.03: accel_flags += 1
    is_accel = accel_flags > 0

    if is_winner and has_factory and is_accel:
        tier = 'S'
    elif is_winner and has_factory:
        tier = 'A'
    elif is_winner and is_accel:
        tier = 'B'
    elif has_factory and is_accel:
        tier = 'C'
    elif is_accel:
        tier = 'D'
    else:
        continue

    # Score (original linear)
    factory_bonus = STAGE_WEIGHTS.get(fs,0)*30
    score = r5*90 + r10*40
    score += (vol_ratio-1)*15 if vol_ratio>1 else 0
    score += 5 if tc>ma20 else -10
    score += chg*50
    score += 15 if chg>=9.5 else (5 if chg>=5 else 0)
    score += 8 if amount>5e8 else (5 if amount>2e8 else (3 if amount>1e8 else 0))
    if code.startswith('688') or code.startswith('30'): score += 5
    score += factory_bonus
    if code in PRIORITY: score += 15

    results.append({'code':code,'tier':tier,'score':round(score,1),'close':tc,
                    'r5':r5,'r10':r10,'r30':r30,'rsi6':rsi6,'ma20_dist':(tc/ma20-1)*100,
                    'vol_ratio':vol_ratio,'chg':chg,'ind':ind,'factory':fs,
                    'accel_flags':accel_flags,'hit_20d':hit_20d})
    df_cache[code] = df

# ── Winner Engine Integration ──
from src.winner_engine import scan_winners
results = scan_winners(results, df_cache)

results.sort(key=lambda x: (0 if x['tier']=='S' else 1 if x['tier']=='A' else 2, -x['score']))

# Get names
from src.data_sources import SinaDirectSource
sina = SinaDirectSource()
dfn = sina.fetch_realtime([r['code'] for r in results])

tier_order = {'S':0,'A':1,'B':2,'C':3,'D':4}

# ===== S层 (Sprint冲锋, 30%) =====
s_tier = [r for r in results if r['tier']=='S']
print('='*140)
print(f'  🔴 S层 — WINNER + Factory + Acceleration — {len(s_tier)}只  |  Sprint 30% 冲锋')
print('='*140)
print(f'{"Rk":<4} {"Code":<10} {"Name":<8} {"Score":>6} {"Wnr":>5} {"Stage":<6} {"Pos":>4} {"r5":>7} {"r10":>7} {"RSI":>4} {"MA20":>5} {"Vol":>5} {"Ind":<8}')
print('─'*140)
for i, r in enumerate(s_tier):
    name = str(dfn.loc[r['code'],'name']) if dfn is not None and r['code'] in dfn.index else '?'
    rsi_e = 'R' if r['rsi6']>90 else 'Y' if r['rsi6']>75 else 'G'
    stage_icon = {'LATE':'*','MID':'+','EARLY':'.','NONE':' '}.get(r.get('winner_stage','?'),'?')
    print(f'{i+1:<4} {r["code"]:<10} {name:<8} {r["score"]:>6.0f} {r.get("winner_score",0):>5.2f} {stage_icon}{r.get("winner_stage","?"):<5} {r.get("position_multiplier",1.0):>4.1f}x {r["r5"]:>+6.1f}% {r["r10"]:>+6.1f}% {rsi_e}{r["rsi6"]:>4.0f} {r["ma20_dist"]:>+4.1f}% {r["vol_ratio"]:>4.1f}x {r["ind"]:<8}')

# ===== A层 (Factory底仓, 70%) =====
a_tier = [r for r in results if r['tier']=='A']
print(f'\n{"="*140}')
print(f'  🟠 A层 — WINNER + Factory (质量底仓) — {len(a_tier)}只  |  Sprint 70% 底仓')
print(f'{"="*140}')
print(f'{"Rk":<4} {"Code":<10} {"Name":<8} {"Score":>6} {"Wnr":>5} {"Stage":<6} {"Pos":>4} {"r5":>7} {"r10":>7} {"RSI":>4} {"MA20":>5} {"Vol":>5} {"Ind":<8}')
print('─'*140)
for i, r in enumerate(a_tier):
    name = str(dfn.loc[r['code'],'name']) if dfn is not None and r['code'] in dfn.index else '?'
    rsi_e = 'R' if r['rsi6']>90 else 'Y' if r['rsi6']>75 else 'G'
    stage_icon = {'LATE':'*','MID':'+','EARLY':'.','NONE':' '}.get(r.get('winner_stage','?'),'?')
    print(f'{i+1:<4} {r["code"]:<10} {name:<8} {r["score"]:>6.0f} {r.get("winner_score",0):>5.2f} {stage_icon}{r.get("winner_stage","?"):<5} {r.get("position_multiplier",1.0):>4.1f}x {r["r5"]:>+6.1f}% {r["r10"]:>+6.1f}% {rsi_e}{r["rsi6"]:>4.0f} {r["ma20_dist"]:>+4.1f}% {r["vol_ratio"]:>4.1f}x {r["ind"]:<8}')

# ===== 统计 =====
print(f'\n{"="*120}')
print(f'  分层统计: S={len(s_tier)}只 | A={len(a_tier)}只 | B={sum(1 for r in results if r["tier"]=="B")}只 | C={sum(1 for r in results if r["tier"]=="C")}只 | D={sum(1 for r in results if r["tier"]=="D")}只')
print(f'  总计: {len(results)}只')

# Sprint current holdings mapping
print(f'\n{"="*140}')
print(f'  当前Sprint持仓 Winner 诊断:')
sprint_current = {'603688':'石英','000100':'TCL','300604':'长川','002916':'深南',
                  '688234':'天岳','688183':'生益','300623':'捷捷','300759':'康龙'}
for code, name in sprint_current.items():
    found = [r for r in results if r['code']==code]
    if found:
        r = found[0]
        print(f'  {code} {name:<4}: Tier={r["tier"]}  Score={r["score"]:>6.0f}  '
              f'Wnr={r.get("winner_score",0):.2f}  Stage={r.get("winner_stage","?"):<5}  '
              f'Pos={r.get("position_multiplier",1.0):.1f}x  '
              f'PLP={r.get("power_law_potential",0):.2f}  '
              f'Profile={r.get("momentum_profile","?")}')
    else:
        print(f'  {code} {name:<4}: 被过滤(WINNER/Factory)')

# ── Winner Summary ──
late_count = sum(1 for r in results if r.get("winner_stage") == "LATE")
mid_count = sum(1 for r in results if r.get("winner_stage") == "MID")
early_count = sum(1 for r in results if r.get("winner_stage") == "EARLY")
top5 = sorted(results, key=lambda x: -x.get("winner_score", 0))[:5]
print(f'\n{"="*140}')
print(f'  🏆 Winner 分布: LATE={late_count}  MID={mid_count}  EARLY={early_count}')
print(f'  Top5 赢家:')
for r in top5:
    name = str(dfn.loc[r['code'],'name']) if dfn is not None and r['code'] in dfn.index else '?'
    print(f'  {r["code"]} {name:<8}  Wnr={r.get("winner_score",0):.2f}  '
          f'Stage={r.get("winner_stage","?"):<5}  Pos={r.get("position_multiplier",1.0):.1f}x  '
          f'PLP={r.get("power_law_potential",0):.2f}')

print()
