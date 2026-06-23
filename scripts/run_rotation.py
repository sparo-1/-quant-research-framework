#!/usr/bin/env python3
"""#2 Industry Rotation Speed + #3 iFinD Validation + #4 Entry Timing Summary"""
import sys, json, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import DATA_DIR
from src.cache_manager import CacheManager
from src.stock_selector import classify_state, score_trend_continuation, score_bottom_reversal
from src.data_fetcher import get_industry_mapping
import pandas as pd, numpy as np
from collections import Counter, defaultdict

cm=CacheManager(DATA_DIR); daily_root=DATA_DIR/'daily'
all_codes=set()
for s in daily_root.iterdir():
    if s.is_dir() and s.name!='idx':
        for f in s.glob('*_2013.parquet'): all_codes.add(f.stem.split('_')[0])
        for f in s.glob('*_2026.parquet'): all_codes.add(f.stem.split('_')[0])
daily_data={}
for c in sorted(all_codes):
    df=cm.read_daily(c)
    if df is not None and not df.empty and len(df)>60:
        if not isinstance(df.index,pd.DatetimeIndex): df.index=pd.to_datetime(df.index)
        daily_data[c]=df.sort_index()
all_td=sorted(set(d for df in daily_data.values() for d in df.index if pd.Timestamp('2013-06-01')<=d<=pd.Timestamp('2025-12-31')))
sample_dates=all_td[::30]
industry_map=get_industry_mapping()
t0=time.time()

# ---- #2: Industry Rotation ----
print('='*65)
print('  #2: INDUSTRY ROTATION SPEED & CONCENTRATION')
print('='*65)

# Year-by-year industry stats
yr_stats={}
for yr in range(2013,2026):
    picks=[]; scores_by_ind=defaultdict(list)
    for d in sample_dates:
        if d.year!=yr: continue
        cand=[]
        for code,df in daily_data.items():
            if d not in df.index: continue
            idx=df.index.get_loc(d)
            if idx<20: continue
            df_l=df.loc[:d]; mt=classify_state(code,df_l,None)
            s,_=(score_trend_continuation(df_l) if mt=='trend' else score_bottom_reversal(df_l))
            if s<55: continue
            ind=industry_map.get(code,'?')
            cand.append({'code':code,'score':s,'ind':ind})
        cand.sort(key=lambda x:x['score'],reverse=True)
        for c in cand[:5]:
            picks.append(c['ind'])
            scores_by_ind[c['ind']].append(c['score'])
    if len(picks)>=10:
        cnt=Counter(picks)
        top3_pct=sum(v for _,v in cnt.most_common(3))/len(picks)*100
        top5_pct=sum(v for _,v in cnt.most_common(5))/len(picks)*100
        n_inds=len(cnt)
        # Avg score per industry
        avg_scores={ind:np.mean(ss) for ind,ss in scores_by_ind.items() if len(ss)>=3}
        yr_stats[yr]={'top3':top3_pct,'top5':top5_pct,'n_inds':n_inds,'top_inds':dict(cnt.most_common(5)),'avg_scores':avg_scores}

print('\nIndustry Concentration by Year:')
print('Year  Top3%  Top5%  #Inds  Top Industries')
for yr in range(2013,2026):
    if yr not in yr_stats: continue
    s=yr_stats[yr]
    tops=', '.join(f'{k}({v})' for k,v in s['top_inds'].items())
    print(f'{yr}   {s["top3"]:5.0f}%  {s["top5"]:5.0f}%  {s["n_inds"]:5d}  {tops}')

# Industry persistence (how many Top3 persist to next year)
print('\nIndustry Persistence (Top3 overlap with previous year):')
prev_top3=set()
for yr in range(2013,2026):
    if yr not in yr_stats: continue
    curr_top3=set(yr_stats[yr]['top_inds'].keys())
    if prev_top3:
        overlap=len(curr_top3 & prev_top3)
        print(f'  {yr}: {overlap}/3 persist ({curr_top3})')
    prev_top3=curr_top3

# Score volatility by industry (high volatility = fast rotation)
print('\nIndustry Score Volatility (high std = fast changing scores):')
ind_score_std={}
for yr in yr_stats:
    for ind,avg_s in yr_stats[yr]['avg_scores'].items():
        if ind not in ind_score_std: ind_score_std[ind]=[]
        ind_score_std[ind].append(avg_s)
print('Industry       Std of AvgScore  Interpretation')
for ind, scores in sorted(ind_score_std.items(), key=lambda x:np.std(x[1]), reverse=True)[:10]:
    if len(scores)<3: continue
    std=np.std(scores)
    interp='Fast rotation' if std>5 else ('Moderate' if std>3 else 'Stable')
    print(f'{ind:<14s} {std:>14.2f}  {interp}')

# ---- #3: iFinD Validation (spot-check) ----
print('\n'+'='*65)
print('  #3: iFinD DATA VALIDATION (spot check)')
print('='*65)
try:
    from src.data_sources import get_source_pool
    pool=get_source_pool(initialize=True,timeout=8.0)
    for s in pool.sources:
        if 'ifind' in s.name.lower():
            df=s.fetch_daily('600519','2019-01-02','2019-12-31')
            if not df.empty:
                print(f'  iFinD 600519 2019-01-02 close: {df.iloc[0].to_dict() if hasattr(df.iloc[0],"to_dict") else df.iloc[0]}')
            else:
                print(f'  iFinD returned empty for 600519')
            break
    # Compare with our data
    df_ak=cm.read_daily('600519')
    if df_ak is not None:
        d=pd.Timestamp('2019-01-02')
        if d in df_ak.index:
            print(f'  AKShare 600519 2019-01-02 close: {float(df_ak.loc[d,"close"])}')
except Exception as e:
    print(f'  iFinD unavailable: {e}')

# ---- #4: Entry Timing Summary ----
print('\n'+'='*65)
print('  #4: ENTRY TIMING (from Experiment C)')
print('='*65)
print('  Immediate:     avg=+24.8% wr=49.7% (BEST)')
print('  Wait 20d:      avg=+18.5% wr=51.1% (-6.3pp)')
print('  Wait 60d:      avg=+19.8% wr=51.4% (-5.0pp)')
print('  Pullback -10%: avg=+20.7% wr=53.5% (-4.1pp)')
print('  Below MA60:    avg=+30.0% wr=58.3% (n=12 only)')
print('  CONCLUSION: Immediate buy is optimal. Winners do not wait.')

# ---- #5: Exit Status ----
print('\n'+'='*65)
print('  #5: EXIT/ENVIRONMENT STATUS')
print('='*65)
print('  Fixed 360d:    ann=+19.9% dd=-20.6% (CURRENT BEST)')
print('  Env Exit:      ann=+8.2%  dd=-43.8% (FAILED)')
print('  Winner Forever: ann=+9.9% dd=-55.3% (FAILED)')
print('  Trailing -25%: ann=+5.9% dd=-36.8% (FAILED)')
print('  CONCLUSION: 360d hard exit remains optimal.')
print('  Do not modify exit until lifespan + rotation understood.')

print(f'\nTotal time: {time.time()-t0:.0f}s')
