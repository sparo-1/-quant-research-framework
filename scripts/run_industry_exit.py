#!/usr/bin/env python3
"""
Industry-level exit signals: Can industry momentum/breadth/ranking predict peak?
Compare fixed holding vs industry-triggered exit.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from src.config import DATA_DIR
from src.cache_manager import CacheManager
from src.stock_selector import classify_state, score_trend_continuation, score_bottom_reversal
from src.data_fetcher import get_industry_mapping
import pandas as pd, numpy as np, time
from collections import defaultdict, Counter

cm=CacheManager(DATA_DIR)
daily_root=DATA_DIR/'daily'
all_codes=set()
for s in daily_root.iterdir():
    if s.is_dir() and s.name!='idx':
        for f in s.iterdir():
            c=f.stem.split('_')[0]
            if c.isdigit() and len(c)==6: all_codes.add(c)
daily_data={}
for c in sorted(all_codes):
    df=cm.read_daily(c)
    if df is not None and not df.empty and len(df)>120:
        if not isinstance(df.index,pd.DatetimeIndex): df.index=pd.to_datetime(df.index)
        daily_data[c]=df.sort_index()
all_td=sorted(set(d for d in next(iter(daily_data.values())).index
    if pd.Timestamp('2019-01-02')<=d<=pd.Timestamp('2026-06-04')))
industry_map=get_industry_mapping()

CAPITAL=150000;STEP=20;POS_PCT=0.13;MAX_POS=7

# Pre-compute industry daily momentum (avg return of top stocks in industry)
print('Pre-computing industry metrics...', flush=True)
t0=time.time()
sample_dates=all_td[::10]
industry_momentum={}  # date -> {industry: avg_return_20d}
industry_breadth={}   # date -> {industry: pct_above_ma20}
industry_top5_conc={} # date -> {industry: top5_score_sum}

for i,d in enumerate(sample_dates):
    if i%50==0: print(f'  {i}/{len(sample_dates)}...', flush=True)
    # Collect per-industry returns and breadth
    ind_rets=defaultdict(list)
    ind_above_ma=defaultdict(list)
    ind_scores=defaultdict(list)
    for code,df in daily_data.items():
        if d not in df.index: continue
        idx=df.index.get_loc(d)
        if idx<20: continue
        df_l=df.loc[:d]
        ind=industry_map.get(code,'?')
        # 20d return
        ret20d=float(df_l['close'].iloc[-1]/df_l['close'].iloc[-21])-1 if len(df_l)>=21 else 0
        ind_rets[ind].append(ret20d)
        # Above MA20
        ma20=float(df_l['close'].rolling(20).mean().iloc[-1])
        ind_above_ma[ind].append(1 if float(df_l['close'].iloc[-1])>ma20 else 0)
        # Score
        mt=classify_state(code,df_l,None)
        s,_=(score_trend_continuation(df_l) if mt=='trend' else score_bottom_reversal(df_l))
        ind_scores[ind].append(s)
    industry_momentum[d]={ind:np.mean(rets) for ind,rets in ind_rets.items() if len(rets)>=3}
    industry_breadth[d]={ind:np.mean(abv) for ind,abv in ind_above_ma.items() if len(abv)>=3}
    industry_top5_conc[d]={ind:sum(sorted(ss,reverse=True)[:5]) for ind,ss in ind_scores.items() if len(ss)>=5}

print(f'Industry metrics ready: {len(industry_momentum)} dates ({time.time()-t0:.0f}s)', flush=True)

# Get nearest sample date for industry metrics lookup
def nearest_industry_date(d):
    return max((sd for sd in sample_dates if sd<=d),default=None)

# Run portfolio simulation with industry-triggered exits
def run_industry_exit(name, exit_mode, exit_param=0):
    positions={}; cash=float(CAPITAL); peak=CAPITAL; max_dd=0; eq=[]
    td=[d for d in all_td if pd.Timestamp('2019-06-01')<=d<=pd.Timestamp('2025-06-30')]; sd=td[::STEP]
    n_exits_industry=0; n_exits_fixed=0

    for d in sd:
        # Get industry metrics for today
        ind_d=nearest_industry_date(d)

        # Exit checks
        for c in list(positions.keys()):
            pos=positions[c]; hd=(d-pos['ed']).days
            should_exit=False; exit_reason=''

            # Base: fixed holding period (safety net)
            if hd>=720: should_exit=True; exit_reason='fixed_720d'; n_exits_fixed+=1

            # Industry-triggered exits
            if not should_exit and ind_d and hd>=60:  # only after 60d minimum hold
                ind=pos['industry']
                # Signal 1: Industry momentum turns negative
                if exit_mode=='mom_neg':
                    mom=industry_momentum.get(ind_d,{}).get(ind,0)
                    if mom<-0.02: should_exit=True; exit_reason='ind_mom_neg'

                # Signal 2: Industry breadth collapses
                elif exit_mode=='breadth':
                    br=industry_breadth.get(ind_d,{}).get(ind,0.5)
                    if br<0.30: should_exit=True; exit_reason='ind_breadth_low'

                # Signal 3: Industry ranking drops significantly
                elif exit_mode=='ranking':
                    cur_conc=industry_top5_conc.get(ind_d,{}).get(ind,0)
                    # Compare to peak concentration in last 60d
                    prior_dates=[pd for pd in sd if pd<d and (d-pd).days<=60]
                    peak_conc=max((industry_top5_conc.get(nearest_industry_date(pd),{}).get(ind,0) for pd in prior_dates),default=cur_conc)
                    if peak_conc>0 and cur_conc/peak_conc<0.70:  # 30% drop from peak
                        should_exit=True; exit_reason='ind_conc_drop'

                # Signal 4: Composite (any of above)
                elif exit_mode=='composite':
                    mom=industry_momentum.get(ind_d,{}).get(ind,0)
                    br=industry_breadth.get(ind_d,{}).get(ind,0.5)
                    if mom<-0.02 or br<0.30: should_exit=True; exit_reason='ind_composite'

                if should_exit: n_exits_industry+=1

            if should_exit:
                if d in daily_data[c].index:
                    cash+=pos['shares']*float(daily_data[c].loc[d,'close'])
                del positions[c]

        # Selection (unchanged)
        prior=[pd for pd in td if pd<d and (d-pd).days<=60]
        cand=[]
        for code,df in daily_data.items():
            if d not in df.index: continue
            idx=df.index.get_loc(d)
            if idx<20: continue
            df_l=df.loc[:d]; mt=classify_state(code,df_l,None)
            s,_=(score_trend_continuation(df_l) if mt=='trend' else score_bottom_reversal(df_l))
            if s<55: continue
            cand.append({'code':code,'score':s,'close':float(df_l['close'].iloc[-1]),
                        'industry':industry_map.get(code,'?')})
        cand.sort(key=lambda x:x['score'],reverse=True)
        slots=MAX_POS-len(positions)
        if slots>0 and cash>5000:
            exc=set(positions.keys()); new=[c for c in cand[:MAX_POS*2] if c['code'] not in exc]; nc=0
            for c in new:
                if nc>=min(1,slots): break
                tv=CAPITAL*POS_PCT
                if cash<tv: tv=cash-2000
                if tv<5000: break
                sh=int(tv/c['close']/100)*100
                if sh==0: continue
                cost=sh*c['close']
                if cost>cash: continue
                cash-=cost; positions[c['code']]={'ed':d,'ep':c['close'],'shares':sh,'industry':c['industry']}; nc+=1

        pv=sum(positions[c]['shares']*float(daily_data[c].loc[d,'close']) for c in positions if d in daily_data[c].index)
        total=cash+pv; peak=max(peak,total); max_dd=min(max_dd,(total/peak-1) if peak>0 else 0); eq.append(total)

    ets=pd.Timestamp('2025-06-30')
    pv=sum(positions[c]['shares']*float(daily_data[c].loc[daily_data[c].index<=ets,'close'].iloc[-1]) for c in positions)
    final=cash+pv; ret=(final/CAPITAL-1)*100
    yrs=(sd[-1]-sd[0]).days/365 if len(sd)>1 else 1; ann=(((final/CAPITAL)**(1/yrs))-1)*100
    return {'name':name,'ret':round(ret,1),'ann':round(ann,1),'dd':round(max_dd*100,1),
            'ind_exits':n_exits_industry,'fixed_exits':n_exits_fixed}

# Run all configurations
configs=[
    ('Fixed 720d','fixed',0),
    ('Ind Mom Neg','mom_neg',0),
    ('Ind Breadth<30%','breadth',0),
    ('Ind Conc Drop30%','ranking',0),
    ('Composite','composite',0),
    ('Fixed 360d','fixed_360',360),
    ('Fixed 180d','fixed_180',180),
]

print('\nRunning exit strategy comparison...', flush=True)
results=[]
for name,mode,param in configs:
    r=run_industry_exit(name,mode,param)
    results.append(r)
    print(f'  {name:<20s} ann={r["ann"]:>+6.1f}% dd={r["dd"]:>6.1f}% ind_exits={r["ind_exits"]} fixed_exits={r["fixed_exits"]}', flush=True)

print('\n'+'='*70)
print('  INDUSTRY-LEVEL EXIT SIGNALS')
print('='*70)
print(f'  {"Strategy":<20s} {"Ann":>7s} {"MaxDD":>7s} {"IndExits":>9s} {"Fixed":>6s}')
for r in results:
    print(f'  {r["name"]:<20s} {r["ann"]:>+6.1f}% {r["dd"]:>6.1f}% {r["ind_exits"]:>9d} {r["fixed_exits"]:>6d}')

best=max(results,key=lambda x:x['ann'])
print(f'\n  Best: {best["name"]} ({best["ann"]:+.1f}%)')
print(f'Time: {time.time()-t0:.0f}s')
