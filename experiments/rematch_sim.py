#!/usr/bin/env python3
"""复赛模拟: 三种策略的Top10%/Top20%/Top5%晋级概率"""
import sys,io,os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
if sys.platform=='win32':sys.stdout=io.TextIOWrapper(sys.stdout.buffer,encoding='utf-8',errors='replace')
import pandas as pd,numpy as np

DAILY_DIR=Path('data/daily');DATA_DIR=Path('data')
PRIORITY_CODES={'601012','002460','300014','600760','603799','300017','300601','300274','300308','300059','002261','002466','300033','000977','300347','300604','600460','002463','002371','601127','002821','300122','300661','600171'}
STAGE_WEIGHTS={'EXPLOSION':1.0,'IGNITION':0.7,'ACTIVE':0.5,'WARNING':0.3}

def load_data(code):
    parts=[]
    for y in range(2013,2027):
        f=DAILY_DIR/code[:3]/f'{code}_{y}.parquet'
        if f.exists():
            df=pd.read_parquet(f)
            if 'date' in df.columns:df['date']=pd.to_datetime(df['date']);df.set_index('date',inplace=True)
            if 'close' not in df.columns:continue
            parts.append(df[['close','volume']].copy())
    if not parts:return None
    d=pd.concat(parts).sort_index();return d[~d.index.duplicated(keep='last')]

codes=set()
for subdir in DAILY_DIR.iterdir():
    if subdir.is_dir() and len(subdir.name)==3:
        for f in subdir.glob('*_20*.parquet'):
            code=f.stem.split('_')[0]
            if len(code)==6 and code.isdigit():codes.add(code)
codes=sorted(codes)

sample=load_data('000001');all_dates=sorted(sample.index)
windows=[]
d=pd.Timestamp('2024-01-01')
while d<=pd.Timestamp('2026-05-15'):
    starts=[t for t in all_dates if t>=d]
    if not starts:break
    s=starts[0]
    later=[t for t in all_dates if t>s]
    if len(later)<20:break
    e=later[19]
    windows.append((s,e))
    d+=pd.Timedelta(days=30)

lc=pd.read_parquet(DATA_DIR/'winner_lifecycle.parquet');lc.index=pd.to_datetime(lc.index)
sig_path=DATA_DIR.parent/'output'/'factory_signals.parquet'
signals_df=pd.read_parquet(sig_path) if sig_path.exists() else None
from src.data_fetcher import get_industry_mapping;im=get_industry_mapping()

cache={}
results={'Factory原版(5等权)':[],'Factory+Accel(80/20)':[],'纯Accel(5只)':[]}

for wi,(start,end) in enumerate(windows):
    if wi%10==0:print(f'  {wi}/{len(windows)}')
    prev_month=(start-pd.DateOffset(months=1)).strftime('%Y-%m')
    recent_w=lc[(lc.index<=start)&(lc.index>=start-pd.Timedelta(days=90))]
    recent_w=recent_w[(pd.Timestamp(start)-recent_w.index).days>=14]
    recent_w=recent_w[recent_w['winner_flag']=='WINNER']
    winner_set=set(recent_w['code'].unique())

    scored=[]
    for code in codes:
        df=load_data(code)
        if df is None:continue;cache[code]=df
        if start not in df.index:continue
        pre=df[df.index<=start]
        if len(pre)<60:continue
        close=pre['close'];tc=float(close.iloc[-1])
        r5=(tc/float(close.iloc[-6])-1);r10=(tc/float(close.iloc[-11])-1);r30=(tc/float(close.iloc[-31])-1)
        ma20=float(close.rolling(20).mean().iloc[-1])
        dr=close.pct_change(fill_method=None).dropna();v20=float(dr.tail(20).std())
        vol=pre['volume'];v5=float(vol.tail(5).mean());v20v=float(vol.tail(20).mean())
        vol_r=v5/v20v if v20v>0 else 1;amt=float(vol.iloc[-1])*tc if len(vol)>0 else 0
        if amt<5e7:continue

        is_winner=code in winner_set
        ind=im.get(code,'?')
        fs='?'
        if signals_df is not None:
            row=signals_df[(signals_df['ind']==ind)&(signals_df['month']==prev_month)]
            fs=str(row.iloc[0]['signal_stage']) if len(row)>0 else '?'
        has_factory=fs in ('EXPLOSION','ACTIVE','IGNITION','WARNING')
        accel_flags=0
        if r5>0.15:accel_flags+=1
        if r10>0.20:accel_flags+=1
        if vol_r>2.0:accel_flags+=1
        has_accel=accel_flags>0

        f_score=0
        if 0.05<=r10<=0.30:f_score+=35
        elif r10>0.30:f_score-=15
        if 0.05<=r30<=0.35:f_score+=25
        elif r30>0.50:f_score-=15
        if tc>ma20:f_score+=15
        if v20<0.04:f_score+=10
        if code in PRIORITY_CODES:f_score+=30
        if has_factory:f_score+=STAGE_WEIGHTS.get(fs,0.3)*30

        fwd20=None
        if end in df.index:
            fwd20=float(df.loc[end,'close'])/float(df.loc[start,'close'])-1

        scored.append({'code':code,'f_score':f_score,'r5':r5,'r10':r10,
                       'is_winner':is_winner,'has_factory':has_factory,
                       'has_accel':has_accel,'amt':amt,'ret':fwd20})

    if len(scored)<200:continue

    all_rets=sorted([s['ret']for s in scored if s['ret']is not None],reverse=True)
    n_all=len(all_rets)
    def pct(ret):
        if ret is None:return 1.0
        return sum(1 for r in all_rets if r>ret)/n_all

    # 策略1: Factory原版
    fp=[s for s in scored if s['is_winner'] and s['has_factory']]
    fp.sort(key=lambda x:x['f_score'],reverse=True)
    if len(fp)>=5:
        r=np.mean([s['ret']for s in fp[:5] if s['ret']is not None])
        results['Factory原版(5等权)'].append((r,pct(r)))

    # 策略2: Factory + Accel
    ap=[s for s in scored if s['has_accel'] and s['amt']>1e8]
    ap.sort(key=lambda x:x['r5'],reverse=True)
    if len(fp)>=4 and len(ap)>=1:
        combo=fp[:4]+ap[:1]
        r=np.mean([s['ret']for s in combo if s['ret']is not None])
        results['Factory+Accel(80/20)'].append((r,pct(r)))

    # 策略3: 纯Accel
    if len(ap)>=5:
        r=np.mean([s['ret']for s in ap[:5] if s['ret']is not None])
        results['纯Accel(5只)'].append((r,pct(r)))

print(f'\n  复赛模拟: {len(windows)}个20日窗口')
print(f'  {"策略":<22} {"N":>4} {"平均收益":>9} {"平均分位":>8} {"Top10%":>8} {"Top20%":>8} {"Top5%":>8}')
print(f'  {"─"*70}')
for name,data in results.items():
    if len(data)==0:continue
    rets=np.array([d[0]for d in data])
    pcts=np.array([d[1]for d in data])
    print(f'  {name:<22} {len(data):>4} {np.mean(rets):>+8.2%} {np.mean(pcts):>7.1%} {(pcts<0.10).mean():>7.0%} {(pcts<0.20).mean():>7.0%} {(pcts<0.05).mean():>7.0%}')
print()
