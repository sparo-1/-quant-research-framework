#!/usr/bin/env python3
"""
排序强度审计: Factory Rank1→Rank5 各自的前向收益曲线
核心问题: Factory是排序器还是组合构建器？
扩展: 2024-2026全样本
"""
import sys, os, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np

DAILY_DIR = Path("data/daily")
DATA_DIR = Path("data")
LOOKBACK = 20

PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}
STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}

def load_stock_data(code):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
            if "close" not in df.columns: continue
            parts.append(df[['close']].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]

def factory_score(code, today, cache):
    if code not in cache:
        cache[code] = load_stock_data(code)
    df = cache.get(code)
    if df is None: return None
    hist = df[df.index <= today]
    if len(hist) < 60: return None
    close = hist['close']; tc = float(close.iloc[-1])
    r5 = (tc/float(close.iloc[-min(6,len(close))])-1)
    r10 = (tc/float(close.iloc[-min(11,len(close))])-1)
    r30 = (tc/float(close.iloc[-min(31,len(close))])-1)
    ma20 = float(close.rolling(20).mean().iloc[-1])
    dr = close.pct_change(fill_method=None).dropna(); v20 = float(dr.tail(20).std())
    score = 0
    if 0.05<=r10<=0.30: score+=35
    elif r10>0.30: score-=15
    if 0.05<=r30<=0.35: score+=25
    elif r30>0.50: score-=15
    if tc>ma20: score+=15
    if v20<0.04: score+=10
    if code in PRIORITY_CODES: score+=30
    return {'code':code,'score':score,'r5':r5,'r10':r10,'r30':r30,'close':tc,'v20':v20}

def fwd_ret(code, entry, n, cache):
    df=cache.get(code)
    if df is None or entry not in df.index: return None
    px=float(df.loc[entry,'close'])
    f=df[df.index>entry]
    if len(f)<n: return None
    return float(f['close'].iloc[n-1])/px-1

def main():
    print("="*100)
    print("  排序强度审计: Factory Rank1→Rank10 各自前向收益 (2024-2026)")
    print("="*100)

    codes=set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name)==3:
            for f in subdir.glob("*_20*.parquet"):
                code=f.stem.split("_")[0]
                if len(code)==6 and code.isdigit(): codes.add(code)
    codes=sorted(codes)
    print(f"  Universe: {len(codes)}只")

    lc=pd.read_parquet(DATA_DIR/"winner_lifecycle.parquet");lc.index=pd.to_datetime(lc.index)
    sig_path=DATA_DIR.parent/"output"/"factory_signals.parquet"
    signals_df=pd.read_parquet(sig_path) if sig_path.exists() else None
    from src.data_fetcher import get_industry_mapping;im=get_industry_mapping()

    sample=load_stock_data('000001')
    # 2024-2026
    trading_days=[d for d in sample.index if pd.Timestamp('2024-01-01')<=d<=pd.Timestamp('2026-06-22')]

    cache={}
    rank_data={r:{'fwd5':[],'fwd10':[],'fwd20':[],'fwd60':[]} for r in range(1,11)}
    # Also track per-day for stability analysis
    daily_ranks=[]

    for ti,today in enumerate(trading_days):
        if ti%50==0: print(f"  ... {today.strftime('%Y-%m')} ({ti}/{len(trading_days)})")
        prev_month=(today-pd.DateOffset(months=1)).strftime("%Y-%m")
        recent_w=lc[(lc.index<=today)&(lc.index>=today-pd.Timedelta(days=90))]
        recent_w=recent_w[(pd.Timestamp(today)-recent_w.index).days>=14]
        recent_w=recent_w[recent_w['winner_flag']=='WINNER']
        winner_set=set(recent_w['code'].unique())

        scored=[]
        for code in codes:
            sd=factory_score(code,today,cache)
            if sd is None or sd['code'] not in winner_set: continue
            ind=im.get(sd['code'],'?')
            if signals_df is not None:
                row=signals_df[(signals_df['ind']==ind)&(signals_df['month']==prev_month)]
                fs=str(row.iloc[0]['signal_stage']) if len(row)>0 else '?'
            else:fs='?'
            if fs not in ('EXPLOSION','ACTIVE','IGNITION','WARNING'): continue
            sd['score']+=STAGE_WEIGHTS.get(fs,0.3)*30
            scored.append(sd)
        scored.sort(key=lambda x:x['score'],reverse=True)
        if len(scored)<10: continue

        # 记录前向收益
        day_entry={}
        for rank,sd in enumerate(scored[:10]):
            r=rank+1
            for n,key in [(5,'fwd5'),(10,'fwd10'),(20,'fwd20'),(60,'fwd60')]:
                f=fwd_ret(sd['code'],today,n,cache)
                if f is not None and not np.isnan(f):
                    rank_data[r][key].append(f)
            day_entry[r]=sd['code']
        daily_ranks.append({'date':today,'ranks':day_entry})

    # ── 结果 ──
    for period,key in [('Fwd5d','fwd5'),('Fwd10d','fwd10'),('Fwd20d','fwd20'),('Fwd60d','fwd60')]:
        print(f"\n{'='*100}")
        print(f"  {period} | {'Rank':<8} {'N':>6} {'Mean':>9} {'Median':>9} {'Std':>8} {'Win%':>7} {'+10%':>7} {'+20%':>7} {'+30%':>7} {'Best':>9} {'Worst':>9}")
        print(f"  {'─'*100}")
        for r in range(1,11):
            arr=np.array([x for x in rank_data[r][key] if not np.isnan(x)])
            if len(arr)==0: continue
            print(f"  {'':10} {'Rank'+str(r):<8} {len(arr):>6} {np.mean(arr):>+8.2%} {np.median(arr):>+8.2%} {np.std(arr):>7.2%} {(arr>0).mean():>6.1%} {(arr>0.10).mean():>6.1%} {(arr>0.20).mean():>6.1%} {(arr>0.30).mean():>6.1%} {np.max(arr):>+8.2%} {np.min(arr):>+8.2%}")

    # ── Rank1 vs Rank5 对比 ──
    print(f"\n{'='*100}")
    print(f"  排序衰减曲线 (Fwd5d)")
    print(f"  Rank1→Rank10 Mean: ",end="")
    for r in range(1,11):
        arr=np.array([x for x in rank_data[r]['fwd5'] if not np.isnan(x)])
        if len(arr)>0: print(f"{np.mean(arr):+.2%}",end=" ")
    print()

    # 衰减斜率: Rank1 vs Rank5
    r1=np.array([x for x in rank_data[1]['fwd5'] if not np.isnan(x)])
    r5=np.array([x for x in rank_data[5]['fwd5'] if not np.isnan(x)])
    r10=np.array([x for x in rank_data[10]['fwd5'] if not np.isnan(x)])

    if len(r1)>0 and len(r5)>0:
        decay=1-np.mean(r5)/np.mean(r1)
        print(f"  Rank1→Rank5衰减: {decay:.0%}")
        if decay>0.5: print(f"  🔴 陡峭衰减: Factory是极强的排序器，Rank1远优于Rank5")
        elif decay>0.2: print(f"  🟡 中等衰减: 排序有效但非压倒性")
        else: print(f"  🟢 平缓衰减: 排序有效，但Top5质量接近")

    print(f"\n  Rank1均值:{np.mean(r1):+.2%} 中位:{np.median(r1):+.2%} 胜率:{(r1>0).mean():.0%} N={len(r1)}")
    print(f"  Rank5均值:{np.mean(r5):+.2%} 中位:{np.median(r5):+.2%} 胜率:{(r5>0).mean():.0%} N={len(r5)}")
    print(f"  Rank10均值:{np.mean(r10):+.2%} 中位:{np.median(r10):+.2%} 胜率:{(r10>0).mean():.0%} N={len(r10)}")

    print()

if __name__=="__main__":
    main()
