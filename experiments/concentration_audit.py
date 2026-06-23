#!/usr/bin/env python3
"""
集中度审计: Factory在不同仓位集中度下的表现
核心问题: Top1全仓 vs Top2各50% vs Top3各33% vs Top5各20%
"""
import sys, os, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np

DAILY_DIR = Path("data/daily")
DATA_DIR = Path("data")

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

def sprint_score(code, today, cache):
    if code not in cache:
        cache[code] = load_stock_data(code)
    df = cache.get(code)
    if df is None: return None
    hist = df[df.index <= today]
    if len(hist) < 20: return None
    close = hist['close']
    tc = float(close.iloc[-1])
    r5 = (tc / float(close.iloc[-min(6,len(close))]) - 1)
    r10 = (tc / float(close.iloc[-min(11,len(close))]) - 1)
    r30 = (tc / float(close.iloc[-min(31,len(close))]) - 1)
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    dr = close.pct_change(fill_method=None).dropna(); v20 = float(dr.tail(20).std())
    score = 0
    if 0.05<=r10<=0.30: score+=35
    elif r10>0.30: score-=15
    elif r10<-0.05: score-=20
    if 0.05<=r30<=0.35: score+=25
    elif r30>0.50: score-=15
    elif r30<-0.05: score-=10
    if tc>ma20: score+=15
    if tc>ma60: score+=5
    if v20<0.04: score+=10
    if code in PRIORITY_CODES: score+=30
    return {'code':code,'score':score,'r5':r5,'r10':r10,'close':tc}

def forward_return(code, entry_date, n_days, cache):
    df = cache.get(code)
    if df is None or entry_date not in df.index: return None
    entry_close = float(df.loc[entry_date,'close'])
    future = df[df.index > entry_date]
    if len(future) < n_days: return None
    return float(future['close'].iloc[n_days-1])/entry_close - 1

def main():
    print("="*95)
    print("  集中度审计: Factory Top N 在不同仓位集中度下的表现")
    print("="*95)

    # 获取代码
    codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name)==3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code)==6 and code.isdigit(): codes.add(code)
    codes = sorted(codes)

    # 加载WINNER+Factory
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet"); lc.index = pd.to_datetime(lc.index)
    sig_path = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(sig_path) if sig_path.exists() else None
    from src.data_fetcher import get_industry_mapping; im = get_industry_mapping()

    # 交易日期 (June only, similar to previous audits)
    sample = load_stock_data('000001')
    trading_days = [d for d in sample.index if pd.Timestamp('2026-06-01') <= d <= pd.Timestamp('2026-06-17')]

    cache = {}
    results = {f'top{n}': {'fwd5':[], 'fwd10':[], 'fwd20':[]} for n in [1,2,3,5]}
    # Also track per-trade returns for drawdown/path simulation
    trade_log = {f'top{n}': [] for n in [1,2,3,5]}

    for today in trading_days:
        prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")
        recent_w = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
        recent_w = recent_w[(pd.Timestamp(today) - recent_w.index).days >= 14]
        recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
        winner_set = set(recent_w['code'].unique())

        scored = []
        for code in codes:
            sd = sprint_score(code, today, cache)
            if sd is None: continue
            if sd['code'] not in winner_set: continue
            ind = im.get(sd['code'], '?')
            if signals_df is not None:
                row = signals_df[(signals_df['ind']==ind) & (signals_df['month']==prev_month)]
                fs = str(row.iloc[0]['signal_stage']) if len(row)>0 else '?'
            else:
                fs = '?'
            if fs not in ('EXPLOSION','ACTIVE','IGNITION','WARNING'): continue
            sd['score'] += STAGE_WEIGHTS.get(fs,0.3) * 30
            scored.append(sd)

        scored.sort(key=lambda x: x['score'], reverse=True)
        if len(scored) < 5: continue

        # 不同集中度下的forward returns
        for n in [1,2,3,5]:
            top_n = scored[:n]
            fwds_5 = [forward_return(s['code'], today, 5, cache) for s in top_n]
            fwds_10 = [forward_return(s['code'], today, 10, cache) for s in top_n]
            fwds_20 = [forward_return(s['code'], today, 20, cache) for s in top_n]

            # 等权组合收益
            valid5 = [f for f in fwds_5 if f is not None and not np.isnan(f)]
            valid10 = [f for f in fwds_10 if f is not None and not np.isnan(f)]
            valid20 = [f for f in fwds_20 if f is not None and not np.isnan(f)]

            if valid5: results[f'top{n}']['fwd5'].append(np.mean(valid5))
            if valid10: results[f'top{n}']['fwd10'].append(np.mean(valid10))
            if valid20: results[f'top{n}']['fwd20'].append(np.mean(valid20))

            # 记录每一笔交易(模拟路径)
            for f in valid5:
                trade_log[f'top{n}'].append(f)

    # ── 结果 ──
    for period, key in [('Forward 5日', 'fwd5'), ('Forward 10日', 'fwd10'), ('Forward 20日', 'fwd20')]:
        print(f"\n  {'='*95}")
        print(f"  {period}")
        print(f"  {'':25} {'N':>6} {'Mean':>9} {'Median':>9} {'Win%':>7} {'+10%':>7} {'+20%':>7} {'+30%':>7} {'MaxDD':>7}")
        print(f"  {'─'*85}")

        for n in [1,2,3,5]:
            arr = np.array([x for x in results[f'top{n}'][key] if not np.isnan(x)])
            if len(arr) == 0: continue
            # 模拟最大回撤(每笔交易独立)
            trades = np.array([x for x in trade_log[f'top{n}'] if not np.isnan(x)])
            if len(trades) > 0:
                cum = np.cumprod(1 + trades)
                peak = np.maximum.accumulate(cum)
                maxdd = np.min(cum / peak - 1)
            else:
                maxdd = 0.0

            label = f'Top{n}等权 ({n}只)'
            print(f"  {label:<25} {len(arr):>6} {np.mean(arr):>+8.2%} {np.median(arr):>+8.2%} {(arr>0).mean():>6.1%} {(arr>0.10).mean():>6.1%} {(arr>0.20).mean():>6.1%} {(arr>0.30).mean():>6.1%} {maxdd:>+6.1%}")

    # ── 右尾增强 ──
    print(f"\n  {'='*95}")
    print(f"  右尾概率对比 (fwd5d)")
    f1 = np.array([x for x in trade_log['top1'] if not np.isnan(x)])
    f5 = np.array([x for x in trade_log['top5'] if not np.isnan(x)])
    print(f"  {'Threshold':>12} {'Top1全仓':>10} {'Top5等权':>10} {'Delta':>10}")
    for t in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        print(f"  {'>'+str(int(t*100))+'%':>12} {(f1>t).mean():>9.1%} {(f5>t).mean():>9.1%} {(f1>t).mean()-(f5>t).mean():>+9.1%}")

    # ── 结论 ──
    print(f"\n  {'='*95}")
    top1_m = np.mean(f1) if len(f1)>0 else 0
    top5_m = np.mean(f5) if len(f5)>0 else 0
    top1_w = (f1>0).mean(); top5_w = (f5>0).mean()
    print(f"  Top1全仓: 均值{top1_m:+.2%} | 胜率{top1_w:.0%}")
    print(f"  Top5等权: 均值{top5_m:+.2%} | 胜率{top5_w:.0%}")
    tail_gain = (f1>0.20).mean() - (f5>0.20).mean()
    win_loss = top1_w - top5_w
    if tail_gain > 0.03 and win_loss > -0.05:
        print(f"  ✅ 集中度提升有效: Top1右尾+{tail_gain:.1%}，胜率仅降{win_loss:.1%}")
    elif tail_gain > 0.03:
        print(f"  🟡 右尾增强但胜率下降{win_loss:.1%}，需权衡")
    else:
        print(f"  🟢 分散更好: Top5胜率高{abs(win_loss):.0%}，且右尾差距不大")
    print()

if __name__ == "__main__":
    main()
