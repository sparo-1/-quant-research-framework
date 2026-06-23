#!/usr/bin/env python3
"""
V2 ACCELERATION Gate 验证: 历史回放 + Forward收益审计
核心问题: V2是在发现未来赢家，还是奖励过去赢家？
"""
import sys, os, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np
from pathlib import Path
from datetime import timedelta

DAILY_DIR = Path("data/daily")
DATA_DIR = Path("data")
MIN_VOLUME_AMOUNT = 50_000_000
MIN_PRICE = 5.0; MAX_PRICE = 500.0

SCORING = {'r5_weight': 3.0, 'r10_weight': 2.0, 'vol_weight': 1.5, 'trend_weight': 1.5}

PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}

FACTORY_BONUS = {'EXPLOSION': 20, 'ACTIVE': 15, 'IGNITION': 10, 'WARNING': 5}

def load_stock_data(code):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
            cols = ["close"]
            for c in ['volume','high','low']:
                if c in df.columns: cols.append(c)
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]

def check_accel_gate(r5, r10, vol_ratio, hit_20d_high, chg_today):
    conditions = 0
    if r5 > 0.15: conditions += 1
    if r10 > 0.20: conditions += 1
    if vol_ratio > 2.0: conditions += 1
    if hit_20d_high and chg_today > 0.03: conditions += 1
    return conditions > 0

def compute_v2_score(code, today, cache):
    if code not in cache:
        cache[code] = load_stock_data(code)
    df = cache.get(code)
    if df is None: return None
    hist = df[df.index <= today]
    if len(hist) < 20: return None

    close = hist['close']
    tc = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) >= 2 else tc
    r5 = (tc / float(close.iloc[-min(6, len(close))]) - 1) if len(close) >= 6 else 0
    r10 = (tc / float(close.iloc[-min(11, len(close))]) - 1) if len(close) >= 11 else 0
    ma20 = float(close.rolling(20).mean().iloc[-1])
    chg_today = tc / prev - 1

    hit_20d_high = False
    if 'high' in hist.columns:
        high20 = float(hist['high'].iloc[-20:].max())
        hit_20d_high = (tc >= high20 * 0.99)

    vol = hist['volume']
    v5 = float(vol.tail(5).mean()) if len(vol) >= 5 else 0
    v20 = float(vol.tail(20).mean()) if len(vol) >= 20 else 0
    vol_ratio = v5 / v20 if v20 > 0 else 1
    amount = float(vol.iloc[-1]) * tc if len(vol) > 0 else 0

    if amount < MIN_VOLUME_AMOUNT or tc < MIN_PRICE or tc > MAX_PRICE:
        return None

    if not check_accel_gate(r5, r10, vol_ratio, hit_20d_high, chg_today):
        return None

    score = r5 * 3.0 * 30 + r10 * 2.0 * 20
    score += (vol_ratio - 1) * 1.5 * 10 if vol_ratio > 1 else 0
    score += 5 if tc > ma20 else -10
    score += chg_today * 50

    if 'high' in hist.columns and 'low' in hist.columns:
        amp = (float(hist['high'].iloc[-1]) - float(hist['low'].iloc[-1])) / prev
    else:
        amp = 0.05
    score += 5 if 0.05 <= amp <= 0.12 else (3 if amp > 0.12 else 0)
    score += 15 if chg_today >= 0.095 else (5 if chg_today >= 0.05 else 0)
    score += 8 if amount > 5e8 else (5 if amount > 2e8 else (3 if amount > 1e8 else 0))
    if code.startswith('688') or code.startswith('30'): score += 5

    return {'code': code, 'score': score, 'r5': r5, 'r10': r10, 'close': tc}

def forward_return(code, entry_date, n_days, cache):
    df = cache.get(code)
    if df is None: return None
    if entry_date not in df.index: return None
    entry_close = float(df.loc[entry_date, 'close'])
    future = df[df.index > entry_date]
    if len(future) < n_days: return None
    return float(future['close'].iloc[n_days-1]) / entry_close - 1

def main():
    print("=" * 85)
    print("  V2 ACCELERATION Gate 回放审计")
    print("  问题: Top20 前向收益 > 0? 是在发现未来还是奖励过去?")
    print("=" * 85)

    # 获取代码
    codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit(): codes.add(code)
    codes = sorted(codes)

    # 交易日期
    sample = load_stock_data('000001')
    all_dates = sorted(sample.index)
    trading_days = [d for d in all_dates if pd.Timestamp('2026-06-01') <= d <= pd.Timestamp('2026-06-22')]

    # 逐日回放
    cache = {}
    v2_results = []  # [(date, rank, code, score, r5, r10, fwd5, fwd10)]

    for today in trading_days:
        scored = []
        for code in codes:
            sd = compute_v2_score(code, today, cache)
            if sd: scored.append(sd)
        scored.sort(key=lambda x: x['score'], reverse=True)

        for rank, s in enumerate(scored[:20]):
            f5 = forward_return(s['code'], today, 5, cache)
            f10 = forward_return(s['code'], today, 10, cache)
            v2_results.append({
                'date': today, 'rank': rank+1, 'code': s['code'],
                'score': s['score'], 'r5': s['r5'], 'r10': s['r10'],
                'fwd5': f5, 'fwd10': f10,
            })

    # ── 汇总统计 ──
    df = pd.DataFrame(v2_results)
    fwd5_valid = df[df['fwd5'].notna() & (df['fwd5'].abs() < 10)]
    fwd10_valid = df[df['fwd10'].notna() & (df['fwd10'].abs() < 10)]

    print(f"\n  回放日期: {len(trading_days)}天 ({trading_days[0].strftime('%m/%d')}→{trading_days[-1].strftime('%m/%d')})")
    print(f"  V2候选样本: {len(fwd5_valid)}(fwd5) / {len(fwd10_valid)}(fwd10)")

    print(f"\n  {'':30} {'N':>6} {'Mean':>9} {'Median':>9} {'Win%':>7} {'+5%':>7} {'+10%':>7} {'+20%':>7} {'+30%':>7}")
    print(f"  {'─'*85}")

    for label, data in [("V2 Top5", fwd5_valid[fwd5_valid['rank']<=5]['fwd5']),
                         ("V2 Top10", fwd5_valid[fwd5_valid['rank']<=10]['fwd5']),
                         ("V2 Top20", fwd5_valid['fwd5'])]:
        arr = data.dropna().values
        print(f"  {label:<30} {len(arr):>6} {np.mean(arr):>+8.2%} {np.median(arr):>+8.2%} {(arr>0).mean():>6.1%} {(arr>0.05).mean():>6.1%} {(arr>0.10).mean():>6.1%} {(arr>0.20).mean():>6.1%} {(arr>0.30).mean():>6.1%}")

    # 与 Sprint V1 对比
    print(f"\n  ── 对比 Sprint V1 (WINNER+Factory) ──")
    # 引用之前的审计结果
    print(f"  Sprint V1 Top15 fwd5: Mean +7.98%, Median +7.23%, Win 70.6%, +10%: 44.5%")
    print(f"  Sprint V1 Top15 fwd10: Mean +12.48%, Median +16.58%, Win 75.0%")

    v2_top15 = fwd5_valid[fwd5_valid['rank']<=15]['fwd5'].dropna().values
    print(f"  V2    Top15 fwd5: Mean {np.mean(v2_top15):+.2%}, Median {np.median(v2_top15):+.2%}, Win {(v2_top15>0).mean():.1%}, +10%: {(v2_top15>0.10).mean():.1%}")

    # 逐日明细
    print(f"\n  {'─'*85}")
    print(f"  逐日 V2 Top10 平均 fwd5:")
    for day in trading_days:
        day_data = fwd5_valid[(fwd5_valid['date']==day) & (fwd5_valid['rank']<=10)]
        if len(day_data) >= 5:
            avg = day_data['fwd5'].mean()
            codes_str = ' '.join([f"{r['code']}" for _,r in day_data.head(5).iterrows()])
            bar = '+' * max(0, int(avg*100)) + '-' * max(0, -int(avg*100))
            print(f"  {day.strftime('%m/%d')}: avg={avg:+.2%} {bar} | {codes_str}")

    # 太辰光在V2中的位置
    print(f"\n  {'─'*85}")
    print(f"  太辰光 300570 在 V2 各日排名:")
    for day in trading_days:
        day_scored = []
        cache2 = {}
        for code in codes:
            sd = compute_v2_score(code, day, cache2)
            if sd: day_scored.append(sd)
        day_scored.sort(key=lambda x: x['score'], reverse=True)
        tcg = [s for s in day_scored if s['code'] == '300570']
        if tcg:
            rank = day_scored.index(tcg[0]) + 1
            print(f"  {day.strftime('%m/%d')}: Rank {rank}/{len(day_scored)} Score={tcg[0]['score']:.0f} r5={tcg[0]['r5']:+.1%} r10={tcg[0]['r10']:+.1%}")
        else:
            print(f"  {day.strftime('%m/%d')}: 被Gate过滤")

    # 结论
    print(f"\n  {'='*85}")
    v2_mean = np.mean(v2_top15)
    if v2_mean > 0.08:
        print(f"  V2均值{v2_mean:+.2%}: ACCELERATION Gate有效 → 可用于实盘")
    elif v2_mean > 0.04:
        print(f"  V2均值{v2_mean:+.2%}: 弱有效，需观察")
    else:
        print(f"  V2均值{v2_mean:+.2%}: 只是追涨，不能用于实盘")
    print()

if __name__ == "__main__":
    main()
