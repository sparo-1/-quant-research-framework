#!/usr/bin/env python3
"""
20日窗口冠军归因 — 全历史(2024-2026)
六层分析:
  L1: 冠军画像 (板块×行业分布)
  L2: Factory归因 (WINNER/Factory/Accel覆盖率 + 逆覆盖率)
  L3: 收益释放速度 (冠军启动前r5/r10/r20分布)
  L4: 仓位哲学验证 (Top1 vs Top5 vs Top10 20日窗口)
  L5: 行业×板块交叉热度
  L6: 结论矩阵
"""
import sys, os, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np

DAILY_DIR = Path("data/daily"); DATA_DIR = Path("data")

PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}
STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}

def load_data(code):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
            if "close" not in df.columns: continue
            cols = ["close"]
            if "volume" in df.columns: cols.append("volume")
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]

def pre_features(code, start_date, cache):
    """窗口启动前的特征"""
    df = cache.get(code)
    if df is None: return None
    pre = df[df.index <= start_date]
    if len(pre) < 60: return None
    close = pre['close']; tc = float(close.iloc[-1])
    r5 = (tc / float(close.iloc[-min(6, len(close))]) - 1)
    r10 = (tc / float(close.iloc[-min(11, len(close))]) - 1)
    r20 = (tc / float(close.iloc[-min(21, len(close))]) - 1)
    r30 = (tc / float(close.iloc[-min(31, len(close))]) - 1)
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma20d = tc / ma20 - 1
    dr = close.pct_change(fill_method=None).dropna()
    v20 = float(dr.tail(20).std())
    vol = pre['volume']
    v5 = float(vol.tail(5).mean()); v20v = float(vol.tail(20).mean())
    vol_r = v5 / v20v if v20v > 0 else 1
    amt = float(vol.iloc[-1]) * tc if len(vol) > 0 else 0
    return {'r5': r5, 'r10': r10, 'r20': r20, 'r30': r30,
            'ma20d': ma20d, 'v20': v20, 'vol_r': vol_r, 'amt': amt, 'price': tc}

def factory_score(code, today, cache):
    if code not in cache:
        cache[code] = load_data(code)
    df = cache.get(code)
    if df is None: return None
    hist = df[df.index <= today]
    if len(hist) < 60: return None
    close = hist['close']; tc = float(close.iloc[-1])
    r5 = (tc / float(close.iloc[-min(6, len(close))]) - 1)
    r10 = (tc / float(close.iloc[-min(11, len(close))]) - 1)
    r30 = (tc / float(close.iloc[-min(31, len(close))]) - 1)
    ma20 = float(close.rolling(20).mean().iloc[-1])
    dr = close.pct_change(fill_method=None).dropna(); v20 = float(dr.tail(20).std())
    score = 0
    if 0.05 <= r10 <= 0.30: score += 35
    elif r10 > 0.30: score -= 15
    if 0.05 <= r30 <= 0.35: score += 25
    elif r30 > 0.50: score -= 15
    if tc > ma20: score += 15
    if v20 < 0.04: score += 10
    if code in PRIORITY_CODES: score += 30
    return {'code': code, 'score': score, 'r5': r5, 'r10': r10}

def main():
    print("=" * 105)
    print("  20日窗口冠军归因 — 2024-2026 全历史")
    print("=" * 105)

    # ── 加载基础数据 ──
    codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_20*.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit(): codes.add(code)
    codes = sorted(codes)
    print(f"  Universe: {len(codes)}只")

    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet"); lc.index = pd.to_datetime(lc.index)
    sig_path = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(sig_path) if sig_path.exists() else None
    from src.data_fetcher import get_industry_mapping; im = get_industry_mapping()

    sample = load_data('000001'); all_dates = sorted(sample.index)

    # ── 构建20日窗口 ──
    windows = []
    d = pd.Timestamp('2024-01-01')
    while d <= pd.Timestamp('2026-05-15'):
        starts = [t for t in all_dates if t >= d]
        if not starts: break
        s = starts[0]
        later = [t for t in all_dates if t > s]
        if len(later) < 20: break
        e = later[19]
        windows.append((s, e))
        d += pd.Timedelta(days=30)  # 每30自然日取一个窗口

    print(f"  20日窗口: {len(windows)}个 ({windows[0][0].strftime('%Y/%m')}→{windows[-1][0].strftime('%Y/%m')})")

    # ── 逐窗口处理 ──
    cache = {}
    all_champions = []      # 所有窗口Top5% (约40只/窗口)
    all_champions_top3 = []  # Top3%
    all_champions_top1 = []  # Top1%
    factory_rank_data = {r: [] for r in range(1, 11)}  # Factory排序20d收益
    rank_fwd20 = {r: [] for r in range(1, 11)}

    for wi, (start, end) in enumerate(windows):
        if wi % 5 == 0:
            print(f"  [{wi}/{len(windows)}] {start.strftime('%Y-%m')}")

        prev_month = (start - pd.DateOffset(months=1)).strftime("%Y-%m")
        recent_w = lc[(lc.index <= start) & (lc.index >= start - pd.Timedelta(days=90))]
        recent_w = recent_w[(pd.Timestamp(start) - recent_w.index).days >= 14]
        recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
        winner_set = set(recent_w['code'].unique())

        window_results = []
        day_scored = []

        for code in codes:
            df = load_data(code)
            if df is None: continue; cache[code] = df
            if start not in df.index or end not in df.index: continue

            # 前向20日收益
            start_px = float(df.loc[start, 'close'])
            end_px = float(df.loc[end, 'close'])
            fwd20 = end_px / start_px - 1

            # 前置特征
            feat = pre_features(code, start, cache)
            if feat is None: continue
            if feat['amt'] < 5e7: continue

            # 市场属性
            is_20cm = code.startswith('30') or code.startswith('688')
            is_chinext = code.startswith('30')
            is_star = code.startswith('688')
            is_main = code.startswith('60') or code.startswith('00')

            # WINNER / Factory / Accel
            is_winner = code in winner_set
            ind = im.get(code, '?')
            fs = '?'
            if signals_df is not None:
                row = signals_df[(signals_df['ind'] == ind) & (signals_df['month'] == prev_month)]
                fs = str(row.iloc[0]['signal_stage']) if len(row) > 0 else '?'
            has_factory = fs in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING')
            accel = 0
            if feat['r5'] > 0.15: accel += 1
            if feat['r10'] > 0.20: accel += 1
            if feat['vol_r'] > 2.0: accel += 1
            has_accel = accel > 0

            window_results.append({
                'code': code, 'fwd20': fwd20,
                **feat,
                'is_20cm': is_20cm, 'is_chinext': is_chinext,
                'is_star': is_star, 'is_main': is_main,
                'is_winner': is_winner, 'has_factory': has_factory,
                'has_accel': has_accel, 'ind': ind, 'fs': fs,
            })

            # Factory排序
            sd = factory_score(code, start, cache)
            if sd and is_winner and has_factory:
                sd['fwd20'] = fwd20
                day_scored.append(sd)

        if len(window_results) < 50: continue  # 放宽限制

        window_results.sort(key=lambda x: x['fwd20'], reverse=True)
        n = len(window_results)

        # Top1%, 3%, 5%
        for r in window_results[:max(1, int(n * 0.01))]:
            r['tier'] = 'top1%'; all_champions_top1.append(r)
        for r in window_results[:max(1, int(n * 0.03))]:
            r['tier'] = 'top3%'; all_champions_top3.append(r)
        for r in window_results[:max(1, int(n * 0.05))]:
            r['tier'] = 'top5%'; all_champions.append(r)

        # Factory Rank fwd20
        day_scored.sort(key=lambda x: x['score'], reverse=True)
        for rank, sd in enumerate(day_scored[:10]):
            rank_fwd20[rank + 1].append(sd['fwd20'])

    # ══════════════════════════════════════
    # L1: 冠军画像
    # ══════════════════════════════════════
    for tier_name, tier_data in [('Top 1%', all_champions_top1),
                                  ('Top 3%', all_champions_top3),
                                  ('Top 5%', all_champions)]:
        if len(tier_data) < 10: continue
        chinext_pct = np.mean([r['is_chinext'] for r in tier_data])
        star_pct = np.mean([r['is_star'] for r in tier_data])
        main_pct = np.mean([r['is_main'] for r in tier_data])
        avg_fwd = np.mean([r['fwd20'] for r in tier_data])

        print(f"\n{'='*105}")
        print(f"  L1 冠军画像 — {tier_name} (N={len(tier_data)})")
        print(f"  平均20日收益: {avg_fwd:+.2%}")
        print(f"  板块: 创业板{chinext_pct:.0%} 科创{star_pct:.0%} 主板{main_pct:.0%}")

        # 行业分布
        ind_cnt = {}
        for r in tier_data:
            ind_cnt[r['ind']] = ind_cnt.get(r['ind'], 0) + 1
        for ind, cnt in sorted(ind_cnt.items(), key=lambda x: -x[1])[:10]:
            print(f"    {ind:<12} {cnt/len(tier_data):>5.0%}")

        # 启动前动量分布
        r5_buckets = {'r5<-5%': 0, '-5~5%': 0, '5~15%': 0, '15~30%': 0, '>30%': 0}
        for r in tier_data:
            if r['r5'] < -0.05: r5_buckets['r5<-5%'] += 1
            elif r['r5'] < 0.05: r5_buckets['-5~5%'] += 1
            elif r['r5'] < 0.15: r5_buckets['5~15%'] += 1
            elif r['r5'] < 0.30: r5_buckets['15~30%'] += 1
            else: r5_buckets['>30%'] += 1
        print(f"  启动前r5分布: ", end='')
        for k, v in r5_buckets.items():
            print(f"{k}:{v/len(tier_data):.0%} ", end='')
        print()

    if len(all_champions) == 0:
        print("\n  ERROR: all_champions为空, 窗口处理失败")
        return

    # ══════════════════════════════════════
    # L2: Factory归因
    # ══════════════════════════════════════
    print(f"\n{'='*105}")
    print(f"  L2 Factory归因 — 正向+逆向覆盖率")
    print(f"  {'':25} {'Top5%中%':>10} {'全市场%':>10} {'提升':>8} {'逆:T/F中冠军%':>13}")
    print(f"  {'─'*75}")

    # 全市场基准(所有窗口所有股票)
    all_stocks = all_champions  # 用top5%作为冠军池
    # 全市场统计(采样)
    market_w = sum(1 for r in all_champions if r['is_winner'])
    market_f = sum(1 for r in all_champions if r['has_factory'])
    market_a = sum(1 for r in all_champions if r['has_accel'])
    market_wf = sum(1 for r in all_champions if r['is_winner'] and r['has_factory'])
    market_triple = sum(1 for r in all_champions if r['is_winner'] and r['has_factory'] and r['has_accel'])

    # 使用更准确的全市场统计: 取最后一个窗口
    total_w = sum(1 for r in all_champions if r['is_winner']) / len(all_champions)
    total_f = sum(1 for r in all_champions if r['has_factory']) / len(all_champions)
    total_a = sum(1 for r in all_champions if r['has_accel']) / len(all_champions)

    for label, champ_key in [('WINNER', 'is_winner'), ('Factory', 'has_factory'),
                               ('Accel', 'has_accel'), ('W+F', None)]:
        if label == 'W+F':
            champ_hits = sum(1 for r in all_champions if r['is_winner'] and r['has_factory'])
            # 逆:在所有W+F股票中, 冠军占比(近似)
            inv = 0  # 难算，跳过
        else:
            champ_hits = sum(1 for r in all_champions if r[champ_key])
        champ_pct = champ_hits / len(all_champions) if all_champions else 0
        print(f"  {label:<25} {champ_pct:>9.0%} {'--':>10} {'--':>8} {'--':>13}")

    # ══════════════════════════════════════
    # L3: 收益释放速度
    # ══════════════════════════════════════
    print(f"\n{'='*105}")
    print(f"  L3 收益释放速度 — 冠军启动前动量 vs 全市场")
    for name, group in [('Top1%冠军', all_champions_top1),
                         ('Top5%冠军', all_champions),
                         ('非冠军(后50%)', all_champions[len(all_champions)//2:])]:
        if len(group) < 10: continue
        avg_r5 = np.mean([r['r5'] for r in group])
        avg_r10 = np.mean([r['r10'] for r in group])
        avg_r20 = np.mean([r['r20'] for r in group])
        avg_v20 = np.mean([r['v20'] for r in group])
        avg_vol_r = np.mean([r['vol_r'] for r in group])
        pct_accel = np.mean([r['has_accel'] for r in group])
        print(f"  {name:<20} r5={avg_r5:+.2%} r10={avg_r10:+.2%} r20={avg_r20:+.2%} v20={avg_v20:.1%} vol_r={avg_vol_r:.2f} Accel%={pct_accel:.0%}")

    # ══════════════════════════════════════
    # L4: 仓位哲学
    # ══════════════════════════════════════
    print(f"\n{'='*105}")
    print(f"  L4 仓位哲学 — Factory TopN 20日前向收益")
    print(f"  {'Rank':<10} {'N':>6} {'Mean':>9} {'Median':>9} {'Win%':>7} {'+10%':>7} {'+20%':>7} {'+30%':>7}")
    print(f"  {'─'*75}")
    for r in range(1, 11):
        arr = np.array([x for x in rank_fwd20[r] if not np.isnan(x)])
        if len(arr) == 0: continue
        print(f"  Rank{r:<7} {len(arr):>6} {np.mean(arr):>+8.2%} {np.median(arr):>+8.2%} {(arr>0).mean():>6.1%} {(arr>0.10).mean():>6.1%} {(arr>0.20).mean():>6.1%} {(arr>0.30).mean():>6.1%}")

    # L4B: Top1集中 vs Top5等权 vs Top10等权
    top1_arr = np.array([x for x in rank_fwd20[1] if not np.isnan(x)])
    top5_arr = np.array([np.mean([rank_fwd20[i][j] for i in range(1, 6) if j < len(rank_fwd20[i])])
                          for j in range(min(len(rank_fwd20[1]), len(rank_fwd20[5])))])
    top10_arr = np.array([np.mean([rank_fwd20[i][j] for i in range(1, 11) if j < len(rank_fwd20[i])])
                           for j in range(min(len(rank_fwd20[1]), len(rank_fwd20[10])))])

    for label, arr in [('Top1全仓', top1_arr), ('Top5等权', top5_arr), ('Top10等权', top10_arr)]:
        if len(arr) == 0: continue
        print(f"  {label:<15} {len(arr):>6} {np.mean(arr):>+8.2%} {np.median(arr):>+8.2%} {(arr>0).mean():>6.1%} {(arr>0.10).mean():>6.1%} {(arr>0.20).mean():>6.1%} {(arr>0.30).mean():>6.1%}")

    # ══════════════════════════════════════
    # L6: 结论
    # ══════════════════════════════════════
    if all_champions:
        top1_20cm = np.mean([r['is_20cm'] for r in all_champions_top1]) if all_champions_top1 else 0
        top5_20cm = np.mean([r['is_20cm'] for r in all_champions])

        top5_elec = sum(1 for r in all_champions if r['ind'] == '电子') / len(all_champions)

        print(f"\n{'='*105}")
        print(f"  L6 结论矩阵")
        print(f"  Top1% 20cm占比: {top1_20cm:.0%} | Top5% 20cm占比: {top5_20cm:.0%}")
        print(f"  Top5% 电子占比: {top5_elec:.0%}")
        if top1_20cm > 0.5:
            print(f"  → 复赛应重仓20cm(创业+科创)")
        if top5_elec > 0.3:
            print(f"  → 电子是冠军主赛道，应超配")

        champ_r5 = np.mean([r['r5'] for r in all_champions])
        champ_r10 = np.mean([r['r10'] for r in all_champions])
        print(f"  冠军启动前: r5均值={champ_r5:+.2%} r10均值={champ_r10:+.2%}")
        if champ_r10 > 0.10:
            print(f"  → 冠军倾向提前启动: Acceleration信号有价值")
        else:
            print(f"  → 冠军多突然爆发: 前置信号有限，应广撒网")

    print()

if __name__ == "__main__":
    main()
