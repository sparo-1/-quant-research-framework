#!/usr/bin/env python3
"""
冠军归因审计: Sprint赛期内(6/16-6/23)全市场最强收益股票的共性
================================================================
核心问题: 冠军赚了什么钱? 20cm成长? 主板趋势? 北交所?
产出: 复赛策略方向
"""
import sys, os, io, json, time, requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np

DAILY_DIR = Path("data/daily")
DATA_DIR = Path("data")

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

def main():
    print("=" * 100)
    print("  冠军归因审计: Sprint赛期(6/16→6/23) 最强股票画像")
    print("=" * 100)

    codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit(): codes.add(code)
    codes = sorted(codes)

    sprint_start = pd.Timestamp('2026-06-16')
    sprint_end = pd.Timestamp('2026-06-23')

    cache = {}
    results = []

    # 加载WINNER+Factory
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet"); lc.index = pd.to_datetime(lc.index)
    sig_path = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(sig_path) if sig_path.exists() else None
    from src.data_fetcher import get_industry_mapping; im = get_industry_mapping()
    prev_month = (sprint_end - pd.DateOffset(months=1)).strftime("%Y-%m")

    # 获取WINNER set
    recent_w = lc[(lc.index <= sprint_start) & (lc.index >= sprint_start - pd.Timedelta(days=90))]
    recent_w = recent_w[(pd.Timestamp(sprint_start) - recent_w.index).days >= 14]
    recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
    winner_set = set(recent_w['code'].unique())

    min_volume = 50_000_000  # 成交额过滤

    for code in codes:
        df = load_stock_data(code)
        if df is None: continue
        cache[code] = df

        # Sprint期收益
        start_hist = df[df.index <= sprint_start]
        end_hist = df[df.index <= sprint_end]
        if len(start_hist) == 0 or len(end_hist) == 0: continue
        if sprint_start not in df.index: continue

        start_px = float(df.loc[sprint_start, 'close'])
        end_px = float(end_hist['close'].iloc[-1])
        total_ret = end_px / start_px - 1

        # 前置指标 (Sprint启动时的状态)
        pre = df[df.index <= sprint_start]
        if len(pre) < 60: continue
        close = pre['close']
        tc = float(close.iloc[-1])
        r5_pre = (tc / float(close.iloc[-min(6, len(close))]) - 1)
        r10_pre = (tc / float(close.iloc[-min(11, len(close))]) - 1)
        r30_pre = (tc / float(close.iloc[-min(31, len(close))]) - 1)
        ma20_pre = float(close.rolling(20).mean().iloc[-1])
        ma60_pre = float(close.rolling(60).mean().iloc[-1])
        dr_pre = close.pct_change(fill_method=None).dropna()
        vol20_pre = float(dr_pre.tail(20).std())

        # 成交量
        vol = pre['volume']
        v5_pre = float(vol.tail(5).mean())
        v20_pre = float(vol.tail(20).mean())
        vol_ratio_pre = v5_pre / v20_pre if v20_pre > 0 else 1

        # 成交额 (启动日)
        amt_pre = float(vol.iloc[-1]) * tc if len(vol) > 0 else 0
        if amt_pre < min_volume: continue

        # 市场属性
        is_chinext = code.startswith('30')
        is_star = code.startswith('688')
        is_20cm = is_chinext or is_star
        is_mainboard = code.startswith('60') or code.startswith('00')

        # WINNER Gate
        is_winner = code in winner_set

        # Factory
        ind = im.get(code, '?')
        fs = '?'
        if signals_df is not None:
            row = signals_df[(signals_df['ind'] == ind) & (signals_df['month'] == prev_month)]
            fs = str(row.iloc[0]['signal_stage']) if len(row) > 0 else '?'
        has_factory = fs in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING')

        # Acceleration signal (at Sprint start)
        accel_flags = 0
        if r5_pre > 0.15: accel_flags += 1
        if r10_pre > 0.20: accel_flags += 1
        if vol_ratio_pre > 2.0: accel_flags += 1
        has_accel = accel_flags > 0

        # 是否在Sprint三层中
        in_triple = is_winner and has_factory and has_accel
        in_winner_factory = is_winner and has_factory

        # 价格区间
        price = tc

        results.append({
            'code': code, 'total_ret': total_ret,
            'r5_pre': r5_pre, 'r10_pre': r10_pre, 'r30_pre': r30_pre,
            'ma20_dist_pre': tc/ma20_pre - 1,
            'vol_ratio_pre': vol_ratio_pre, 'amt_pre': amt_pre,
            'is_20cm': is_20cm, 'is_chinext': is_chinext, 'is_star': is_star,
            'is_mainboard': is_mainboard,
            'is_winner': is_winner, 'has_factory': has_factory,
            'has_accel': has_accel, 'in_triple': in_triple,
            'in_winner_factory': in_winner_factory,
            'ind': ind, 'factory_stage': fs, 'price': price,
        })

    results.sort(key=lambda x: x['total_ret'], reverse=True)

    # ── 分层分析 ──
    top50 = results[:50]
    top100 = results[:100]
    top200 = results[:200]
    all_stocks = results

    print(f"\n  有效样本: {len(results)}只 (成交额>{min_volume/1e8:.0f}亿)")
    print(f"  Sprint赛期: {sprint_start.strftime('%m/%d')} → {sprint_end.strftime('%m/%d')} ({7}个自然日)")

    # Top50画像
    for label, group in [('Top50 (冠军层)', top50), ('Top100', top100),
                           ('Top200', top200), ('全市场', all_stocks)]:
        arr = np.array([r['total_ret'] for r in group])
        chinext = sum(1 for r in group if r['is_chinext'])
        star = sum(1 for r in group if r['is_star'])
        mainboard = sum(1 for r in group if r['is_mainboard'])
        winner_pct = sum(1 for r in group if r['is_winner']) / len(group)
        factory_pct = sum(1 for r in group if r['has_factory']) / len(group)
        accel_pct = sum(1 for r in group if r['has_accel']) / len(group)
        triple_pct = sum(1 for r in group if r['in_triple']) / len(group)
        wf_pct = sum(1 for r in group if r['in_winner_factory']) / len(group)
        avg_ret = np.mean(arr)
        avg_r5 = np.mean([r['r5_pre'] for r in group])
        avg_r10 = np.mean([r['r10_pre'] for r in group])
        avg_amt = np.mean([r['amt_pre'] for r in group]) / 1e8

        print(f"\n  {'─'*95}")
        print(f"  {label}: 均值{avg_ret:+.2%} | 中位{np.median(arr):+.2%} | 最高{np.max(arr):+.2%} | 最低{np.min(arr):+.2%}")
        print(f"  市场: 创业板{chinext}({chinext/len(group):.0%}) 科创{star}({star/len(group):.0%}) 主板{mainboard}({mainboard/len(group):.0%})")
        print(f"  启动时: avg_r5={avg_r5:+.1%} avg_r10={avg_r10:+.1%} avg_amt={avg_amt:.1f}亿")
        print(f"  WINNER通过率: {winner_pct:.0%} | Factory通过率: {factory_pct:.0%}")
        print(f"  Accel通过率: {accel_pct:.0%} | 三层全过: {triple_pct:.0%} | W+F通过: {wf_pct:.0%}")

    # ── 行业分布 ──
    print(f"\n  {'='*95}")
    print(f"  Top50 行业分布:")
    ind_count = {}
    for r in top50:
        ind = r['ind']
        ind_count[ind] = ind_count.get(ind, 0) + 1
    for ind, cnt in sorted(ind_count.items(), key=lambda x: -x[1]):
        avg_ret = np.mean([r['total_ret'] for r in top50 if r['ind'] == ind])
        print(f"  {ind:<12}: {cnt}只 平均收益{avg_ret:+.2%}")

    # ── Top20明细 ──
    print(f"\n  {'='*95}")
    print(f"  Top20 冠军明细:")
    print(f"  {'Rank':<5} {'Code':<10} {'Ret':>8} {'r5':>7} {'r10':>7} {'20cm':>6} {'Winner':>7} {'Fty':>5} {'Accel':>6} {'三层':>5} {'Ind':<10} {'Price':>8}")
    print(f"  {'─'*95}")
    for i, r in enumerate(top50[:20]):
        print(f"  {i+1:<5} {r['code']:<10} {r['total_ret']:>+7.2%} {r['r5_pre']:>+6.1%} {r['r10_pre']:>+6.1%} "
              f"{'是' if r['is_20cm'] else '否':>6} {'Y' if r['is_winner'] else 'N':>7} "
              f"{'Y' if r['has_factory'] else 'N':>5} {'Y' if r['has_accel'] else 'N':>6} "
              f"{'Y' if r['in_triple'] else 'N':>5} {r['ind']:<10} {r['price']:>8.2f}")

    # ── 关键对比 ──
    print(f"\n  {'='*95}")
    print(f"  关键对比: 冠军 vs 你的Sprint持仓")
    sprint_holdings = {'002371': '北方华创', '603688': '石英股份', '300604': '长川科技',
                       '603259': '药明康德', '688041': '海光信息', '600030': '中信证券'}
    for code, name in sprint_holdings.items():
        found = [r for r in results if r['code'] == code]
        if found:
            r = found[0]
            rank = results.index(r) + 1
            print(f"  {code} {name}: 排名{rank}/{len(results)} 收益{r['total_ret']:+.2%} "
                  f"Winner={'Y' if r['is_winner'] else 'N'} Fty={'Y' if r['has_factory'] else 'N'} Accel={'Y' if r['has_accel'] else 'N'}")
        else:
            print(f"  {code} {name}: 不在样本中")

    # ── 结论 ──
    print(f"\n  {'='*95}")
    print(f"  复赛策略方向:")
    top50_chinext_pct = sum(1 for r in top50 if r['is_chinext']) / len(top50)
    top50_20cm_pct = sum(1 for r in top50 if r['is_20cm']) / len(top50)
    top50_accel_pct = sum(1 for r in top50 if r['has_accel']) / len(top50)
    top50_triple_pct = sum(1 for r in top50 if r['in_triple']) / len(top50)

    if top50_20cm_pct > 0.5:
        print(f"  ✅ 冠军偏好20cm: {top50_20cm_pct:.0%}的Top50是创业板/科创板")
    if top50_accel_pct > 0.5:
        print(f"  ✅ Acceleration信号: {top50_accel_pct:.0%}的Top50在启动时有加速信号")
    if top50_triple_pct > 0.3:
        print(f"  ✅ 三层叠加: {top50_triple_pct:.0%}的Top50满足WINNER+Factory+Accel")
    print()

if __name__ == "__main__":
    main()
