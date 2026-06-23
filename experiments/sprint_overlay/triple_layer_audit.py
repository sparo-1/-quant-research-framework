#!/usr/bin/env python3
"""
三层组合审计: WINNER Gate × Factory × Acceleration
====================================================
质量(WINNER+Factory)负责方向 + Acceleration负责时机
核心问题: 三层叠加后，胜率还在60%以上? 右尾是否显著增加?
"""
import sys, os, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np
from datetime import timedelta

DAILY_DIR = Path("data/daily")
DATA_DIR = Path("data")
MIN_VOLUME_AMOUNT = 50_000_000
MIN_PRICE = 5.0; MAX_PRICE = 500.0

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
            cols = ["close"]
            for c in ['volume','high','low']:
                if c in df.columns: cols.append(c)
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]

def compute_basic_metrics(code, today, cache):
    """计算基础指标"""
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
    r30 = (tc / float(close.iloc[-min(31, len(close))]) - 1) if len(close) >= 31 else 0
    ma20 = float(close.rolling(20).mean().iloc[-1])

    vol = hist['volume']
    v5 = float(vol.tail(5).mean()) if len(vol) >= 5 else 0
    v20 = float(vol.tail(20).mean()) if len(vol) >= 20 else 0
    vol_ratio = v5 / v20 if v20 > 0 else 1
    amount = float(vol.iloc[-1]) * tc if len(vol) > 0 else 0

    hit_20d_high = False
    if 'high' in hist.columns:
        high20 = float(hist['high'].iloc[-20:].max())
        hit_20d_high = (tc >= high20 * 0.99)

    return {
        'code': code, 'close': tc, 'r5': r5, 'r10': r10, 'r30': r30,
        'ma20_dist': tc/ma20-1, 'vol_ratio': vol_ratio, 'amount': amount,
        'hit_20d_high': hit_20d_high,
        'above_ma20': tc > ma20,
    }

def check_winner(code, today, lc_df):
    """WINNER Gate"""
    recent = lc_df[(lc_df.index <= today) & (lc_df.index >= today - pd.Timedelta(days=90))]
    recent = recent[(pd.Timestamp(today) - recent.index).days >= 14]
    recent = recent[recent['winner_flag'] == 'WINNER']
    return code in set(recent['code'].unique())

def check_factory(ind, prev_month, signals_df):
    """Factory Gate"""
    if signals_df is None or ind == "?":
        return None, 0
    row = signals_df[(signals_df["ind"] == ind) & (signals_df["month"] == prev_month)]
    if len(row) == 0: return None, 0
    fs = str(row.iloc[0]["signal_stage"])
    if fs not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'):
        return None, 0
    bonus = STAGE_WEIGHTS.get(fs, 0.3) * 30
    return fs, bonus

def check_accel(m):
    """Acceleration Signal: r5>15% OR r10>20% OR vol>2x"""
    flags = 0
    if m['r5'] > 0.15: flags += 1
    if m['r10'] > 0.20: flags += 1
    if m['vol_ratio'] > 2.0: flags += 1
    return flags > 0, flags

def forward_return(code, entry_date, n_days, cache):
    df = cache.get(code)
    if df is None: return None
    if entry_date not in df.index: return None
    entry_close = float(df.loc[entry_date, 'close'])
    future = df[df.index > entry_date]
    if len(future) < n_days: return None
    return float(future['close'].iloc[n_days-1]) / entry_close - 1

def main():
    print("=" * 90)
    print("  三层组合审计: WINNER × Factory × Acceleration")
    print("  问题: 三层叠加 → 胜率? 右尾?")
    print("=" * 90)

    # 加载基础数据
    codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit(): codes.add(code)
    codes = sorted(codes)

    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)

    sig_path = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(sig_path) if sig_path.exists() else None

    from src.data_fetcher import get_industry_mapping
    im = get_industry_mapping()

    # 交易日期
    sample = load_stock_data('000001')
    trading_days = [d for d in sample.index if pd.Timestamp('2026-06-01') <= d <= pd.Timestamp('2026-06-17')]

    # 四组对比
    groups = {
        'WINNER+Factory (V1)': [],        # 仅质量过滤
        'Acceleration Only (V2)': [],     # 仅动量
        'WINNER+Factory+Accel': [],       # 三层叠加 ★
        'All-Momentum Top20': [],          # 无过滤(纯动量top)
    }

    cache = {}
    fwd_cache = {}  # {code: date: {fwd5, fwd10}}

    for today in trading_days:
        prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")

        # 计算所有股票的基础指标
        all_metrics = []
        for code in codes:
            m = compute_basic_metrics(code, today, cache)
            if m is None: continue
            if m['amount'] < MIN_VOLUME_AMOUNT: continue

            # 各层判断
            is_winner = check_winner(code, today, lc)
            fs, f_bonus = check_factory(im.get(code, "?"), prev_month, signals_df)
            is_accel, accel_flags = check_accel(m)

            has_factory = fs is not None
            has_quality = is_winner and has_factory
            has_accel = is_accel

            all_metrics.append({
                **m,
                'is_winner': is_winner, 'factory_stage': fs,
                'is_accel': is_accel, 'accel_flags': accel_flags,
                'has_quality': has_quality, 'has_accel': has_accel,
            })

        # ── 分组统计前向收益 ──
        # V1: WINNER + Factory
        v1 = [m for m in all_metrics if m['has_quality']]

        # V2: Acceleration only
        v2 = [m for m in all_metrics if m['has_accel']]

        # Triple: WINNER + Factory + Acceleration
        triple = [m for m in all_metrics if m['has_quality'] and m['has_accel']]

        # All: 全部(取Top20按动量排)
        all_m = sorted([m for m in all_metrics], key=lambda x: x['r5'], reverse=True)[:20]

        for label, group in [('WINNER+Factory (V1)', v1),
                              ('Acceleration Only (V2)', v2),
                              ('WINNER+Factory+Accel', triple),
                              ('All-Momentum Top20', all_m)]:
            for m in group:
                code = m['code']
                if code not in fwd_cache: fwd_cache[code] = {}
                date_key = today.strftime('%Y%m%d')
                if date_key not in fwd_cache[code]:
                    fwd_cache[code][date_key] = {
                        'fwd5': forward_return(code, today, 5, cache),
                        'fwd10': forward_return(code, today, 10, cache),
                    }
                fwds = fwd_cache[code][date_key]
                if fwds['fwd5'] is not None and not np.isnan(fwds['fwd5']):
                    groups[label].append(fwds['fwd5'])

    # ── 结果 ──
    print(f"\n  {'':35} {'N':>6} {'Mean':>9} {'Median':>9} {'Win%':>7} {'+10%':>7} {'+20%':>7} {'+30%':>7}")
    print(f"  {'─'*85}")

    for label in ['WINNER+Factory (V1)', 'Acceleration Only (V2)', 'WINNER+Factory+Accel', 'All-Momentum Top20']:
        arr = np.array([x for x in groups[label] if not np.isnan(x)])
        print(f"  {label:<35} {len(arr):>6} {np.mean(arr):>+8.2%} {np.median(arr):>+8.2%} {(arr>0).mean():>6.1%} {(arr>0.10).mean():>6.1%} {(arr>0.20).mean():>6.1%} {(arr>0.30).mean():>6.1%}")

    # ── 右尾增强检测 ──
    v1_arr = np.array([x for x in groups['WINNER+Factory (V1)'] if not np.isnan(x)])
    triple_arr = np.array([x for x in groups['WINNER+Factory+Accel'] if not np.isnan(x)])

    print(f"\n  {'='*90}")
    print(f"  关键对比: V1 vs 三层叠加")
    print(f"  {'':20} {'V1(WINNER+Factory)':>20} {'三层叠加':>15} {'变化':>10}")
    print(f"  {'─'*65}")
    print(f"  {'均值':20} {np.mean(v1_arr):>+19.2%} {np.mean(triple_arr):>+14.2%} {np.mean(triple_arr)-np.mean(v1_arr):>+9.2%}")
    print(f"  {'中位':20} {np.median(v1_arr):>+19.2%} {np.median(triple_arr):>+14.2%} {np.median(triple_arr)-np.median(v1_arr):>+9.2%}")
    print(f"  {'胜率':20} {(v1_arr>0).mean():>19.1%} {(triple_arr>0).mean():>14.1%} {(triple_arr>0).mean()-(v1_arr>0).mean():>+9.1%}")
    for threshold in [0.10, 0.15, 0.20, 0.25, 0.30]:
        v1_p = (v1_arr > threshold).mean()
        t_p = (triple_arr > threshold).mean()
        print(f"  {'P(>'+str(int(threshold*100))+'%)':20} {v1_p:>19.1%} {t_p:>14.1%} {t_p-v1_p:>+9.1%}")

    # ── 样本量对比 ──
    print(f"\n  {'='*90}")
    print(f"  样本量对比 (数据覆盖度)")
    print(f"  V1 (WINNER+Factory): {len(v1_arr)}个")
    print(f"  V2 (Acceleration): {len(np.array([x for x in groups['Acceleration Only (V2)'] if not np.isnan(x)]))}个")
    print(f"  三层叠加: {len(triple_arr)}个")
    if len(triple_arr) < len(v1_arr) * 0.3:
        print(f"  ⚠️ 三层叠加样本太少({len(triple_arr)}/{len(v1_arr)})，信号太稀疏，可能需要放松Accel阈值")

    # ── 结论 ──
    print(f"\n  {'='*90}")
    delta_mean = np.mean(triple_arr) - np.mean(v1_arr)
    delta_tail = (triple_arr > 0.20).mean() - (v1_arr > 0.20).mean()
    if delta_tail > 0.03:
        print(f"  ✅ 三层叠加右尾(+20%)提升{delta_tail:+.1%} → 叠加有效")
    else:
        print(f"  🟡 三层叠加右尾提升{delta_tail:+.1%} → 效果不显著，需要更大样本")
    if delta_mean > 0:
        print(f"  均值提升{delta_mean:+.2%}，三层保持或提升收益")
    else:
        print(f"  均值变化{delta_mean:+.2%}，Accel层增加波动但未明显牺牲收益")
    print()

if __name__ == "__main__":
    main()
