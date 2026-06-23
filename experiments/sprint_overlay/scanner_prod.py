#!/usr/bin/env python3
"""
Sprint Overlay 生产扫描器 — 全A三层(WINNER+Factory+Accel)
===========================================================
明天开盘前执行: python experiments/sprint_overlay/scanner_prod.py
输出: 候选池 + Sprint调仓建议
"""
import sys, os, io, json, time, requests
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

# ── 数据加载 ──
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

# ── 获取Vibe扩展数据 ──
try:
    from experiments.sprint_overlay.data_vibe import VibeDataSource
    vibe = VibeDataSource()
    VIBE_OK = vibe.available
except:
    VIBE_OK = False

def get_extended_data(code, today, db_cache, vibe_cache):
    """优先本地DB，fallback Vibe"""
    if code in db_cache:
        return db_cache[code]
    df = load_stock_data(code)
    if df is None and VIBE_OK:
        start = (today - timedelta(days=200)).strftime("%Y-%m-%d")
        end = today.strftime("%Y-%m-%d")
        vdf = vibe.get_daily(code, start, end)
        if vdf is not None and len(vdf) >= 20:
            df = vdf
    if df is not None:
        db_cache[code] = df
    return df

# ── 三层判断 ──
def analyze_stock(code, today, db_cache, vibe_cache, winner_set, industry_info):
    df = get_extended_data(code, today, db_cache, vibe_cache)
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
    chg_today = tc / prev - 1

    vol = hist['volume']
    v5 = float(vol.tail(5).mean()) if len(vol) >= 5 else 0
    v20 = float(vol.tail(20).mean()) if len(vol) >= 20 else 0
    vol_ratio = v5 / v20 if v20 > 0 else 1
    amount = float(vol.iloc[-1]) * tc if len(vol) > 0 else 0

    if amount < MIN_VOLUME_AMOUNT or tc < MIN_PRICE or tc > MAX_PRICE:
        return None

    # 20日新高
    hit_20d_high = False
    if 'high' in hist.columns:
        high20 = float(hist['high'].iloc[-20:].max())
        hit_20d_high = (tc >= high20 * 0.99)

    # Layer 1: WINNER
    is_winner = code in winner_set

    # Layer 2: Factory
    ind, fs = industry_info.get(code, ("?", "?"))
    has_factory = fs in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING')
    factory_bonus = STAGE_WEIGHTS.get(fs, 0) * 30 if has_factory else 0

    # Layer 3: Acceleration
    accel_flags = 0
    if r5 > 0.15: accel_flags += 1
    if r10 > 0.20: accel_flags += 1
    if vol_ratio > 2.0: accel_flags += 1
    if hit_20d_high and chg_today > 0.03: accel_flags += 1
    is_accel = accel_flags > 0

    # 组合分类
    if is_winner and has_factory and is_accel:
        tier = 'S'  # 三层全过 ← 最优先
    elif is_winner and has_factory:
        tier = 'A'  # 质量通过,缺加速
    elif is_winner and is_accel:
        tier = 'B'  # WINNER+加速,缺工厂
    elif has_factory and is_accel:
        tier = 'C'  # 工厂+加速,非WINNER
    elif is_accel:
        tier = 'D'  # 纯加速
    else:
        return None

    # 综合评分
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
    score += factory_bonus
    if code in PRIORITY_CODES: score += 15

    # 获取名称
    name = "?"

    return {
        'code': code, 'name': name, 'tier': tier,
        'score': round(score, 1), 'close': tc,
        'r5': r5, 'r10': r10, 'r30': r30,
        'ma20_dist': tc/ma20-1, 'vol_ratio': vol_ratio,
        'amount': amount, 'chg_today': chg_today,
        'ind': ind, 'factory': fs,
        'is_winner': is_winner, 'is_accel': is_accel,
        'accel_flags': accel_flags,
    }

def main():
    print("=" * 100)
    print("  SPRINT 生产扫描器 — 全A三层: WINNER × Factory × Acceleration")
    print("=" * 100)

    today = pd.Timestamp.now()
    print(f"  扫描日: {today.strftime('%Y-%m-%d %H:%M')}")

    # ── 获取所有代码 ──
    db_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit(): db_codes.add(code)

    # 扩展: 创业板301 + 部分科创板 via 扫描
    extra_codes = set()
    for i in range(0, 1000):
        extra_codes.add(f"301{i:03d}")
        extra_codes.add(f"688{i:03d}")

    all_codes = sorted(db_codes | extra_codes)
    print(f"  Universe: {len(all_codes)}只 (DB:{len(db_codes)} + 扩展:{len(extra_codes)})")

    # ── 加载WINNER数据 ──
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    recent_w = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
    recent_w = recent_w[(pd.Timestamp(today) - recent_w.index).days >= 14]
    recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
    winner_set = set(recent_w['code'].unique())
    print(f"  WINNER Gate: {len(winner_set)}只")

    # ── 加载Factory数据 ──
    sig_path = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(sig_path) if sig_path.exists() else None
    prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")

    try:
        from src.data_fetcher import get_industry_mapping
        im = get_industry_mapping()
    except:
        im = {}
    industry_info = {}
    for code in all_codes:
        ind = im.get(code, "?")
        fs = "?"
        if signals_df is not None:
            row = signals_df[(signals_df["ind"] == ind) & (signals_df["month"] == prev_month)]
            fs = str(row.iloc[0]["signal_stage"]) if len(row) > 0 else "?"
        industry_info[code] = (ind, fs)

    # ── 扫描 ──
    db_cache = {}
    vibe_cache = {}
    results = []
    tier_counts = {'S': 0, 'A': 0, 'B': 0, 'C': 0, 'D': 0}

    for code in all_codes:
        r = analyze_stock(code, today, db_cache, vibe_cache, winner_set, industry_info)
        if r:
            results.append(r)
            tier_counts[r['tier']] += 1

    results.sort(key=lambda x: (0 if x['tier']=='S' else 1 if x['tier']=='A' else 2 if x['tier']=='B' else 3 if x['tier']=='C' else 4, -x['score']))

    # ── 获取名称 ──
    top_codes = [r['code'] for r in results[:50]]
    try:
        from src.data_sources import SinaDirectSource
        sina = SinaDirectSource()
        df = sina.fetch_realtime(top_codes)
        if df is not None:
            for r in results:
                if r['code'] in df.index:
                    r['name'] = str(df.loc[r['code'], 'name'])
    except:
        pass

    # ── 输出 ──
    print(f"\n  分层统计: S(全过)={tier_counts['S']} A(W+F)={tier_counts['A']} B(W+A)={tier_counts['B']} C(F+A)={tier_counts['C']} D(纯A)={tier_counts['D']}")
    print(f"\n  {'Rank':<5} {'Tier':<5} {'Code':<10} {'Name':<10} {'Score':>7} {'r5':>7} {'r10':>7} {'MA20':>7} {'Vol':>6} {'Ind':<10} {'Fty':<10}")
    print(f"  {'─'*95}")

    for i, r in enumerate(results[:40]):
        if i >= 40: break
        tier_mark = '🔴' if r['tier']=='S' else '🟠' if r['tier']=='A' else '🟡' if r['tier']=='B' else '⚪' if r['tier']=='C' else '⬜'
        print(f"  {i+1:<5} {tier_mark:<5} {r['code']:<10} {r['name']:<10} {r['score']:>7.1f} {r['r5']:>+6.1%} {r['r10']:>+6.1%} {r['ma20_dist']:>+6.1%} {r['vol_ratio']:>5.1f} {r['ind']:<10} {r['factory']:<10}")

    # ── S级 详细 ──
    s_tier = [r for r in results if r['tier'] == 'S']
    print(f"\n  {'='*100}")
    print(f"  🔴 S级: WINNER + Factory + Acceleration (全A三层通过) — {len(s_tier)}只")
    print(f"  {'─'*100}")
    for r in s_tier[:20]:
        print(f"  {r['code']} {r['name']:<10} Score={r['score']:.0f} r5={r['r5']:+.1%} r10={r['r10']:+.1%} r30={r['r30']:+.1%} "
              f"MA20={r['ma20_dist']:+.1%} Vol={r['vol_ratio']:.1f}x {r['ind']}/{r['factory']} "
              f"Accel: {r['accel_flags']}旗")

    # ── Sprint持仓对照 ──
    print(f"\n  {'='*100}")
    print(f"  当前Sprint持仓在三层扫描中的位置:")
    holdings = {'002371':'北方华创','603688':'石英股份','603259':'药明康德','688041':'海光信息','600030':'中信证券'}
    for code, name in holdings.items():
        found = [r for r in results if r['code'] == code]
        if found:
            r = found[0]
            print(f"  {code} {name}: Tier={r['tier']} Rank={results.index(r)+1}/{len(results)} Score={r['score']:.0f}")
        else:
            print(f"  {code} {name}: 被所有Gate过滤")

    # ── 调仓建议 ──
    print(f"\n  {'='*100}")
    print(f"  明天Sprint调仓建议:")
    s_names = [f"{r['code']} {r['name']}" for r in s_tier[:5]]
    print(f"  冲锋仓(30-50%): {' | '.join(s_names) if s_names else '(无S级候选)'}")

    a_tier = [r for r in results if r['tier'] == 'A'][:5]
    a_names = [f"{r['code']} {r['name']}" for r in a_tier]
    print(f"  核心仓(50-70%): {' | '.join(a_names) if a_names else '(无A级候选)'}")

    print()

if __name__ == "__main__":
    main()
