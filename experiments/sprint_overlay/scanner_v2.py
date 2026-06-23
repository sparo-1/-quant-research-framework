#!/usr/bin/env python3
"""
Sprint Overlay V2 — ACCELERATION Gate 版 (7/10赛后删除)
=========================================================
独立Gate: r5>15% OR 量比>2x OR 突破20日新高
Factory: 保留加分(非门槛)
Universe: 全A(806+Vibe扩展301/北交所)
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

# ═══════════════════════════════════════
# ACCELERATION Gate (替代 WINNER Gate)
# ═══════════════════════════════════════
def check_accel_gate(r5, r10, vol_ratio, hit_20d_high, chg_today):
    """
    满足任一条件即通过:
      - r5 > 15% (短期爆发行情)
      - r10 > 20% (中期加速)
      - 量比 > 2x (资金异常涌入)
      - 突破20日新高 + 今日涨幅>3%
    """
    conditions = []
    if r5 > 0.15:
        conditions.append(f'r5={r5:+.1%}')
    if r10 > 0.20:
        conditions.append(f'r10={r10:+.1%}')
    if vol_ratio > 2.0:
        conditions.append(f'vol_ratio={vol_ratio:.1f}x')
    if hit_20d_high and chg_today > 0.03:
        conditions.append('突破20日新高')

    return len(conditions) > 0, conditions


# ═══════════════════════════════════════
# Factory 加分 (非门槛)
# ═══════════════════════════════════════
FACTORY_BONUS = {
    'EXPLOSION': 20,
    'ACTIVE': 15,
    'IGNITION': 10,
    'WARNING': 5,
}
PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}

def load_stock_data(code):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
            cols = ["close"]
            for c in ['volume','high','low','open']:
                if c in df.columns: cols.append(c)
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]


def compute_v2_score(code, today, cache, industry_info=None):
    """ACCELERATION Gate + 纯动量评分 + Factory加分"""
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
    chg_today = tc / prev - 1

    # 20日新高
    if 'high' in hist.columns:
        high20 = float(hist['high'].iloc[-20:].max())
        hit_20d_high = (tc >= high20 * 0.99)  # 距20日高<1%
    else:
        hit_20d_high = False

    vol = hist['volume']
    v5 = float(vol.tail(5).mean()) if len(vol) >= 5 else 0
    v20 = float(vol.tail(20).mean()) if len(vol) >= 20 else 0
    vol_ratio = v5 / v20 if v20 > 0 else 1

    amount = float(vol.iloc[-1]) * tc if len(vol) > 0 else 0
    if amount < MIN_VOLUME_AMOUNT or tc < MIN_PRICE or tc > MAX_PRICE:
        return None

    # ── ACCELERATION Gate ──
    passed, reasons = check_accel_gate(r5, r10, vol_ratio, hit_20d_high, chg_today)
    if not passed:
        return None  # Gate过滤

    # ── 动量评分 (同V1, 权重不变) ──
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

    # ── Factory加分 ──
    factory_bonus = 0
    if industry_info and code in industry_info:
        ind, fs = industry_info[code]
        factory_bonus = FACTORY_BONUS.get(fs, 0)
    if code in PRIORITY_CODES:
        score += 15  # 白名单加分(减半,非Gate)

    score += factory_bonus

    return {
        'code': code, 'score': round(score, 1),
        'r5': r5, 'r10': r10, 'r30': r30,
        'ma20_dist': tc/ma20-1, 'vol_ratio': vol_ratio,
        'amount': amount, 'close': tc,
        'chg_today': chg_today, 'gate_reasons': reasons,
        'factory_bonus': factory_bonus,
        'above_ma20': tc > ma20,
    }


def main():
    print("=" * 100)
    print("  SPRINT OVERLAY V2 — ACCELERATION Gate")
    print("  Gate: r5>15% | r10>20% | 量比>2x | 突破20日新高")
    print("  Factory: 加分(非门槛) | Universe: 全A(806+301+北交所)")
    print("=" * 100)

    # 获取候选代码
    codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit(): codes.add(code)

    # 配置 (可通过args覆盖)
    today = pd.Timestamp.now()
    print(f"\n  扫描日: {today.strftime('%Y-%m-%d')} | Universe: {len(codes)}只")

    # 加载行业/工厂信息
    try:
        from src.data_fetcher import get_industry_mapping
        im = get_industry_mapping()
    except:
        im = {}
    sig_path = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(sig_path) if sig_path.exists() else None
    prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")

    industry_info = {}
    for code in codes:
        ind = im.get(code, "?")
        fs = "?"
        if signals_df is not None:
            row = signals_df[(signals_df["ind"] == ind) & (signals_df["month"] == prev_month)]
            fs = str(row.iloc[0]["signal_stage"]) if len(row) > 0 else "?"
        industry_info[code] = (ind, fs)

    # 扫描
    cache = {}
    scored = []
    passed_count = 0
    blocked_count = 0

    for code in sorted(codes):
        sd = compute_v2_score(code, today, cache, industry_info)
        if sd:
            passed_count += 1
            scored.append(sd)
        else:
            if code in cache:
                blocked_count += 1

    scored.sort(key=lambda x: x['score'], reverse=True)

    print(f"  ACCELERATION Gate: {passed_count}通过 / {blocked_count}未通过")
    print(f"\n  {'Rank':<5} {'Code':<10} {'Score':>7} {'r5':>7} {'r10':>7} {'MA20':>7} {'Vol':>7} {'Chg%':>7} {'Fty+':>5} {'Gate原因'}")
    print(f"  {'─'*95}")

    for i, s in enumerate(scored[:30]):
        if i >= 30: break
        reasons = ','.join(s['gate_reasons']) if s['gate_reasons'] else 'N/A'
        print(f"  {i+1:<5} {s['code']:<10} {s['score']:>7.1f} {s['r5']:>+6.1%} {s['r10']:>+6.1%} {s['ma20_dist']:>+6.1%} {s['vol_ratio']:>6.1f} {s['chg_today']:>+6.2%} {s['factory_bonus']:>5} {reasons}")

    # Sprint现有持仓在V2中的位置
    print(f"\n  {'─'*95}")
    print(f"  当前Sprint持仓在V2中的位置:")
    holdings = ['002371','603688','603259','688041','600030']
    for code in holdings:
        found = [s for s in scored if s['code'] == code]
        if found:
            rank = scored.index(found[0]) + 1
            print(f"    {code}: Rank {rank}/{len(scored)}, Score={found[0]['score']}")
        else:
            print(f"    {code}: 被ACCELERATION Gate过滤(动量不足)")

    # 冠军对照
    print(f"\n  冠军票对照:")
    for code, name in [('300570','太辰光'),('301217','铜冠铜箔')]:
        found = [s for s in scored if s['code'] == code]
        if found:
            rank = scored.index(found[0]) + 1
            print(f"    {code} {name}: Rank {rank}/{len(scored)}, Score={found[0]['score']}")
        else:
            print(f"    {code} {name}: 不在候选池")

    print(f"\n  ACCELERATION Gate配置: r5>15% | r10>20% | 量比>2x | 突破20日新高+涨>3%")
    print()

    return scored


if __name__ == "__main__":
    main()
