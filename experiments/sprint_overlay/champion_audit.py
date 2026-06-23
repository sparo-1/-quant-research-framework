#!/usr/bin/env python3
"""
P2: 冠军审计 — 重放关键日期，查冠军票在扩展Universe中的真实排名
================================================================
验证: 太辰光/铜冠铜箔/惠丰钻石 在Sprint扫描器+扩展Universe中的位置
不改主架构，纯审计报告
"""
import sys, os, io
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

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

# ── 加载现有数据库股票 ──
def load_stock_data(code):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
            cols = ["close"]
            if "volume" in df.columns: cols.append("volume")
            if "high" in df.columns: cols.append("high")
            if "low" in df.columns: cols.append("low")
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]

# ── Vibe数据层 ──
try:
    from experiments.sprint_overlay.data_vibe import VibeDataSource
    vibe = VibeDataSource()
    VIBE_OK = vibe.available
except Exception:
    VIBE_OK = False

def get_data(code, today, cache):
    """优先本地DB，fallback到Vibe"""
    if code in cache:
        return cache[code]
    df = load_stock_data(code)
    if df is None and VIBE_OK:
        # 从Vibe拉取扩展数据
        start = (today - timedelta(days=200)).strftime("%Y-%m-%d")
        end = today.strftime("%Y-%m-%d")
        vdf = vibe.get_daily(code, start, end)
        if vdf is not None and len(vdf) >= 20:
            df = vdf
    if df is not None:
        cache[code] = df
    return df

def compute_score(code, today, cache, mode="overlay"):
    """mode: 'overlay'(纯动量) or 'sprint'(WINNER+Factory)"""
    df = get_data(code, today, cache)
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

    # 硬过滤
    if amount < MIN_VOLUME_AMOUNT or tc < MIN_PRICE or tc > MAX_PRICE:
        return None

    # 纯动量评分 (Overlay)
    score = r5 * SCORING['r5_weight'] * 30 + r10 * SCORING['r10_weight'] * 20
    score += (vol_ratio - 1) * SCORING['vol_weight'] * 10 if vol_ratio > 1 else 0
    score += 5 if tc > ma20 else -10
    score += chg_today * 50

    # 振幅
    if 'high' in hist.columns and 'low' in hist.columns:
        amp = (float(hist['high'].iloc[-1]) - float(hist['low'].iloc[-1])) / prev
    else:
        amp = 0.05
    score += 5 if 0.05 <= amp <= 0.12 else (3 if amp > 0.12 else 0)
    score += 15 if chg_today >= 0.095 else (5 if chg_today >= 0.05 else 0)
    score += 8 if amount > 5e8 else (5 if amount > 2e8 else (3 if amount > 1e8 else 0))
    if code.startswith('688') or code.startswith('30'): score += 5

    return {'code': code, 'score': score, 'r5': r5, 'r10': r10, 'r30': r30,
            'ma20_dist': tc/ma20-1, 'vol_ratio': vol_ratio, 'amount': amount,
            'close': tc, 'chg_today': chg_today}

def main():
    print("=" * 90)
    print("  P2: 冠军审计 — 重放关键日期，扩展Universe排名")
    print("=" * 90)

    # ── 获取现有数据库代码 ──
    db_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    db_codes.add(code)
    print(f"  现有DB: {len(db_codes)}只 | Vibe扩展: {'可用' if VIBE_OK else '不可用'}")

    # ── 冠军候选 ──
    champions = {
        '300570': '太辰光(创业板)',
        '301217': '铜冠铜箔(301)',
        '301580': '爱迪特(301,今日爆发)',
        '600460': '士兰微(对照)',
        '002371': '北方华创(对照)',
    }
    if VIBE_OK:
        champions['839725'] = '惠丰钻石(北交所)'

    # ── 关键日期 ──
    key_dates = [
        pd.Timestamp('2026-06-13'),  # Sprint前, 那波行情起点
        pd.Timestamp('2026-06-16'),  # Sprint启动日
        pd.Timestamp('2026-06-22'),  # 端午后首日
    ]

    # ── 逐日扫描 ──
    cache = {}

    for today in key_dates:
        print(f"\n{'─'*90}")
        print(f"  {today.strftime('%Y-%m-%d')} (星期{'一二三四五六日'[today.dayofweek]})")
        print(f"{'─'*90}")

        # 扫描现有DB所有代码
        all_scored = []
        for code in sorted(db_codes):
            sd = compute_score(code, today, cache, mode="overlay")
            if sd: all_scored.append(sd)

        all_scored.sort(key=lambda x: x['score'], reverse=True)

        print(f"  总候选: {len(all_scored)}只 (现有DB)")

        # 冠军票排名
        print(f"\n  {'Code':<10} {'Name':<20} {'Score':>7} {'Rank':>6} {'r5':>7} {'r10':>7} {'MA20':>7} {'VolRatio':>7} {'Chg%':>7} {'Amount(亿)':>9}")
        print(f"  {'─'*85}")

        for code, name in champions.items():
            # 先在现有DB中找
            found_db = [s for s in all_scored if s['code'] == code]
            if found_db:
                s = found_db[0]
                rank = all_scored.index(s) + 1
                print(f"  {code:<10} {name:<20} {s['score']:>7.1f} {rank:>5}/{len(all_scored)} {s['r5']:>+6.1%} {s['r10']:>+6.1%} {s['ma20_dist']:>+6.1%} {s['vol_ratio']:>7.2f} {s['chg_today']:>+6.2%} {s['amount']/1e8:>9.2f}")
            elif VIBE_OK:
                # 从Vibe补拉
                sd = compute_score(code, today, cache, mode="overlay")
                if sd:
                    # 计算在现有DB中的近似排名
                    rank = sum(1 for s in all_scored if s['score'] > sd['score']) + 1
                    print(f"  {code:<10} {name:<20} {sd['score']:>7.1f} ~{rank:>5}/{len(all_scored)} {sd['r5']:>+6.1%} {sd['r10']:>+6.1%} {sd['ma20_dist']:>+6.1%} {sd['vol_ratio']:>7.2f} {sd['chg_today']:>+6.2%} {sd['amount']/1e8:>9.2f} [VIBE]")
                else:
                    print(f"  {code:<10} {name:<20} {'N/A':>7} {'--':>6} (无数据/停牌/不满足过滤条件)")
            else:
                print(f"  {code:<10} {name:<20} {'N/A':>7} {'--':>6} (不在DB且Vibe不可用)")

        # Top5参考
        print(f"\n  当日Top5:")
        for i, s in enumerate(all_scored[:5]):
            print(f"    #{i+1} {s['code']} Score={s['score']:.0f} r5={s['r5']:+.1%} r10={s['r10']:+.1%} MA20={s['ma20_dist']:+.1%}")

    # ── 结论 ──
    print(f"\n{'='*90}")
    print(f"  审计结论")
    print(f"{'='*90}")
    if VIBE_OK:
        print(f"  Vibe数据层: 已接入 | 北交所/301xxx 可覆盖")
    else:
        print(f"  Vibe数据层: 未接入 | 仅限现有806只DB")
    print()

if __name__ == "__main__":
    main()
