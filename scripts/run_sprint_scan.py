#!/usr/bin/env python3
"""
Sprint Competition Scanner — 100万/20交易日短跑专用
与长线策略不同：动量优先、集中持仓、不偏好慢热、MA20非硬门槛
"""
import sys, os, io, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

import pandas as pd, numpy as np
from datetime import date, timedelta
from src.data_sources import SinaDirectSource
from src.data_fetcher import get_industry_mapping
from src.dsm_table import get_p_legend
from src.config import DAILY_DIR, DATA_DIR

# ═══════════════════════════════════════
# Sprint 专用参数
# ═══════════════════════════════════════
CAPITAL = 1_000_000
DAYS_REMAINING = 19  # 20天赛期，已过1天
MAX_POSITIONS = 5     # 集中持仓
POSITION_PCT = 0.20   # 每只20%
COMMISSION = 0.0015
LOOKBACK_DAYS = 120
HARD_STOP = -0.08     # 8%硬止损（没时间恢复）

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
            cols = ["close"]
            if "volume" in df.columns: cols.append("volume")
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]


def compute_sprint_score(code, today, cache):
    """Sprint scoring: 短动量 > 安全性, 10d回报权重最高"""
    if code not in cache:
        cache[code] = load_stock_data(code)
    df = cache.get(code)
    if df is None: return None
    hist = df[df.index <= today]
    if len(hist) < LOOKBACK_DAYS: return None

    close = hist["close"]
    tc = float(close.iloc[-1])
    r5 = (tc / float(close.iloc[-min(6, len(close))]) - 1) if len(close) >= 6 else 0
    r10 = (tc / float(close.iloc[-min(11, len(close))]) - 1) if len(close) >= 11 else 0
    r30 = (tc / float(close.iloc[-min(31, len(close))]) - 1) if len(close) >= 31 else 0
    r60 = (tc / float(close.iloc[-min(61, len(close))]) - 1) if len(close) >= 61 else 0

    ma5 = float(close.rolling(5).mean().iloc[-1])
    ma10 = float(close.rolling(10).mean().iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])

    dr = close.pct_change().dropna()
    v20 = float(dr.tail(20).std())

    vol_trend = 0
    if "volume" in hist.columns:
        vol = hist["volume"]
        v5a = float(vol.tail(5).mean()) if len(vol) >= 5 else float(vol.mean())
        v20a = float(vol.tail(20).mean()) if len(vol) >= 20 else float(vol.mean())
        vol_trend = (v5a / v20a - 1) if v20a > 0 else 0

    score = 0
    # ── 短动量（权重最高）──
    if 0.05 <= r10 <= 0.30: score += 35
    elif r10 > 0.30: score += 15
    elif r10 < -0.05: score -= 20
    # ── 中期动量 ──
    if 0.05 <= r30 <= 0.35: score += 25
    elif r30 > 0.50: score -= 15
    elif r30 < -0.05: score -= 10
    # ── 趋势 ──
    if tc > ma5: score += 10
    if tc > ma10: score += 10
    if tc > ma20: score += 15
    if tc > ma60: score += 5
    # ── 低波 ──
    if v20 < 0.04: score += 10
    # ── 量能 ──
    if 0.1 <= vol_trend <= 1.0: score += 10
    elif vol_trend < -0.3: score -= 10
    # ── 白名单 ──
    if code in PRIORITY_CODES: score += 30

    return {
        'code': code, 'price': tc, 'score': score,
        'r5': r5, 'r10': r10, 'r30': r30, 'r60': r60,
        'v20': v20,
        'above_ma5': tc > ma5, 'above_ma10': tc > ma10,
        'above_ma20': tc > ma20, 'above_ma60': tc > ma60,
        'ma20_dist': (tc / ma20 - 1),
        'vol_trend': vol_trend,
        'is_slow_burn': (0.02 <= r30 <= 0.20 and dr.tail(60).std() < 0.04),
    }


def get_factory_stage(ind, month, signals_df):
    if signals_df is None: return "?"
    row = signals_df[(signals_df["ind"] == ind) & (signals_df["month"] == month)]
    return str(row.iloc[0]["signal_stage"]) if len(row) > 0 else "?"


def is_genuine_factory(signals_df, industry, month_str):
    prior = signals_df[(signals_df['ind'] == industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE', 'DEATH'])).sum() >= 2


def main():
    today = pd.Timestamp(date.today())
    print(f"\n  ⚡ SPRINT SCAN — 100万/20日赛 | 第2天 | 剩余{DAYS_REMAINING}个交易日")
    print("=" * 105)

    # Load signals
    fp = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(fp) if fp.exists() else None
    im = get_industry_mapping()
    prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")

    # WINNER gate
    lc_path = DATA_DIR / "winner_lifecycle.parquet"
    winner_codes = set()
    if lc_path.exists():
        lc = pd.read_parquet(lc_path)
        lc.index = pd.to_datetime(lc.index)
        recent_w = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
        recent_w = recent_w[(pd.Timestamp(today) - recent_w.index).days >= 14]
        recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
        winner_codes = set(recent_w['code'].unique())

    # All available codes
    all_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    all_codes.add(code)

    cache = {}
    candidates = []
    for code in sorted(all_codes):
        if code not in winner_codes: continue
        sd = compute_sprint_score(code, today, cache)
        if sd is None: continue
        ind = im.get(code, "?")
        fs = get_factory_stage(ind, prev_month, signals_df)
        if fs not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'): continue
        stage_wt = STAGE_WEIGHTS.get(fs, 0.3)
        sd['score'] += stage_wt * 30
        if is_genuine_factory(signals_df, ind, prev_month): sd['score'] += 30
        sd['ind'] = ind; sd['factory_stage'] = fs
        sd['p_legend'] = get_p_legend(fs, "Seed")
        candidates.append(sd)

    # Sort by sprint score
    candidates.sort(key=lambda x: x['score'], reverse=True)

    # Top 15 for display (no strict industry cap — concentration is OK)
    picks = candidates[:15]

    # Fetch names
    sina = SinaDirectSource()
    names = {}
    top_codes = [c['code'] for c in picks]
    for i in range(0, len(top_codes), 60):
        batch = top_codes[i:i+60]
        try:
            df = sina.fetch_realtime(batch)
            if df is not None and 'name' in df.columns:
                for c in batch:
                    if c in df.index:
                        names[c] = str(df.loc[c, 'name'])
        except Exception:
            continue

    print(f"  WINNER Gate: {len(winner_codes)} stocks | Candidates: {len(candidates)}")
    print()
    print(f"  {'Code':<8} {'Name':<10} {'Score':<5} {'10d':>7} {'30d':>7} {'MA20':>7} {'Vol20':>6} {'Price':>8} {'Ind':<10} {'Factory':<10} {'P(L)':>6}")
    print("  " + "-" * 95)

    for c in picks:
        name = names.get(c['code'], '?')
        ma20_s = f"{c['ma20_dist']:+.0%}"
        pl = f"{c['p_legend']:.0%}" if c['p_legend'] else "N/A"
        print(f"  {c['code']:<8} {name:<10} {c['score']:<5} {c['r10']:>+6.1%} {c['r30']:>+6.1%} {ma20_s:>7} {c['v20']:>5.1%} {c['price']:>8.2f} {c['ind']:<10} {c['factory_stage']:<10} {pl:>6}")

    print("  " + "-" * 95)
    print()

    # ── Sprint allocation plan ──
    print(f"  ═══ SPRINT 建仓方案 (集中{MAX_POSITIONS}只, 每只{POSITION_PCT:.0%}) ═══")
    print()
    total_alloc = 0
    for i, c in enumerate(picks[:MAX_POSITIONS]):
        amount = CAPITAL * POSITION_PCT
        shares = int(amount / c['price'] / 100) * 100
        if shares < 100: shares = 100
        cost = shares * c['price'] * (1 + COMMISSION)
        name = names.get(c['code'], '?')
        ma20_flag = "✓" if c['above_ma20'] else "✗"
        total_alloc += cost
        print(f"  #{i+1} {c['code']} {name:<10} {shares}股 @ {c['price']:.2f} = {cost:,.0f}  "
              f"[Score={c['score']} {c['factory_stage']} MA20={ma20_flag} r10={c['r10']:+.1%}]")

    print(f"  {'─'*70}")
    print(f"  总投入: {total_alloc:,.0f} | 仓位: {total_alloc/CAPITAL:.0%} | 现金: {CAPITAL-total_alloc:,.0f}")
    print()
    print(f"  ⚠️  硬止损: {HARD_STOP:.0%} | 赛期剩余: {DAYS_REMAINING}天 | 策略: 动量驱动+集中持仓")
    print()

    return picks, names


if __name__ == "__main__":
    main()
