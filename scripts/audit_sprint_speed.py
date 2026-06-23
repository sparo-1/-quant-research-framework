#!/usr/bin/env python3
"""
Sprint 收益释放速度审计
对比: Sprint候选生成器 vs 纯动量Top50 → forward 5日收益
回答: Factory在找稳健赢家 → Sprint需要高弹性赢家 → 是否存在系统性错配？
"""
import sys, os, io
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np
from datetime import date
from collections import defaultdict

DAILY_DIR = Path("data/daily")
DATA_DIR = Path("data")
LOOKBACK_DAYS = 120

# Sprint scoring (copied from run_sprint_scan.py, stripped of WINNER/factory filter)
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
    """Identical to run_sprint_scan.py"""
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
    if 0.05 <= r10 <= 0.30: score += 35
    elif r10 > 0.30: score -= 15
    elif r10 < -0.05: score -= 20
    if 0.05 <= r30 <= 0.35: score += 25
    elif r30 > 0.50: score -= 15
    elif r30 < -0.05: score -= 10
    if tc > ma5: score += 10
    if tc > ma10: score += 10
    if tc > ma20: score += 15
    if tc > ma60: score += 5
    if v20 < 0.04: score += 10
    if 0.1 <= vol_trend <= 1.0: score += 10
    elif vol_trend < -0.3: score -= 10
    if code in PRIORITY_CODES: score += 30

    return {'code': code, 'price': tc, 'score': score, 'r5': r5, 'r10': r10, 'r30': r30, 'v20': v20}


def get_winner_codes(today, lc_df):
    """WINNER gate (same as run_sprint_scan.py)"""
    recent = lc_df[(lc_df.index <= today) & (lc_df.index >= today - pd.Timedelta(days=90))]
    recent = recent[(pd.Timestamp(today) - recent.index).days >= 14]
    recent = recent[recent['winner_flag'] == 'WINNER']
    return set(recent['code'].unique())


def get_industry_mapping():
    """Simple industry mapping from available data or return empty"""
    try:
        from src.data_fetcher import get_industry_mapping
        return get_industry_mapping()
    except:
        return {}


def get_factory_stage(ind, month, signals_df):
    if signals_df is None or ind == "?": return "?"
    row = signals_df[(signals_df["ind"] == ind) & (signals_df["month"] == month)]
    return str(row.iloc[0]["signal_stage"]) if len(row) > 0 else "?"


def forward_return(code, entry_date, n_days, cache):
    """Calculate forward n-day return from entry_date"""
    df = cache.get(code)
    if df is None: return None
    hist = df[df.index > entry_date]
    if len(hist) < n_days: return None
    entry_close = float(df.loc[entry_date, 'close']) if entry_date in df.index else None
    if entry_close is None: return None
    future = hist.iloc[:n_days]
    exit_close = float(future['close'].iloc[-1])
    return (exit_close / entry_close - 1)


def main():
    print("\n" + "=" * 80)
    print("  SPRINT 收益释放速度审计")
    print("  问题: Sprint候选股 vs 全市场最强动量 → forward 5d/10d 收益差距？")
    print("=" * 80)

    # ── Load data ──
    lc_path = DATA_DIR / "winner_lifecycle.parquet"
    lc_df = pd.read_parquet(lc_path) if lc_path.exists() else None
    if lc_df is not None:
        lc_df.index = pd.to_datetime(lc_df.index)

    sig_path = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(sig_path) if sig_path.exists() else None

    im = get_industry_mapping()

    # ── Collect all codes ──
    all_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    all_codes.add(code)
    print(f"\n  Universe: {len(all_codes)} stocks")

    # ── Get trading days ──
    cache = {}
    sample_code = sorted(all_codes)[0]
    sample_df = load_stock_data(sample_code)
    cache[sample_code] = sample_df

    # All trading days in 2026 up to 6/22 (for forward returns to be available)
    all_dates = sorted(sample_df.index)
    # Filter: 2026 dates from June, up to 6/17 (so 5-day forward return is available by 6/22)
    # Actually let's go back further for better statistics
    trading_days = [d for d in all_dates if d >= pd.Timestamp('2026-06-01') and d <= pd.Timestamp('2026-06-17')]
    print(f"  Trading days for audit: {len(trading_days)} ({trading_days[0].strftime('%m/%d')} → {trading_days[-1].strftime('%m/%d')})")

    # ── Collect results ──
    # For each trading day:
    #   sprint_top10: top 10 by Sprint score (with WINNER+factory gate)
    #   mom_top50: top 50 by pure r10 momentum (no gate)
    # For each: forward 5d and 10d return

    sprint_fwd5, sprint_fwd10 = [], []
    mom_fwd5, mom_fwd10 = [], []
    sprint_picks_daily = defaultdict(list)
    mom_picks_daily = defaultdict(list)

    for day_idx, today in enumerate(trading_days):
        prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")
        day_str = today.strftime('%m/%d')

        # Get all scored stocks
        scored = []
        for code in sorted(all_codes):
            sd = compute_sprint_score(code, today, cache)
            if sd is None: continue
            scored.append(sd)

        if not scored: continue

        # ── Sprint channel (with WINNER gate + factory filter) ──
        winner_codes = get_winner_codes(today, lc_df) if lc_df is not None else set()
        sprint_candidates = []
        for sd in scored:
            if sd['code'] not in winner_codes: continue
            ind = im.get(sd['code'], "?")
            fs = get_factory_stage(ind, prev_month, signals_df)
            if fs not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'): continue
            stage_wt = STAGE_WEIGHTS.get(fs, 0.3)
            sd['score'] += stage_wt * 30
            sprint_candidates.append(sd)

        sprint_candidates.sort(key=lambda x: x['score'], reverse=True)
        sprint_top = sprint_candidates[:10]

        # ── Momentum channel (pure r10, no gate) ──
        scored.sort(key=lambda x: x['r10'], reverse=True)
        mom_top = scored[:50]

        # ── Forward returns ──
        for sd in sprint_top:
            f5 = forward_return(sd['code'], today, 5, cache)
            f10 = forward_return(sd['code'], today, 10, cache)
            if f5 is not None: sprint_fwd5.append(f5)
            if f10 is not None: sprint_fwd10.append(f10)
            sprint_picks_daily[day_str].append({'code': sd['code'], 'r10': sd['r10'], 'score': sd['score'], 'fwd5': f5})

        for sd in mom_top:
            f5 = forward_return(sd['code'], today, 5, cache)
            f10 = forward_return(sd['code'], today, 10, cache)
            if f5 is not None: mom_fwd5.append(f5)
            if f10 is not None: mom_fwd10.append(f10)
            if day_idx < 3:
                mom_picks_daily[day_str].append({'code': sd['code'], 'r10': sd['r10'], 'fwd5': f5})

    # ── Results ──
    print(f"\n{'='*80}")
    print(f"  结果: Forward 5日收益对比")
    print(f"{'='*80}")
    print(f"  {'':30} {'样本数':>8} {'均值':>10} {'中位':>10} {'>0%':>8} {'>5%':>8} {'>10%':>8}")
    print(f"  {'─'*80}")

    for label, data in [("Sprint候选 (WINNER+工厂)", sprint_fwd5),
                         ("纯动量Top50 (r10最强)", mom_fwd5)]:
        arr = np.array([x for x in data if x is not None and not np.isnan(x)])
        pos = (arr > 0).mean()
        gt5 = (arr > 0.05).mean()
        gt10 = (arr > 0.10).mean()
        print(f"  {label:<30} {len(arr):>8} {np.mean(arr):>+9.2%} {np.median(arr):>+9.2%} {pos:>7.1%} {gt5:>7.1%} {gt10:>7.1%}")

    print(f"\n  {'='*80}")
    print(f"  结果: Forward 10日收益对比")
    print(f"{'='*80}")
    for label, data in [("Sprint候选 (WINNER+工厂)", sprint_fwd10),
                         ("纯动量Top50 (r10最强)", mom_fwd10)]:
        arr = np.array([x for x in data if x is not None and not np.isnan(x)])
        pos = (arr > 0).mean()
        gt5 = (arr > 0.05).mean()
        gt10 = (arr > 0.10).mean()
        print(f"  {label:<30} {len(arr):>8} {np.mean(arr):>+9.2%} {np.median(arr):>+9.2%} {pos:>7.1%} {gt5:>7.1%} {gt10:>7.1%}")

    # ── Daily breakdown ──
    print(f"\n{'='*80}")
    print(f"  每日 Sprint Top5 及 Forward 5日收益")
    print(f"{'='*80}")
    for day_str in sorted(sprint_picks_daily.keys()):
        picks = sprint_picks_daily[day_str][:5]
        fwds = [p['fwd5'] for p in picks if p['fwd5'] is not None]
        if fwds:
            print(f"  {day_str}: mean fwd5={np.mean(fwds):+.2%} | " +
                  " | ".join([f"{p['code']}(S={p['score']},r10={p['r10']:+.1%},f5={p['fwd5']:+.1%})" if p['fwd5'] is not None else f"{p['code']}(S={p['score']},r10={p['r10']:+.1%},f5=N/A)" for p in picks[:5]]))

    # ── Also check: Sprint ACTUAL holdings forward returns ──
    print(f"\n{'='*80}")
    print(f"  Sprint 实际持仓 前向收益")
    print(f"{'='*80}")
    sprint_holdings = {
        '002371': '2026-06-16', '300604': '2026-06-16', '688037': '2026-06-16',
        '603688': '2026-06-16', '002384': '2026-06-16', '000977': '2026-06-22'
    }
    for code, entry_str in sprint_holdings.items():
        entry_date = pd.Timestamp(entry_str)
        f5 = forward_return(code, entry_date, 5, cache)
        f_all = forward_return(code, entry_date, 100, cache)  # to today
        # get forward to latest available date
        df = cache.get(code)
        if df is not None and entry_date in df.index:
            entry_px = float(df.loc[entry_date, 'close'])
            latest = df[df.index > entry_date]
            if len(latest) > 0:
                latest_px = float(latest['close'].iloc[-1])
                total_ret = latest_px / entry_px - 1
                days_held = len(latest)
                print(f"  {code} 入场{entry_str} → 至今{days_held}天: {total_ret:+.2%} (fwd5d={f5:+.2%})" if f5 else f"  {code} 入场{entry_str} → 至今{days_held}天: {total_ret:+.2%}")

    print()

    # ── Key insight ──
    s5m = np.mean(sprint_fwd5)
    m5m = np.mean(mom_fwd5)
    delta = m5m - s5m
    ratio = m5m / s5m if s5m != 0 else float('inf')
    print(f"{'='*80}")
    print(f"  结论")
    print(f"{'='*80}")
    print(f"  Sprint候选 forward 5d均值: {s5m:+.2%}")
    print(f"  纯动量Top50 forward 5d均值:  {m5m:+.2%}")
    print(f"  差距: {delta:+.2%} (动量比Sprint高 {ratio:.1f}x)")
    print()

    if delta > 0.03:
        print(f"  🔴 系统性错配确认: 动量Top50的收益释放速度显著快于Sprint候选池")
        print(f"     Sprint的WINNER Gate + 工厂过滤器在排除高弹性股票")
    elif delta > 0.01:
        print(f"  🟡 轻微错配: Sprint候选略慢于纯动量，差距在可接受范围")
    else:
        print(f"  🟢 无明显错配: Sprint候选生成器与动量选股收益释放速度相近")

    print()


if __name__ == "__main__":
    main()
