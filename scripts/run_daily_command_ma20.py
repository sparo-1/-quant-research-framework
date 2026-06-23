#!/usr/bin/env python3
"""
Daily Command Center v2 + MA20硬门槛
与主版本唯一区别：入场必须站上MA20
"""
import sys, os, io, time, json, argparse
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
# Policy Radar 仅做观察层，不接入执行层
# from src.policy_radar import get_policy_scores, compute_policy_bonus

ACCOUNTS = {
    "competition": {"name": "比赛盘", "capital": 9_380_000, "positions_file": "output/positions_competition.json"},
    "personal": {"name": "自有盘", "capital": 150_000, "positions_file": "output/positions_personal.json"},
}

MAX_POSITIONS = 10
CORE_PCT, SATELLITE_PCT = 0.10, 0.05
CASH_RESERVE = 0.15
COMMISSION = 0.0015
LOOKBACK_DAYS = 120

STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}
PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}

POSITION_STATES = [
    ("Seed",0,60),("Sprout",60,120),("Growth",120,180),
    ("Winner",180,360),("Trust",360,540),("Legend",540,9999),
]

# ═══════════════════════════════════════════
# ★ 唯一的改动：入场必须站上MA20
# ═══════════════════════════════════════════
ENTRY_MA20_REQUIRED = True


def load_stock_data(code):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "close" not in df.columns: continue
            cols = ["close"]
            if "volume" in df.columns: cols.append("volume")
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]


def compute_historical_score(code, today, stock_cache):
    if code not in stock_cache:
        stock_cache[code] = load_stock_data(code)
    df = stock_cache.get(code)
    if df is None: return None
    hist = df[df.index <= today]
    if len(hist) < LOOKBACK_DAYS: return None
    close = hist["close"]
    tc = float(close.iloc[-1])
    r30 = (tc / float(close.iloc[-min(31, len(close))]) - 1) if len(close) >= 31 else 0
    r60 = (tc / float(close.iloc[-min(61, len(close))]) - 1) if len(close) >= 61 else 0
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    dr = close.pct_change().dropna()
    v60 = float(dr.tail(60).std())
    vol_trend = 0
    if "volume" in hist.columns:
        vol = hist["volume"]
        v20a = float(vol.tail(20).mean()) if len(vol) >= 20 else float(vol.mean())
        v60a = float(vol.tail(60).mean()) if len(vol) >= 60 else float(vol.mean())
        vol_trend = (v20a / v60a - 1) if v60a > 0 else 0
    score = 0
    if 0.02 <= r30 <= 0.20: score += 30
    elif r30 > 0.40: score -= 20
    elif r30 < -0.10: score -= 10
    if 0.05 <= r60 <= 0.40: score += 20
    elif r60 > 0.80: score -= 15
    if tc > ma20: score += 10
    if tc > ma60: score += 10
    if v60 < 0.025: score += 15
    elif v60 < 0.04: score += 5
    elif v60 > 0.06: score -= 10
    if -0.2 <= vol_trend <= 0.5: score += 5
    elif vol_trend > 1.0: score -= 10
    if code in PRIORITY_CODES: score += 50
    return {'code': code, 'price': tc, 'score': score, 'ret_30d': r30, 'ret_60d': r60,
            'vol_60d': v60, 'is_slow_burn': (0.02 <= r30 <= 0.20 and v60 < 0.04),
            'above_ma20': tc > ma20, 'above_ma60': tc > ma60}


def get_factory_stage(ind, month, signals_df):
    if signals_df is None: return "?"
    row = signals_df[(signals_df["ind"] == ind) & (signals_df["month"] == month)]
    return str(row.iloc[0]["signal_stage"]) if len(row) > 0 else "?"


def is_genuine_factory(signals_df, industry, month_str):
    prior = signals_df[(signals_df['ind'] == industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE', 'DEATH'])).sum() >= 2


def fetch_names(codes, sina):
    names = {}
    for i in range(0, len(codes), 60):
        batch = codes[i:i + 60]
        try:
            df = sina.fetch_realtime(batch)
            if df is not None and 'name' in df.columns:
                for c in batch:
                    if c in df.index:
                        names[c] = str(df.loc[c, 'name'])
        except Exception:
            continue
    return names


def run_entry_scan(today, top_n=20):
    print(f"\n[Step 3] Full Market Entry Scan + MA20 Filter — {today.date()}")
    print("=" * 100)

    fp = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(fp) if fp.exists() else None
    im = get_industry_mapping()
    prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")
    sina = SinaDirectSource()

    all_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    all_codes.add(code)

    lc_path = DATA_DIR / "winner_lifecycle.parquet"
    winner_codes = set()
    if lc_path.exists():
        lc = pd.read_parquet(lc_path)
        lc.index = pd.to_datetime(lc.index)
        recent_w = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
        recent_w = recent_w[(pd.Timestamp(today) - recent_w.index).days >= 14]
        recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
        winner_codes = set(recent_w['code'].unique())
        print(f"  WINNER Gate: {len(winner_codes)} stocks (D10>10% in 90d)")

    cache = {}
    candidates = []
    ma20_rejects = 0
    for code in sorted(all_codes):
        if code not in winner_codes: continue
        sd = compute_historical_score(code, today, cache)
        if sd is None: continue

        # ★ MA20 hard filter
        if ENTRY_MA20_REQUIRED and not sd.get('above_ma20', False):
            ma20_rejects += 1
            continue

        ind = im.get(code, "?")
        fs = get_factory_stage(ind, prev_month, signals_df)
        if fs not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'): continue
        stage_wt = STAGE_WEIGHTS.get(fs, 0.3)
        sd['score'] += stage_wt * 40
        if is_genuine_factory(signals_df, ind, prev_month): sd['score'] += 40
        sd['ind'] = ind; sd['factory_stage'] = fs
        sd['p_legend'] = get_p_legend(fs, "Seed")
        candidates.append(sd)

    if ENTRY_MA20_REQUIRED:
        print(f"  MA20 Filter: rejected {ma20_rejects} stocks below MA20")

    candidates.sort(key=lambda x: (x["is_slow_burn"], x["score"]), reverse=True)

    ind_count = {}; picks = []
    for c in candidates:
        ind = c["ind"]
        if ind_count.get(ind, 0) >= 4: continue
        picks.append(c)
        ind_count[ind] = ind_count.get(ind, 0) + 1

    top_codes = [c['code'] for c in picks[:top_n]]
    names = fetch_names(top_codes, sina)

    print(f"  Candidates: {len(candidates)} -> Industry-diversified Top {min(top_n, len(picks))}")
    print()
    print(f"  {'Code':<8} {'Name':<10} {'Slow':<5} {'Score':<5} {'30d':>8} {'Vol':>6} {'Price':>8} {'Ind':<10} {'Factory':<10} {'P(Legend)':>10}")
    print("  " + "-" * 95)
    slow_n = 0
    for c in picks[:top_n]:
        sl = "Y" if c["is_slow_burn"] else "-"
        if c["is_slow_burn"]: slow_n += 1
        name = names.get(c['code'], '?')
        pl = f"{c['p_legend']:.1%}" if c['p_legend'] else "N/A"
        print(f"  {c['code']:<8} {name:<10} {sl:<5} {c['score']:<5} {c['ret_30d']:>+7.1%}  {c['vol_60d']:>5.1%}  {c['price']:>8.2f}  {c['ind']:<10} {c['factory_stage']:<10} {pl:>10}")
    print("  " + "-" * 95)
    print(f"  Slow-burn: {slow_n} | Rocket: {min(top_n, len(picks)) - slow_n}")

    # Buy suggestions
    for acct_key, acct_cfg in ACCOUNTS.items():
        positions = json.loads(Path(acct_cfg["positions_file"]).read_text(encoding='utf-8')) if Path(acct_cfg["positions_file"]).exists() else []
        occupied = {p['code'] for p in positions if p.get('shares', 0) > 0}
        available_slots = MAX_POSITIONS - len(occupied)
        if available_slots <= 0: continue

        print(f"\n  --- {acct_cfg['name']} (capital={acct_cfg['capital']:,}, {len(occupied)}/{MAX_POSITIONS} occupied, {available_slots} slots) ---")
        buy_count = 0
        for c in picks:
            if c['code'] in occupied: continue
            if buy_count >= available_slots: break
            is_core = c.get('is_slow_burn', False)
            pct = CORE_PCT if is_core else SATELLITE_PCT
            amount = acct_cfg['capital'] * pct
            shares = int(amount / c['price'] / 100) * 100
            if shares < 100: continue
            cost = shares * c['price'] * (1 + COMMISSION)
            name = names.get(c['code'], '?')
            label = "SLOW(CORE)" if is_core else "ROCKET(SAT)"
            print(f"    BUY {c['code']} {name:<10} {label:<14} {shares} shares @ {c['price']:.2f} = {cost:,.0f}  [{c['factory_stage']} s={c['score']}]")
            buy_count += 1
        if buy_count == 0:
            print(f"    (no new buys)")

    return picks, names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--top", type=int, default=20)
    args = parser.parse_args()
    today = pd.Timestamp(date.today())
    print(f"\n  DAILY COMMAND v2 + MA20 FILTER — {today.date()}")
    print("=" * 60)
    for k, v in ACCOUNTS.items():
        pf = Path(v["positions_file"])
        pos = json.loads(pf.read_text(encoding='utf-8')) if pf.exists() else []
        print(f"  {v['name']}: capital={v['capital']:,} | positions={len(pos)}")
    run_entry_scan(today, args.top)


if __name__ == "__main__":
    main()
