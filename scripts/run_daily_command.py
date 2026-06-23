#!/usr/bin/env python3
"""
Daily Command Center v2 — 双账户生产线

账户:
  比赛盘: 初始 9,380,000
  自有盘: 初始 150,000

用法:
  python scripts/run_daily_command.py                  # 完整流程
  python scripts/run_daily_command.py --scan-only      # 只扫描入场
  python scripts/run_daily_command.py --update-only    # 只更新数据

逻辑（与日模拟回测一致）:
  时间梯度止损 + 慢热豁免<180d + Trust Zone D360+ + WINNER门控 + DSM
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
from src.dsm_table import get_p_legend, get_dsm_stats
# Policy Radar 仅做观察层，不接入执行层
# from src.policy_radar import get_policy_scores, compute_policy_bonus
from src.config import DAILY_DIR, DATA_DIR

# ══════════════════════════════════════════════════════════
# 双账户配置
# ══════════════════════════════════════════════════════════
ACCOUNTS = {
    "competition": {
        "name": "比赛盘",
        "capital": 9_380_000,
        "positions_file": "output/positions_competition.json",
    },
    "personal": {
        "name": "自有盘",
        "capital": 150_000,
        "positions_file": "output/positions_personal.json",
    },
}

# ══════════════════════════════════════════════════════════
# 模型参数（生产配置 — 与日模拟/回测v3一致）
# ══════════════════════════════════════════════════════════
MAX_POSITIONS = 10
CORE_PCT = 0.10          # 慢热核心仓位
SATELLITE_PCT = 0.05     # 火箭卫星仓位
CASH_RESERVE = 0.15      # 保留现金比例
COMMISSION = 0.0015
MIN_HOLD_DAYS = 30
MAX_HOLD_DAYS = 540
LOOKBACK_DAYS = 120

STOP_SLOW_BURN, STOP_ROCKET = -0.25, -0.15
STOP_STAGE = {'EXPLOSION': -0.20, 'ACTIVE': -0.15, 'IGNITION': -0.12, 'WARNING': -0.10}
STOP_TIME = {(0, 60): -0.12, (60, 180): -0.18, (180, 9999): -0.25}
TRUST_ZONE_DAYS = 360
SLOW_BURN_PROTECT_DAYS = 180

STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}

PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}

POSITION_STATES = [
    ("Seed", 0, 60), ("Sprout", 60, 120), ("Growth", 120, 180),
    ("Winner", 180, 360), ("Trust", 360, 540), ("Legend", 540, 9999),
]


def get_position_stage(hd):
    for name, lo, hi in POSITION_STATES:
        if lo <= hd < hi: return name
    return "Legend"


def get_stop_threshold(pos):
    hd = pos.get('holding_days', 0)
    is_slow = pos.get('is_slow_burn', False)
    in_trust = pos.get('trust_zone', False)
    if in_trust: return -0.99
    if is_slow and hd < SLOW_BURN_PROTECT_DAYS:
        for (lo, hi), t in STOP_TIME.items():
            if lo <= hd < hi: return t
        return STOP_ROCKET
    for (lo, hi), t in STOP_TIME.items():
        if lo <= hd < hi: return t
    return STOP_ROCKET


def load_positions(filepath):
    path = Path(__file__).parent.parent / filepath
    if path.exists():
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []


def save_positions(filepath, positions):
    path = Path(__file__).parent.parent / filepath
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = []
    for p in positions:
        sp = dict(p)
        if 'entry_date' in sp and hasattr(sp['entry_date'], 'isoformat'):
            pass  # already str
        serializable.append(sp)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(positions, f, ensure_ascii=False, indent=2, default=str)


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
            'vol_60d': v60, 'is_slow_burn': (0.02 <= r30 <= 0.20 and v60 < 0.04)}


def get_factory_stage(ind, month, signals_df):
    if signals_df is None: return "?"
    row = signals_df[(signals_df["ind"] == ind) & (signals_df["month"] == month)]
    return str(row.iloc[0]["signal_stage"]) if len(row) > 0 else "?"


def is_genuine_factory(signals_df, industry, month_str):
    prior = signals_df[(signals_df['ind']==industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE','DEATH'])).sum() >= 2


def fetch_names(codes, sina):
    """Batch fetch stock names via Sina"""
    names = {}
    for i in range(0, len(codes), 60):
        batch = codes[i:i+60]
        try:
            df = sina.fetch_realtime(batch)
            if df is not None and 'name' in df.columns:
                for c in batch:
                    if c in df.index:
                        names[c] = str(df.loc[c, 'name'])
        except Exception:
            continue
    return names


# ══════════════════════════════════════════════════════════
# Step 1-2: 数据更新（保持不变）
# ══════════════════════════════════════════════════════════

def update_daily_prices():
    sina = SinaDirectSource()
    print("[Step 1] Fetching today's quotes...")
    codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    codes.add(code)
    codes = sorted(codes)
    print(f"  {len(codes)} stocks, batching...")
    updated = 0
    for i in range(0, len(codes), 40):
        batch = codes[i:i+40]
        try:
            df = sina.fetch_realtime(batch)
            if df is not None and len(df) > 0:
                for idx, row in df.iterrows():
                    code = str(idx)
                    price = float(row.get('price', 0))
                    if not code or price <= 0: continue
                    prefix = code[:3]
                    fpath = DAILY_DIR / prefix / f"{code}_2026.parquet"
                    today_ts = pd.Timestamp(date.today())
                    # Build row matching existing parquet columns
                    new_row = {
                        'open': float(row.get('open', price)),
                        'high': float(row.get('high', price)),
                        'low': float(row.get('low', price)),
                        'close': price,
                        'volume': float(row.get('volume', 0)),
                        'amount': float(row.get('amount', 0)),
                        'turnover': np.nan,
                    }
                    if fpath.exists():
                        existing = pd.read_parquet(fpath)
                        if "date" in existing.columns:
                            existing["date"] = pd.to_datetime(existing["date"])
                            existing.set_index("date", inplace=True)
                        existing.loc[today_ts] = new_row
                        existing = existing[~existing.index.duplicated(keep="last")]
                        existing.sort_index(inplace=True)
                        existing.to_parquet(fpath)
                    updated += 1
            time.sleep(0.3)
        except Exception as e:
            print(f"  [WARN] batch {i//40+1} failed: {e}")
    print(f"  Updated: {updated} stocks")


def update_factory_signals():
    fp = DATA_DIR.parent / "output" / "factory_signals.parquet"
    if not fp.exists():
        print("[Step 2] Factory signals missing, generating...")
        _run_factory_detect()
        return
    df = pd.read_parquet(fp)
    this_month = pd.Timestamp(date.today()).strftime("%Y-%m")
    if this_month not in df["month"].values:
        print(f"[Step 2] Factory signals missing {this_month}, updating...")
        _run_factory_detect()
    else:
        print("[Step 2] Factory signals up to date")


def _run_factory_detect():
    import subprocess
    result = subprocess.run(
        [sys.executable, "scripts/run_factory_detect.py"],
        capture_output=True, text=True, cwd=Path(__file__).parent.parent
    )
    if result.returncode != 0:
        print(f"  [WARN] Factory detect failed: {result.stderr[-200:]}")
    else:
        print("  Factory signals updated")


# ══════════════════════════════════════════════════════════
# Step 3: 入场扫描（双账户版）
# ══════════════════════════════════════════════════════════

def run_entry_scan(today, top_n=20):
    print(f"\n[Step 3] Full Market Entry Scan — {today.date()}")
    print("=" * 80)

    fp = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(fp) if fp.exists() else None
    im = get_industry_mapping()
    prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")
    sina = SinaDirectSource()

    # Get all available codes
    all_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    all_codes.add(code)

    # ── WINNER gate ──
    lc_path = DATA_DIR / "winner_lifecycle.parquet"
    winner_codes = set()
    if lc_path.exists():
        lc = pd.read_parquet(lc_path)
        lc.index = pd.to_datetime(lc.index)
        recent_w = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
        recent_w = recent_w[(pd.Timestamp(today) - recent_w.index).days >= 14]
        recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
        winner_codes = set(recent_w['code'].unique())
        print(f"  WINNER Gate: {len(winner_codes)} stocks have D10>10% in last 90d")

    # ── Scan candidates ──
    cache = {}
    candidates = []
    for code in sorted(all_codes):
        if code not in winner_codes: continue
        sd = compute_historical_score(code, today, cache)
        if sd is None: continue
        ind = im.get(code, "?")
        fs = get_factory_stage(ind, prev_month, signals_df)
        if fs not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'): continue
        stage_wt = STAGE_WEIGHTS.get(fs, 0.3)
        sd['score'] += stage_wt * 40
        if is_genuine_factory(signals_df, ind, prev_month): sd['score'] += 40
        sd['ind'] = ind; sd['factory_stage'] = fs
        p_legend = get_p_legend(fs, "Seed")
        sd['p_legend'] = p_legend
        candidates.append(sd)

    candidates.sort(key=lambda x: (x["is_slow_burn"], x["score"]), reverse=True)

    # Industry diversity: max 4 per industry, slow-burn first
    ind_count = {}
    picks = []
    for c in candidates:
        ind = c["ind"]
        if ind_count.get(ind, 0) >= 4: continue
        picks.append(c)
        ind_count[ind] = ind_count.get(ind, 0) + 1

    # ── Fetch names for top picks ──
    top_codes = [c['code'] for c in picks[:top_n]]
    names = fetch_names(top_codes, sina)

    # ── Print scan results ──
    print(f"  Candidates: {len(candidates)} -> Industry-diversified Top {min(top_n, len(picks))}")
    print()
    print(f"  {'Code':<8} {'Name':<10} {'Slow':<5} {'Score':<5} {'30d':>8} {'Vol':>6} {'Price':>8} {'Ind':<10} {'Factory':<10} {'P(Legend)':>10}")
    print("  " + "-" * 90)
    slow_n = 0
    for c in picks[:top_n]:
        sl = "Y" if c["is_slow_burn"] else "-"
        if c["is_slow_burn"]: slow_n += 1
        name = names.get(c['code'], '?')
        pl = f"{c['p_legend']:.1%}" if c['p_legend'] else "N/A"
        print(f"  {c['code']:<8} {name:<10} {sl:<5} {c['score']:<5} {c['ret_30d']:>+7.1%}  {c['vol_60d']:>5.1%}  {c['price']:>8.2f}  {c['ind']:<10} {c['factory_stage']:<10} {pl:>10}")
    print("  " + "-" * 90)
    print(f"  Slow-burn: {slow_n} | Rocket: {min(top_n, len(picks)) - slow_n}")

    # ── Buy suggestions per account ──
    # Load existing positions for each account
    for acct_key, acct_cfg in ACCOUNTS.items():
        existing = load_positions(acct_cfg["positions_file"])
        occupied = {p['code'] for p in existing if p.get('shares', 0) > 0}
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
            print(f"    (no new buys — all slots full or no candidates)")

    return picks, names


# ══════════════════════════════════════════════════════════
# Step 4: 持仓诊断（双账户版）
# ══════════════════════════════════════════════════════════

def run_position_diagnosis(today):
    print(f"\n[Step 4] Position Diagnosis — {today.date()}")
    fp = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(fp) if fp.exists() else None
    im = get_industry_mapping()
    prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")
    cache = {}
    sina = SinaDirectSource()

    for acct_key, acct_cfg in ACCOUNTS.items():
        positions = load_positions(acct_cfg["positions_file"])
        if not positions:
            print(f"\n  {acct_cfg['name']}: EMPTY (no positions)")
            continue

        print(f"\n  {'='*80}")
        print(f"  {acct_cfg['name']} — {len(positions)} positions")
        print(f"  {'='*80}")

        total_mv = 0
        for pos in positions:
            code = pos['code']
            df = load_stock_data(code)
            if df is None:
                print(f"    {code}: no data")
                continue
            hist = df[df.index <= today]
            if len(hist) == 0: continue
            close = float(hist["close"].iloc[-1])
            holding_days = (today.date() - pd.Timestamp(pos['entry_date']).date()).days
            cum_return = close / pos['entry_price'] - 1
            mv = pos['shares'] * close
            total_mv += mv

            sd = compute_historical_score(code, today, cache)
            is_slow = sd['is_slow_burn'] if sd else pos.get('is_slow_burn', False)
            ind = im.get(code, "?")
            fs = get_factory_stage(ind, prev_month, signals_df)
            ps = get_position_stage(holding_days)
            if holding_days >= TRUST_ZONE_DAYS:
                pos['trust_zone'] = True

            # Stop threshold
            stop_threshold = get_stop_threshold(pos)
            in_trust = holding_days >= TRUST_ZONE_DAYS
            if in_trust:
                stop_str = "TRUST(closed)"
                exempt = True
            elif is_slow and holding_days < SLOW_BURN_PROTECT_DAYS:
                stop_str = f"{stop_threshold:+.0%}(SLOW EXEMPT)"
                exempt = True
            else:
                stop_str = f"{stop_threshold:+.0%}"
                exempt = False

            pl = get_p_legend(fs, ps)

            # Sell signal
            sell_signal = None
            if cum_return <= stop_threshold and holding_days >= MIN_HOLD_DAYS and not exempt:
                if not in_trust:
                    sell_signal = f"HARD_STOP({stop_threshold:+.0%})"
            if holding_days >= MAX_HOLD_DAYS:
                sell_signal = "MAX_HOLD(540d)"
            if fs in ('DECLINE', 'DEATH') and holding_days >= MIN_HOLD_DAYS:
                sell_signal = f"FACTORY_{fs}"

            label = "SLOW" if is_slow else "ROCKET"
            pl_str = f"P(Legend)={pl:.1%}" if pl else ""
            signal_str = f"  >>> {sell_signal} <<<" if sell_signal else f"  [OK] {pl_str}"
            print(f"    {code} {pos.get('name',''):<10} {label:<6} {ind:<8} {fs:<10} SSM:{ps:<8} {holding_days:>3}d  {cum_return:>+7.1%}  mv={mv:,.0f}  {signal_str}")

        print(f"    ---")
        print(f"    Total MV: {total_mv:,.0f} | Capital: {acct_cfg['capital']:,} | PnL: {total_mv/acct_cfg['capital']-1:+.1%}")


# ══════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Daily Command Center v2")
    parser.add_argument("--scan-only", action="store_true")
    parser.add_argument("--update-only", action="store_true")
    parser.add_argument("--top", type=int, default=20)
    parser.add_argument("--buy", action="store_true", help="Record buys into position file")
    parser.add_argument("--buy-code", type=str, help="Stock code bought")
    parser.add_argument("--buy-shares", type=int, help="Shares bought")
    parser.add_argument("--buy-price", type=float, help="Buy price")
    parser.add_argument("--buy-account", type=str, choices=["competition","personal"])
    parser.add_argument("--buy-is-slow", action="store_true")
    parser.add_argument("--buy-stage", type=str, default="?")
    parser.add_argument("--buy-name", type=str, default="?")
    parser.add_argument("--buy-ind", type=str, default="?")
    parser.add_argument("--sell", action="store_true", help="Remove a sold position")
    parser.add_argument("--sell-code", type=str)
    parser.add_argument("--sell-account", type=str, choices=["competition","personal"])
    args = parser.parse_args()

    today = pd.Timestamp(date.today())
    print(f"\n  DAILY COMMAND CENTER v2 — {today.date()}")
    print("=" * 60)
    for k, v in ACCOUNTS.items():
        pos = load_positions(v["positions_file"])
        print(f"  {v['name']}: capital={v['capital']:,} | positions={len(pos)}")

    # Handle --buy / --sell (position management)
    if args.buy and args.buy_code and args.buy_account:
        positions = load_positions(ACCOUNTS[args.buy_account]["positions_file"])
        positions.append({
            "code": args.buy_code,
            "name": args.buy_name,
            "shares": args.buy_shares,
            "entry_date": str(today.date()),
            "entry_price": args.buy_price,
            "is_slow_burn": args.buy_is_slow,
            "entry_stage": args.buy_stage,
            "ind": args.buy_ind,
        })
        save_positions(ACCOUNTS[args.buy_account]["positions_file"], positions)
        print(f"  [OK] Recorded BUY {args.buy_code} {args.buy_name} {args.buy_shares}sh @ {args.buy_price}")
        return

    if args.sell and args.sell_code and args.sell_account:
        positions = load_positions(ACCOUNTS[args.sell_account]["positions_file"])
        positions = [p for p in positions if p['code'] != args.sell_code]
        save_positions(ACCOUNTS[args.sell_account]["positions_file"], positions)
        print(f"  [OK] Removed {args.sell_code} from {args.sell_account}")
        return

    # Normal workflow
    if not args.scan_only:
        update_daily_prices()
        update_factory_signals()

    if not args.update_only:
        picks, names = run_entry_scan(today, args.top)
        run_position_diagnosis(today)
        print()
        print("=" * 60)
        print("  After buying, record with:")
        print("  python scripts/run_daily_command.py --buy --buy-code CODE --buy-shares N --buy-price P --buy-account [competition|personal] --buy-is-slow --buy-stage STAGE --buy-name 'NAME' --buy-ind IND")
        print("  After selling, record with:")
        print("  python scripts/run_daily_command.py --sell --sell-code CODE --sell-account [competition|personal]")
        print("=" * 60)


if __name__ == "__main__":
    main()
