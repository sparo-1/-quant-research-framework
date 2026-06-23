#!/usr/bin/env python3
"""
P0-5: Friction-Adjusted Transition Replay

Tests whether regime-based alpha survives real-world execution friction:
  - T+1 delay (signal T, execute T+1)
  - Partial fill (80% of target)
  - Liquidity cap (max position ≤ 5% of avg daily volume)
  - Turnover cost (0.15% round-trip)

Output: raw vs friction-adjusted forward returns by regime
"""

import sys, json, time, io
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

from src.regime_classifier import RegimeClassifier
from src.cache_manager import CacheManager
from src.config import DATA_DIR, OUTPUT_DIR
from loguru import logger


# ═══════════════════════════════════════════════════════
# Friction parameters (A-share realistic)
# ═══════════════════════════════════════════════════════

FRICTION = {
    "t_plus_1": True,          # T日信号，T+1执行
    "fill_rate": 0.80,         # 只成交80%
    "liquidity_cap_pct": 0.05,  # 单票≤日成交额5%
    "turnover_cost": 0.0015,   # 单边0.15% (印花税0.1%+佣金0.05%)
    "slippage": 0.001,         # 冲击成本0.1%
}


def make_classifier():
    c = RegimeClassifier.__new__(RegimeClassifier)
    c.lookback_short = 5
    c.lookback_medium = 10
    c.lookback_long = 20
    c.calibrated = True
    c._p85 = 0.5384
    c._p35 = 0.4361
    return c


def apply_friction(
    entry_date_idx: int,
    exit_date_idx: int,
    df: pd.DataFrame,
    daily_turnover: float,
) -> dict:
    """
    Apply real-world friction to a hypothetical trade.

    Returns: {raw_return, friction_return, survived, kill_reason}
    """
    close = df["close"]
    volume = df.get("volume", pd.Series([0] * len(df)))
    amount = df.get("amount", pd.Series([0] * len(df)))

    if entry_date_idx >= len(close) or exit_date_idx >= len(close):
        return None

    # T+1: entry price is NEXT day's close (or open, using close as proxy)
    actual_entry_idx = min(entry_date_idx + 1, len(close) - 1)
    actual_exit_idx = min(exit_date_idx + 1, len(close) - 1)

    if actual_entry_idx >= actual_exit_idx:
        return None

    entry_price = float(close.iloc[actual_entry_idx])
    exit_price = float(close.iloc[actual_exit_idx])
    signal_entry_price = float(close.iloc[entry_date_idx])
    signal_exit_price = float(close.iloc[exit_date_idx])

    # Raw return (no friction, immediate execution)
    raw_return = (signal_exit_price / signal_entry_price - 1)

    # Friction-adjusted return
    fills = FRICTION["fill_rate"]
    cost = FRICTION["turnover_cost"]
    slip = FRICTION["slippage"]

    # Entry: only get fill_rate of desired position, plus cost + slippage
    effective_entry = entry_price * (1 + slip)
    effective_exit = exit_price * (1 - slip)

    friction_return = (
        (effective_exit / effective_entry - 1) * fills
        - cost * 2  # round-trip cost
    )

    # Liquidity check: can we actually trade this size?
    kill_reason = None
    survived = True

    # Avg daily amount over last 20 days
    if amount is not None and len(amount) > 20:
        avg_amount = float(amount.iloc[max(0, entry_date_idx - 20):entry_date_idx].mean())
        cap = avg_amount * FRICTION["liquidity_cap_pct"]
        # Assume 10万 per trade as minimum meaningful position
        min_trade = 100_000
        if cap < min_trade:
            kill_reason = "liquidity_cap"
            survived = False

    # Gap limit check (A-share: daily limit ±10%)
    if abs(raw_return) > 0.095:
        kill_reason = "limit_hit"
        survived = False
        friction_return = min(friction_return, 0.095) if raw_return > 0 else max(friction_return, -0.095)

    return {
        "raw_return": round(raw_return, 4),
        "friction_return": round(friction_return, 4),
        "survived": survived,
        "kill_reason": kill_reason,
        "entry_delay_days": actual_entry_idx - entry_date_idx,
    }


def main():
    t0_total = time.time()

    # Load data
    logger.info("Loading data...")
    ind_df = pd.read_csv("data/industry/industry_map.csv", dtype=str)
    ind_df["stock_code"] = ind_df["stock_code"].str.zfill(6)
    industry_map = dict(zip(ind_df["stock_code"], ind_df["industry"]))

    cm = CacheManager(DATA_DIR)
    daily_data = {}
    daily_root = DATA_DIR / "daily"
    count = 0
    for f in daily_root.rglob("*.parquet"):
        code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
        if code.isdigit() and len(code) == 6 and code not in daily_data and code in industry_map:
            df = cm.read_daily(code)
            if df is not None and not df.empty and len(df) > 120:
                daily_data[code] = df
                count += 1
                if count >= 804:
                    break

    ind_filtered = {c: i for c, i in industry_map.items() if c in daily_data}
    logger.info(f"Loaded {len(daily_data)} stocks, {len(set(ind_filtered.values()))} industries")

    # 5d sampling (best scale from multiscale replay)
    STEP = 5
    HORIZONS = [5, 10, 20]

    classifier = make_classifier()
    dates = sorted({d for df in daily_data.values() for d in df.index})
    dates = [d for d in dates if d >= pd.Timestamp("2019-01-01")]
    sample_dates = dates[::STEP]
    logger.info(f"{len(sample_dates)} sample dates (step={STEP}d)")

    # Classify each date
    regime_seq = []
    logger.info("Classifying regimes...")
    t0 = time.time()
    for i, date in enumerate(sample_dates):
        try:
            result = classifier.classify(daily_data, ind_filtered, date=date)
            regime_seq.append(result.regime)
        except Exception:
            regime_seq.append("混沌市")  # default
        if (i + 1) % 50 == 0:
            logger.info(f"  {i+1}/{len(sample_dates)} [{time.time()-t0:.0f}s]")

    # ── Forward return with friction ──
    logger.info("Computing friction-adjusted returns...")
    results = defaultdict(lambda: defaultdict(list))  # results[regime][horizon] = [trades]

    kill_counts = Counter()
    total_trades = 0

    for i, date in enumerate(sample_dates):
        regime = regime_seq[i]
        if regime not in ("混沌市", "轮动市", "趋势市"):
            continue

        for h in HORIZONS:
            exit_date_idx_approx = i + h // STEP
            if exit_date_idx_approx >= len(sample_dates):
                continue

            # For each stock that has data at this date, simulate a "buy signal"
            for code, df in daily_data.items():
                if date not in df.index:
                    continue
                entry_idx = df.index.get_loc(date)
                exit_date = sample_dates[min(exit_date_idx_approx, len(sample_dates) - 1)]

                # Find nearest actual trading day for exit
                if exit_date not in df.index:
                    # find closest date after
                    future = df.index[df.index >= exit_date]
                    if len(future) == 0:
                        continue
                    exit_date = future[0]

                exit_idx = df.index.get_loc(exit_date)
                if exit_idx <= entry_idx:
                    continue

                # Compute avg daily turnover (amount / total_mv proxy)
                avg_amount = float(df["amount"].iloc[max(0, entry_idx - 20):entry_idx + 1].mean()) if "amount" in df.columns else 1e9

                trade = apply_friction(entry_idx, exit_idx, df, avg_amount)
                if trade is None:
                    continue

                total_trades += 1
                results[regime][h].append(trade)
                if not trade["survived"]:
                    kill_counts[trade["kill_reason"]] += 1

    # ── Aggregate ──
    print()
    print("=" * 70)
    print("   Execution Realism: Friction-Adjusted Replay")
    print(f"   {len(daily_data)} stocks × {len(set(ind_filtered.values()))} industries")
    print(f"   2019-2026 | step={STEP}d | {total_trades:,} simulated trades")
    print("=" * 70)

    print(f"\n  [Friction Parameters]")
    print(f"  T+1 delay: {FRICTION['t_plus_1']}")
    print(f"  Fill rate: {FRICTION['fill_rate']:.0%}")
    print(f"  Turnover cost: {FRICTION['turnover_cost']:.2%} (round-trip: {FRICTION['turnover_cost']*2:.2%})")
    print(f"  Slippage: {FRICTION['slippage']:.2%}")
    print(f"  Liquidity cap: {FRICTION['liquidity_cap_pct']:.0%} of daily volume")

    # Main comparison table
    REGIME_ORDER = ["混沌市", "轮动市", "趋势市"]

    print(f"\n  [Forward Return: Raw vs Friction-Adjusted]")
    for h in HORIZONS:
        print(f"\n  --- Horizon: {h}d ---")
        print(f"  {'Regime':<8s} {'Raw Mean':>8s} {'Raw Win%':>8s} "
              f"{'Fric Mean':>8s} {'Fric Win%':>8s} {'Survival':>8s} {'Trades':>8s}")
        print(f"  " + "-" * 55)

        for regime in REGIME_ORDER:
            trades = results.get(regime, {}).get(h, [])
            if not trades:
                continue

            raw_rets = [t["raw_return"] for t in trades]
            fric_rets = [t["friction_return"] for t in trades]
            survived = [t for t in trades if t["survived"]]
            survival_rate = len(survived) / len(trades) if trades else 0

            raw_mean = np.mean(raw_rets) if raw_rets else 0
            raw_win = sum(1 for r in raw_rets if r > 0) / len(raw_rets) if raw_rets else 0
            fric_mean = np.mean(fric_rets) if fric_rets else 0
            fric_win = sum(1 for r in fric_rets if r > 0) / len(fric_rets) if fric_rets else 0

            print(f"  {regime:<8s} {raw_mean:>+7.2%} {raw_win:>7.1%} "
                  f"{fric_mean:>+7.2%} {fric_win:>7.1%} {survival_rate:>7.1%} {len(trades):>8,}")

    # Alpha decay: how much alpha is lost to friction
    print(f"\n  [Alpha Decay by Regime (5d horizon)]")
    print(f"  {'Regime':<8s} {'Raw α':>8s} {'Fric α':>8s} {'Decay':>8s} {'Realizable':>10s}")
    print(f"  " + "-" * 50)
    for regime in REGIME_ORDER:
        trades = results.get(regime, {}).get(5, [])
        if not trades:
            continue
        raw_mean = np.mean([t["raw_return"] for t in trades])
        fric_mean = np.mean([t["friction_return"] for t in trades])
        decay = raw_mean - fric_mean
        realizable = max(0, fric_mean / raw_mean) if raw_mean > 0 else 0
        print(f"  {regime:<8s} {raw_mean:>+7.2%} {fric_mean:>+7.2%} "
              f"{decay:>7.2%} {realizable:>9.0%}")

    # Kill reasons
    print(f"\n  [Kill Reasons]")
    for reason, count in kill_counts.most_common():
        pct = count / max(total_trades, 1)
        print(f"  {reason}: {count:,} ({pct:.1%})")

    # Friction survival summary
    print(f"\n  [Friction Survival Summary]")
    for regime in REGIME_ORDER:
        trades_5d = results.get(regime, {}).get(5, [])
        if not trades_5d:
            continue
        survived = sum(1 for t in trades_5d if t["survived"])
        rate = survived / len(trades_5d)
        raw_m = np.mean([t["raw_return"] for t in trades_5d if t["survived"]])
        fric_m = np.mean([t["friction_return"] for t in trades_5d if t["survived"]])
        print(f"  {regime}: {rate:.0%} survive, survived-only α: raw={raw_m:+.2%} → fric={fric_m:+.2%}")

    print()
    print("=" * 70)

    # Save
    out_path = OUTPUT_DIR / "transitions" / "friction_replay.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Simplify results for JSON (too many trades to save individually)
    summary = {}
    for regime in REGIME_ORDER:
        summary[regime] = {}
        for h in HORIZONS:
            trades = results.get(regime, {}).get(h, [])
            if not trades:
                continue
            raw_rets = [t["raw_return"] for t in trades]
            fric_rets = [t["friction_return"] for t in trades]
            summary[regime][str(h)] = {
                "n_trades": len(trades),
                "raw_mean": round(float(np.mean(raw_rets)), 4),
                "raw_median": round(float(np.median(raw_rets)), 4),
                "raw_win_rate": round(sum(1 for r in raw_rets if r > 0) / len(raw_rets), 3),
                "fric_mean": round(float(np.mean(fric_rets)), 4),
                "fric_median": round(float(np.median(fric_rets)), 4),
                "fric_win_rate": round(sum(1 for r in fric_rets if r > 0) / len(fric_rets), 3),
                "survival_rate": round(sum(1 for t in trades if t["survived"]) / len(trades), 3),
            }

    json.dump({
        "generated_at": datetime.now().isoformat(),
        "n_stocks": len(daily_data),
        "step": STEP,
        "n_samples": len(sample_dates),
        "total_trades": total_trades,
        "friction_params": FRICTION,
        "results": summary,
        "kill_reasons": dict(kill_counts.most_common()),
    }, out_path.open("w", encoding="utf-8"), ensure_ascii=False, indent=2)

    logger.info(f"Saved: {out_path}")
    logger.info(f"Total: {time.time()-t0_total:.0f}s")


if __name__ == "__main__":
    main()
