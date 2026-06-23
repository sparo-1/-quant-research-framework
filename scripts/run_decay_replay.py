#!/usr/bin/env python3
"""
Post-entry Decay Speed — measure alpha death velocity by regime.

For each sample date:
  1. Classify regime
  2. Score all stocks, identify "selected" candidates (above threshold)
  3. Track forward cumulative return day-by-day for 30 trading days
  4. Compute: decay curve, half-life, plateau point, decay velocity

Key question: how fast does the entry edge die?

Usage:
  python scripts/run_decay_replay.py
  python scripts/run_decay_replay.py --max-stocks 300 --save
"""

import sys, io, json, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.stock_selector import (
    compute_regime_modulation,
    score_trend_continuation,
    score_bottom_reversal,
    classify_state,
)
from src.cache_manager import CacheManager
from src.config import DATA_DIR, OUTPUT_DIR
from loguru import logger


def load_data(max_stocks=500):
    logger.info("Loading data...")
    ind_df = pd.read_csv("data/industry/industry_map.csv", dtype=str)
    ind_df["stock_code"] = ind_df["stock_code"].str.zfill(6)
    industry_map = dict(zip(ind_df["stock_code"], ind_df["industry"]))

    cm = CacheManager(DATA_DIR)
    daily_data = {}
    for f in sorted((DATA_DIR / "daily").rglob("*.parquet")):
        code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
        if code.isdigit() and len(code) == 6 and code not in daily_data and code in industry_map:
            df = cm.read_daily(code)
            if df is not None and not df.empty and len(df) > 200:
                daily_data[code] = df
                if len(daily_data) >= max_stocks:
                    break
    logger.info(f"Loaded {len(daily_data)} stocks")
    return daily_data, industry_map


def get_daily_forward_return(df, entry_idx, days_ahead):
    """Get forward return from entry_idx to entry_idx + days_ahead."""
    close = df["close"]
    if entry_idx + days_ahead >= len(close):
        return None
    entry_price = float(close.iloc[entry_idx])
    exit_price = float(close.iloc[entry_idx + days_ahead])
    return exit_price / entry_price - 1.0


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-stocks", type=int, default=500)
    parser.add_argument("--max-days", type=int, default=30)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    t0_total = time.time()

    daily_data, industry_map = load_data(max_stocks=args.max_stocks)
    all_codes = sorted(daily_data.keys())

    # Sample dates
    dates = sorted({d for df in daily_data.values() for d in df.index})
    dates = [d for d in dates if d >= pd.Timestamp("2019-01-01")]
    sample_dates = dates[::args.step]
    logger.info(f"{len(sample_dates)} sample dates (step={args.step}d)")

    # ── Track forward returns by regime ──
    # decay_tracker[regime][days_ahead] = [returns]
    decay_tracker = defaultdict(lambda: defaultdict(list))
    # Also track: cumulative return path for each trade
    # trade_paths[regime] = [[ret_d1, ret_d2, ..., ret_d30], ...]
    trade_paths = defaultdict(list)

    total_trades = 0
    regime_counts = defaultdict(int)

    for i, date in enumerate(sample_dates):
        # Skip if too close to end (need 30 days forward)
        date_idx_in_master = dates.index(date)
        if date_idx_in_master + args.max_days >= len(dates):
            continue

        regime_mod = compute_regime_modulation(trendiness=0.5)  # default
        rlabel = "未知"

        # ── Classify regime for this date ──
        try:
            # Use all available data up to this date
            active_now = {}
            for code in all_codes:
                df = daily_data[code]
                if date in df.index and df.index.get_loc(date) >= 60:
                    active_now[code] = df

            if len(active_now) >= 50:
                # Compute mean trendiness from active stocks
                trendiness_scores = []
                for code, df in list(active_now.items())[:100]:
                    idx = df.index.get_loc(date)
                    if idx >= 20:
                        ret_20d = float(df["close"].iloc[idx] / df["close"].iloc[idx - 20] - 1)
                        vol_20d = float(df["close"].iloc[idx - 19:idx + 1].pct_change().std())
                        ma20 = float(df["close"].iloc[idx - 19:idx + 1].mean())
                        above_ma = float(df["close"].iloc[idx]) > ma20
                        # Simple trendiness proxy
                        t_score = (0.4 * min(1.0, max(0, ret_20d * 10 + 0.5)) +
                                   0.3 * (1.0 - min(1.0, vol_20d * 4)) +
                                   0.3 * (1.0 if above_ma else 0.0))
                        trendiness_scores.append(t_score)

                avg_t = np.mean(trendiness_scores) if trendiness_scores else 0.5
                regime_mod = compute_regime_modulation(trendiness=avg_t)
        except Exception:
            pass

        rlabel = regime_mod["regime_label"]
        blend = regime_mod["blend_factor"]

        # ── Thresholds ──
        a_thr = 55.0 + int(12 * (1 - blend))
        b_thr = 50.0 + int(12 * (1 - blend))

        # ── Score stocks and select candidates ──
        candidates = []
        for code in all_codes:
            df = daily_data[code]
            if date not in df.index:
                continue
            entry_idx = df.index.get_loc(date)
            if entry_idx < 60:
                continue

            df_latest = df.loc[:date]
            model_type = classify_state(code, df_latest, None)

            if model_type == "trend":
                score, _ = score_trend_continuation(df_latest, regime_mod=regime_mod)
                threshold = a_thr
            else:
                score, _ = score_bottom_reversal(df_latest, regime_mod=regime_mod)
                threshold = b_thr

            if score >= threshold:
                candidates.append((code, entry_idx, score))

        # ── Track forward returns ──
        for code, entry_idx, score in candidates:
            df = daily_data[code]
            path = []
            for d in range(1, args.max_days + 1):
                ret = get_daily_forward_return(df, entry_idx, d)
                if ret is not None:
                    decay_tracker[rlabel][d].append(ret)
                    path.append(ret)
                else:
                    break

            if len(path) >= 10:
                trade_paths[rlabel].append(path)
                total_trades += 1
                regime_counts[rlabel] += 1

        if (i + 1) % 30 == 0:
            logger.info(f"  {i+1}/{len(sample_dates)} [{time.time()-t0_total:.0f}s] "
                       f"trades={total_trades}")

    logger.info(f"Total: {total_trades} trades across {len(sample_dates)} dates")

    # ── Aggregate results ──
    print()
    print("=" * 72)
    print("   Post-Entry Decay Speed — Alpha Death Velocity")
    print(f"   {len(daily_data)} stocks | {len(sample_dates)} dates")
    print(f"   {total_trades} simulated trades | max {args.max_days}d forward")
    print("=" * 72)

    REGIME_ORDER = ["混沌市", "轮动市", "趋势市"]

    print(f"\n  [Trade Count by Regime]")
    for r in REGIME_ORDER:
        print(f"  {r}: {regime_counts.get(r, 0):,} trades")

    # ── Decay curves ──
    print(f"\n  [Cumulative Return Curve]")
    print(f"  {'Day':>4s} ", end="")
    for r in REGIME_ORDER:
        print(f"{r+' Mean':>12s} {r+' Win%':>8s}", end="  ")
    print()
    print("  " + "-" * 65)

    key_days = [1, 3, 5, 10, 15, 20, 25, 30]
    for d in key_days:
        print(f"  {d:>4d} ", end="")
        for r in REGIME_ORDER:
            rets = decay_tracker[r].get(d, [])
            if rets:
                mean_ret = np.mean(rets)
                win_rate = sum(1 for x in rets if x > 0) / len(rets)
                print(f"{mean_ret:>+10.2%}  {win_rate:>7.1%}", end="  ")
            else:
                print(f"{'N/A':>12s}  {'N/A':>7s}", end="  ")
        print()

    # ── Decay velocity ──
    print(f"\n  [Decay Velocity — daily alpha erosion]")
    print(f"  Velocity(d) = (cum_ret[d+5] - cum_ret[d]) / 5")
    print(f"  {'Day':>4s} ", end="")
    for r in REGIME_ORDER:
        print(f"{r+' Vel':>12s}", end="  ")
    print()
    print("  " + "-" * 42)

    for d in [1, 5, 10, 15, 20]:
        if d + 5 > args.max_days:
            break
        print(f"  {d:>4d} ", end="")
        for r in REGIME_ORDER:
            rets_now = decay_tracker[r].get(d, [])
            rets_next = decay_tracker[r].get(d + 5, [])
            if rets_now and rets_next and len(rets_now) > 10:
                vel = (np.mean(rets_next) - np.mean(rets_now)) / 5
                print(f"{vel:>+11.2%}", end="  ")
            else:
                print(f"{'N/A':>12s}", end="  ")
        print()

    # ── Alpha half-life ──
    print(f"\n  [Alpha Half-Life — when cumulative return peaks]")
    for r in REGIME_ORDER:
        cum_means = []
        for d in range(1, args.max_days + 1):
            rets = decay_tracker[r].get(d, [])
            cum_means.append(np.mean(rets) if rets else 0.0)

        if cum_means:
            peak_day = np.argmax(cum_means) + 1
            peak_val = cum_means[peak_day - 1]
            # Find where return first reaches 80% of peak
            threshold_80 = peak_val * 0.8
            plateau_day = peak_day
            for d_idx, val in enumerate(cum_means):
                if val >= threshold_80:
                    plateau_day = d_idx + 1
                    break

            # Decline rate after peak
            post_peak = cum_means[peak_day - 1:]
            if len(post_peak) > 1:
                decay_rate = (post_peak[-1] - post_peak[0]) / len(post_peak)
            else:
                decay_rate = 0.0

            print(f"  {r}: peak={peak_val:+.2%} at day {peak_day}, "
                  f"80% threshold at day {plateau_day}, "
                  f"post-peak decay={decay_rate:+.3%}/day")

    # ── Win rate trajectory ──
    print(f"\n  [Win Rate Trajectory]")
    print(f"  {'Day':>4s} ", end="")
    for r in REGIME_ORDER:
        print(f"{r:>10s}", end="  ")
    print()
    print("  " + "-" * 36)
    for d in key_days:
        print(f"  {d:>4d} ", end="")
        for r in REGIME_ORDER:
            rets = decay_tracker[r].get(d, [])
            if rets:
                wr = sum(1 for x in rets if x > 0) / len(rets)
                print(f"{wr:>9.1%}", end="  ")
            else:
                print(f"{'N/A':>10s}", end="  ")
        print()

    # ── Survival: what fraction of trades are still positive at day d? ──
    print(f"\n  [Positive Survival Rate]")
    print(f"  Fraction of trades that NEVER went negative up to day d.")
    for r in REGIME_ORDER:
        paths = trade_paths.get(r, [])
        if not paths:
            continue
        survival = []
        for d in [1, 5, 10, 15, 20, 25, 30]:
            survived = sum(1 for p in paths
                          if len(p) >= d and all(x >= -0.01 for x in p[:d]))
            survival.append((d, survived / len(paths)))
        rates = "  ".join([f"d{d}:{s:.0%}" for d, s in survival])
        print(f"  {r}: {rates}")

    # ── Optimal holding by regime ──
    print(f"\n  [Optimal Holding Recommendation]")
    print(f"  Based on: peak day × friction survival constraint.")
    print(f"  Friction floor = 10d (from P0-5)")
    print(f"  {'Regime':<8s} {'Peak':>6s} {'80%':>6s} {'Rec':>8s} {'Note':>30s}")
    print(f"  " + "-" * 60)
    for r in REGIME_ORDER:
        cum_means = []
        for d in range(1, args.max_days + 1):
            rets = decay_tracker[r].get(d, [])
            cum_means.append(np.mean(rets) if rets else 0.0)
        if not cum_means:
            continue
        peak_day = np.argmax(cum_means) + 1
        peak_val = cum_means[peak_day - 1]
        plateau_day = next((i+1 for i, v in enumerate(cum_means)
                           if v >= peak_val * 0.8), peak_day)

        # Recommendation: between plateau and peak, but never below friction floor
        rec_min = max(10, plateau_day - 2)
        rec_opt = max(10, int((plateau_day + peak_day) / 2))
        note = ""
        if peak_day <= 5:
            note = "edge dies fast — tight exits"
        elif peak_day <= 12:
            note = "moderate persistence"
        else:
            note = "long-lived alpha — hold through"

        print(f"  {r:<8s} d{peak_day:>4d}  d{plateau_day:>4d}  "
              f"{rec_min:>3d}-{rec_opt:<3d}  {note}")

    # ── Summary line ──
    print(f"\n  {'='*72}")
    print(f"  DECAY SUMMARY")
    total_t = sum(regime_counts.values())
    for r in REGIME_ORDER:
        n = regime_counts.get(r, 0)
        pct = n / max(total_t, 1)
        cum_means = [np.mean(decay_tracker[r].get(d, [0]))
                    for d in range(1, args.max_days + 1)]
        peak = max(cum_means) if cum_means else 0
        peak_d = np.argmax(cum_means) + 1 if cum_means else 0
        final = cum_means[-1] if cum_means else 0
        print(f"  {r}: {n:,} trades ({pct:.0%}) | "
              f"peak={peak:+.2%}@d{peak_d} | final={final:+.2%}@d{args.max_days}")
    print(f"  {'='*72}")
    print()

    # Save
    if args.save:
        out_path = OUTPUT_DIR / "transitions" / "decay_replay.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        summary = {}
        for r in REGIME_ORDER:
            cum_means = []
            cum_medians = []
            win_rates = []
            for d in range(1, args.max_days + 1):
                rets = decay_tracker[r].get(d, [])
                cum_means.append(round(float(np.mean(rets)), 6) if rets else 0)
                cum_medians.append(round(float(np.median(rets)), 6) if rets else 0)
                win_rates.append(round(sum(1 for x in rets if x > 0) / len(rets), 4) if rets else 0)
            summary[r] = {
                "n_trades": regime_counts.get(r, 0),
                "cumulative_mean": cum_means,
                "cumulative_median": cum_medians,
                "win_rate": win_rates,
                "peak_day": int(np.argmax(cum_means) + 1) if cum_means else 0,
                "peak_value": round(max(cum_means), 6) if cum_means else 0,
            }

        json.dump({
            "generated_at": datetime.now().isoformat(),
            "n_stocks": len(daily_data),
            "n_dates": len(sample_dates),
            "total_trades": total_trades,
            "max_days": args.max_days,
            "step": args.step,
            "results": summary,
        }, out_path.open("w", encoding="utf-8"), ensure_ascii=False, indent=2)
        logger.info(f"Saved: {out_path}")

    logger.info(f"Total: {time.time()-t0_total:.0f}s")


if __name__ == "__main__":
    main()
