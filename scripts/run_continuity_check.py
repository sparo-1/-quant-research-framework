#!/usr/bin/env python3
"""
Portfolio Continuity Diagnostics — topology stability under regime morphing.

Measures:
  1. marginal replacement velocity — how many stocks swap per 0.05 trendiness change
  2. overlap persistence — Top-N Jaccard between adjacent trendiness levels
  3. rank elasticity — mean rank change per stock across morphing sweep
  4. candidate half-life — how many trendiness steps a stock survives in Top-N
  5. decision boundary density — fraction of stocks within 3pts of threshold

Core question: does continuous morphing produce continuous portfolios,
or does it cause discrete churn at ranking boundaries?

Usage:
  python scripts/run_continuity_check.py
  python scripts/run_continuity_check.py --step 0.02 --top-n 30
"""

import sys, io, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict, Counter
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.stock_selector import (
    compute_regime_modulation,
    compute_policy_inertia,
    score_trend_continuation,
    score_bottom_reversal,
    classify_state,
)
from src.cache_manager import CacheManager
from src.config import DATA_DIR, OUTPUT_DIR
from loguru import logger


def load_data(max_stocks: int = 200):
    """Load daily data with industry mapping."""
    logger.info("Loading data...")
    ind_df = pd.read_csv("data/industry/industry_map.csv", dtype=str)
    ind_df["stock_code"] = ind_df["stock_code"].str.zfill(6)
    industry_map = dict(zip(ind_df["stock_code"], ind_df["industry"]))

    cm = CacheManager(DATA_DIR)
    daily_data = {}
    daily_root = DATA_DIR / "daily"
    count = 0
    for f in sorted(daily_root.rglob("*.parquet")):
        code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
        if code.isdigit() and len(code) == 6 and code not in daily_data and code in industry_map:
            df = cm.read_daily(code)
            if df is not None and not df.empty and len(df) > 120:
                daily_data[code] = df
                count += 1
                if count >= max_stocks:
                    break
    logger.info(f"Loaded {len(daily_data)} stocks")
    return daily_data, industry_map


def score_one_stock(code, df, latest, regime_mod, model_a_thr, model_b_thr):
    """Score a single stock with the given regime modulation."""
    if latest not in df.index:
        return None
    df_latest = df.loc[:latest]
    model_type = classify_state(code, df_latest, None)

    if model_type == "trend":
        score, details = score_trend_continuation(df_latest, regime_mod=regime_mod)
        threshold = model_a_thr
    else:
        score, details = score_bottom_reversal(df_latest, regime_mod=regime_mod)
        threshold = model_b_thr

    return {
        "code": code,
        "score": round(score, 1),
        "model": model_type,
        "above_threshold": score >= threshold,
        "anti_fragile": details.get("anti_fragile", {}),
        "trend_quality": details.get("trend_quality", 0),
    }


def run_sweep(
    daily_data,
    industry_map,
    trendiness_levels,
    top_n=30,
    base_a_thr=55.0,
    base_b_thr=50.0,
    inertia_sim=False,
):
    """
    Run selection across a sweep of trendiness values.

    Returns: dict mapping trendiness -> list of top-N candidates (code, score, rank)
    """
    dates = sorted({d for df in daily_data.values() for d in df.index})
    latest = max(dates)
    logger.info(f"Latest date: {latest.date()}")

    results = {}
    all_codes = sorted(daily_data.keys())
    # Policy inertia simulation: track consecutive top-N appearances
    persistence_tracker = {code: 0 for code in all_codes}
    prev_top_codes = set()

    for t_val in trendiness_levels:
        t0 = time.time()
        regime_mod = compute_regime_modulation(trendiness=t_val)
        blend = regime_mod["blend_factor"]

        # Blend-based threshold adjustment (mirrors select_stocks logic)
        a_thr = base_a_thr + int(12 * (1 - blend))
        b_thr = base_b_thr + int(12 * (1 - blend))

        # Score all stocks
        scored = []
        for code in all_codes:
            s = score_one_stock(code, daily_data[code], latest, regime_mod,
                               a_thr, b_thr)
            if s is not None:
                # ── Policy Inertia simulation ──
                if inertia_sim and persistence_tracker.get(code, 0) > 0:
                    thr = a_thr if s["model"] == "trend" else b_thr
                    bonus = compute_policy_inertia(
                        s["score"], thr, persistence_days=persistence_tracker[code]
                    )
                    if bonus > 0:
                        s["score"] = round(s["score"] + bonus, 1)
                        s["inertia_bonus"] = bonus
                scored.append(s)

        # Sort by score descending
        scored.sort(key=lambda x: x["score"], reverse=True)

        # Top-N with industry diversification (simple: max 5 per industry)
        top_candidates = []
        ind_counts = Counter()
        for s in scored:
            ind = industry_map.get(s["code"], "unknown")
            if ind_counts[ind] < 5:
                s["rank"] = len(top_candidates) + 1
                top_candidates.append(s)
                ind_counts[ind] += 1
                if len(top_candidates) >= top_n:
                    break

        results[t_val] = {
            "blend": blend,
            "rlabel": regime_mod["regime_label"],
            "top_n": top_candidates,
            "all_scored": scored,
            "a_thr": a_thr,
            "b_thr": b_thr,
        }

        # ── Update persistence tracker ──
        if inertia_sim:
            current_top = {c["code"] for c in top_candidates}
            for code in all_codes:
                if code in current_top:
                    persistence_tracker[code] = persistence_tracker.get(code, 0) + 1
                else:
                    persistence_tracker[code] = 0
            prev_top_codes = current_top

        elapsed = time.time() - t0
        above = sum(1 for s in scored if s["above_threshold"])
        avg_score = np.mean([s["score"] for s in top_candidates]) if top_candidates else 0
        logger.info(
            f"  t={t_val:.2f} blend={blend:.3f} [{regime_mod['regime_label']}] "
            f"scored={len(scored)} above_thr={above} top_avg={avg_score:.1f} "
            f"({elapsed:.1f}s)"
        )

    return results


def compute_metrics(results, trendiness_levels, top_n=30):
    """Compute all continuity metrics from sweep results."""
    metrics = {}

    # ── 1. Overlap persistence: Jaccard between adjacent levels ──
    overlaps = []
    for i in range(len(trendiness_levels) - 1):
        t_a = trendiness_levels[i]
        t_b = trendiness_levels[i + 1]
        codes_a = {c["code"] for c in results[t_a]["top_n"]}
        codes_b = {c["code"] for c in results[t_b]["top_n"]}
        if codes_a and codes_b:
            jaccard = len(codes_a & codes_b) / len(codes_a | codes_b)
            overlaps.append({
                "t_from": t_a, "t_to": t_b,
                "overlap_count": len(codes_a & codes_b),
                "jaccard": round(jaccard, 4),
                "replaced": len(codes_b - codes_a),
                "entered": len(codes_b - codes_a),
                "exited": len(codes_a - codes_b),
            })

    metrics["overlap_series"] = overlaps
    metrics["mean_jaccard"] = round(np.mean([o["jaccard"] for o in overlaps]), 4) if overlaps else 0
    metrics["min_jaccard"] = round(min(o["jaccard"] for o in overlaps), 4) if overlaps else 0

    # ── 2. Marginal replacement velocity ──
    # How many stocks replaced per 0.05 trendiness change
    replacements = []
    for i in range(len(trendiness_levels) - 1):
        t_a = trendiness_levels[i]
        t_b = trendiness_levels[i + 1]
        dt = t_b - t_a
        codes_a = {c["code"] for c in results[t_a]["top_n"]}
        codes_b = {c["code"] for c in results[t_b]["top_n"]}
        n_replaced = len(codes_b - codes_a)
        # Normalize to "per 0.05"
        velocity = n_replaced / (dt / 0.05) if dt > 0 else 0
        replacements.append({
            "t_from": t_a, "t_to": t_b,
            "replaced": n_replaced,
            "velocity_per_005": round(velocity, 1),
        })

    metrics["replacement_series"] = replacements
    metrics["mean_replacement_velocity"] = round(
        np.mean([r["velocity_per_005"] for r in replacements]), 1
    ) if replacements else 0
    metrics["max_replacement_velocity"] = round(
        max(r["velocity_per_005"] for r in replacements), 1
    ) if replacements else 0

    # ── 3. Rank elasticity ──
    # Mean absolute rank change per stock across two extreme regime states
    if len(trendiness_levels) >= 2:
        t_lo = trendiness_levels[0]
        t_hi = trendiness_levels[-1]
        ranks_lo = {c["code"]: c["rank"] for c in results[t_lo]["top_n"]}
        ranks_hi = {c["code"]: c["rank"] for c in results[t_hi]["top_n"]}
        all_codes = set(ranks_lo.keys()) | set(ranks_hi.keys())
        rank_changes = []
        for code in all_codes:
            r_lo = ranks_lo.get(code, top_n + 5)  # not in list = worse than last
            r_hi = ranks_hi.get(code, top_n + 5)
            rank_changes.append(abs(r_lo - r_hi))
        metrics["rank_elasticity"] = {
            "mean_abs_rank_change": round(np.mean(rank_changes), 1),
            "median_abs_rank_change": round(np.median(rank_changes), 1),
            "max_abs_rank_change": round(max(rank_changes), 1),
            "extreme_t_range": f"{t_lo} -> {t_hi}",
        }

    # ── 5. Decision boundary density ──
    # Fraction of ALL scored stocks within 3 points of their threshold
    boundary_stocks = []
    for t_val in trendiness_levels:
        scored = results[t_val]["all_scored"]
        a_thr = results[t_val]["a_thr"]
        b_thr = results[t_val]["b_thr"]
        near = 0
        for s in scored:
            thr = a_thr if s["model"] == "trend" else b_thr
            if abs(s["score"] - thr) < 3.0:
                near += 1
        density = near / len(scored) if scored else 0
        boundary_stocks.append({
            "trendiness": t_val,
            "boundary_count": near,
            "total_scored": len(scored),
            "density": round(density, 4),
        })

    metrics["boundary_series"] = boundary_stocks
    metrics["mean_boundary_density"] = round(
        np.mean([b["density"] for b in boundary_stocks]), 4
    ) if boundary_stocks else 0

    return metrics


def compute_half_lives(results, trendiness_levels, top_n=30):
    """Compute candidate half-life: consecutive steps each stock survives."""
    stock_steps = defaultdict(list)
    for t_val in trendiness_levels:
        codes_in_top = {c["code"] for c in results[t_val]["top_n"]}
        for code in codes_in_top:
            stock_steps[code].append(t_val)

    half_lives = {}
    for code, steps in stock_steps.items():
        # Count longest consecutive run
        steps_sorted = sorted(steps)
        max_run = 1
        current_run = 1
        for i in range(1, len(steps_sorted)):
            if steps_sorted[i] - steps_sorted[i-1] <= (
                trendiness_levels[1] - trendiness_levels[0] + 0.001
            ):
                current_run += 1
            else:
                max_run = max(max_run, current_run)
                current_run = 1
        max_run = max(max_run, current_run)
        half_lives[code] = max_run

    return half_lives


def print_report(metrics, trendiness_levels, results, half_lives, top_n=30):
    """Print formatted continuity report."""
    print()
    print("=" * 72)
    print("   Portfolio Continuity Diagnostics")
    print(f"   Adaptive Morphing Topology Stability")
    print("=" * 72)

    # Overview
    t_range = f"{trendiness_levels[0]:.2f} -> {trendiness_levels[-1]:.2f}"
    n_levels = len(trendiness_levels)
    print(f"\n  Trendiness range: {t_range} ({n_levels} levels)")
    print(f"  Top-N: {top_n}")

    # ── 1. Overlap persistence ──
    print(f"\n  [1] Overlap Persistence (Jaccard between adjacent levels)")
    print(f"  {'From':>6s} {'To':>6s} {'Overlap':>8s} {'Jaccard':>8s} {'Replaced':>8s}")
    print(f"  " + "-" * 42)
    for o in metrics["overlap_series"]:
        marker = " !" if o["jaccard"] < 0.6 else ""
        print(f"  {o['t_from']:>5.2f} -> {o['t_to']:>4.2f}  "
              f"{o['overlap_count']:>5d}/{top_n:<3d}  {o['jaccard']:>7.1%}   "
              f"{o['replaced']:>5d}{marker}")
    print(f"  Mean Jaccard: {metrics['mean_jaccard']:.1%}  "
          f"Min Jaccard: {metrics['min_jaccard']:.1%}")

    # Health assessment
    mean_j = metrics["mean_jaccard"]
    min_j = metrics["min_jaccard"]
    if mean_j > 0.7 and min_j > 0.5:
        health = "HEALTHY — portfolio transitions smoothly"
    elif mean_j > 0.5:
        health = "MODERATE — some churn, monitor boundary density"
    else:
        health = "UNSTABLE — large portfolio swings, needs ranking inertia"
    print(f"  Assessment: {health}")

    # ── 2. Marginal replacement velocity ──
    print(f"\n  [2] Marginal Replacement Velocity (replacements per Δt=0.05)")
    print(f"  {'From':>6s} {'To':>6s} {'Replaced':>8s} {'Velocity':>10s}")
    print(f"  " + "-" * 34)
    for r in metrics["replacement_series"]:
        print(f"  {r['t_from']:>5.2f} -> {r['t_to']:>4.2f}  "
              f"{r['replaced']:>5d}     {r['velocity_per_005']:>6.1f}/0.05")
    print(f"  Mean velocity: {metrics['mean_replacement_velocity']:.1f} stocks/0.05  "
          f"Max: {metrics['max_replacement_velocity']:.1f}")

    # ── 3. Rank elasticity ──
    if "rank_elasticity" in metrics:
        re_ = metrics["rank_elasticity"]
        print(f"\n  [3] Rank Elasticity (extreme regime: {re_['extreme_t_range']})")
        print(f"  Mean |Δrank|: {re_['mean_abs_rank_change']:.1f}")
        print(f"  Median |Δrank|: {re_['median_abs_rank_change']:.1f}")
        print(f"  Max |Δrank|: {re_['max_abs_rank_change']:.1f}")
        if re_["mean_abs_rank_change"] < top_n * 0.2:
            print(f"  Assessment: STABLE — ranking topology preserved")
        elif re_["mean_abs_rank_change"] < top_n * 0.4:
            print(f"  Assessment: MODERATE — significant reordering")
        else:
            print(f"  Assessment: ELASTIC — ranking fundamentally changes")

    # ── 4. Candidate half-life ──
    print(f"\n  [4] Candidate Half-Life (consecutive steps in Top-{top_n})")
    if half_lives:
        hl_values = sorted(half_lives.values(), reverse=True)
        print(f"  Max: {max(hl_values)} steps  "
              f"Mean: {np.mean(hl_values):.1f}  "
              f"Median: {np.median(hl_values):.1f}  "
              f"Min: {min(hl_values)}")
        # Distribution
        bins = defaultdict(int)
        for hl in hl_values:
            if hl >= n_levels * 0.8:
                bins["stable (>=80%)"] += 1
            elif hl >= n_levels * 0.5:
                bins["persistent (50-80%)"] += 1
            elif hl >= n_levels * 0.3:
                bins["transient (30-50%)"] += 1
            else:
                bins["ephemeral (<30%)"] += 1
        print(f"  Distribution:")
        for label in ["stable (>=80%)", "persistent (50-80%)",
                       "transient (30-50%)", "ephemeral (<30%)"]:
            count = bins.get(label, 0)
            pct = count / len(hl_values) * 100 if hl_values else 0
            print(f"    {label}: {count} ({pct:.0f}%)")

    # ── 5. Decision boundary density ──
    print(f"\n  [5] Decision Boundary Density (stocks within 3pts of threshold)")
    print(f"  {'Trendiness':>10s} {'Boundary':>8s} {'Total':>8s} {'Density':>8s}")
    print(f"  " + "-" * 38)
    for b in metrics["boundary_series"]:
        marker = " !" if b["density"] > 0.15 else ""
        print(f"  {b['trendiness']:>8.2f}   {b['boundary_count']:>5d}    "
              f"{b['total_scored']:>5d}   {b['density']:>7.1%}{marker}")
    mean_bd = metrics["mean_boundary_density"]
    print(f"  Mean boundary density: {mean_bd:.1%}")
    if mean_bd > 0.15:
        print(f"  WARNING: High boundary density -> ranking instability risk")
    elif mean_bd > 0.08:
        print(f"  OK: Moderate boundary density")
    else:
        print(f"  GOOD: Low boundary density -> clean separation")

    # ── Summary ──
    print(f"\n  " + "=" * 72)
    print(f"  CONTINUITY SUMMARY")
    print(f"  Overlap: {metrics['mean_jaccard']:.1%} mean Jaccard")
    print(f"  Velocity: {metrics['mean_replacement_velocity']:.1f} stocks/0.05")
    if "rank_elasticity" in metrics:
        print(f"  Elasticity: {metrics['rank_elasticity']['mean_abs_rank_change']:.1f} mean |Δrank|")
    print(f"  Half-life: {np.mean(list(half_lives.values())):.1f} mean steps" if half_lives else "")
    print(f"  Boundary: {metrics['mean_boundary_density']:.1%} density")
    print(f"  Assessment: {health}")
    print("=" * 72)
    print()


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Portfolio Continuity Diagnostics")
    parser.add_argument("--step", type=float, default=0.05,
                       help="Trendiness step size (default: 0.05)")
    parser.add_argument("--top-n", type=int, default=30,
                       help="Top N candidates (default: 30)")
    parser.add_argument("--max-stocks", type=int, default=200,
                       help="Max stocks to load (default: 200)")
    parser.add_argument("--save", action="store_true",
                       help="Save detailed JSON report")
    parser.add_argument("--inertia", action="store_true",
                       help="Simulate policy inertia (persistence bonus)")
    args = parser.parse_args()

    t0_total = time.time()

    # Load
    daily_data, industry_map = load_data(max_stocks=args.max_stocks)

    # Sweep
    trendiness_levels = [round(x, 3) for x in np.arange(0.0, 1.01, args.step)]
    logger.info(f"Sweeping {len(trendiness_levels)} trendiness levels "
                f"({trendiness_levels[0]:.2f} -> {trendiness_levels[-1]:.2f})")

    results = run_sweep(
        daily_data, industry_map, trendiness_levels,
        top_n=args.top_n,
        inertia_sim=args.inertia,
    )

    # Metrics
    metrics = compute_metrics(results, trendiness_levels, top_n=args.top_n)
    half_lives = compute_half_lives(results, trendiness_levels, top_n=args.top_n)

    # Report
    print_report(metrics, trendiness_levels, results, half_lives, top_n=args.top_n)

    # Save
    if args.save:
        out_path = OUTPUT_DIR / "transitions" / "continuity_check.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        # Simplify for JSON
        json_results = {}
        for t_val, r in results.items():
            json_results[str(t_val)] = {
                "blend": r["blend"],
                "regime_label": r["rlabel"],
                "top_codes": [c["code"] for c in r["top_n"]],
                "top_scores": [c["score"] for c in r["top_n"]],
            }

        json.dump({
            "generated_at": datetime.now().isoformat(),
            "n_stocks": len(daily_data),
            "top_n": args.top_n,
            "trendiness_range": [trendiness_levels[0], trendiness_levels[-1]],
            "n_levels": len(trendiness_levels),
            "metrics": {
                "mean_jaccard": metrics["mean_jaccard"],
                "min_jaccard": metrics["min_jaccard"],
                "mean_replacement_velocity": metrics["mean_replacement_velocity"],
                "max_replacement_velocity": metrics["max_replacement_velocity"],
                "rank_elasticity": metrics.get("rank_elasticity", {}),
                "mean_boundary_density": metrics["mean_boundary_density"],
                "half_life_mean": float(np.mean(list(half_lives.values()))) if half_lives else 0,
                "half_life_median": float(np.median(list(half_lives.values()))) if half_lives else 0,
            },
            "overlap_series": metrics["overlap_series"],
            "replacement_series": metrics["replacement_series"],
            "boundary_series": metrics["boundary_series"],
            "results": json_results,
        }, out_path.open("w", encoding="utf-8"), ensure_ascii=False, indent=2)
        logger.info(f"Saved: {out_path}")

    logger.info(f"Total: {time.time()-t0_total:.0f}s")


if __name__ == "__main__":
    main()
