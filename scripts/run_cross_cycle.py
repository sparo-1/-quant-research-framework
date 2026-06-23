#!/usr/bin/env python3
"""
Cross-cycle Validation — verify architecture stability across market regimes.

Three sub-periods:
  1. 2019-2021: 抱团牛市 (group-buying bull)
  2. 2022-2023: 崩塌 + 轮动 (collapse + rotation)
  3. 2024-2026: AI主线 (AI theme)

For each period, compute:
  - Survival curve S(t), hazard shape
  - Decay profile (cumulative return by day)
  - Regime distribution
  - Quick-death rate vs survival rate
  - Survivor vs quick-death pre-entry characteristics

Then flag any period where patterns DIVERGE from aggregate.

Usage:
  python scripts/run_cross_cycle.py --max-stocks 200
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
    _score_anti_fragile,
)
from src.cache_manager import CacheManager
from src.config import DATA_DIR, OUTPUT_DIR
from loguru import logger

PERIODS = {
    "2019-2021 抱团": ("2019-01-01", "2021-12-31"),
    "2022-2023 崩塌": ("2022-01-01", "2023-12-31"),
    "2024-2026 AI":  ("2024-01-01", "2026-12-31"),
}

DEATH_THRESHOLD = -0.02
MAX_DAYS = 30
STEP = 5


def load_data(max_stocks=400):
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


def analyze_period(daily_data, industry_map, all_codes, start_date, end_date, label):
    """Run full survival + decay analysis for a date range."""
    dates = sorted({d for df in daily_data.values() for d in df.index})
    dates = [d for d in dates
             if pd.Timestamp(start_date) <= d <= pd.Timestamp(end_date)]
    if len(dates) < 60:
        logger.warning(f"{label}: only {len(dates)} dates, skipping")
        return None

    sample_dates = dates[::STEP]
    logger.info(f"{label}: {len(dates)} dates, {len(sample_dates)} samples")

    trades = []
    regime_dist = defaultdict(int)

    for i, date in enumerate(sample_dates):
        date_idx_master = dates.index(date)
        if date_idx_master + MAX_DAYS >= len(dates):
            continue

        # Regime classification
        regime_mod = compute_regime_modulation(trendiness=0.5)
        try:
            trendiness_scores = []
            for code in list(all_codes)[:100]:
                df = daily_data[code]
                if date not in df.index:
                    continue
                idx = df.index.get_loc(date)
                if idx < 20:
                    continue
                ret_20d = float(df["close"].iloc[idx] / df["close"].iloc[idx - 20] - 1)
                vol_20d = float(df["close"].iloc[idx - 19:idx + 1].pct_change().std())
                ma20 = float(df["close"].iloc[idx - 19:idx + 1].mean())
                above_ma = float(df["close"].iloc[idx]) > ma20
                t_score = (0.4 * min(1.0, max(0, ret_20d * 10 + 0.5)) +
                           0.3 * (1.0 - min(1.0, vol_20d * 4)) +
                           0.3 * (1.0 if above_ma else 0.0))
                trendiness_scores.append(t_score)
            if trendiness_scores:
                regime_mod = compute_regime_modulation(trendiness=np.mean(trendiness_scores))
        except Exception:
            pass

        rlabel = regime_mod["regime_label"]
        blend = regime_mod["blend_factor"]
        regime_dist[rlabel] += 1

        a_thr = 55.0 + int(12 * (1 - blend))
        b_thr = 50.0 + int(12 * (1 - blend))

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
                score, details = score_trend_continuation(df_latest, regime_mod=regime_mod)
                threshold = a_thr
            else:
                score, details = score_bottom_reversal(df_latest, regime_mod=regime_mod)
                threshold = b_thr

            if score < threshold:
                continue

            close = df["close"]
            entry_price = float(close.iloc[entry_idx])
            cum_rets = []
            death_day = None
            peak = entry_price
            max_dd = 0.0

            for d in range(1, MAX_DAYS + 1):
                if entry_idx + d >= len(close):
                    break
                price_d = float(close.iloc[entry_idx + d])
                cum_ret = price_d / entry_price - 1
                cum_rets.append(round(cum_ret, 6))
                if price_d > peak:
                    peak = price_d
                dd = price_d / peak - 1
                if dd < max_dd:
                    max_dd = dd
                if death_day is None and cum_ret < DEATH_THRESHOLD:
                    death_day = d

            if len(cum_rets) >= 10:
                trades.append({
                    "regime": rlabel,
                    "entry_score": round(score, 1),
                    "trend_quality": round(details.get("trend_quality", 0), 1),
                    "death_day": death_day,
                    "max_dd": round(max_dd, 4),
                    "survived_30d": death_day is None,
                    "final_cum": round(cum_rets[-1], 4),
                    "cum_rets": cum_rets,
                })

    if not trades:
        return None

    # Compute metrics
    n = len(trades)
    surv_rate = sum(1 for t in trades if t["survived_30d"]) / n
    quick_rate = sum(1 for t in trades if t["death_day"] is not None and t["death_day"] <= 5) / n
    mean_death = np.mean([t["death_day"] for t in trades if t["death_day"] is not None])

    # Hazard shape
    early_d = sum(1 for t in trades if t["death_day"] is not None and t["death_day"] <= 5)
    late_at_risk = sum(1 for t in trades if t["death_day"] is None or t["death_day"] > 15)
    late_d = sum(1 for t in trades if t["death_day"] is not None and 15 < t["death_day"] <= 25)
    h_early = early_d / n
    h_late = late_d / max(late_at_risk, 1)

    if h_early > h_late * 1.5:
        hazard_shape = "burn-in"
    elif h_late > h_early * 1.5:
        hazard_shape = "wear-out"
    else:
        hazard_shape = "flat"

    # Cumulative returns
    cum_by_day = {}
    for d in [5, 10, 15, 20, 25, 30]:
        rets = [t["cum_rets"][d-1] for t in trades if len(t["cum_rets"]) >= d]
        cum_by_day[d] = float(np.mean(rets)) if rets else 0

    # Survivor vs quick-death characteristics
    survivors = [t for t in trades if t["survived_30d"]]
    quick = [t for t in trades if t["death_day"] is not None and t["death_day"] <= 5]
    surv_maxdd = float(np.mean([abs(t["max_dd"]) for t in survivors])) if survivors else 0
    quick_maxdd = float(np.mean([abs(t["max_dd"]) for t in quick])) if quick else 0
    dd_ratio = surv_maxdd / quick_maxdd if quick_maxdd > 0 else 1.0

    return {
        "label": label,
        "n_trades": n,
        "survival_rate": round(surv_rate, 4),
        "quick_death_rate": round(quick_rate, 4),
        "mean_death_day": round(mean_death, 1),
        "hazard_shape": hazard_shape,
        "h_early": round(h_early, 4),
        "h_late": round(h_late, 4),
        "cum_by_day": cum_by_day,
        "dd_ratio": round(dd_ratio, 3),
        "regime_dist": dict(regime_dist),
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-stocks", type=int, default=200)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    daily_data, industry_map = load_data(max_stocks=args.max_stocks)
    all_codes = sorted(daily_data.keys())

    results = {}
    for label, (start, end) in PERIODS.items():
        r = analyze_period(daily_data, industry_map, all_codes, start, end, label)
        if r:
            results[label] = r
            logger.info(f"  {label}: {r['n_trades']:,} trades | "
                       f"surv={r['survival_rate']:.0%} quick={r['quick_death_rate']:.0%} "
                       f"hazard={r['hazard_shape']}")

    # ═══════════════════════════════════════════════════
    # Cross-cycle comparison report
    # ═══════════════════════════════════════════════════
    print()
    print("=" * 78)
    print("   Cross-cycle Validation — Architecture Stability")
    print(f"   {len(daily_data)} stocks | {len(results)} sub-periods")
    print("=" * 78)

    # 1. Survival & Death Rates
    print(f"\n  [1] Survival & Death Consistency")
    print(f"  {'Period':<20s} {'Trades':>8s} {'Surv30':>8s} {'QuickDie':>8s} "
          f"{'MeanDeath':>10s} {'Hazard':>10s} {'DD Ratio':>8s}")
    print("  " + "-" * 76)
    agg_surv = []
    agg_quick = []
    for label in PERIODS:
        r = results.get(label)
        if not r:
            continue
        agg_surv.append(r["survival_rate"])
        agg_quick.append(r["quick_death_rate"])
        print(f"  {label:<20s} {r['n_trades']:>7,} "
              f"{r['survival_rate']:>7.1%} {r['quick_death_rate']:>7.1%} "
              f"{r['mean_death_day']:>8.0f}d {r['hazard_shape']:>10s} "
              f"{r['dd_ratio']:>7.2f}x")
    if agg_surv:
        print(f"  {'Stability':<20s} "
              f"{'σ=' + str(round(np.std(agg_surv)*100,1)) + '%':>15s} "
              f"{'σ=' + str(round(np.std(agg_quick)*100,1)) + '%':>15s}")

    # 2. Cumulative return trajectory by period
    print(f"\n  [2] Cumulative Return Trajectory")
    print(f"  {'Day':>4s} ", end="")
    for label in PERIODS:
        print(f"{label:>16s}", end="  ")
    print()
    print("  " + "-" * 58)
    for d in [5, 10, 15, 20, 25, 30]:
        print(f"  {d:>4d} ", end="")
        for label in PERIODS:
            r = results.get(label)
            if r:
                cum = r["cum_by_day"].get(d, 0)
                print(f"{cum:>+15.2%}", end="  ")
            else:
                print(f"{'N/A':>16s}", end="  ")
        print()

    # 3. Regime distribution stability
    print(f"\n  [3] Regime Distribution by Period")
    print(f"  {'Period':<20s} {'混沌市':>8s} {'轮动市':>8s} {'趋势市':>8s}")
    print("  " + "-" * 44)
    for label in PERIODS:
        r = results.get(label)
        if not r:
            continue
        dist = r["regime_dist"]
        total = sum(dist.values())
        c = dist.get("混沌市", 0) / max(total, 1)
        ro = dist.get("轮动市", 0) / max(total, 1)
        t = dist.get("趋势市", 0) / max(total, 1)
        print(f"  {label:<20s} {c:>7.0%} {ro:>7.0%} {t:>7.0%}")

    # 4. Hazard shape stability
    print(f"\n  [4] Hazard Shape Stability")
    print(f"  {'Period':<20s} {'h(early)':>10s} {'h(late)':>10s} "
          f"{'Shape':>12s} {'Consistent?':>12s}")
    print("  " + "-" * 58)
    shapes = []
    for label in PERIODS:
        r = results.get(label)
        if not r:
            continue
        shapes.append(r["hazard_shape"])
        consistent = "✓" if r["hazard_shape"] == "burn-in" else "⚠ diverges"
        print(f"  {label:<20s} {r['h_early']:>9.1%} {r['h_late']:>9.1%} "
              f"{r['hazard_shape']:>12s} {consistent:>12s}")
    all_burnin = all(s == "burn-in" for s in shapes)
    print(f"  {'→ All burn-in?':<20s} {'YES — persistence is structural across cycles' if all_burnin else 'NO — persistence varies by cycle'}")

    # 5. Key divergence flags
    print(f"\n  [5] Divergence Flags")
    flags = []
    if len(results) >= 2:
        surv_vals = [r["survival_rate"] for r in results.values()]
        if max(surv_vals) - min(surv_vals) > 0.10:
            flags.append(f"survival rate varies >10% across cycles "
                        f"({min(surv_vals):.0%} to {max(surv_vals):.0%})")

        dd_vals = [r["dd_ratio"] for r in results.values()]
        if max(dd_vals) - min(dd_vals) > 0.3:
            flags.append(f"DD ratio unstable ({min(dd_vals):.2f}x to {max(dd_vals):.2f}x)")

        shapes_set = set(shapes)
        if len(shapes_set) > 1:
            flags.append(f"hazard shape varies across cycles: {shapes_set}")

        # Check cumulative return trajectory consistency
        for d in [15, 30]:
            cum_vals = [r["cum_by_day"].get(d, 0) for r in results.values()]
            if cum_vals and max(cum_vals) - min(cum_vals) > 0.08:
                flags.append(f"d{d} cum return varies >8% across cycles")

    if flags:
        for f in flags:
            print(f"  ⚠ {f}")
    else:
        print(f"  No significant divergences detected.")
        print(f"  → Architecture appears stable across market cycles.")

    # ═══════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════
    print(f"\n  {'='*78}")
    print(f"  CROSS-CYCLE VERDICT")
    n_flags = len(flags)
    if n_flags == 0:
        verdict = "Stable — no significant divergence across cycles"
    elif n_flags <= 2:
        verdict = "Mostly stable — minor cycle-dependent variation"
    else:
        verdict = "Unstable — significant cycle dependence, architecture needs attention"
    print(f"  {verdict}")
    print(f"  Flags: {n_flags}")
    print(f"  {'='*78}")
    print()

    # Save
    if args.save:
        out_path = OUTPUT_DIR / "transitions" / "cross_cycle_validation.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump({
            "generated_at": datetime.now().isoformat(),
            "n_stocks": len(daily_data),
            "periods": PERIODS,
            "results": results,
            "flags": flags,
            "verdict": verdict,
        }, out_path.open("w", encoding="utf-8"), ensure_ascii=False, indent=2)
        logger.info(f"Saved: {out_path}")

    logger.info(f"Total: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
