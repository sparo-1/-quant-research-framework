#!/usr/bin/env python3
"""
Multi-scale Transition Replay — P0-3

Run at 5d / 10d / 15d / 20d sampling intervals.
Compare: persistence / transition matrix / hazard rate across scales.
Detect sampling aliasing in coarser scales.

Key question: does 15d sampling distort trend persistence measurement?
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

from src.regime_classifier import RegimeClassifier, RegimeResult


def load_data(n_stocks: int = 200):
    """Load stocks with industry mapping."""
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
                if count >= n_stocks:
                    break

    ind_filtered = {c: i for c, i in industry_map.items() if c in daily_data}
    return daily_data, ind_filtered


def make_classifier():
    c = RegimeClassifier.__new__(RegimeClassifier)
    c.lookback_short = 5
    c.lookback_medium = 10
    c.lookback_long = 20
    c.calibrated = True
    c._p85 = 0.5384
    c._p35 = 0.4361
    return c


def run_scale(daily_data, industry_map, step: int):
    """Run transition analysis at a given sampling interval."""
    classifier = make_classifier()

    dates = sorted({d for df in daily_data.values() for d in df.index})
    dates = [d for d in dates if d >= pd.Timestamp("2019-01-01")]
    sample_dates = dates[::step]

    regime_seq = []
    counts = Counter()
    for date in sample_dates:
        try:
            result = classifier.classify(daily_data, industry_map, date=date)
            regime_seq.append(result.regime)
            counts[result.regime] += 1
        except Exception:
            pass

    REGIME_ORDER = ["混沌市", "轮动市", "趋势市"]

    # Transition matrix
    t_counts = defaultdict(lambda: defaultdict(int))
    for i in range(len(regime_seq) - 1):
        t_counts[regime_seq[i]][regime_seq[i + 1]] += 1

    matrix = {}
    for c in REGIME_ORDER:
        total = sum(t_counts[c].values())
        matrix[c] = {nr: round(t_counts[c][nr] / total, 3) if total > 0 else 0 for nr in REGIME_ORDER}

    # Durations
    segments = defaultdict(list)
    if regime_seq:
        cr = regime_seq[0]
        cl = 1
        for r in regime_seq[1:]:
            if r == cr:
                cl += 1
            else:
                segments[cr].append(cl)
                cr = r
                cl = 1
        segments[cr].append(cl)

    durations = {}
    for r in REGIME_ORDER:
        s = segments.get(r, [])
        if s:
            a = np.array(s)
            durations[r] = {
                "mean": round(float(a.mean()), 1),
                "median": round(float(np.median(a)), 1),
                "max": int(a.max()),
                "p25": round(float(np.percentile(a, 25)), 1),
                "p75": round(float(np.percentile(a, 75)), 1),
                "count": len(s),
            }

    # Hazard rate at key points
    hazard = {}
    for r in REGIME_ORDER:
        s = segments.get(r, [])
        if not s:
            continue
        hazard[r] = {}
        for d in [1, 2, 3, 5]:
            survived = sum(1 for x in s if x >= d)
            ended = sum(1 for x in s if x == d)
            hazard[r][str(d)] = round(ended / survived, 3) if survived > 0 else 0

    return {
        "step": step,
        "n_samples": len(sample_dates),
        "n_dates": len(dates),
        "counts": dict(counts),
        "matrix": matrix,
        "durations": durations,
        "hazard": hazard,
    }


def print_comparison(results: list[dict]):
    """Print multi-scale comparison report."""
    REGIME_ORDER = ["混沌市", "轮动市", "趋势市"]
    scales = [r["step"] for r in results]

    print()
    print("=" * 75)
    print("   Multi-Scale Transition Replay")
    print(f"   200 stocks × 28 industries | 2019-2026")
    print("=" * 75)

    # ── Table 1: Appearance frequency ──
    print(f"\n  [Regime Appearance %]")
    header = f"  {'Regime':<8s}"
    for s in scales:
        header += f" {s}d{'':>4s}"
    print(header)
    print(f"  " + "-" * (12 + len(scales) * 7))
    for r in REGIME_ORDER:
        row = f"  {r:<8s}"
        for res in results:
            n = res["counts"].get(r, 0)
            total = sum(res["counts"].values())
            pct = n / max(total, 1)
            row += f" {pct:5.1%} "
        print(row)

    # ── Table 2: Persistence (mean episodes in samples) ──
    print(f"\n  [Mean Persistence — in SAMPLES (multiply by scale for days)]")
    header = f"  {'Regime':<8s}"
    for s in scales:
        header += f" {s}d{'':>4s}"
    print(header)
    print(f"  " + "-" * (12 + len(scales) * 7))
    for r in REGIME_ORDER:
        row = f"  {r:<8s}"
        for res in results:
            d = res["durations"].get(r, {})
            mean = d.get("mean", 0)
            row += f" {mean:4.1f}s  "
        print(row)

    # ── Table 3: Persistence in approximate TRADING DAYS ──
    print(f"\n  [Mean Persistence — approximate TRADING DAYS]")
    header = f"  {'Regime':<8s}"
    for s in scales:
        header += f" {s}d{'':>4s}"
    print(header)
    print(f"  " + "-" * (12 + len(scales) * 7))
    for r in REGIME_ORDER:
        row = f"  {r:<8s}"
        for res in results:
            d = res["durations"].get(r, {})
            mean_samples = d.get("mean", 0)
            row += f" {mean_samples * res['step']:5.0f}d "
        print(row)

    # ── Table 4: Self-stick probability ──
    print(f"\n  [Self-stick P(stay | current)]")
    header = f"  {'Regime':<8s}"
    for s in scales:
        header += f" {s}d{'':>4s}"
    print(header)
    print(f"  " + "-" * (12 + len(scales) * 7))
    for r in REGIME_ORDER:
        row = f"  {r:<8s}"
        for res in results:
            p = res["matrix"].get(r, {}).get(r, 0)
            row += f" {p:5.1%} "
        print(row)

    # ── Table 5: Hazard rate at sample 1 ──
    print(f"\n  [Hazard Rate h(1) — exit prob at first sample]")
    header = f"  {'Regime':<8s}"
    for s in scales:
        header += f" {s}d{'':>4s}"
    print(header)
    print(f"  " + "-" * (12 + len(scales) * 7))
    for r in REGIME_ORDER:
        row = f"  {r:<8s}"
        for res in results:
            h = res["hazard"].get(r, {}).get("1", 0)
            row += f" {h:5.1%} "
        print(row)

    # ── Sampling aliasing diagnosis ──
    print(f"\n  [Sampling Aliasing Diagnosis]")
    coarse = results[-1]  # 20d
    fine = results[0]     # 5d

    for r in REGIME_ORDER:
        coarse_mean = coarse["durations"].get(r, {}).get("mean", 0) * coarse["step"]
        fine_mean = fine["durations"].get(r, {}).get("mean", 0) * fine["step"]
        coarse_self = coarse["matrix"].get(r, {}).get(r, 0)
        fine_self = fine["matrix"].get(r, {}).get(r, 0)

        if coarse_mean > 0 and fine_mean > 0:
            ratio = coarse_mean / fine_mean
            if ratio > 1.5:
                print(f"  {r}: 粗采样高估 persistence {ratio:.1f}× → ALIASING DETECTED")
            elif ratio < 0.7:
                print(f"  {r}: 粗采样低估 persistence {ratio:.1f}× → UNDER-SAMPLING")
            else:
                print(f"  {r}: persistence ratio={ratio:.1f}×, OK")

        if abs(coarse_self - fine_self) > 0.25:
            print(f"  {r}: self-stick 偏差 {abs(coarse_self-fine_self):.0%} → 粗采样失真")

    print()
    print("=" * 75)


def main():
    t0 = time.time()
    logger.info("Loading ALL stocks with industry data...")
    daily_data, industry_map = load_data(9999)  # no limit
    logger.info(f"Loaded {len(daily_data)} stocks, {len(set(industry_map.values()))} industries")

    scales = [5, 10, 15, 20]
    all_results = []

    for step in scales:
        logger.info(f"--- Scale: {step}d ---")
        t1 = time.time()
        res = run_scale(daily_data, industry_map, step)
        elapsed = time.time() - t1
        logger.info(
            f"  {step}d: {res['n_samples']} samples, "
            f"counts={res['counts']}, "
            f"[{elapsed:.0f}s]"
        )
        all_results.append(res)

    print_comparison(all_results)

    # Save
    out_path = OUTPUT_DIR / "transitions" / "multiscale_replay.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(
        {
            "generated_at": datetime.now().isoformat(),
            "n_stocks": 200,
            "scales": all_results,
        },
        out_path.open("w", encoding="utf-8"),
        ensure_ascii=False,
        indent=2,
    )
    logger.info(f"Saved: {out_path}")
    logger.info(f"Total: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
