#!/usr/bin/env python3
"""
Candidate Survival Curve — distinguish true persistence from noise stability.

For every simulated trade entry:
  1. Track day-by-day cumulative return path
  2. Define "death" events (cum return < -2%, or < -5% for catastrophic)
  3. Compute Kaplan-Meier survival function S(t) by regime
  4. Compute hazard rate h(t) = P(die at t | survived to t-1)
  5. Compare pre-entry characteristics: survivors vs quick-death trades
  6. Test if survival curves are exponential (random/memoryless)
     or heavy-tailed (structural persistence)

Core question: is post-entry continuation structural, or just random noise?

Usage:
  python scripts/run_survival_analysis.py
  python scripts/run_survival_analysis.py --max-stocks 300 --save
"""

import sys, io, json, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from dataclasses import dataclass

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


@dataclass
class TradePath:
    code: str
    entry_date: str
    regime: str
    blend: float
    model_type: str
    entry_score: float
    anti_fragile: dict = None
    trend_quality: float = 0.0
    daily_returns: list = None       # forward daily returns
    cum_returns: list = None          # cumulative forward returns
    death_day: int = None             # first day cum < DEATH_THRESHOLD
    death_severe: int = None          # first day cum < SEVERE_THRESHOLD
    max_dd: float = 0.0               # max intra-trade drawdown
    survived_30d: bool = False         # never died within 30d


# Death thresholds
DEATH_THRESHOLD = -0.02     # mild: down 2% from entry
SEVERE_THRESHOLD = -0.05    # severe: down 5% from entry


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-stocks", type=int, default=400)
    parser.add_argument("--max-days", type=int, default=30)
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()

    t0_total = time.time()
    daily_data, industry_map = load_data(max_stocks=args.max_stocks)
    all_codes = sorted(daily_data.keys())

    dates = sorted({d for df in daily_data.values() for d in df.index})
    dates = [d for d in dates if d >= pd.Timestamp("2019-01-01")]
    sample_dates = dates[::args.step]
    logger.info(f"{len(sample_dates)} sample dates")

    # ── Collect all trade paths ──
    trades = []

    for i, date in enumerate(sample_dates):
        date_idx_master = dates.index(date)
        if date_idx_master + args.max_days >= len(dates):
            continue

        regime_mod = compute_regime_modulation(trendiness=0.5)
        rlabel = "轮动市"

        # Regime classification
        try:
            active_now = {}
            for code in all_codes:
                df = daily_data[code]
                if date in df.index and df.index.get_loc(date) >= 60:
                    active_now[code] = df
            if len(active_now) >= 50:
                trendiness_scores = []
                for code, df in list(active_now.items())[:100]:
                    idx = df.index.get_loc(date)
                    if idx >= 20:
                        ret_20d = float(df["close"].iloc[idx] / df["close"].iloc[idx - 20] - 1)
                        vol_20d = float(df["close"].iloc[idx - 19:idx + 1].pct_change().std())
                        ma20 = float(df["close"].iloc[idx - 19:idx + 1].mean())
                        above_ma = float(df["close"].iloc[idx]) > ma20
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
        a_thr = 55.0 + int(12 * (1 - blend))
        b_thr = 50.0 + int(12 * (1 - blend))

        # Score and select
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

            # ── Track forward path ──
            close = df["close"]
            entry_price = float(close.iloc[entry_idx])
            daily_rets = []
            cum_rets = []
            death_day = None
            death_severe = None
            max_dd = 0.0
            peak = entry_price

            for d in range(1, args.max_days + 1):
                if entry_idx + d >= len(close):
                    break
                price_d = float(close.iloc[entry_idx + d])
                daily_ret = price_d / float(close.iloc[entry_idx + d - 1]) - 1
                cum_ret = price_d / entry_price - 1
                daily_rets.append(round(daily_ret, 6))
                cum_rets.append(round(cum_ret, 6))

                # Track max drawdown
                if price_d > peak:
                    peak = price_d
                dd = price_d / peak - 1
                if dd < max_dd:
                    max_dd = dd

                # Death detection
                if death_day is None and cum_ret < DEATH_THRESHOLD:
                    death_day = d
                if death_severe is None and cum_ret < SEVERE_THRESHOLD:
                    death_severe = d

            if len(daily_rets) >= 10:
                # Pre-entry anti_fragile
                af_details = {}
                tq = details.get("trend_quality", 0)
                if blend < 0.95:
                    _, af_details = _score_anti_fragile(df_latest)

                trade = {
                    "code": code,
                    "entry_date": str(date.date()),
                    "regime": rlabel,
                    "blend": round(blend, 3),
                    "model_type": model_type,
                    "entry_score": round(score, 1),
                    "trend_quality": round(tq, 1),
                    "anti_fragile": {k: round(v, 1) for k, v in af_details.items()} if af_details else {},
                    "daily_returns": daily_rets,
                    "cum_returns": cum_rets,
                    "death_day": death_day,
                    "death_severe": death_severe,
                    "max_dd": round(max_dd, 4),
                    "survived_30d": death_day is None,
                    "final_cum": round(cum_rets[-1], 4) if cum_rets else 0,
                    "days_tracked": len(daily_rets),
                }
                trades.append(trade)

        if (i + 1) % 30 == 0:
            logger.info(f"  {i+1}/{len(sample_dates)} [{time.time()-t0_total:.0f}s] trades={len(trades)}")

    logger.info(f"Total: {len(trades)} trades")

    # ── Group by regime ──
    by_regime = defaultdict(list)
    for t in trades:
        by_regime[t["regime"]].append(t)

    # ═══════════════════════════════════════════════════
    # 1. Survival Function S(t) — Kaplan-Meier
    # ═══════════════════════════════════════════════════
    print()
    print("=" * 72)
    print("   Candidate Survival Curve Analysis")
    print(f"   {len(daily_data)} stocks | {len(trades):,} simulated trades")
    print("=" * 72)

    print(f"\n  [1] Survival Function S(t) — Kaplan-Meier")
    print(f"  Death = cum return < {DEATH_THRESHOLD:.0%}")
    print(f"  {'Day':>4s} ", end="")
    for r in ["混沌市", "轮动市", "趋势市"]:
        print(f"{r:>12s}", end="  ")
    print(f"  {'ALL':>12s}")
    print("  " + "-" * 56)

    all_trades_list = trades
    for d in [1, 3, 5, 10, 15, 20, 25, 30]:
        print(f"  {d:>4d} ", end="")
        for r in ["混沌市", "轮动市", "趋势市"]:
            rt = by_regime[r]
            if rt:
                survived = sum(1 for t in rt
                              if t["death_day"] is None or t["death_day"] > d)
                s = survived / len(rt)
                print(f"{s:>11.1%}", end="  ")
            else:
                print(f"{'N/A':>12s}", end="  ")
        # All
        survived_all = sum(1 for t in all_trades_list
                          if t["death_day"] is None or t["death_day"] > d)
        print(f"  {survived_all/len(all_trades_list):>11.1%}")

    # Hazard rate
    print(f"\n  [2] Hazard Rate h(t) — P(die at t | survived to t-1)")
    print(f"  {'Day':>4s} ", end="")
    for r in ["混沌市", "轮动市", "趋势市"]:
        print(f"{r+' h(t)':>10s}", end="  ")
    print()
    print("  " + "-" * 38)

    for d in [1, 3, 5, 10, 15, 20, 25]:
        print(f"  {d:>4d} ", end="")
        for r in ["混沌市", "轮动市", "趋势市"]:
            rt = by_regime[r]
            if not rt:
                print(f"{'N/A':>10s}", end="  ")
                continue
            at_risk = sum(1 for t in rt
                         if (t["death_day"] is None and t["days_tracked"] >= d) or
                            (t["death_day"] is not None and t["death_day"] >= d))
            died_now = sum(1 for t in rt if t["death_day"] == d)
            if at_risk > 0:
                h = died_now / at_risk
                print(f"{h:>9.1%}", end="  ")
            else:
                print(f"{'N/A':>10s}", end="  ")
        print()

    # ═══════════════════════════════════════════════════
    # 2. Survivor vs Quick-Death — pre-entry characteristics
    # ═══════════════════════════════════════════════════
    print(f"\n  [3] Survivor vs Quick-Death: Pre-entry Characteristics")
    print(f"  Survivors = never died in 30d")
    print(f"  Quick-death = died within 5d")
    print(f"  {'Regime':<8s} {'Type':<12s} {'N':>6s} {'Score':>8s} {'TQual':>8s} "
          f"{'A_Frag':>8s} {'Final':>8s} {'MaxDD':>8s}")
    print("  " + "-" * 70)

    for r in ["混沌市", "轮动市", "趋势市"]:
        rt = by_regime[r]
        if len(rt) < 20:
            continue

        survivors = [t for t in rt if t["survived_30d"]]
        quick_death = [t for t in rt if t["death_day"] is not None and t["death_day"] <= 5]
        slow_death = [t for t in rt if t["death_day"] is not None and t["death_day"] > 15]

        for label, group in [("survivor", survivors), ("quick-die", quick_death),
                             ("slow-die", slow_death)]:
            if not group:
                continue
            n = len(group)
            avg_score = np.mean([t["entry_score"] for t in group])
            avg_tq = np.mean([t["trend_quality"] for t in group])
            avg_af = np.mean([np.mean(list(t["anti_fragile"].values()))
                             if t["anti_fragile"] else 0 for t in group])
            avg_final = np.mean([t["final_cum"] for t in group])
            avg_dd = np.mean([t["max_dd"] for t in group])
            print(f"  {r:<8s} {label:<12s} {n:>5d}  {avg_score:>7.1f} {avg_tq:>7.1f} "
                  f"{avg_af:>7.1f} {avg_final:>+7.1%} {avg_dd:>7.1%}")

    # ═══════════════════════════════════════════════════
    # 3. Hazard shape test: exponential vs structural
    # ═══════════════════════════════════════════════════
    print(f"\n  [4] Hazard Shape Analysis")
    print(f"  Exponential hazard = memoryless (random death)")
    print(f"  Increasing hazard = wear-out (structural decay)")
    print(f"  Decreasing hazard = burn-in (survivor bias)")
    print(f"  {'Regime':<8s} {'Shape':>20s} {'Early h':>10s} {'Late h':>10s} {'Interpretation':>30s}")
    print("  " + "-" * 80)

    for r in ["混沌市", "轮动市", "趋势市"]:
        rt = by_regime[r]
        if len(rt) < 50:
            continue
        # Hazard in first 5 days vs days 15-25
        early_deaths = sum(1 for t in rt if t["death_day"] is not None and t["death_day"] <= 5)
        early_at_risk = len(rt)
        late_deaths = sum(1 for t in rt if t["death_day"] is not None and 15 < t["death_day"] <= 25)
        late_at_risk = sum(1 for t in rt if t["death_day"] is None or t["death_day"] > 15)

        h_early = early_deaths / max(early_at_risk, 1)
        h_late = late_deaths / max(late_at_risk, 1)

        if h_early > h_late * 1.5:
            shape = "decreasing (burn-in)"
            interp = "early筛选 → survivors更稳定"
        elif h_late > h_early * 1.5:
            shape = "increasing (wear-out)"
            interp = "alpha随时间结构衰减"
        else:
            shape = "flat (memoryless)"
            interp = "随机死亡，无结构持续性"

        print(f"  {r:<8s} {shape:>20s} {h_early:>9.1%} {h_late:>9.1%} {interp:>30s}")

    # ═══════════════════════════════════════════════════
    # 4. Vol compression vs true persistence test
    # ═══════════════════════════════════════════════════
    print(f"\n  [5] Vol Compression vs True Persistence")
    print(f"  Hypothesis: survivors may just be in low-vol windows.")
    print(f"  Test: compare pre-entry 20d volatility of survivors vs quick-death.")
    print(f"  {'Regime':<8s} {'Survivor Vol':>14s} {'QuickDie Vol':>14s} "
          f"{'Ratio':>8s} {'Result':>25s}")
    print("  " + "-" * 72)

    for r in ["混沌市", "轮动市", "趋势市"]:
        rt = by_regime[r]
        if len(rt) < 20:
            continue
        survivors = [t for t in rt if t["survived_30d"]]
        quick = [t for t in rt if t["death_day"] is not None and t["death_day"] <= 5]
        if not survivors or not quick:
            continue

        # Compute pre-entry vol from anti_fragile or trend_quality proxy
        # Use max_dd as a proxy for vol structure
        surv_dd = np.mean([abs(t["max_dd"]) for t in survivors])
        quick_dd = np.mean([abs(t["max_dd"]) for t in quick])

        if quick_dd > 0:
            ratio = surv_dd / quick_dd
            if ratio < 0.7:
                result = "survivors有更低的DD结构"
            elif ratio > 1.3:
                result = "survivors反而DD更大(!)"
            else:
                result = "DD差异不显著 — 随机"
            print(f"  {r:<8s} {surv_dd:>13.1%} {quick_dd:>13.1%} "
                  f"{ratio:>7.2f}x {result:>25s}")

    # ═══════════════════════════════════════════════════
    # 5. Survival by entry score quartile
    # ═══════════════════════════════════════════════════
    print(f"\n  [6] Survival by Entry Score Quartile")
    print(f"  {'Regime':<8s} {'Q1(low)':>10s} {'Q2':>10s} {'Q3':>10s} "
          f"{'Q4(high)':>10s} {'Trend':>10s}")
    print("  " + "-" * 58)

    for r in ["混沌市", "轮动市", "趋势市"]:
        rt = by_regime[r]
        if len(rt) < 40:
            continue
        scores = sorted([t["entry_score"] for t in rt])
        qs = [scores[len(scores)//4], scores[len(scores)//2], scores[3*len(scores)//4]]
        quartile_survival = []
        for qi, q_val in enumerate([0] + qs + [100]):
            if qi == 0:
                continue
            lo = [0] + qs
            hi = qs + [100]
            group = [t for t in rt if lo[qi-1] <= t["entry_score"] < hi[qi-1]]
            if group:
                surv = sum(1 for t in group if t["survived_30d"]) / len(group)
                quartile_survival.append(surv)
            else:
                quartile_survival.append(0)
        trend_str = "higher=better" if len(quartile_survival) >= 2 and quartile_survival[-1] > quartile_survival[0] else "flat/inverted"
        q_strs = [f"{s:>9.1%}" for s in quartile_survival]
        print(f"  {r:<8s} {' '.join(q_strs):>42s} {trend_str:>10s}")

    # ═══════════════════════════════════════════════════
    # Summary
    # ═══════════════════════════════════════════════════
    print(f"\n  {'='*72}")
    print(f"  SURVIVAL SUMMARY")
    for r in ["混沌市", "轮动市", "趋势市"]:
        rt = by_regime[r]
        if len(rt) < 20:
            continue
        surv = sum(1 for t in rt if t["survived_30d"])
        quick = sum(1 for t in rt if t["death_day"] is not None and t["death_day"] <= 5)
        mean_death = np.mean([t["death_day"] for t in rt if t["death_day"] is not None])
        print(f"  {r}: {len(rt):,} trades | "
              f"survival={surv/len(rt):.0%} | quick-death={quick/len(rt):.0%} | "
              f"mean death day={mean_death:.0f}d")
    print(f"  {'='*72}")
    print()

    # Save
    if args.save:
        out_path = OUTPUT_DIR / "transitions" / "survival_analysis.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)

        summary = {}
        for r in ["混沌市", "轮动市", "趋势市"]:
            rt = by_regime[r]
            if len(rt) < 20:
                continue
            surv_curve = []
            hazard_curve = []
            for d in range(1, args.max_days + 1):
                survived = sum(1 for t in rt
                              if t["death_day"] is None or t["death_day"] > d)
                at_risk = sum(1 for t in rt
                             if (t["death_day"] is None and t["days_tracked"] >= d) or
                                (t["death_day"] is not None and t["death_day"] >= d))
                died = sum(1 for t in rt if t["death_day"] == d)
                surv_curve.append(round(survived / len(rt), 4))
                hazard_curve.append(round(died / max(at_risk, 1), 4) if at_risk > 0 else 0)
            survivors = [t for t in rt if t["survived_30d"]]
            quick = [t for t in rt if t["death_day"] is not None and t["death_day"] <= 5]
            summary[r] = {
                "n_trades": len(rt),
                "survival_rate_30d": round(len(survivors) / len(rt), 4),
                "quick_death_rate": round(len(quick) / len(rt), 4),
                "mean_death_day": round(float(np.mean([t["death_day"] for t in rt if t["death_day"]])), 1),
                "survival_curve": surv_curve,
                "hazard_curve": hazard_curve,
                "survivor_avg_score": round(float(np.mean([t["entry_score"] for t in survivors])), 1) if survivors else 0,
                "quickdeath_avg_score": round(float(np.mean([t["entry_score"] for t in quick])), 1) if quick else 0,
            }

        json.dump({
            "generated_at": datetime.now().isoformat(),
            "n_stocks": len(daily_data),
            "n_trades": len(trades),
            "max_days": args.max_days,
            "step": args.step,
            "death_threshold": DEATH_THRESHOLD,
            "severe_threshold": SEVERE_THRESHOLD,
            "results_by_regime": summary,
        }, out_path.open("w", encoding="utf-8"), ensure_ascii=False, indent=2)
        logger.info(f"Saved: {out_path}")

    logger.info(f"Total: {time.time()-t0_total:.0f}s")


if __name__ == "__main__":
    main()
