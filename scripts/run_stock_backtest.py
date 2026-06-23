#!/usr/bin/env python3
"""
选股层回测 — 逐周运行行业排名+选股，跟踪前向收益

用法:
  python scripts/run_stock_backtest.py
  python scripts/run_stock_backtest.py --model-b-threshold 50  # 测试不同阈值
  python scripts/run_stock_backtest.py --max-per-industry 5
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import pandas as pd
from collections import defaultdict
from loguru import logger

from src.config import DAILY_DIR, POOL_DIR, OUTPUT_DIR, INDEX_CODE
from src.data_fetcher import _load_cache, get_industry_mapping
from src.industry_scorer import compute_industry_ranking, detect_market_regime
from src.stock_selector import select_stocks, classify_state, score_trend_continuation, score_bottom_reversal


def find_weekly_dates(all_dates: list[pd.Timestamp]) -> list[int]:
    """找到每周最后一个交易日的索引，用于生成周度信号"""
    if not all_dates:
        return []
    # 按 ISO 周分组，取每周最后一个交易日
    weekly_groups = {}
    for i, d in enumerate(all_dates):
        iso_key = d.isocalendar()[:2]  # (year, week_number)
        weekly_groups[iso_key] = i
    # 返回按日期排序的索引
    return [idx for _, idx in sorted(weekly_groups.items())]


def forward_return(code: str, daily_data: dict, from_date: pd.Timestamp, horizon_days: int) -> float | None:
    """计算从 from_date 起 horizon_days 后的收益"""
    if code not in daily_data:
        return None
    df = daily_data[code]
    if from_date not in df.index:
        return None
    idx = df.index.get_loc(from_date)
    to_idx = idx + horizon_days
    if to_idx >= len(df.index):
        return None
    start_price = float(df.iloc[idx]["close"])
    end_price = float(df.iloc[to_idx]["close"])
    if start_price <= 0:
        return None
    return end_price / start_price - 1


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Stock selection backtest")
    parser.add_argument("--model-a-threshold", type=float, default=60.0)
    parser.add_argument("--model-b-threshold", type=float, default=55.0)
    parser.add_argument("--max-per-industry", type=int, default=6)
    parser.add_argument("--top-n", type=int, default=20)
    parser.add_argument("--top-industries-k", type=int, default=5)
    parser.add_argument("--min-weeks", type=int, default=8,
                        help="Minimum weeks of history needed before first signal")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("Stock Selection Backtest — Weekly Signals")
    logger.info(f"  Model A threshold: {args.model_a_threshold}")
    logger.info(f"  Model B threshold: {args.model_b_threshold}")
    logger.info(f"  Max per industry: {args.max_per_industry}")
    logger.info(f"  Top N: {args.top_n}")
    logger.info("=" * 60)

    # ---- 1. Load data ----
    logger.info("[1/4] Loading data...")
    pool = _load_cache(INDEX_CODE, POOL_DIR)
    pool["stock_code"] = pool["stock_code"].astype(str).str.zfill(6)
    all_codes = pool["stock_code"].tolist()
    stock_info = dict(zip(pool["stock_code"], pool["stock_name"]))

    daily_data = {}
    for code in all_codes:
        df = _load_cache(code, DAILY_DIR)
        if df is not None and not df.empty and "close" in df.columns:
            daily_data[code] = df

    all_dates = sorted(set().union(*[set(d.index) for d in daily_data.values()]))
    logger.info(f"  Stocks: {len(daily_data)}, Date range: {all_dates[0].date()} → {all_dates[-1].date()}")

    industry_map = get_industry_mapping()
    industry_map = {c: i for c, i in industry_map.items() if c in daily_data}

    # ---- 2. Generate weekly signals ----
    logger.info("[2/4] Generating weekly signals...")
    week_indices = find_weekly_dates(all_dates)

    records = []  # Each: (week_date, code, name, industry, model, score, fwd_1w, fwd_2w, fwd_4w)
    skipped_no_data = 0
    skipped_no_candidates = 0

    week_count = 0
    for week_idx in week_indices:
        week_count += 1
        if week_idx < args.min_weeks * 5:  # Need some history
            continue

        signal_date = all_dates[week_idx]
        # Only use data up to and including signal_date
        use_dates = all_dates[:week_idx + 1]

        # Run industry ranking
        try:
            ranking = compute_industry_ranking(
                daily_data, industry_map, use_dates, mode="weekly"
            )
        except Exception as e:
            logger.warning(f"  [{signal_date.date()}] Industry ranking failed: {e}")
            skipped_no_data += 1
            continue

        top_industries = ranking.top_industries
        if not top_industries:
            skipped_no_data += 1
            continue

        # Detect regime for position sizing
        regime = detect_market_regime(daily_data, use_dates)

        # Run stock selection
        report = select_stocks(
            daily_data=daily_data,
            stock_info=stock_info,
            industry_map=industry_map,
            top_industries=top_industries,
            dates=use_dates,
            top_n=args.top_n,
            model_a_threshold=args.model_a_threshold,
            model_b_threshold=args.model_b_threshold,
            max_per_industry=args.max_per_industry,
            regime=regime,
        )

        if not report.buy_candidates:
            skipped_no_candidates += 1
            continue

        # Track forward returns
        for c in report.buy_candidates:
            fwd_1w = forward_return(c.stock_code, daily_data, signal_date, 5)
            fwd_2w = forward_return(c.stock_code, daily_data, signal_date, 10)
            fwd_4w = forward_return(c.stock_code, daily_data, signal_date, 20)

            records.append({
                "week": signal_date,
                "code": c.stock_code,
                "name": c.stock_name,
                "industry": c.industry,
                "model": c.model_type,
                "score": c.total_score,
                "fwd_1w": fwd_1w,
                "fwd_2w": fwd_2w,
                "fwd_4w": fwd_4w,
                "top_industries": ",".join(top_industries),
            })

        n_a = sum(1 for c in report.buy_candidates if c.model_type == "trend")
        n_b = sum(1 for c in report.buy_candidates if c.model_type == "reversal")
        # Log every 4 weeks
        if week_count % 4 == 0:
            logger.info(f"  [{signal_date.date()}] Top5 inds={top_industries}, "
                        f"candidates={len(report.buy_candidates)} (A:{n_a} B:{n_b})")

    df = pd.DataFrame(records)
    logger.info(f"  Total signals: {len(df)}")
    logger.info(f"  Weeks skipped (no data): {skipped_no_data}")
    logger.info(f"  Weeks skipped (no candidates): {skipped_no_candidates}")

    if df.empty:
        logger.error("No signals generated. Check data and thresholds.")
        return

    # ---- 3. Analyze ----
    logger.info("[3/4] Analyzing performance...")

    # Group by week to get aggregate weekly returns
    weekly_returns = df.groupby("week").agg(
        avg_fwd_1w=("fwd_1w", "mean"),
        avg_fwd_2w=("fwd_2w", "mean"),
        avg_fwd_4w=("fwd_4w", "mean"),
        n_picks=("code", "count"),
    ).dropna()

    # ---- A. By Model ----
    print("\n" + "=" * 70)
    print("  MODEL COMPARISON")
    print("=" * 70)

    for model_name, model_label in [("trend", "Model A: Trend Continuation"),
                                     ("reversal", "Model B: Bottom Reversal")]:
        sub = df[df["model"] == model_name]
        if sub.empty:
            print(f"\n  {model_label}: NO SIGNALS")
            continue

        print(f"\n  {model_label}  ({len(sub)} picks, {sub['week'].nunique()} weeks)")
        for horizon, col in [("1-week", "fwd_1w"), ("2-week", "fwd_2w"), ("4-week", "fwd_4w")]:
            valid = sub[col].dropna()
            if valid.empty:
                print(f"    {horizon}: no data")
                continue
            win_rate = (valid > 0).sum() / len(valid)
            avg_ret = valid.mean()
            med_ret = valid.median()
            std_ret = valid.std()
            print(f"    {horizon}:  avg={avg_ret:+.2%}  median={med_ret:+.2%}  "
                  f"std={std_ret:.2%}  win_rate={win_rate:.0%}  n={len(valid)}")

    # ---- B. By Industry ----
    print("\n" + "=" * 70)
    print("  BY INDUSTRY (1-week forward)")
    print("=" * 70)
    ind_stats = df.dropna(subset=["fwd_1w"]).groupby("industry").agg(
        avg_1w=("fwd_1w", "mean"),
        win_rate_1w=("fwd_1w", lambda x: (x > 0).mean()),
        n=("fwd_1w", "count"),
        model_a=("model", lambda x: (x == "trend").sum()),
        model_b=("model", lambda x: (x == "reversal").sum()),
    ).sort_values("avg_1w", ascending=False)

    for ind, row in ind_stats.iterrows():
        if row["n"] >= 5:
            print(f"  {ind:<12}  avg={row['avg_1w']:+.2%}  "
                  f"win={row['win_rate_1w']:.0%}  "
                  f"n={int(row['n']):>3}  A={int(row['model_a'])}  B={int(row['model_b'])}")

    # ---- C. Weekly Aggregate ----
    print("\n" + "=" * 70)
    print("  WEEKLY AGGREGATE (avg return of all picks in the week)")
    print("=" * 70)
    for horizon, col in [("1-week", "avg_fwd_1w"), ("2-week", "avg_fwd_2w"),
                          ("4-week", "avg_fwd_4w")]:
        valid = weekly_returns[col].dropna()
        if valid.empty:
            continue
        win_rate = (valid > 0).sum() / len(valid)
        avg_ret = valid.mean()
        cum_ret = (1 + valid).prod() - 1
        print(f"  {horizon}:  avg={avg_ret:+.2%}  cum={cum_ret:+.2%}  "
              f"win_rate={win_rate:.0%}  n_weeks={len(valid)}")

    # ---- D. Score Decile Analysis ----
    print("\n" + "=" * 70)
    print("  BY SCORE DECILE (1-week forward)")
    print("=" * 70)
    df_valid = df.dropna(subset=["fwd_1w"]).copy()
    df_valid["score_decile"] = pd.qcut(df_valid["score"], 5,
                                        labels=["Q1(low)", "Q2", "Q3", "Q4", "Q5(high)"])
    for decile in ["Q1(low)", "Q2", "Q3", "Q4", "Q5(high)"]:
        sub = df_valid[df_valid["score_decile"] == decile]
        if sub.empty:
            continue
        avg = sub["fwd_1w"].mean()
        win = (sub["fwd_1w"] > 0).mean()
        print(f"  {decile}:  avg={avg:+.2%}  win={win:.0%}  n={len(sub)}")

    # ---- 4. Save ----
    logger.info("[4/4] Saving results...")
    output_dir = OUTPUT_DIR / "backtest"
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save summary
    summary = {
        "config": {
            "model_a_threshold": args.model_a_threshold,
            "model_b_threshold": args.model_b_threshold,
            "max_per_industry": args.max_per_industry,
            "top_n": args.top_n,
            "top_industries_k": args.top_industries_k,
        },
        "overview": {
            "total_signals": len(df),
            "total_weeks": df["week"].nunique(),
            "model_a_picks": int((df["model"] == "trend").sum()),
            "model_b_picks": int((df["model"] == "reversal").sum()),
        },
        "weekly_aggregate": {},
        "by_model": {},
        "by_industry": {},
    }

    for horizon, col in [("1w", "avg_fwd_1w"), ("2w", "avg_fwd_2w"), ("4w", "avg_fwd_4w")]:
        valid = weekly_returns[col].dropna()
        if not valid.empty:
            summary["weekly_aggregate"][horizon] = {
                "avg_return": round(float(valid.mean()), 4),
                "cum_return": round(float((1 + valid).prod() - 1), 4),
                "win_rate": round(float((valid > 0).mean()), 4),
                "n_weeks": len(valid),
            }

    for model_name in ["trend", "reversal"]:
        sub = df[df["model"] == model_name]
        if not sub.empty:
            summary["by_model"][model_name] = {"n_picks": len(sub)}
            for horizon, col in [("1w", "fwd_1w"), ("2w", "fwd_2w"), ("4w", "fwd_4w")]:
                valid = sub[col].dropna()
                if not valid.empty:
                    summary["by_model"][model_name][horizon] = {
                        "avg": round(float(valid.mean()), 4),
                        "median": round(float(valid.median()), 4),
                        "win_rate": round(float((valid > 0).mean()), 4),
                        "n": len(valid),
                    }

    for ind, row in ind_stats.iterrows():
        summary["by_industry"][ind] = {
            "avg_1w": round(float(row["avg_1w"]), 4),
            "win_rate": round(float(row["win_rate_1w"]), 4),
            "n": int(row["n"]),
            "model_a": int(row["model_a"]),
            "model_b": int(row["model_b"]),
        }

    summary_path = output_dir / "stock_backtest_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Summary saved: {summary_path}")

    # Save full signal log
    df["week"] = df["week"].astype(str)
    signals_path = output_dir / "stock_backtest_signals.csv"
    df.to_csv(signals_path, index=False, encoding="utf-8-sig")
    logger.info(f"Signals saved: {signals_path}")

    print(f"\n  Results saved to: {output_dir}")


if __name__ == "__main__":
    main()
