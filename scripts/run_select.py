#!/usr/bin/env python3
"""
每周选股 + 持仓监控

用法:
  python scripts/run_select.py                        # 使用最新行业排名
  python scripts/run_select.py --industries 电子,计算机,通信  # 手动指定行业
  python scripts/run_select.py --top-n 30 --save      # 输出30只 + 保存
  python scripts/run_select.py --check-positions positions.json  # 检查持仓出逃信号
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import pandas as pd
from loguru import logger

from src.config import DAILY_DIR, POOL_DIR, OUTPUT_DIR, INDEX_CODE
from src.data_fetcher import _load_cache, get_industry_mapping
from src.stock_selector import (
    select_stocks, check_positions,
    save_selection_report, format_selection_report,
)
from src.industry_scorer import compute_industry_momentum, detect_market_regime


def load_latest_ranking():
    """加载最新的行业排名"""
    ranking_dir = OUTPUT_DIR / "industry"
    if not ranking_dir.exists():
        return None, []
    files = sorted(ranking_dir.glob("ranking_*.json"))
    if not files:
        return None, []
    latest = files[-1]
    data = json.loads(latest.read_text(encoding="utf-8"))
    top = data.get("top_industries", [])
    return data, top


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Weekly stock selection")
    parser.add_argument("--industries", type=str, help="Comma-separated industry names")
    parser.add_argument("--top-n", type=int, default=20, help="Number of candidates")
    parser.add_argument("--save", action="store_true", help="Save report to JSON")
    parser.add_argument("--check-positions", type=str, help="JSON file with current positions")
    parser.add_argument("--days", type=int, default=90, help="Data window")
    parser.add_argument("--model-a-threshold", type=float, default=60.0)
    parser.add_argument("--model-b-threshold", type=float, default=55.0)
    parser.add_argument("--max-per-industry", type=int, default=6,
                        help="Max stocks per industry (0=no limit)")
    args = parser.parse_args()

    logger.info("=" * 50)
    logger.info("Stock Selection Engine v1")
    logger.info("=" * 50)

    # ---- 1. Load data ----
    logger.info("[1/4] Loading stock data...")
    pool = _load_cache(INDEX_CODE, POOL_DIR)
    pool["stock_code"] = pool["stock_code"].astype(str).str.zfill(6)
    all_codes = pool["stock_code"].tolist()
    stock_info = dict(zip(pool["stock_code"], pool["stock_name"]))

    daily_data = {}
    for code in all_codes:
        df = _load_cache(code, DAILY_DIR)
        if df is not None and not df.empty:
            daily_data[code] = df

    all_dates = sorted(set().union(*[set(d.index) for d in daily_data.values()]))
    use_dates = all_dates[-args.days:]
    logger.info(f"  Stocks: {len(daily_data)}, Dates: {use_dates[-1].date()}")

    # ---- 2. Industry ----
    logger.info("[2/4] Loading industry data...")
    industry_map = get_industry_mapping()
    industry_map = {c: i for c, i in industry_map.items() if c in daily_data}

    # Determine focus industries
    if args.industries:
        top_industries = [x.strip() for x in args.industries.split(",")]
        logger.info(f"  Focus: {top_industries}")
    else:
        # Full market scan — align with research backtest universe
        top_industries = ["*"]  # wildcard = full market
        logger.info(f"  Full market scan (no industry filter)")

    # ---- 3. Precompute industry momentum for state classification ----
    logger.info("[3/4] Computing industry returns...")
    ind_mom = compute_industry_momentum(daily_data, industry_map, use_dates)

    # ---- 4. Select stocks ----
    logger.info("[4/4] Scoring stocks...")
    regime = detect_market_regime(daily_data, use_dates)
    logger.info(f"  Market regime: {regime}")

    # ---- 市场择时 ----
    timing_result = None
    position_pct = 1.0
    try:
        from src.market_timing import compute_market_timing, _load_csi500
        from src.config import MARKET_TIMING as MT_CFG
        if MT_CFG.get("enabled", True):
            csi500 = _load_csi500()
            if csi500 is not None:
                timing_result = compute_market_timing(
                    daily_data=daily_data,
                    index_df=csi500,
                )
                position_pct = timing_result.position_pct
                logger.info(f"  Timing: {timing_result.composite_score:.0f}/100 -> "
                           f"{timing_result.position_label} ({position_pct:.0%})")
                if timing_result.risk_warnings:
                    for w in timing_result.risk_warnings:
                        logger.warning(f"  !! {w}")
    except Exception as e:
        logger.warning(f"Timing analysis failed: {e}")

    report = select_stocks(
        daily_data=daily_data,
        stock_info=stock_info,
        industry_map=industry_map,
        top_industries=top_industries,
        dates=use_dates,
        industry_momentum={ind: pd.Series(0) for ind in top_industries},  # simplified
        top_n=args.top_n,
        model_a_threshold=args.model_a_threshold,
        model_b_threshold=args.model_b_threshold,
        max_per_industry=args.max_per_industry,
        regime=regime,
    )

    # ---- 5. Output ----
    print()
    print(format_selection_report(report))

    if timing_result:
        print(f"\n  Market Timing: {timing_result.composite_score:.0f}/100 -> {timing_result.position_label}")
        print(f"  Suggested position: {timing_result.position_pct:.0%} of capital")
        print(f"  Regime: {timing_result.market_regime} | "
              f"Trend:{timing_result.trend_strength:.0f} Vol:{timing_result.volume_analysis:.0f} "
              f"Breadth:{timing_result.market_breadth:.0f} Risk:{timing_result.volatility_risk:.0f}")
        if timing_result.risk_warnings:
            for w in timing_result.risk_warnings:
                print(f"  !! {w}")

    if args.save:
        path = save_selection_report(report)

    # ---- 6. Position check (if requested) ----
    if args.check_positions:
        logger.info("Checking positions...")
        positions_file = Path(args.check_positions)
        if positions_file.exists():
            positions = json.loads(positions_file.read_text(encoding="utf-8"))
            warnings = check_positions(positions, daily_data, stock_info)
            if warnings:
                print("\n  --- Exit Warnings ---")
                for w in warnings:
                    bar = "!" * (3 if w.level == "red" else (2 if w.level == "orange" else 1))
                    print(f"  {bar} [{w.level.upper()}] {w.stock_code} {w.stock_name}: "
                          f"score={w.exit_score} | {', '.join(w.reasons)}")
            else:
                print("\n  All positions OK, no exit signals.")
        else:
            logger.error(f"Positions file not found: {args.check_positions}")

    # Summary
    n_trend = sum(1 for c in report.buy_candidates if c.model_type == "trend")
    n_reversal = sum(1 for c in report.buy_candidates if c.model_type == "reversal")
    print(f"\n  Model A (trend): {n_trend} candidates")
    print(f"  Model B (reversal): {n_reversal} candidates")


if __name__ == "__main__":
    main()
