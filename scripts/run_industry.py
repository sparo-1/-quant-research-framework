#!/usr/bin/env python3
"""
每周行业风口评估 — 综合四维度打分

用法:
  python scripts/run_industry.py              # 用最新数据, 纯输出终端报告
  python scripts/run_industry.py --save       # 保存 JSON
  python scripts/run_industry.py --days 90    # 指定数据窗口
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from loguru import logger

from src.config import (
    DAILY_DIR, POOL_DIR, FINANCIAL_DIR, DATA_DIR,
    INDEX_CODE, OUTPUT_DIR,
)
from src.data_fetcher import _load_cache
from src.industry_scorer import (
    compute_industry_ranking,
    save_ranking,
    ranking_to_dataframe,
    format_ranking_report,
)
from src.data_fetcher import get_industry_mapping


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Weekly industry scoring")
    parser.add_argument("--save", action="store_true", help="Save ranking to JSON")
    parser.add_argument("--days", type=int, default=90, help="Data window (trading days)")
    parser.add_argument("--fundamentals", action="store_true", default=True, help="Include fundamentals")
    parser.add_argument("--news", action="store_true", default=True, help="Include news signals")
    args = parser.parse_args()

    logger.info("=" * 50)
    logger.info("Industry Scoring Engine v1")
    logger.info("=" * 50)

    # ---- 1. Load data ----
    logger.info("[1/4] Loading stock data...")
    pool = _load_cache(INDEX_CODE, POOL_DIR)
    if pool is None:
        logger.error("No constituent data. Run download_data.py first.")
        return
    pool["stock_code"] = pool["stock_code"].astype(str).str.zfill(6)
    all_codes = pool["stock_code"].tolist()

    daily_data = {}
    for code in all_codes:
        df = _load_cache(code, DAILY_DIR)
        if df is not None and not df.empty:
            daily_data[code] = df

    all_dates = sorted(set().union(*[set(d.index) for d in daily_data.values()]))
    use_dates = all_dates[-args.days:]
    logger.info(f"  Stocks: {len(daily_data)}, Dates: {use_dates[0].date()} -> {use_dates[-1].date()}")

    # ---- 2. Industry mapping ----
    logger.info("[2/4] Loading industry classification...")
    industry_map = get_industry_mapping()
    if not industry_map:
        logger.error("No industry mapping. Run download_data.py first.")
        return
    # Filter to stocks with data
    industry_map = {c: i for c, i in industry_map.items() if c in daily_data}
    logger.info(f"  {len(set(industry_map.values()))} industries, {len(industry_map)} stocks")

    # ---- 3. Fundamentals (optional) ----
    pit_financials = None
    if args.fundamentals:
        logger.info("[3/4] Loading fundamentals...")
        from src.fundamentals import load_financial_data, build_pit_financials
        fin_data = load_financial_data(all_codes)
        if fin_data:
            pit_financials = build_pit_financials(fin_data, use_dates, all_codes)
            logger.info(f"  {len(pit_financials)} metrics available")
        else:
            logger.warning("  No financial data, skipping fundamentals dimension")

    # ---- 4. News (optional) ----
    news_dir = None
    if args.news:
        news_dir = OUTPUT_DIR / "news"
        if not news_dir.exists():
            logger.warning("[4/4] No news briefs found. Run daily_news.py first.")
        else:
            briefs = list(sorted(news_dir.glob("brief_*.json")))
            logger.info(f"[4/4] News: {len(briefs)} briefs available")

    # ---- 5. Score ----
    logger.info("Computing industry scores...")
    ranking = compute_industry_ranking(
        daily_data=daily_data,
        industry_map=industry_map,
        dates=use_dates,
        pit_financials=pit_financials,
        news_dir=news_dir,
    )

    # ---- 6. Output ----
    print()
    print(format_ranking_report(ranking))

    if args.save:
        path = save_ranking(ranking)
        df = ranking_to_dataframe(ranking)
        csv_path = path.with_suffix(".csv")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")
        logger.info(f"CSV saved: {csv_path}")

    # Hint for module 4
    top5 = ranking.top_industries
    print(f"\n  -> Module 4: focus on {', '.join(top5)}")
    print(f"  -> Use: from src.industry_scorer import load_ranking")


if __name__ == "__main__":
    main()
