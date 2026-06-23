#!/usr/bin/env python3
"""
Stage 0 Pre-flight: Build fallback top30 for 2013-2018

Efficient, reproducible: preload all stock close prices into a single DataFrame,
compute momentum scores, save top30 to parquet.

Output: data/fallback_top30_2013_2018.parquet
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import time
import pandas as pd
import numpy as np
from collections import defaultdict
from loguru import logger

from src.config import DAILY_DIR, DATA_DIR

OUTPUT_PATH = DATA_DIR / "fallback_top30_2013_2018.parquet"


def build_close_matrix(start_year: int = 2013, end_year: int = 2018) -> pd.DataFrame:
    """
    Load all stock close prices into a single DataFrame (dates × codes).
    Cached to disk for reproducibility.
    """
    cache_path = DATA_DIR / f"close_matrix_{start_year}_{end_year}.parquet"
    if cache_path.exists():
        logger.info(f"Loading cached close matrix from {cache_path}")
        return pd.read_parquet(cache_path)

    logger.info(f"Building close matrix {start_year}-{end_year}...")

    # Collect all codes and their data
    all_data = {}
    total = 0
    for y in range(start_year, end_year + 1):
        for prefix in ["000", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689"]:
            year_dir = DAILY_DIR / prefix
            if not year_dir.exists():
                continue
            for f in year_dir.glob(f"*_{y}.parquet"):
                code = f.stem.rsplit("_", 1)[0]
                df = pd.read_parquet(f)
                # Normalize: ensure DatetimeIndex
                if "date" in df.columns:
                    df["date"] = pd.to_datetime(df["date"])
                    df = df.set_index("date")
                elif not isinstance(df.index, pd.DatetimeIndex):
                    continue
                if "close" not in df.columns:
                    continue
                close = df["close"]
                if code in all_data:
                    all_data[code] = pd.concat([all_data[code], close])
                else:
                    all_data[code] = close
                total += 1
                if total % 500 == 0:
                    logger.info(f"  Loaded {total} files...")

    # Combine into single DataFrame
    result = pd.DataFrame(all_data).sort_index()
    # Deduplicate index
    result = result[~result.index.duplicated(keep="last")]
    # Forward-fill gaps (non-trading days for some stocks)
    result = result.ffill()

    logger.info(f"Close matrix: {result.shape[0]} days × {result.shape[1]} codes")
    result.to_parquet(cache_path)
    logger.info(f"Cached to {cache_path}")
    return result


def build_top30(close_matrix: pd.DataFrame) -> dict:
    """
    For each date, rank stocks by momentum score (0.6 × ret_20d + 0.4 × ret_60d),
    return top 30 as {date: [codes]}.
    """
    logger.info(f"Computing top30 for {len(close_matrix)} dates...")
    close = close_matrix

    # Compute returns
    ret_20d = close.pct_change(20).shift(-1)  # Use past returns
    ret_60d = close.pct_change(60).shift(-1)

    # Actually: we want returns UP TO the given date, not including future
    # ret_20d on date t = close[t] / close[t-20] - 1
    ret_20d = close / close.shift(20) - 1
    ret_60d = close / close.shift(60) - 1

    score = 0.6 * ret_20d.fillna(0) + 0.4 * ret_60d.fillna(0)

    result = {}
    dates = sorted(close.index)
    n = len(dates)

    for i, d in enumerate(dates):
        if i < 60:  # need at least 60 days of history
            continue
        row = score.loc[d].dropna()
        top = row.nlargest(30)
        result[d] = list(top.index)

        if i % 250 == 0:
            logger.info(f"  top30: {i}/{n} dates ({d.date()})")

    logger.info(f"Built top30 for {len(result)} dates")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=2013)
    parser.add_argument("--end", type=int, default=2018)
    args = parser.parse_args()

    logger.info(f"Building fallback top30: {args.start}-{args.end}")

    # Step 1: Build close matrix
    close_matrix = build_close_matrix(args.start, args.end)
    logger.info(f"Close matrix: {close_matrix.shape}")

    # Step 2: Build top30
    top30 = build_top30(close_matrix)

    # Step 3: Save
    rows = []
    for d, codes in top30.items():
        for rank, code in enumerate(codes):
            rows.append({"date": d, "code": code, "rank": rank})

    result_df = pd.DataFrame(rows)
    result_df.to_parquet(OUTPUT_PATH, index=False)
    logger.info(f"Saved {len(result_df)} rows to {OUTPUT_PATH}")

    # Quick stats
    dates_covered = len(result_df["date"].unique())
    codes_covered = len(result_df["code"].unique())
    logger.info(f"Coverage: {dates_covered} dates, {codes_covered} codes")


if __name__ == "__main__":
    main()
