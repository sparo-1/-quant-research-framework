#!/usr/bin/env python3
"""
Stage 0 v2: Build Holding-Independent Winner Lifecycle Dataset

核心区别：不依赖 V7 交易行为。只跟踪股票进入候选池后的客观价格表现。
回答的问题：「这只股票作为赢家，客观活了多久？」
而不是：「V7 拿住了多久？」

方法：
  对于每个交易日进入 Top30 候选池的股票：
    1. 记录 entry 价格
    2. 跟踪 Day10, Day20, Day30, Day60, Day90, Day180, Day360, Day720 forward return
    3. 找到峰值日期和峰值收益
    4. 定义「赢家阶段」= 从 entry 到 cum_return 首次跌破 X% 以下的天数
    5. 完全不依赖 V7 持仓决策

输出: data/winner_lifecycle.parquet — 每笔候选 entry 一行，含完整生命周期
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

# Output
LIFECYCLE_PATH = DATA_DIR / "winner_lifecycle.parquet"
TOP30_PATH = DATA_DIR / "daily_top30_full.parquet"
FALLBACK_TOP30_PATH = DATA_DIR / "fallback_top30_2013_2018.parquet"

# Horizon checkpoints (trading days after entry)
HORIZONS = [5, 10, 15, 20, 30, 60, 90, 120, 180, 270, 360, 540, 720]

# Winner classification (same as V7)
WINNER_THRESHOLD = 0.10    # Day10 > 10% → WINNER
LOSER_THRESHOLD = -0.05    # Day10 < -5% → LOSER


def load_stock_data(code: str) -> pd.DataFrame | None:
    """Load all years of data for a stock."""
    parts = []
    for y in range(2013, 2027):
        year_dir = DAILY_DIR / code[:3]
        year_file = year_dir / f"{code}_{y}.parquet"
        if year_file.exists():
            df = pd.read_parquet(year_file)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            elif isinstance(df.index, pd.DatetimeIndex):
                pass
            else:
                continue
            if "close" not in df.columns:
                continue
            parts.append(df[["close"]].copy())
    if not parts:
        return None
    combined = pd.concat(parts).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined


def get_pit_universe() -> dict[str, int]:
    """Return {code: first_available_year}."""
    pit = {}
    for y in range(2013, 2027):
        for prefix in ["000", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689"]:
            year_dir = DAILY_DIR / prefix
            if not year_dir.exists():
                continue
            for f in year_dir.glob(f"*_{y}.parquet"):
                code = f.stem.rsplit("_", 1)[0]
                if code not in pit:
                    pit[code] = y
    return pit


def load_top30() -> dict[pd.Timestamp, set]:
    """Load combined top30 from 2013-2026."""
    top30 = {}
    # 2019-2026
    if TOP30_PATH.exists():
        df = pd.read_parquet(TOP30_PATH)
        for d, group in df.groupby("date"):
            top30[pd.Timestamp(d)] = set(group["code"].values)
        logger.info(f"Loaded top30 2019-2026: {len(df['date'].unique())} dates")
    # 2013-2018 fallback
    if FALLBACK_TOP30_PATH.exists():
        df = pd.read_parquet(FALLBACK_TOP30_PATH)
        for d, group in df.groupby("date"):
            top30[pd.Timestamp(d)] = set(group["code"].values)
        logger.info(f"Loaded top30 2013-2018: {len(df['date'].unique())} dates")
    return top30


def compute_lifecycle(
    code: str,
    entry_date: pd.Timestamp,
    price_data: pd.DataFrame,
    trading_dates: list[pd.Timestamp],
) -> dict | None:
    """
    For one stock entry, compute its full lifecycle.

    Returns dict with forward returns at each horizon, peak info, and survival duration.
    """
    # Find entry_date index in trading_dates
    try:
        entry_idx = trading_dates.index(entry_date)
    except ValueError:
        return None

    entry_price = price_data.loc[entry_date, "close"]
    if entry_price <= 0:
        return None

    result = {
        "code": code,
        "entry_date": entry_date,
        "entry_price": entry_price,
    }

    # Track cumulative return at each horizon
    cum_returns = {}
    peak_return = 0.0
    peak_date = entry_date
    peak_idx = entry_idx
    survival_days = 0  # days until cum_return drops below -10% from peak or entry

    for h in HORIZONS:
        h_idx = entry_idx + h
        if h_idx >= len(trading_dates):
            cum_returns[f"ret_{h}d"] = None
            continue

        h_date = trading_dates[h_idx]
        try:
            h_price = price_data.loc[h_date, "close"]
        except KeyError:
            # Try nearest
            nearby = price_data[price_data.index <= h_date]
            if nearby.empty:
                cum_returns[f"ret_{h}d"] = None
                continue
            h_price = nearby["close"].iloc[-1]

        ret = (h_price / entry_price - 1)
        cum_returns[f"ret_{h}d"] = round(ret, 6)

        # Track peak
        if ret > peak_return:
            peak_return = ret
            peak_date = h_date
            peak_idx = h_idx

    # Compute survival: days until cum_return drops below 0 from entry for non-winners
    # For winners: days until cum_return drops below 50% of peak
    d10_ret = cum_returns.get("ret_10d")
    is_winner = d10_ret is not None and d10_ret > WINNER_THRESHOLD
    is_loser = d10_ret is not None and d10_ret < LOSER_THRESHOLD

    # Survival: find when cum_return first goes negative (for non-winners)
    # or drops below 30% of peak (for winners)
    survival_date = entry_date
    for h in range(1, min(len(trading_dates) - entry_idx, 1080)):
        check_idx = entry_idx + h
        if check_idx >= len(trading_dates):
            break
        check_date = trading_dates[check_idx]
        try:
            check_price = price_data.loc[check_date, "close"]
        except KeyError:
            continue
        check_ret = (check_price / entry_price - 1)

        if is_winner:
            # Winner: consider "dead" when ret drops below 30% of peak
            death_threshold = peak_return * 0.3
            if check_ret < death_threshold and check_idx > peak_idx:
                survival_date = check_date
                survival_days = h
                break
        else:
            # Non-winner: consider "dead" when ret goes negative
            if check_ret < 0:
                survival_date = check_date
                survival_days = h
                break
    else:
        survival_days = min(len(trading_dates) - entry_idx, 1080)

    result.update(cum_returns)
    result.update({
        "winner_flag": "WINNER" if is_winner else ("LOSER" if is_loser else "NEUTRAL"),
        "d10_return": d10_ret,
        "peak_return": round(peak_return, 6),
        "peak_date": peak_date,
        "peak_days": int((peak_date - entry_date).days) if peak_date > entry_date else 0,
        "survival_days": survival_days,
        "survival_date": survival_date,
    })

    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default="2026-06-06")
    parser.add_argument("--sample-rate", type=int, default=1,
                        help="Sample every N entry dates (1=all)")
    args = parser.parse_args()

    logger.info(f"Building Winner Lifecycle Dataset: {args.start} → {args.end}")

    # Load top30
    top30 = load_top30()
    pit = get_pit_universe()
    logger.info(f"PIT universe: {len(pit)} codes")

    # Get trading dates from a sample stock
    sample = load_stock_data("000001")
    all_dates = sorted(d for d in sample.index if str(d.date()) >= args.start and str(d.date()) <= args.end)
    logger.info(f"Trading dates: {len(all_dates)}")

    # For each date, for each new entry in top30, track its lifecycle
    # But to avoid duplicate work, we only track each (code, entry_date) once
    entries = {}  # (code, entry_date) → True
    entry_dates_map = defaultdict(set)  # date → {codes}

    date_set = set(all_dates)
    for d in sorted(top30.keys()):
        if d not in date_set:
            continue
        codes = top30[d]
        for code in codes:
            if (code, d) not in entries:
                entries[(code, d)] = True
                entry_dates_map[d].add(code)

    total_entries = len(entries)
    logger.info(f"Unique entries to track: {total_entries}")

    # Sample if needed
    if args.sample_rate > 1:
        sampled = list(entries.keys())[::args.sample_rate]
        entries = {k: True for k in sampled}
        logger.info(f"Sampled: {len(entries)} entries")

    # Process
    stock_cache = {}
    results = []
    processed = 0
    start_time = time.time()

    for (code, entry_date), _ in entries.items():
        if code not in stock_cache:
            stock_cache[code] = load_stock_data(code)

        price_data = stock_cache[code]
        if price_data is None or entry_date not in price_data.index:
            continue

        # PIT filter
        entry_year = entry_date.year
        if pit.get(code, 9999) > entry_year:
            continue

        lifecycle = compute_lifecycle(code, entry_date, price_data, all_dates)
        if lifecycle:
            results.append(lifecycle)

        processed += 1
        if processed % 5000 == 0:
            elapsed = time.time() - start_time
            rate = processed / elapsed
            eta = (total_entries - processed) / rate / 60 if rate > 0 else 0
            logger.info(f"  {processed}/{total_entries} ({processed/total_entries*100:.0f}%) "
                        f"rate={rate:.0f}/s ETA={eta:.1f}m")

    # Save
    if not results:
        logger.error("No results generated!")
        return

    df = pd.DataFrame(results)
    df["entry_date"] = pd.to_datetime(df["entry_date"])
    df = df.set_index("entry_date").sort_index()

    # Save with proper schema
    df.to_parquet(LIFECYCLE_PATH, index=True)
    logger.info(f"Saved {len(df)} entries to {LIFECYCLE_PATH}")

    # Quick stats
    print("\n" + "=" * 65)
    print("  Winner Lifecycle Dataset Summary")
    print("=" * 65)
    print(f"  Total entries:     {len(df):,}")
    print(f"  Unique codes:      {df['code'].nunique():,}")
    print(f"  Date range:        {df.index.min().date()} → {df.index.max().date()}")

    if "winner_flag" in df.columns:
        for flag in ["WINNER", "NEUTRAL", "LOSER"]:
            n = (df["winner_flag"] == flag).sum()
            print(f"  {flag}:             {n:,} ({n/len(df)*100:.1f}%)")

    if "survival_days" in df.columns:
        winners = df[df["winner_flag"] == "WINNER"]
        if len(winners) > 0:
            print(f"\n  WINNER survival (days):")
            print(f"    Mean:   {winners['survival_days'].mean():.0f}d")
            print(f"    Median: {winners['survival_days'].median():.0f}d")
            print(f"    P90:    {winners['survival_days'].quantile(0.90):.0f}d")
            print(f"    P10:    {winners['survival_days'].quantile(0.10):.0f}d")

    if "peak_return" in df.columns:
        w = df[df["winner_flag"] == "WINNER"]
        if len(w) > 0:
            print(f"\n  WINNER peak return:")
            print(f"    Mean:   {w['peak_return'].mean()*100:.1f}%")
            print(f"    Median: {w['peak_return'].median()*100:.1f}%")
            print(f"    Max:    {w['peak_return'].max()*100:.1f}%")

    print("=" * 65)


if __name__ == "__main__":
    main()
