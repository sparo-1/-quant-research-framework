#!/usr/bin/env python3
"""
Stage 0: Replay Infrastructure — 生成全量 position_registry + winner_flag

从股票价格数据 + 选股信号出发，模拟完整持仓生命周期，
输出 position_registry.parquet 供 WPI/Regime/Industry 模块消费。

不同于 run_portfolio_replay.py（侧重回测收益），这个脚本侧重：
  - 记录每日每笔持仓的完整状态
  - 计算 winner_flag (Day10 confirmation)
  - 输出可直接被 Decision Engine / WPI 消费的 registry

用法:
  python scripts/build_replay_registry.py                    # 2019-2026 (默认)
  python scripts/build_replay_registry.py --start 2013-01-01 # 2013-2026
  python scripts/build_replay_registry.py --dry-run          # 只跑一个月测试
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import time
import pandas as pd
import numpy as np
from datetime import date, timedelta
from collections import defaultdict
from loguru import logger

from src.config import DAILY_DIR, DATA_DIR

# ── Default params ──
DEFAULT_CAPITAL = 1_000_000
MAX_POSITIONS = 15
WINNER_THRESHOLD = 0.10       # day10_return > 10% → WINNER
LOSER_THRESHOLD = -0.05       # day10_return < -5% → LOSER
HARD_STOP = -0.12
WINNER_PROTECTION_DAYS = 15
STALE_MAX_DAYS = 360          # hard max holding — force rotation
WINNER_MAX_DAYS = 720         # winners get extended but still eventually exit
SINGLE_POSITION_LIMIT = 0.15  # 15% single position cap
PIT_FILTER = True             # only allow stocks that existed at the time

# Output
REGISTRY_OUTPUT = DATA_DIR / "position_registry_replay.parquet"
TOP30_PATH = DATA_DIR / "daily_top30_full.parquet"
FALLBACK_TOP30_PATH = DATA_DIR / "fallback_top30_2013_2018.parquet"


def build_pit_universe() -> dict[str, int]:
    """
    Scan all parquet files to determine each stock's first available year.
    Returns {code: first_year}.
    Used for PIT (Point-In-Time) filtering — only allow stocks that existed.
    """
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


_PIT_UNIVERSE = None

def get_pit_universe() -> dict[str, int]:
    global _PIT_UNIVERSE
    if _PIT_UNIVERSE is None:
        _PIT_UNIVERSE = build_pit_universe()
    return _PIT_UNIVERSE


def filter_pit(codes: list[str], year: int) -> list[str]:
    """Filter codes to only those that existed in or before the given year."""
    if not PIT_FILTER:
        return codes
    pit = get_pit_universe()
    return [c for c in codes if pit.get(c, 9999) <= year]


def load_stock_data(code: str) -> pd.DataFrame | None:
    """Load daily data for a stock across all years."""
    parts = []
    for y in range(2013, 2027):
        year_dir = DAILY_DIR / code[:3]
        year_file = year_dir / f"{code}_{y}.parquet"
        if year_file.exists():
            df = pd.read_parquet(year_file)
            if "date" not in df.columns and df.index.name != "date":
                df.index = pd.to_datetime(df.index)
            elif "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            parts.append(df)

    if not parts:
        return None

    combined = pd.concat(parts).sort_index()
    # Deduplicate index
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined


def get_trading_dates(start: str = "2013-01-01", end: str = "2026-06-06") -> list[pd.Timestamp]:
    """Get all trading days in range using a sample stock."""
    sample = load_stock_data("000001")
    if sample is None:
        return pd.date_range(start, end, freq="B").tolist()
    mask = (sample.index >= start) & (sample.index <= end)
    return sorted(sample.index[mask].tolist())


def get_top30_for_date(d: pd.Timestamp, top30_dict: dict) -> list[str]:
    """Get top 30 candidates for a date from pre-loaded top30 data."""
    codes = top30_dict.get(d, set())
    if codes:
        return sorted(codes)

    # Fallback: try nearest date within 3 days
    for offset in range(1, 4):
        for sign in [-1, 1]:
            try_date = d + pd.Timedelta(days=offset * sign)
            codes = top30_dict.get(try_date, set())
            if codes:
                return sorted(codes)

    return []


def build_fallback_top30(dates: list[pd.Timestamp]) -> dict:
    """
    Build a simple momentum-based top30 for dates not covered by daily_top30_full.
    Uses 20d return ranking across available stocks.
    """
    logger.info("Building fallback top30 via momentum ranking...")

    # Collect all stock codes
    all_codes = set()
    for y in range(2013, 2027):
        for prefix in ["000", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689"]:
            year_dir = DAILY_DIR / prefix
            if not year_dir.exists():
                continue
            for f in year_dir.glob(f"*_{y}.parquet"):
                all_codes.add(f.stem.rsplit("_", 1)[0])

    all_codes = sorted(all_codes)
    logger.info(f"  {len(all_codes)} unique stocks")

    result = {}
    batch_size = 60
    for i in range(0, len(dates), batch_size):
        batch = dates[i:i + batch_size]
        for d in batch:
            scores = []
            for code in all_codes:
                df = load_stock_data(code)
                if df is None or df.empty:
                    continue
                # Find data on or before d
                before = df[df.index <= d]
                if len(before) < 30:
                    continue
                close = before["close"]
                ret_20d = (close.iloc[-1] / close.iloc[-min(20, len(close))] - 1)
                ret_60d = (close.iloc[-1] / close.iloc[-min(60, len(close))] - 1)
                score = ret_20d * 0.6 + ret_60d * 0.4
                scores.append((code, score))

            scores.sort(key=lambda x: x[1], reverse=True)
            result[d] = set(c[0] for c in scores[:30])

        if (i // batch_size) % 10 == 0:
            logger.info(f"  top30: {min(i + batch_size, len(dates))}/{len(dates)} dates")

    return result


def run_replay(
    start_date: str = "2019-01-01",
    end_date: str = "2026-06-06",
    capital: float = DEFAULT_CAPITAL,
    max_positions: int = MAX_POSITIONS,
    dry_run: bool = False,
) -> pd.DataFrame:
    """
    Run portfolio simulation and return position_registry DataFrame.

    Returns a DataFrame compatible with position_registry schema,
    with added winner_flag column.
    """
    # ── Load top30 data ──
    top30_dict = {}
    if TOP30_PATH.exists():
        top30_df = pd.read_parquet(TOP30_PATH)
        for d, group in top30_df.groupby("date"):
            top30_dict[pd.Timestamp(d)] = set(group["code"].values)
        logger.info(f"Loaded top30: {len(top30_dict)} dates from {TOP30_PATH}")
    else:
        logger.warning("daily_top30_full.parquet not found")

    # ── Get trading dates ──
    all_dates = get_trading_dates("2013-01-01", end_date)
    dates = [d for d in all_dates if str(d.date()) >= start_date and str(d.date()) <= end_date]

    if dry_run:
        dates = dates[:60]  # ~3 months
        logger.info(f"DRY RUN: {len(dates)} trading days ({dates[0].date()} → {dates[-1].date()})")
    else:
        logger.info(f"Replay: {len(dates)} trading days ({dates[0].date()} → {dates[-1].date()})")

    # ── Fill missing top30 for 2013-2018 ──
    missing_dates = [d for d in dates if d not in top30_dict]
    if missing_dates:
        if FALLBACK_TOP30_PATH.exists():
            logger.info(f"Loading cached fallback top30 from {FALLBACK_TOP30_PATH}")
            fb_df = pd.read_parquet(FALLBACK_TOP30_PATH)
            for d, group in fb_df.groupby("date"):
                top30_dict[pd.Timestamp(d)] = set(group["code"].values)
            logger.info(f"  Loaded {len(fb_df['date'].unique())} dates")
        else:
            logger.info(f"Building fallback top30 for {len(missing_dates)} missing dates...")
            fallback = build_fallback_top30(missing_dates)
            top30_dict.update(fallback)

    # ── Portfolio state ──
    positions: dict[str, dict] = {}  # code → {entry_date, entry_price, shares, d10_return, day10_locked}
    cash = capital
    registry_rows = []

    # Warm-up: preload stock data cache
    stock_cache: dict[str, pd.DataFrame] = {}

    def get_price(code: str, d: pd.Timestamp) -> float | None:
        if code not in stock_cache:
            stock_cache[code] = load_stock_data(code)
        df = stock_cache[code]
        if df is None or df.empty:
            return None
        before = df[df.index <= d]
        if before.empty:
            return None
        return float(before["close"].iloc[-1])

    def classify_winner(d10_return: float | None, cum_return: float) -> str:
        signal = d10_return if d10_return is not None else cum_return
        if signal > WINNER_THRESHOLD:
            return "WINNER"
        elif signal < LOSER_THRESHOLD:
            return "LOSER"
        return "NEUTRAL"

    # ── Main simulation loop ──
    total_dates = len(dates)
    start_time = time.time()

    for day_idx, today in enumerate(dates):
        if day_idx % 250 == 0:
            elapsed = time.time() - start_time
            eta = (elapsed / (day_idx + 1)) * (total_dates - day_idx) if day_idx > 0 else 0
            logger.info(f"Replay: {day_idx}/{total_dates} days ({day_idx/total_dates*100:.0f}%) "
                        f"| positions={len(positions)} | ETA={eta/60:.0f}m")

        # ── Check exits ──
        exit_codes = []
        for code, pos in list(positions.items()):
            close_price = get_price(code, today)
            if close_price is None:
                exit_codes.append(code)
                continue

            cum_return = (close_price / pos["entry_price"] - 1)
            holding_days = (today.date() - pos["entry_date"]).days
            d10r = pos.get("day10_return")

            # Day10 lock
            if holding_days >= 10 and d10r is None:
                entry_day = pd.Timestamp(pos["entry_date"])
                entry_close = get_price(code, entry_day)
                if entry_close and entry_close > 0:
                    # Find close at day10
                    d10_date = today
                    d10_close = get_price(code, d10_date)
                    if d10_close:
                        pos["day10_return"] = (d10_close / entry_close - 1)

            # Update cum_return
            pos["cum_return"] = cum_return
            pos["close"] = close_price
            pos["holding_days"] = holding_days

            # Hard stop — always triggers regardless of holding days
            if cum_return <= HARD_STOP:
                exit_codes.append(code)
                continue

            # Determine max holding based on winner status
            d10r = pos.get("day10_return")
            if d10r is not None and d10r > WINNER_THRESHOLD:
                max_hold = WINNER_MAX_DAYS  # winners get 720d
            else:
                max_hold = STALE_MAX_DAYS   # others get 360d

            # Hard max holding — force rotation to prevent infinite hold
            if holding_days > max_hold:
                exit_codes.append(code)
                continue

            # Stale: held too long with minimal return (only for non-winners)
            if holding_days > STALE_MAX_DAYS and abs(cum_return) < 0.03:
                exit_codes.append(code)
                continue

        # ── Record daily snapshot ──
        for code, pos in positions.items():
            if code in exit_codes:
                continue
            registry_rows.append({
                "date": today,
                "code": code,
                "entry_date": pos["entry_date"],
                "entry_price": pos["entry_price"],
                "close": pos.get("close", 0),
                "holding_days": pos.get("holding_days", 0),
                "cum_return": pos.get("cum_return", 0.0),
                "position_size": pos.get("shares", 0),
            })

        # ── Execute exits ──
        for code in exit_codes:
            if code in positions:
                close_price = positions[code].get("close", 0)
                shares = positions[code]["shares"]
                sell_amount = close_price * shares * 100  # assuming 100 shares/lot
                cash += sell_amount * (1 - 0.00175)  # 0.175% sell cost
                del positions[code]

        # ── Fill slots ──
        slots = max_positions - len(positions)
        if slots > 0:
            candidates = get_top30_for_date(today, top30_dict)

            # Exclude already held
            candidates = [c for c in candidates if c not in positions]

            # PIT filter: only allow stocks that existed at that time
            if PIT_FILTER:
                year = today.year
                candidates = filter_pit(candidates, year)

            # Buy top candidates
            for code in candidates[:slots]:
                price = get_price(code, today)
                if price is None or price <= 0:
                    continue

                # Position sizing: equal weight up to single position limit
                target_weight = min(1.0 / max_positions, SINGLE_POSITION_LIMIT)
                target_amount = capital * target_weight

                if target_amount > cash / max(slots, 1):
                    target_amount = cash / max(slots, 1)

                shares = int(target_amount / (price * 100))
                if shares <= 0:
                    continue

                cost = shares * price * 100 * (1 + 0.00125)  # 0.125% buy cost
                if cost > cash:
                    continue

                cash -= cost
                positions[code] = {
                    "entry_date": today.date(),
                    "entry_price": price,
                    "shares": shares,
                    "day10_return": None,
                    "cum_return": 0.0,
                    "close": price,
                    "holding_days": 0,
                }

    # ── Build output DataFrame ──
    if not registry_rows:
        logger.error("No registry rows generated!")
        return pd.DataFrame()

    result = pd.DataFrame(registry_rows)
    result["date"] = pd.to_datetime(result["date"])
    result = result.set_index("date").sort_index()

    # ── Compute winner_flag ──
    logger.info("Computing winner_flag...")
    winner_flags = []
    d10_returns = []

    for idx, row in result.iterrows():
        code = row["code"]
        hd = row["holding_days"]
        cr = row["cum_return"]

        # Get day10 return for this position
        entry_date = row["entry_date"]
        if isinstance(entry_date, pd.Timestamp):
            entry_date = entry_date.date()

        # Find the row where this position hit day 10
        code_rows = result[result["code"] == code]
        d10_val = None

        for idx2, row2 in code_rows.iterrows():
            hd2 = row2["holding_days"]
            if hd2 >= 10 and d10_val is None:
                d10_val = row2["cum_return"]
                break

        d10_returns.append(d10_val)
        winner_flags.append(classify_winner(d10_val, cr))

    result["day10_return"] = d10_returns
    result["winner_flag"] = winner_flags

    # ── Save ──
    result.to_parquet(REGISTRY_OUTPUT, index=True)

    # Stats
    total_rows = len(result)
    winner_pct = (result["winner_flag"] == "WINNER").mean() * 100
    logger.info(f"Registry saved: {total_rows} rows, {len(result['code'].unique())} unique codes")
    logger.info(f"Winner %: {winner_pct:.1f}%")
    logger.info(f"Date range: {result.index.min().date()} → {result.index.max().date()}")

    return result


def main():
    global REGISTRY_OUTPUT

    parser = argparse.ArgumentParser(description="Build replay position registry")
    parser.add_argument("--start", default="2019-01-01", help="Start date")
    parser.add_argument("--end", default="2026-06-06", help="End date")
    parser.add_argument("--capital", type=float, default=DEFAULT_CAPITAL)
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument("--dry-run", action="store_true", help="Only run ~3 months")
    parser.add_argument("--output", default=str(REGISTRY_OUTPUT), help="Output path")
    args = parser.parse_args()

    REGISTRY_OUTPUT = Path(args.output)

    logger.info(f"Stage 0 Replay: {args.start} → {args.end}")
    logger.info(f"  Capital: {args.capital:,.0f}")
    logger.info(f"  Max positions: {args.max_positions}")
    logger.info(f"  Output: {REGISTRY_OUTPUT}")

    df = run_replay(
        start_date=args.start,
        end_date=args.end,
        capital=args.capital,
        max_positions=args.max_positions,
        dry_run=args.dry_run,
    )

    if df.empty:
        logger.error("No data generated")
        return

    # Quick audit
    print("\n" + "=" * 60)
    print("  Stage 0 Replay — Quick Audit")
    print("=" * 60)
    print(f"  Total rows:     {len(df):,}")
    print(f"  Unique codes:   {len(df['code'].unique()):,}")
    print(f"  Date range:     {df.index.min().date()} → {df.index.max().date()}")

    if "winner_flag" in df.columns:
        flags = df["winner_flag"].value_counts()
        for k, v in sorted(flags.items()):
            print(f"  {k}:             {v:,} ({v/len(df)*100:.1f}%)")

    # Annual winner ratio
    if "winner_flag" in df.columns:
        print(f"\n  {'Year':<6s} {'Rows':>8s} {'Winner%':>8s}")
        print(f"  {'-'*25}")
        for y in range(2013, 2027):
            year_data = df[df.index.year == y]
            if len(year_data) == 0:
                continue
            wpct = (year_data["winner_flag"] == "WINNER").mean() * 100
            print(f"  {y:<6d} {len(year_data):>8,} {wpct:>7.1f}%")

    print("=" * 60)
    print(f"  Output: {REGISTRY_OUTPUT}")
    print("=" * 60)


if __name__ == "__main__":
    main()
