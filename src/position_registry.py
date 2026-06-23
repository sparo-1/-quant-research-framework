"""
Position Lifecycle Database v1 — 事实层（Facts only）

记录每只持仓的每日快照，不包含任何派生结论（state/winner_flag 等）。
所有派生字段可由事实重新计算，确保 Schema 长期稳定。

Schema:
  date           snapshot date (index)
  code           6-digit stock code
  entry_date     date position was entered
  entry_price    entry price
  close          today's closing price
  holding_days   calendar days since entry
  cum_return     cumulative return since entry
  position_size  number of shares held
"""

from pathlib import Path
from datetime import date, datetime
import pandas as pd
from loguru import logger

from src.config import DATA_DIR

# Default: real account (150K, autonomous)
ACCOUNT = "real"

def set_account(name: str):
    """Switch between 'real' and 'competition' account registries."""
    global ACCOUNT, REGISTRY_PATH
    ACCOUNT = name
    if name == "competition":
        REGISTRY_PATH = DATA_DIR / "position_registry_competition.parquet"
    else:
        REGISTRY_PATH = DATA_DIR / "position_registry.parquet"

REGISTRY_PATH = DATA_DIR / "position_registry.parquet"

SCHEMA_COLUMNS = [
    "code",
    "entry_date",
    "entry_price",
    "close",
    "holding_days",
    "cum_return",
    "position_size",
]


def record_snapshot(
    holdings: dict[str, dict],
    snapshot_date: date | None = None,
) -> pd.DataFrame:
    """
    Record one row per holding for today.

    Args:
        holdings: {code: {"shares": int, "entry_date": date, "entry_price": float}}
        snapshot_date: defaults to today

    Returns:
        DataFrame of the new snapshot rows
    """
    if snapshot_date is None:
        snapshot_date = date.today()

    from src.data_fetcher import _load_cache
    from src.config import DAILY_DIR

    rows = []
    for code, info in holdings.items():
        # Get today's close
        df = _load_cache(code, DAILY_DIR)
        if df is None or df.empty or "close" not in df.columns:
            logger.warning(f"PositionRegistry: no data for {code}, skip")
            continue

        # Find the most recent close on or before snapshot_date
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df = df.sort_index()
        mask = df.index <= pd.Timestamp(snapshot_date)
        if not mask.any():
            logger.warning(f"PositionRegistry: no data <= {snapshot_date} for {code}")
            continue
        close = float(df.loc[mask, "close"].iloc[-1])

        entry_date = info.get("entry_date", snapshot_date)
        if isinstance(entry_date, str):
            entry_date = date.fromisoformat(entry_date)
        entry_price = float(info.get("entry_price", close))

        holding_days = (snapshot_date - entry_date).days
        cum_return = (close / entry_price - 1) if entry_price > 0 else 0.0

        rows.append({
            "code": code,
            "entry_date": entry_date,
            "entry_price": entry_price,
            "close": close,
            "holding_days": holding_days,
            "cum_return": cum_return,
            "position_size": int(info.get("shares", 0)),
        })

    if not rows:
        return pd.DataFrame()

    new_df = pd.DataFrame(rows)
    new_df["date"] = pd.Timestamp(snapshot_date)
    new_df = new_df.set_index("date")
    new_df = new_df[SCHEMA_COLUMNS]

    # Append to existing registry (or create new)
    if REGISTRY_PATH.exists():
        existing = pd.read_parquet(REGISTRY_PATH)
        # Dedup: remove any existing rows for same (date, code)
        existing_idx = existing.reset_index()
        existing_idx["date"] = pd.to_datetime(existing_idx["date"])
        existing_idx = existing_idx.set_index(["date", "code"])

        new_idx = new_df.reset_index()
        new_idx["date"] = pd.to_datetime(new_idx["date"])
        new_idx = new_idx.set_index(["date", "code"])

        # Remove old entries for same date+codes
        existing_idx = existing_idx[~existing_idx.index.isin(new_idx.index)]
        combined = pd.concat([existing_idx, new_idx]).sort_index()
        combined = combined.reset_index()
        combined["date"] = pd.to_datetime(combined["date"])
        combined = combined.set_index("date")
        combined = combined[SCHEMA_COLUMNS]
    else:
        combined = new_df

    combined.to_parquet(REGISTRY_PATH, index=True)
    logger.info(f"PositionRegistry: recorded {len(rows)} holdings @ {snapshot_date} ({REGISTRY_PATH})")
    return new_df


def read_registry(
    codes: list[str] | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
) -> pd.DataFrame:
    """Read position registry with optional filters."""
    if not REGISTRY_PATH.exists():
        return pd.DataFrame(columns=SCHEMA_COLUMNS)

    df = pd.read_parquet(REGISTRY_PATH)
    if df.index.name != "date":
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
            df = df.set_index("date")

    if codes:
        df = df[df["code"].isin(codes)]
    if start_date:
        df = df[df.index >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df.index <= pd.Timestamp(end_date)]

    return df


def backfill_from(
    holdings: dict[str, dict],
    from_date: date,
    to_date: date | None = None,
) -> int:
    """
    Backfill position registry from a start date.
    For each calendar day in [from_date, to_date], records the close price.

    Returns number of rows written.
    """
    if to_date is None:
        to_date = date.today()

    from src.data_fetcher import _load_cache
    from src.config import DAILY_DIR

    date_range = pd.date_range(from_date, to_date, freq="B")  # business days
    total_rows = 0

    for d in date_range:
        d_date = d.date()
        rows = []
        for code, info in holdings.items():
            df = _load_cache(code, DAILY_DIR)
            if df is None or df.empty:
                continue
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            mask = df.index <= pd.Timestamp(d_date)
            if not mask.any():
                continue
            close = float(df.loc[mask, "close"].iloc[-1])

            entry_date = info.get("entry_date", d_date)
            if isinstance(entry_date, str):
                entry_date = date.fromisoformat(entry_date)
            entry_price = float(info.get("entry_price", close))

            holding_days = max(0, (d_date - entry_date).days)
            cum_return = (close / entry_price - 1) if entry_price > 0 else 0.0

            rows.append({
                "code": code,
                "entry_date": entry_date,
                "entry_price": entry_price,
                "close": close,
                "holding_days": holding_days,
                "cum_return": cum_return,
                "position_size": int(info.get("shares", 0)),
            })

        if rows:
            day_df = pd.DataFrame(rows)
            day_df["date"] = pd.Timestamp(d_date)
            day_df = day_df.set_index("date")
            day_df = day_df[SCHEMA_COLUMNS]
            total_rows += len(day_df)

    logger.info(f"PositionRegistry: backfilled {total_rows} rows from {from_date} to {to_date}")
    return total_rows


def summary(reference_date: date | None = None) -> dict:
    """Quick summary of current position registry state."""
    if not REGISTRY_PATH.exists():
        return {"exists": False, "holdings": 0, "first_date": None, "last_date": None}

    df = pd.read_parquet(REGISTRY_PATH)
    if "date" not in df.columns and df.index.name != "date":
        return {"exists": True, "error": "no date column"}

    if df.index.name == "date":
        dates = df.index
    else:
        dates = pd.to_datetime(df["date"])

    if reference_date:
        latest = df[dates <= pd.Timestamp(reference_date)]
    else:
        latest = df

    if latest.empty:
        return {"exists": True, "holdings": 0}

    last_date = dates.max()
    latest_snapshot = df[dates == last_date]

    return {
        "exists": True,
        "holdings": len(latest_snapshot),
        "first_date": dates.min().strftime("%Y-%m-%d") if hasattr(dates.min(), "strftime") else str(dates.min()),
        "last_date": last_date.strftime("%Y-%m-%d") if hasattr(last_date, "strftime") else str(last_date),
        "latest_codes": sorted(latest_snapshot["code"].tolist()),
    }
