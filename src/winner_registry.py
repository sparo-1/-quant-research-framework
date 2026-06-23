"""
Winner Registry v1 — 赢家聚合统计

Phase 4: 从 Decision Engine 输出中聚合赢家统计。
        不产生新决策，只提供可查询的统计数据。

输出:
  data/winner_registry.parquet — 每日一行，赢家统计快照

字段:
  date             快照日期
  total_positions  总持仓数
  winner_count     赢家数量
  winner_ratio     赢家占比
  winner_avg_return 赢家平均收益
  loser_count      输家数量
  neutral_count    中性数量
  winner_codes     赢家股票列表
"""

from datetime import date
import pandas as pd
import numpy as np
from loguru import logger

import src.position_registry as _pr
from src.position_registry import read_registry
from src.config import DATA_DIR

WINNER_REGISTRY_PATH = DATA_DIR / "winner_registry.parquet"

def set_account(name: str):
    """Switch between 'real' and 'competition' account registries."""
    global WINNER_REGISTRY_PATH
    if name == "competition":
        WINNER_REGISTRY_PATH = DATA_DIR / "winner_registry_competition.parquet"
    else:
        WINNER_REGISTRY_PATH = DATA_DIR / "winner_registry.parquet"


def compute_daily_stats(snapshot_date: date | None = None) -> dict:
    """
    Compute winner statistics for the latest snapshot.

    Returns a dict with all stats.
    """
    if not _pr.REGISTRY_PATH.exists():
        return {"error": "registry not found"}

    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if df.index.name == "date":
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    if snapshot_date is None:
        snapshot_date = df["date"].max().date()
    latest_date = pd.Timestamp(snapshot_date)

    latest = df[df["date"] == latest_date]
    if latest.empty:
        return {"error": f"no data for {snapshot_date}"}

    total = len(latest)

    if "winner_flag" not in latest.columns:
        return {"error": "winner_flag not in registry (run Decision Engine first)"}

    winners = latest[latest["winner_flag"] == "WINNER"]
    losers = latest[latest["winner_flag"] == "LOSER"]
    neutrals = latest[latest["winner_flag"] == "NEUTRAL"]

    winner_count = len(winners)
    loser_count = len(losers)
    neutral_count = len(neutrals)
    winner_ratio = winner_count / total if total > 0 else 0.0
    winner_avg_return = float(winners["cum_return"].mean()) if winner_count > 0 else 0.0

    # Winner quality: % of winners with cum_return > 20%
    if winner_count > 0:
        high_quality = len(winners[winners["cum_return"] > 0.20])
        winner_quality = high_quality / winner_count
    else:
        winner_quality = 0.0

    # Average allocation weight
    if "target_weight" in latest.columns:
        avg_weight = float(latest["target_weight"].mean())
    else:
        avg_weight = 0.0

    return {
        "date": snapshot_date,
        "total_positions": total,
        "winner_count": winner_count,
        "winner_ratio": round(winner_ratio, 4),
        "winner_avg_return": round(winner_avg_return, 4),
        "winner_quality": round(winner_quality, 4),
        "loser_count": loser_count,
        "neutral_count": neutral_count,
        "avg_target_weight": round(avg_weight, 4),
        "winner_codes": sorted(winners["code"].tolist()) if winner_count > 0 else [],
        "loser_codes": sorted(losers["code"].tolist()) if loser_count > 0 else [],
    }


def update_winner_registry(snapshot_date: date | None = None):
    """
    Compute and persist winner stats for today.
    Appends one row to winner_registry.parquet.
    """
    stats = compute_daily_stats(snapshot_date)
    if "error" in stats:
        logger.warning(f"WinnerRegistry: {stats['error']}")
        return stats

    new_row = pd.DataFrame([stats])
    new_row = new_row.set_index("date")

    if WINNER_REGISTRY_PATH.exists():
        existing = pd.read_parquet(WINNER_REGISTRY_PATH)
        # Remove existing row for same date (if re-running)
        existing = existing[existing.index != pd.Timestamp(stats["date"])]
        combined = pd.concat([existing, new_row]).sort_index()
    else:
        combined = new_row

    combined.to_parquet(WINNER_REGISTRY_PATH, index=True)

    logger.info(
        f"WinnerRegistry: {stats['total_positions']} pos | "
        f"winners={stats['winner_count']}/{stats['winner_ratio']:.0%} | "
        f"avg_return={stats['winner_avg_return']:+.1%} | "
        f"quality={stats['winner_quality']:.0%} | "
        f"avg_weight={stats['avg_target_weight']:.0%}"
    )
    return stats


def get_winner_trend(lookback: int = 5) -> dict:
    """Get winner ratio trend over last N days."""
    if not WINNER_REGISTRY_PATH.exists():
        return {"trend": "no_data"}

    df = pd.read_parquet(WINNER_REGISTRY_PATH)
    if len(df) < 2:
        return {"trend": "insufficient_data"}

    recent = df.tail(lookback)
    current = float(recent["winner_ratio"].iloc[-1])
    prev = float(recent["winner_ratio"].iloc[0])

    if current > prev * 1.2:
        trend = "improving"
    elif current < prev * 0.8:
        trend = "deteriorating"
    else:
        trend = "stable"

    return {
        "trend": trend,
        "current_ratio": round(current, 4),
        "prev_ratio": round(prev, 4),
        "lookback_days": lookback,
    }


def backfill_winner_registry():
    """Backfill winner registry from all dates in position registry."""
    if not _pr.REGISTRY_PATH.exists():
        return

    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if df.index.name == "date":
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    dates = sorted(df["date"].unique())
    all_stats = []

    for d in dates:
        stats = compute_daily_stats(d.date())
        if "error" not in stats:
            all_stats.append(stats)

    if all_stats:
        result_df = pd.DataFrame(all_stats)
        result_df = result_df.set_index("date")
        result_df.to_parquet(WINNER_REGISTRY_PATH, index=True)
        logger.info(f"WinnerRegistry backfill: {len(all_stats)} dates")


def print_winner_report():
    """Print current winner registry summary."""
    stats = compute_daily_stats()
    if "error" in stats:
        print(f"WinnerRegistry: {stats['error']}")
        return

    trend = get_winner_trend()

    print("\n" + "=" * 50)
    print(f"  Winner Registry  |  {stats['date']}")
    print("=" * 50)
    print(f"  Total Positions:    {stats['total_positions']}")
    print(f"  Winners:            {stats['winner_count']} ({stats['winner_ratio']:.0%})")
    print(f"  Winner Avg Return:  {stats['winner_avg_return']:+.1%}")
    print(f"  Winner Quality:     {stats['winner_quality']:.0%} (>20% return)")
    print(f"  Losers:             {stats['loser_count']}")
    print(f"  Neutral:            {stats['neutral_count']}")
    print(f"  Avg Target Weight:  {stats['avg_target_weight']:.0%}")
    print(f"  Trend ({trend.get('lookback_days','?')}d):        {trend.get('trend','?')}")
    if stats["winner_codes"]:
        print(f"  Winner Codes:       {stats['winner_codes']}")
    if stats["loser_codes"]:
        print(f"  Loser Codes:        {stats['loser_codes']}")
    print("=" * 50)
