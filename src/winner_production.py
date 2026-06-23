"""
Winner Production Monitor v1 — 赢家生产指数 (WPI)

GPT 基金经理视角 P1: 量化「市场是否在生产赢家」这个一阶问题。

核心假设 (待回填验证):
  - 16-18 WPI 会极低 (市场不生产赢家)
  - 2019/2020/2021 WPI 会极高 (大量长寿命赢家)
  - WPI 高 → 长持有, WPI 低 → 短持有

指标:
  new_winners_Nd     过去 N 个交易日新出现的 WINNER 数量 (归一化到 [0,1])
  winner_survival_Nd  N 天前被标记 WINNER 的持仓中, 今天仍为 WINNER 的比例
  winner_avg_lifespan 过去 N 天内退出 WINNER 的平均持有天数 (归一化到 [0,1])
  wpi                加权综合: 0.4×new + 0.3×survival + 0.3×lifespan

输出:
  data/winner_production.parquet — 每日一行
"""

from datetime import date, timedelta
import pandas as pd
import numpy as np
from loguru import logger

import src.position_registry as _pr
from src.config import DATA_DIR

WPI_PATH = DATA_DIR / "winner_production.parquet"

# ── Default parameters ──

DEFAULT_PARAMS = {
    "new_winners_window": 90,       # trading days
    "survival_window": 180,         # trading days
    "lifespan_window": 360,         # trading days
    "wpi_weights": {"new": 0.4, "survival": 0.3, "lifespan": 0.3},
    "wpi_high": 0.7,
    "wpi_low": 0.3,
    # Normalization reference points (for mapping raw values to [0,1])
    "new_winners_max_ref": 30,      # >30 new winners/90d → score=1.0
    "lifespan_max_ref": 360,        # 360d avg lifespan → score=1.0
}

SCHEMA_COLUMNS = [
    "new_winners_raw",         # raw count of new winners in window
    "new_winners_score",       # normalized [0,1]
    "winner_survival_rate",    # fraction [0,1]
    "winner_avg_lifespan_days", # raw average days
    "winner_avg_lifespan_score", # normalized [0,1]
    "wpi",                     # composite [0,1]
    "wpi_label",               # HIGH / NORMAL / LOW
    "total_winners_today",     # total WINNER count today
    "total_positions_today",   # total positions today
]


# ═══════════════════════════════════════════════
# Core computation
# ═══════════════════════════════════════════════

def compute_wpi(
    snapshot_date: date | None = None,
    params: dict | None = None,
) -> dict:
    """
    Compute Winner Production Index for a given date.

    Requires position_registry.parquet with winner_flag column
    (run Decision Engine backfill first).

    Returns dict with all WPI components.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    if not _pr.REGISTRY_PATH.exists():
        return {"error": "position_registry not found — run daily_workflow first"}

    df = pd.read_parquet(_pr.REGISTRY_PATH)

    # Normalize: ensure date is a column
    if df.index.name == "date":
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    if "winner_flag" not in df.columns:
        return {"error": "winner_flag not in registry — run Decision Engine backfill first"}

    # Determine snapshot date
    if snapshot_date is None:
        snapshot_date = df["date"].max().date()
    today = pd.Timestamp(snapshot_date)

    # Get sorted unique trading dates
    all_dates = sorted(df["date"].unique())
    if today not in all_dates:
        # Find nearest date <= today
        candidates = [d for d in all_dates if d <= today]
        if not candidates:
            return {"error": f"no data on or before {snapshot_date}"}
        today = candidates[-1]

    today_idx = all_dates.index(today)

    # ── Helper: get trading day offset ──
    def trading_days_ago(n: int) -> pd.Timestamp:
        idx = max(0, today_idx - n)
        return all_dates[idx]

    # ═══════════════════════════════════════
    # 1. New Winners Count
    # ═══════════════════════════════════════
    new_win_window = p["new_winners_window"]
    start_date = trading_days_ago(new_win_window)

    window_df = df[(df["date"] >= start_date) & (df["date"] <= today)]

    # Find codes that BECAME winner in this window
    # A code "becomes" a winner on the first day its winner_flag == "WINNER"
    # after not being WINNER previously (or being absent)
    window_codes = window_df["code"].unique()
    new_winners = set()

    for code in window_codes:
        code_data = window_df[window_df["code"] == code].sort_values("date")
        flags = code_data["winner_flag"].tolist()

        # Find first occurrence of WINNER in this window
        first_winner_idx = None
        for i, f in enumerate(flags):
            if f == "WINNER":
                first_winner_idx = i
                break

        if first_winner_idx is not None:
            # Check if it was already WINNER before this window
            before = df[(df["date"] < start_date) & (df["code"] == code)]
            before = before.sort_values("date")
            if not before.empty:
                last_flag = before["winner_flag"].iloc[-1]
                if last_flag != "WINNER":
                    new_winners.add(code)
            else:
                # First appearance ever — count as new
                new_winners.add(code)

    new_winners_raw = len(new_winners)

    # Normalize to [0,1]
    new_winners_score = min(1.0, new_winners_raw / p["new_winners_max_ref"])

    # ═══════════════════════════════════════
    # 2. Winner Survival Rate
    # ═══════════════════════════════════════
    surv_window = p["survival_window"]
    surv_start = trading_days_ago(surv_window)

    past_df = df[df["date"] == surv_start]
    past_winners = set(past_df[past_df["winner_flag"] == "WINNER"]["code"].tolist())

    today_df = df[df["date"] == today]
    today_winners = set(today_df[today_df["winner_flag"] == "WINNER"]["code"].tolist())

    if len(past_winners) > 0:
        survived = past_winners & today_winners
        survival_rate = len(survived) / len(past_winners)
    else:
        survival_rate = 1.0  # no past winners → perfect survival (avoid div/0)

    # ═══════════════════════════════════════
    # 3. Winner Average Lifespan
    # ═══════════════════════════════════════
    life_window = p["lifespan_window"]
    life_start = trading_days_ago(life_window)

    # Find winners that EXITED in this window
    # An exit is when a code had winner_flag == "WINNER" and then
    # either disappears from registry or changes to non-WINNER
    life_df = df[(df["date"] >= life_start) & (df["date"] <= today)]

    exited_lifespans = []

    # Track all codes that appear as WINNER in this window
    winner_codes_in_window = set()
    for code in life_df["code"].unique():
        code_data = life_df[life_df["code"] == code].sort_values("date")
        flags = code_data["winner_flag"].tolist()
        if "WINNER" in flags:
            winner_codes_in_window.add(code)

    for code in winner_codes_in_window:
        code_all = df[df["code"] == code].sort_values("date")

        # Find consecutive WINNER streaks
        flags = code_all["winner_flag"].tolist()
        dates_list = code_all["date"].tolist()

        in_streak = False
        streak_start_idx = None

        for i, (f, d) in enumerate(zip(flags, dates_list)):
            if f == "WINNER" and not in_streak:
                in_streak = True
                streak_start_idx = i
            elif f != "WINNER" and in_streak:
                # Streak ended
                in_streak = False
                if streak_start_idx is not None:
                    streak_start_date = dates_list[streak_start_idx]
                    streak_end_date = dates_list[i - 1]  # last WINNER day

                    # Only count if exit happened in our window
                    exit_date = dates_list[i]
                    if life_start <= exit_date <= today:
                        hd_at_exit = int(code_all.iloc[i - 1]["holding_days"])
                        exited_lifespans.append(hd_at_exit)

                    streak_start_idx = None

        # Check if streak is still ongoing at end of data
        if in_streak and streak_start_idx is not None:
            # Streak hasn't ended — don't count (still alive)
            pass

    if exited_lifespans:
        avg_lifespan = np.mean(exited_lifespans)
    else:
        avg_lifespan = 0.0

    # Normalize to [0,1]
    lifespan_score = min(1.0, avg_lifespan / p["lifespan_max_ref"])

    # ═══════════════════════════════════════
    # 4. WPI Composite
    # ═══════════════════════════════════════
    w = p["wpi_weights"]
    wpi = (
        w["new"] * new_winners_score +
        w["survival"] * survival_rate +
        w["lifespan"] * lifespan_score
    )
    wpi = round(wpi, 4)

    # Label
    if wpi >= p["wpi_high"]:
        wpi_label = "HIGH"
    elif wpi >= p["wpi_low"]:
        wpi_label = "NORMAL"
    else:
        wpi_label = "LOW"

    # Today's totals
    total_winners = len(today_winners)
    total_positions = len(today_df)

    return {
        "date": snapshot_date if isinstance(snapshot_date, date) else today.date(),
        "new_winners_raw": new_winners_raw,
        "new_winners_score": round(new_winners_score, 4),
        "winner_survival_rate": round(survival_rate, 4),
        "winner_avg_lifespan_days": round(avg_lifespan, 1),
        "winner_avg_lifespan_score": round(lifespan_score, 4),
        "wpi": wpi,
        "wpi_label": wpi_label,
        "total_winners_today": total_winners,
        "total_positions_today": total_positions,
    }


# ═══════════════════════════════════════════════
# Persistence
# ═══════════════════════════════════════════════

def update_winner_production(
    snapshot_date: date | None = None,
    params: dict | None = None,
) -> dict:
    """Compute and persist WPI for today."""
    result = compute_wpi(snapshot_date, params)
    if "error" in result:
        logger.warning(f"WPI: {result['error']}")
        return result

    new_row = pd.DataFrame([result])
    new_row = new_row.set_index("date")

    if WPI_PATH.exists():
        existing = pd.read_parquet(WPI_PATH)
        existing = existing[existing.index != pd.Timestamp(str(result["date"]))]
        combined = pd.concat([existing, new_row]).sort_index()
    else:
        combined = new_row

    # Ensure schema consistency
    for col in SCHEMA_COLUMNS:
        if col not in combined.columns:
            combined[col] = None
    combined = combined[SCHEMA_COLUMNS]
    combined.to_parquet(WPI_PATH, index=True)

    icon = {"HIGH": "●", "NORMAL": "◐", "LOW": "○"}
    logger.info(
        f"WPI: {icon.get(result['wpi_label'], '?')} {result['wpi_label']} | "
        f"wpi={result['wpi']:.3f} | "
        f"new={result['new_winners_raw']} | "
        f"survival={result['winner_survival_rate']:.0%} | "
        f"lifespan={result['winner_avg_lifespan_days']:.0f}d"
    )
    return result


def backfill_winner_production(params: dict | None = None):
    """Backfill WPI for all dates in position registry."""
    if not _pr.REGISTRY_PATH.exists():
        logger.error("WPI backfill: position_registry not found")
        return

    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if df.index.name == "date":
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    if "winner_flag" not in df.columns:
        logger.error("WPI backfill: winner_flag not in registry — run Decision Engine backfill first")
        return

    dates = sorted(df["date"].unique())
    all_results = []
    skipped = 0

    for d in dates:
        result = compute_wpi(d.date(), params)
        if "error" in result:
            skipped += 1
            continue
        all_results.append(result)

        if len(all_results) % 250 == 0:
            logger.info(f"WPI backfill: {len(all_results)}/{len(dates)} dates processed")

    if all_results:
        result_df = pd.DataFrame(all_results)
        result_df = result_df.set_index("date")
        for col in SCHEMA_COLUMNS:
            if col not in result_df.columns:
                result_df[col] = None
        result_df = result_df[SCHEMA_COLUMNS]
        result_df.to_parquet(WPI_PATH, index=True)
        logger.info(f"WPI backfill: {len(all_results)} dates written ({skipped} skipped)")
    else:
        logger.warning("WPI backfill: no results generated")


def get_current_wpi() -> dict:
    """Get the most recent WPI reading."""
    if not WPI_PATH.exists():
        return {"error": "WPI data not found — run backfill first"}

    df = pd.read_parquet(WPI_PATH)
    latest = df.sort_index().iloc[-1]
    return {
        "date": str(latest.name.date()) if hasattr(latest.name, "date") else str(latest.name),
        "wpi": float(latest["wpi"]),
        "wpi_label": latest["wpi_label"],
        "new_winners_raw": int(latest["new_winners_raw"]),
        "winner_survival_rate": float(latest["winner_survival_rate"]),
        "winner_avg_lifespan_days": float(latest["winner_avg_lifespan_days"]),
        "total_winners_today": int(latest["total_winners_today"]),
    }


def get_wpi_history(start_date: date | None = None) -> pd.DataFrame:
    """Get WPI history, optionally filtered from start_date."""
    if not WPI_PATH.exists():
        return pd.DataFrame()

    df = pd.read_parquet(WPI_PATH)
    if start_date:
        df = df[df.index >= pd.Timestamp(start_date)]
    return df


def print_wpi_report():
    """Print current WPI status."""
    wpi_info = get_current_wpi()
    if "error" in wpi_info:
        print(f"WPI: {wpi_info['error']}")
        return

    icon = {"HIGH": "GREEN ●", "NORMAL": "YELLOW ◐", "LOW": "RED ○"}

    print("\n" + "=" * 55)
    print(f"  Winner Production Index (WPI)  |  {wpi_info['date']}")
    print("=" * 55)
    print(f"  WPI:          {wpi_info['wpi']:.3f}  ({icon.get(wpi_info['wpi_label'], '?')} {wpi_info['wpi_label']})")
    print(f"  New Winners:  {wpi_info['new_winners_raw']} (90d)")
    print(f"  Survival:     {wpi_info['winner_survival_rate']:.0%} (180d)")
    print(f"  Avg Lifespan: {wpi_info['winner_avg_lifespan_days']:.0f}d")
    print(f"  Live Winners: {wpi_info['total_winners_today']}")
    print("=" * 55)


# ── Era analysis ──

def analyze_wpi_by_era() -> dict:
    """
    Compute average WPI for known market eras.
    Returns dict with era-level WPI stats.
    """
    if not WPI_PATH.exists():
        return {"error": "WPI data not found"}

    df = pd.read_parquet(WPI_PATH)

    eras = {
        "13-15 Bull": ("2013-01-01", "2015-06-12"),
        "15 Crash": ("2015-06-15", "2016-01-31"),
        "16-18 Sideways": ("2016-02-01", "2018-12-31"),
        "19-21 COVID": ("2019-01-01", "2021-12-31"),
        "22-25 Bear": ("2022-01-01", "2025-12-31"),
    }

    result = {}
    for era_name, (start, end) in eras.items():
        era_df = df[(df.index >= start) & (df.index <= end)]
        if era_df.empty:
            result[era_name] = {"avg_wpi": None, "days": 0, "note": "no data"}
            continue

        result[era_name] = {
            "avg_wpi": round(float(era_df["wpi"].mean()), 4),
            "median_wpi": round(float(era_df["wpi"].median()), 4),
            "wpi_std": round(float(era_df["wpi"].std()), 4),
            "high_pct": round(float((era_df["wpi_label"] == "HIGH").mean()) * 100, 1),
            "low_pct": round(float((era_df["wpi_label"] == "LOW").mean()) * 100, 1),
            "days": len(era_df),
        }

    return result


def print_era_report():
    """Print WPI by era comparison."""
    era_stats = analyze_wpi_by_era()
    if "error" in era_stats:
        print(f"WPI Era: {era_stats['error']}")
        return

    print("\n" + "=" * 75)
    print("  WPI by Market Era")
    print("=" * 75)
    print(f"  {'Era':<20s} {'AvgWPI':>8s} {'MedWPI':>8s} {'Std':>7s} {'HIGH%':>7s} {'LOW%':>7s} {'Days':>6s}")
    print(f"  {'-'*65}")
    for era_name, stats in era_stats.items():
        if stats["avg_wpi"] is None:
            print(f"  {era_name:<20s} {'—':>8s}")
        else:
            print(f"  {era_name:<20s} {stats['avg_wpi']:>8.3f} {stats['median_wpi']:>8.3f} "
                  f"{stats['wpi_std']:>7.3f} {stats['high_pct']:>6.1f}% {stats['low_pct']:>6.1f}% {stats['days']:>5d}")
    print("=" * 75)
