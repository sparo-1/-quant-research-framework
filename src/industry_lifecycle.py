"""
Industry Lifecycle Classifier v1 — 行业生命周期

GPT 基金经理视角 P3: Peak Forensics 已证明个股顶部难预测，
但行业生命周期可能可预测。基金经理不预测个股顶部，预测的是赛道周期。

生命周期阶段:
  EMERGING  — 赢家率上升 + 动量加速 → 导入/成长期 (延长持有)
  MATURE    — 赢家率高位但动量减速 → 成熟/繁荣期 (标准持有)
  DECLINING — 赢家率下降 + 动量转负 → 衰退期 (缩短持有)
  DORMANT   — 赢家率持续低位 → 休眠期 (避开)

数据来源:
  - 行业成分股 winner_flag (从 position_registry 聚合)
  - 行业动量 (从 industry_selector 借用)

输出:
  data/industry_lifecycle.parquet — 每行业每日一行
"""

from datetime import date, timedelta
import pandas as pd
import numpy as np
from loguru import logger

from src.config import DATA_DIR
import src.position_registry as _pr

IL_PATH = DATA_DIR / "industry_lifecycle.parquet"

# ── Default parameters ──

DEFAULT_PARAMS = {
    # Momentum windows
    "momentum_window_short": 20,   # short-term momentum
    "momentum_window_long": 60,    # long-term momentum (primary)
    # Lifecycle classification thresholds
    "emerging_winner_ratio_rise": 0.05,   # 5pp increase in winner ratio → emerging
    "declining_winner_ratio_fall": -0.05, # 5pp decrease → declining
    "mature_winner_ratio_min": 0.15,      # min winner ratio for mature
    "dormant_winner_ratio_max": 0.05,     # max winner ratio for dormant
    # Concentration
    "high_concentration_threshold": 0.50, # top 3 codes > 50% of industry winners
    # Lookback for trend detection
    "trend_lookback": 60,                 # trading days
}

SCHEMA_COLUMNS = [
    "industry",
    "winner_ratio",
    "winner_count",
    "total_positions",
    "momentum_60d",
    "momentum_20d",
    "momentum_accel",
    "concentration",
    "lifecycle_stage",
    "holding_modifier",     # multiplier on base holding period
]


# ═══════════════════════════════════════════════
# Industry mapping
# ═══════════════════════════════════════════════

def _get_industry_map() -> dict[str, str]:
    """Get {code: industry_name} mapping. Cached in memory."""
    if not hasattr(_get_industry_map, "_cache"):
        try:
            from src.data_fetcher import get_industry_mapping
            _get_industry_map._cache = get_industry_mapping()
        except Exception:
            logger.warning("IndustryLifecycle: cannot load industry map, using empty")
            _get_industry_map._cache = {}
    return _get_industry_map._cache


# ═══════════════════════════════════════════════
# Core classification
# ═══════════════════════════════════════════════

def classify_industry_lifecycle(
    winner_ratio: float,
    winner_ratio_change: float,
    momentum_60d: float,
    momentum_accel: float,
    concentration: float = 0.0,
    params: dict | None = None,
) -> tuple[str, float]:
    """
    Classify an industry's lifecycle stage.

    Args:
        winner_ratio: current % of positions in this industry flagged as WINNER
        winner_ratio_change: change in winner_ratio over lookback period
        momentum_60d: 60-day industry return
        momentum_accel: change in momentum (m20d - m60d)
        concentration: top-N winner concentration in industry [0,1]

    Returns:
        (lifecycle_stage, holding_modifier)
        holding_modifier: 0.7 (declining) to 1.3 (emerging), 1.0 = neutral
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    # DORMANT: very low winner ratio, nothing happening
    if winner_ratio < p["dormant_winner_ratio_max"]:
        return ("DORMANT", 0.5)

    # EMERGING: winner ratio rising + momentum accelerating
    if (winner_ratio_change >= p["emerging_winner_ratio_rise"] and
        momentum_accel > 0 and momentum_60d > -0.05):
        return ("EMERGING", 1.3)

    # EMERGING (early): winner ratio still low but rising fast
    if winner_ratio_change >= p["emerging_winner_ratio_rise"] * 1.5:
        return ("EMERGING", 1.2)

    # DECLINING: winner ratio falling + negative momentum
    if (winner_ratio_change <= p["declining_winner_ratio_fall"] and
        momentum_60d < 0):
        return ("DECLINING", 0.7)

    # DECLINING (late): winner ratio falling significantly
    if winner_ratio_change <= p["declining_winner_ratio_fall"] * 1.5:
        return ("DECLINING", 0.6)

    # MATURE: high winner ratio but momentum decelerating
    if (winner_ratio >= p["mature_winner_ratio_min"] and
        momentum_accel < 0 and momentum_60d > -0.10):
        return ("MATURE", 1.0)

    # MATURE (peak): high winner ratio, momentum still positive
    if winner_ratio >= p["mature_winner_ratio_min"] * 1.5 and momentum_60d > 0:
        return ("MATURE", 0.9)  # slightly reduce — peak might be near

    # Default: NORMAL (transitional)
    return ("MATURE", 1.0)


# ═══════════════════════════════════════════════
# Computation
# ═══════════════════════════════════════════════

def compute_industry_lifecycle(
    snapshot_date: date | None = None,
    params: dict | None = None,
) -> list[dict]:
    """
    Compute lifecycle stage for all industries on a given date.

    Requires position_registry with winner_flag (run Decision Engine first).

    Returns list of dicts, one per industry.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    if not _pr.REGISTRY_PATH.exists():
        return [{"error": "position_registry not found"}]

    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if df.index.name == "date":
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    if "winner_flag" not in df.columns:
        return [{"error": "winner_flag not in registry — run Decision Engine first"}]

    if snapshot_date is None:
        snapshot_date = df["date"].max().date()
    today = pd.Timestamp(snapshot_date)

    all_dates = sorted(df["date"].unique())
    if today not in all_dates:
        candidates = [d for d in all_dates if d <= today]
        if not candidates:
            return [{"error": f"no data on or before {snapshot_date}"}]
        today = candidates[-1]
    today_idx = all_dates.index(today)

    # Lookback date for trend
    lookback = p["trend_lookback"]
    past_idx = max(0, today_idx - lookback)
    past_date = all_dates[past_idx]

    # Get industry mapping
    industry_map = _get_industry_map()
    if not industry_map:
        return [{"error": "industry mapping not available"}]

    # Tag each position with industry
    today_df = df[df["date"] == today].copy()
    today_df["industry"] = today_df["code"].map(industry_map).fillna("未知")

    past_df = df[df["date"] == past_date].copy()
    past_df["industry"] = past_df["code"].map(industry_map).fillna("未知")

    industries = sorted(set(today_df["industry"].unique()) | set(past_df["industry"].unique()))
    if "未知" in industries:
        industries.remove("未知")

    results = []
    for ind in industries:
        # Current stats
        ind_today = today_df[today_df["industry"] == ind]
        total = len(ind_today)
        if total == 0:
            continue

        winners = ind_today[ind_today["winner_flag"] == "WINNER"]
        winner_count = len(winners)
        winner_ratio = winner_count / total if total > 0 else 0.0

        # Past stats (for change detection)
        ind_past = past_df[past_df["industry"] == ind]
        past_total = len(ind_past)
        past_winners = len(ind_past[ind_past["winner_flag"] == "WINNER"]) if past_total > 0 else 0
        past_ratio = past_winners / past_total if past_total > 0 else 0.0
        winner_ratio_change = winner_ratio - past_ratio

        # Concentration (top 3 winners / all winners)
        concentration = 0.0
        if winner_count >= 3 and "cum_return" in winners.columns:
            top3 = winners.nlargest(3, "cum_return")
            top3_return = top3["cum_return"].sum() if "cum_return" in top3.columns else 0
            all_return = winners["cum_return"].sum() if "cum_return" in winners.columns else 1
            concentration = abs(top3_return / all_return) if all_return != 0 else 0.0

        # Industry momentum (approximate from position returns)
        if "cum_return" in ind_today.columns:
            momentum_60d = float(ind_today["cum_return"].mean()) if len(ind_today) > 0 else 0.0
        else:
            momentum_60d = 0.0

        # Short momentum (20d) — approximate from recent returns
        if "cum_return" in ind_today.columns and "holding_days" in ind_today.columns:
            recent = ind_today[ind_today["holding_days"] <= 20]
            momentum_20d = float(recent["cum_return"].mean()) if len(recent) > 0 else momentum_60d
        else:
            momentum_20d = momentum_60d

        momentum_accel = momentum_20d - momentum_60d

        # Classify
        stage, modifier = classify_industry_lifecycle(
            winner_ratio, winner_ratio_change,
            momentum_60d, momentum_accel, concentration, params
        )

        results.append({
            "date": snapshot_date if isinstance(snapshot_date, date) else today.date(),
            "industry": ind,
            "winner_ratio": round(winner_ratio, 4),
            "winner_count": winner_count,
            "total_positions": total,
            "momentum_60d": round(momentum_60d, 4),
            "momentum_20d": round(momentum_20d, 4),
            "momentum_accel": round(momentum_accel, 4),
            "concentration": round(concentration, 4),
            "lifecycle_stage": stage,
            "holding_modifier": modifier,
        })

    return results


# ═══════════════════════════════════════════════
# Persistence
# ═══════════════════════════════════════════════

def update_industry_lifecycle(
    snapshot_date: date | None = None,
    params: dict | None = None,
) -> pd.DataFrame:
    """Compute and persist industry lifecycle for today."""
    results = compute_industry_lifecycle(snapshot_date, params)

    if not results or "error" in results[0]:
        logger.warning(f"IndustryLifecycle: {results[0].get('error', 'no results')}")
        return pd.DataFrame()

    new_rows = pd.DataFrame(results)
    new_rows = new_rows.set_index(["date", "industry"])

    if IL_PATH.exists():
        existing = pd.read_parquet(IL_PATH)
        # Remove existing rows for same date
        if "date" in existing.index.names:
            existing = existing.reset_index()
            existing = existing[existing["date"] != str(results[0]["date"])]
            existing = existing.set_index(["date", "industry"])
        combined = pd.concat([existing, new_rows]).sort_index()
    else:
        combined = new_rows

    combined.to_parquet(IL_PATH, index=True)

    stages = new_rows["lifecycle_stage"].value_counts().to_dict()
    logger.info(
        f"IndustryLifecycle: {len(results)} industries | "
        + " | ".join(f"{k}={v}" for k, v in sorted(stages.items()))
    )
    return new_rows.reset_index()


def backfill_industry_lifecycle(params: dict | None = None):
    """Backfill industry lifecycle for all dates in position registry."""
    if not _pr.REGISTRY_PATH.exists():
        logger.error("IndustryLifecycle backfill: position_registry not found")
        return

    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if df.index.name == "date":
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    if "winner_flag" not in df.columns:
        logger.error("IndustryLifecycle backfill: winner_flag not in registry")
        return

    dates = sorted(df["date"].unique())
    all_results = []

    for d in dates:
        results = compute_industry_lifecycle(d.date(), params)
        if results and "error" not in results[0]:
            all_results.extend(results)
        if len(all_results) % 5000 == 0:
            logger.info(f"IndustryLifecycle backfill: {len(dates)} dates, {len(all_results)} rows so far")

    if all_results:
        result_df = pd.DataFrame(all_results)
        result_df = result_df.set_index(["date", "industry"])
        result_df.to_parquet(IL_PATH, index=True)
        logger.info(f"IndustryLifecycle backfill: {len(all_results)} rows across {len(dates)} dates")


# ═══════════════════════════════════════════════
# Query
# ═══════════════════════════════════════════════

def get_industry_lifecycle(industry: str) -> dict:
    """Get current lifecycle stage for a specific industry."""
    if not IL_PATH.exists():
        return {"industry": industry, "lifecycle_stage": "MATURE", "holding_modifier": 1.0}

    df = pd.read_parquet(IL_PATH)
    if "industry" in df.index.names:
        df = df.reset_index()

    ind_data = df[df["industry"] == industry].sort_values("date")
    if ind_data.empty:
        return {"industry": industry, "lifecycle_stage": "MATURE", "holding_modifier": 1.0}

    latest = ind_data.iloc[-1]
    return {
        "industry": industry,
        "lifecycle_stage": latest["lifecycle_stage"],
        "holding_modifier": float(latest["holding_modifier"]),
        "winner_ratio": float(latest["winner_ratio"]),
        "momentum_60d": float(latest["momentum_60d"]),
        "momentum_accel": float(latest["momentum_accel"]),
    }


def get_all_industry_lifecycles(snapshot_date: date | None = None) -> dict[str, dict]:
    """Get lifecycle for all industries on a given date."""
    if not IL_PATH.exists():
        return {}

    df = pd.read_parquet(IL_PATH)
    if "date" in df.index.names:
        df = df.reset_index()

    df["date"] = pd.to_datetime(df["date"])
    if snapshot_date is None:
        snapshot_date = df["date"].max().date()

    latest = df[df["date"] == pd.Timestamp(snapshot_date)]
    result = {}
    for _, row in latest.iterrows():
        result[row["industry"]] = {
            "lifecycle_stage": row["lifecycle_stage"],
            "holding_modifier": float(row["holding_modifier"]),
            "winner_ratio": float(row["winner_ratio"]),
            "momentum_60d": float(row["momentum_60d"]),
        }
    return result


def get_code_industry_lifecycle(code: str) -> dict:
    """Get lifecycle stage for the industry a stock belongs to."""
    industry_map = _get_industry_map()
    industry = industry_map.get(code, "未知")
    return get_industry_lifecycle(industry)


def print_industry_lifecycle_report():
    """Print current industry lifecycle summary."""
    stages = get_all_industry_lifecycles()

    if not stages:
        print("IndustryLifecycle: no data")
        return

    # Group by stage
    from collections import Counter
    stage_counts = Counter(s["lifecycle_stage"] for s in stages.values())

    icon = {"EMERGING": "●", "MATURE": "◆", "DECLINING": "▼", "DORMANT": "○"}

    print("\n" + "=" * 75)
    print(f"  Industry Lifecycle  |  {date.today()}")
    print("=" * 75)
    print(f"  Summary: " + " | ".join(f"{icon.get(k,'?')} {k}: {v}" for k, v in sorted(stage_counts.items())))
    print()
    print(f"  {'Industry':<12s} {'Stage':<12s} {'Mod':>5s} {'Win%':>7s} {'Mom60':>8s} {'Accel':>8s}")
    print(f"  {'-'*60}")

    # Sort: EMERGING first, then MATURE, DECLINING, DORMANT
    stage_order = {"EMERGING": 0, "MATURE": 1, "DECLINING": 2, "DORMANT": 3}
    for ind, s in sorted(stages.items(), key=lambda x: stage_order.get(x[1]["lifecycle_stage"], 99)):
        print(f"  {ind:<12s} {icon.get(s['lifecycle_stage'],'?'):<1s} {s['lifecycle_stage']:<11s} "
              f"{s['holding_modifier']:>4.1f}x {s['winner_ratio']:>6.1%} "
              f"{s['momentum_60d']:>+7.1%} {s['momentum_accel']:>+7.1%}")
    print("=" * 75)
