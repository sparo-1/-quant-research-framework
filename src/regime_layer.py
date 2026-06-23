"""
Regime Layer v1 — 市场是否在生产赢家

GPT 基金经理视角 P2: 判断「今天属于哪个时代」。
这是投资的第一性问题——先判断有没有鱼，再研究哪条鱼最大。

不同于 regime_classifier.py (趋势/轮动/混沌的市场技术状态),
Regime Layer 关注的是: 这个市场环境是否在生产可持有的赢家。

输入:
  - WPI (Winner Production Index) — 来自 winner_production.py
  - Winner Registry (winner_ratio, winner_quality) — 来自 winner_registry.py

输出:
  - regime: BULL_PRODUCER / NORMAL / SCARCE / DROUGHT
  - suggested_holding_min / suggested_holding_max
  - 持久化到 data/regime_state.parquet

Regime 分类逻辑:
  BULL_PRODUCER: WPI 高 + 赢家占比高 → 市场大量生产长寿命赢家 → 长持有
  NORMAL:        WPI 中等 → 正常赢家生产 → 标准持有
  SCARCE:        WPI 低 + 赢家稀少 → 赢家稀缺 → 短持有
  DROUGHT:       WPI 极低 + 赢家几乎为零 → 市场不生产赢家 → 防御
"""

from datetime import date
import pandas as pd
import numpy as np
from loguru import logger

from src.config import DATA_DIR
from src.winner_registry import WINNER_REGISTRY_PATH
from src.winner_production import WPI_PATH

REGIME_STATE_PATH = DATA_DIR / "regime_state.parquet"

# ── Default parameters ──

DEFAULT_PARAMS = {
    # WPI thresholds (from winner_production.py)
    "wpi_high": 0.7,
    "wpi_low": 0.3,
    # Winner ratio thresholds
    "bull_winner_ratio": 0.30,
    "drought_winner_ratio": 0.05,
    "scarce_winner_ratio": 0.15,
    # Winner quality thresholds
    "bull_winner_quality": 0.15,
    # Regime → suggested holding (min_days, max_days)
    "regime_holding_map": {
        "BULL_PRODUCER": (180, 360),
        "NORMAL":        (60, 180),
        "SCARCE":        (20, 60),
        "DROUGHT":       (10, 30),
    },
    # Smoothing: require N consecutive days to change regime
    "regime_change_confirm_days": 5,
}

SCHEMA_COLUMNS = [
    "regime",
    "wpi",
    "winner_ratio",
    "winner_quality",
    "holding_min",
    "holding_max",
    "regime_since",
    "reason",
]


# ═══════════════════════════════════════════════
# Core classification
# ═══════════════════════════════════════════════

def classify_regime(
    wpi: float,
    winner_ratio: float,
    winner_quality: float = 0.0,
    params: dict | None = None,
) -> tuple[str, int, int, str]:
    """
    Classify the market regime based on winner production metrics.

    Args:
        wpi: Winner Production Index [0,1]
        winner_ratio: Fraction of positions flagged as WINNER
        winner_quality: Fraction of winners with cum_return > 20%

    Returns:
        (regime_label, holding_min_days, holding_max_days, reasoning)
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    holding_map = p["regime_holding_map"]

    # BULL_PRODUCER: strong winner production + high winner ratio
    if wpi >= p["wpi_high"] and winner_ratio >= p["bull_winner_ratio"]:
        regime = "BULL_PRODUCER"
        hmin, hmax = holding_map[regime]
        return (regime, hmin, hmax,
                f"WPI={wpi:.2f}, winners={winner_ratio:.0%}, quality={winner_quality:.0%} → 市场大量生产赢家")

    # DROUGHT: very low winner production
    if wpi < p["wpi_low"] and winner_ratio < p["drought_winner_ratio"]:
        regime = "DROUGHT"
        hmin, hmax = holding_map[regime]
        return (regime, hmin, hmax,
                f"WPI={wpi:.2f}, winners={winner_ratio:.0%}, quality={winner_quality:.0%} → 市场不生产赢家")

    # SCARCE: low WPI or low winner ratio
    if wpi < p["wpi_low"] or winner_ratio < p["scarce_winner_ratio"]:
        regime = "SCARCE"
        hmin, hmax = holding_map[regime]
        return (regime, hmin, hmax,
                f"WPI={wpi:.2f}, winners={winner_ratio:.0%}, quality={winner_quality:.0%} → 赢家稀缺")

    # NORMAL: everything else
    regime = "NORMAL"
    hmin, hmax = holding_map[regime]
    return (regime, hmin, hmax,
            f"WPI={wpi:.2f}, winners={winner_ratio:.0%}, quality={winner_quality:.0%} → 正常赢家生产")


# ═══════════════════════════════════════════════
# Daily update
# ═══════════════════════════════════════════════

def update_regime_state(
    snapshot_date: date | None = None,
    params: dict | None = None,
) -> dict:
    """
    Compute and persist regime state for today.
    Requires WPI and Winner Registry to be up-to-date.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    if not WPI_PATH.exists():
        logger.warning("RegimeLayer: WPI data not found — run WPI first")
        return {"error": "WPI data not found"}

    if not WINNER_REGISTRY_PATH.exists():
        logger.warning("RegimeLayer: Winner Registry not found")
        return {"error": "Winner Registry not found"}

    # Read latest WPI
    wpi_df = pd.read_parquet(WPI_PATH)
    if wpi_df.empty:
        return {"error": "WPI registry empty"}
    latest_wpi = wpi_df.sort_index().iloc[-1]
    wpi_val = float(latest_wpi["wpi"])

    # Read latest Winner Registry
    winner_df = pd.read_parquet(WINNER_REGISTRY_PATH)
    if winner_df.empty:
        return {"error": "Winner Registry empty"}
    latest_winner = winner_df.sort_index().iloc[-1]
    winner_ratio = float(latest_winner["winner_ratio"])
    winner_quality = float(latest_winner.get("winner_quality", 0))

    # Classify
    regime, hmin, hmax, reason = classify_regime(wpi_val, winner_ratio, winner_quality, params)

    if snapshot_date is None:
        snapshot_date = date.today()

    # Determine regime_since
    regime_since = snapshot_date
    if REGIME_STATE_PATH.exists():
        existing = pd.read_parquet(REGIME_STATE_PATH)
        if not existing.empty:
            last_row = existing.sort_index().iloc[-1]
            if last_row["regime"] == regime:
                regime_since = last_row.get("regime_since", snapshot_date)
                if isinstance(regime_since, pd.Timestamp):
                    regime_since = regime_since.date()

    result = {
        "date": snapshot_date,
        "regime": regime,
        "wpi": round(wpi_val, 4),
        "winner_ratio": round(winner_ratio, 4),
        "winner_quality": round(winner_quality, 4),
        "holding_min": hmin,
        "holding_max": hmax,
        "regime_since": regime_since,
        "reason": reason,
    }

    # Persist
    new_row = pd.DataFrame([result])
    new_row = new_row.set_index("date")

    if REGIME_STATE_PATH.exists():
        existing = pd.read_parquet(REGIME_STATE_PATH)
        existing = existing[existing.index != pd.Timestamp(str(snapshot_date))]
        combined = pd.concat([existing, new_row]).sort_index()
    else:
        combined = new_row

    for col in SCHEMA_COLUMNS:
        if col not in combined.columns:
            combined[col] = None
    combined = combined[SCHEMA_COLUMNS]
    combined.to_parquet(REGIME_STATE_PATH, index=True)

    icon = {"BULL_PRODUCER": "●", "NORMAL": "◐", "SCARCE": "○", "DROUGHT": "×"}
    logger.info(
        f"RegimeLayer: {icon.get(regime, '?')} {regime} | "
        f"holding={hmin}-{hmax}d | {reason}"
    )

    return result


def backfill_regime_state(params: dict | None = None):
    """Backfill regime state from WPI and Winner Registry history."""
    if not WPI_PATH.exists():
        logger.error("RegimeLayer backfill: WPI data not found")
        return

    wpi_df = pd.read_parquet(WPI_PATH)
    winner_df = pd.read_parquet(WINNER_REGISTRY_PATH) if WINNER_REGISTRY_PATH.exists() else pd.DataFrame()

    if wpi_df.empty:
        return

    all_results = []
    prev_regime = None

    for d in sorted(wpi_df.index):
        d_date = d.date() if hasattr(d, "date") else d

        wpi_val = float(wpi_df.loc[d, "wpi"])

        # Get winner stats for this date (or nearest before)
        if not winner_df.empty:
            winner_before = winner_df[winner_df.index <= d]
            if not winner_before.empty:
                wr_row = winner_before.sort_index().iloc[-1]
                winner_ratio = float(wr_row["winner_ratio"])
                winner_quality = float(wr_row.get("winner_quality", 0))
            else:
                winner_ratio = 0.0
                winner_quality = 0.0
        else:
            winner_ratio = 0.0
            winner_quality = 0.0

        regime, hmin, hmax, reason = classify_regime(wpi_val, winner_ratio, winner_quality, params)

        regime_since = d_date
        if prev_regime == regime and all_results:
            # Keep previous regime_since
            regime_since = all_results[-1]["regime_since"]
        prev_regime = regime

        all_results.append({
            "date": d_date,
            "regime": regime,
            "wpi": round(wpi_val, 4),
            "winner_ratio": round(winner_ratio, 4),
            "winner_quality": round(winner_quality, 4),
            "holding_min": hmin,
            "holding_max": hmax,
            "regime_since": regime_since,
            "reason": reason,
        })

    if all_results:
        result_df = pd.DataFrame(all_results)
        result_df = result_df.set_index("date")
        for col in SCHEMA_COLUMNS:
            if col not in result_df.columns:
                result_df[col] = None
        result_df = result_df[SCHEMA_COLUMNS]
        result_df.to_parquet(REGIME_STATE_PATH, index=True)
        logger.info(f"RegimeLayer backfill: {len(all_results)} dates")


# ═══════════════════════════════════════════════
# Query
# ═══════════════════════════════════════════════

def get_current_regime() -> dict:
    """Get current regime state."""
    if not REGIME_STATE_PATH.exists():
        return {"regime": "NORMAL", "holding_min": 60, "holding_max": 180,
                "reason": "no regime data — using default"}

    df = pd.read_parquet(REGIME_STATE_PATH)
    latest = df.sort_index().iloc[-1]
    return {
        "date": str(latest.name.date()) if hasattr(latest.name, "date") else str(latest.name),
        "regime": latest["regime"],
        "wpi": float(latest["wpi"]),
        "winner_ratio": float(latest["winner_ratio"]),
        "holding_min": int(latest["holding_min"]),
        "holding_max": int(latest["holding_max"]),
        "regime_since": str(latest["regime_since"])[:10] if pd.notna(latest.get("regime_since")) else "",
        "reason": latest.get("reason", ""),
    }


def get_suggested_holding(regime: str | None = None) -> tuple[int, int]:
    """
    Get suggested holding period (min_days, max_days) for a regime.
    If regime is None, uses current regime.
    """
    if regime is None:
        info = get_current_regime()
        return (info["holding_min"], info["holding_max"])

    holding_map = DEFAULT_PARAMS["regime_holding_map"]
    return holding_map.get(regime, (60, 180))


def get_regime_history(start_date: date | None = None) -> pd.DataFrame:
    """Get regime history."""
    if not REGIME_STATE_PATH.exists():
        return pd.DataFrame()

    df = pd.read_parquet(REGIME_STATE_PATH)
    if start_date:
        df = df[df.index >= pd.Timestamp(start_date)]
    return df


def print_regime_report():
    """Print current regime status."""
    info = get_current_regime()

    icon = {"BULL_PRODUCER": "GREEN ●", "NORMAL": "BLUE ◐",
            "SCARCE": "YELLOW ○", "DROUGHT": "RED ×"}

    print("\n" + "=" * 60)
    print(f"  Market Regime Layer  |  {info['date']}")
    print("=" * 60)
    print(f"  Regime:       {icon.get(info['regime'], '?')} {info['regime']}")
    print(f"  WPI:          {info['wpi']:.3f}")
    print(f"  Winner Ratio: {info['winner_ratio']:.0%}")
    print(f"  Holding:      {info['holding_min']}d – {info['holding_max']}d")
    if info['regime_since']:
        print(f"  Since:        {info['regime_since']}")
    print(f"  Reason:       {info['reason']}")
    print("=" * 60)


# ── Era summary ──

def summarize_regime_by_era() -> dict:
    """Summarize regime distribution by market era."""
    if not REGIME_STATE_PATH.exists():
        return {"error": "regime_state not found"}

    df = pd.read_parquet(REGIME_STATE_PATH)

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
            result[era_name] = {"days": 0}
            continue

        regime_counts = era_df["regime"].value_counts()
        result[era_name] = {
            "days": len(era_df),
            "dominant_regime": regime_counts.index[0] if len(regime_counts) > 0 else "?",
            "bull_pct": round(float((era_df["regime"] == "BULL_PRODUCER").mean()) * 100, 1),
            "normal_pct": round(float((era_df["regime"] == "NORMAL").mean()) * 100, 1),
            "scarce_pct": round(float((era_df["regime"] == "SCARCE").mean()) * 100, 1),
            "drought_pct": round(float((era_df["regime"] == "DROUGHT").mean()) * 100, 1),
            "avg_holding_max": round(float(era_df["holding_max"].mean()), 0),
        }

    return result


def print_era_regime_report():
    """Print regime-by-era summary."""
    era_summary = summarize_regime_by_era()
    if "error" in era_summary:
        print(f"Regime Era: {era_summary['error']}")
        return

    print("\n" + "=" * 85)
    print("  Regime Distribution by Market Era")
    print("=" * 85)
    print(f"  {'Era':<20s} {'Days':>5s} {'Dominant':>14s} {'BULL%':>8s} {'NORM%':>8s} {'SCARCE%':>8s} {'DROUGHT%':>8s} {'HoldMax':>8s}")
    print(f"  {'-'*80}")
    for era_name, stats in era_summary.items():
        if stats["days"] == 0:
            print(f"  {era_name:<20s} {'no data':>5s}")
        else:
            print(f"  {era_name:<20s} {stats['days']:>5d} {stats['dominant_regime']:>14s} "
                  f"{stats['bull_pct']:>7.1f}% {stats['normal_pct']:>7.1f}% "
                  f"{stats['scarce_pct']:>7.1f}% {stats['drought_pct']:>7.1f}% "
                  f"{stats['avg_holding_max']:>7.0f}d")
    print("=" * 85)
