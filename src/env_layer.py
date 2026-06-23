"""
Environment Layer v1 — 仓位环境调节

Phase 5: 基于 Winner Registry 统计 + Market Breadth 输出仓位调节信号。

输入:
  - Winner Registry (winner_ratio, winner_quality, winner_avg_return)
  - Market Breadth (from exit system)

输出:
  - env_state: NORMAL / CAUTION / DEFENSE
  - target_exposure: 0.0 ~ 1.0

设计原则:
  - 接口固定，触发阈值可配置
  - V7 回测结论作为初始默认参数（待长周期验证）
"""

from datetime import date
import pandas as pd
from loguru import logger

from src.winner_registry import WINNER_REGISTRY_PATH, get_winner_trend
from src.config import DATA_DIR

ENV_PATH = DATA_DIR / "env_state.parquet"

def set_account(name: str):
    """Switch between 'real' and 'competition' account registries."""
    global ENV_PATH
    if name == "competition":
        ENV_PATH = DATA_DIR / "env_state_competition.parquet"
    else:
        ENV_PATH = DATA_DIR / "env_state.parquet"

DEFAULT_PARAMS = {
    # NORMAL: winners plentiful, quality high
    "normal_winner_ratio": 0.30,     # >30% winners
    "normal_winner_quality": 0.15,   # >15% high-quality winners
    # CAUTION: between NORMAL and DEFENSE
    # DEFENSE: winners scarce, quality low
    "defense_winner_ratio": 0.15,    # <15% winners
    "defense_winner_quality": 0.05,  # <5% high-quality
    # Exposure
    "normal_exposure": 1.0,          # full deployment
    "caution_exposure": 0.60,        # 60% of capital
    "defense_exposure": 0.30,        # 30% of capital
}


def classify_environment(
    winner_ratio: float,
    winner_quality: float,
    params: dict | None = None,
) -> tuple[str, float, str]:
    """
    Classify market environment and compute target exposure.

    Returns (env_state, target_exposure, reasoning).
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    if winner_ratio >= p["normal_winner_ratio"] and winner_quality >= p["normal_winner_quality"]:
        return ("NORMAL", p["normal_exposure"],
                f"winners={winner_ratio:.0%}, quality={winner_quality:.0%}")

    elif winner_ratio < p["defense_winner_ratio"] or winner_quality < p["defense_winner_quality"]:
        return ("DEFENSE", p["defense_exposure"],
                f"winners={winner_ratio:.0%}, quality={winner_quality:.0%}")

    else:
        return ("CAUTION", p["caution_exposure"],
                f"winners={winner_ratio:.0%}, quality={winner_quality:.0%}")


def update_env_state(snapshot_date: date | None = None, params: dict | None = None):
    """
    Compute and persist environment state for today.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    if not WINNER_REGISTRY_PATH.exists():
        logger.warning("EnvLayer: Winner Registry not found")
        return {"env_state": "CAUTION", "target_exposure": 0.50, "reason": "no_winner_data"}

    winner_df = pd.read_parquet(WINNER_REGISTRY_PATH)
    if winner_df.empty:
        return {"env_state": "CAUTION", "target_exposure": 0.50, "reason": "empty_registry"}

    # Get latest winner stats
    latest = winner_df.sort_index().iloc[-1]
    winner_ratio = float(latest["winner_ratio"])
    winner_quality = float(latest["winner_quality"])
    trend_info = get_winner_trend()

    env_state, target_exposure, reason = classify_environment(
        winner_ratio, winner_quality, params
    )

    result = {
        "date": snapshot_date or date.today(),
        "env_state": env_state,
        "target_exposure": target_exposure,
        "winner_ratio": winner_ratio,
        "winner_quality": winner_quality,
        "winner_trend": trend_info.get("trend", "?"),
        "reason": reason,
    }

    # Persist
    new_row = pd.DataFrame([result]).set_index("date")
    if ENV_PATH.exists():
        existing = pd.read_parquet(ENV_PATH)
        existing = existing[existing.index != pd.Timestamp(str(result["date"]))]
        combined = pd.concat([existing, new_row]).sort_index()
    else:
        combined = new_row
    combined.to_parquet(ENV_PATH, index=True)

    icon = {"NORMAL": "●", "CAUTION": "◐", "DEFENSE": "○"}
    logger.info(
        f"EnvLayer: {icon.get(env_state,'?')} {env_state} | "
        f"exposure={target_exposure:.0%} | {reason}"
    )

    return result


def get_current_env() -> dict:
    """Get current environment state."""
    if not ENV_PATH.exists():
        return {"env_state": "CAUTION", "target_exposure": 0.50}

    df = pd.read_parquet(ENV_PATH)
    latest = df.sort_index().iloc[-1]
    return {
        "env_state": latest["env_state"],
        "target_exposure": float(latest["target_exposure"]),
        "winner_ratio": float(latest.get("winner_ratio", 0)),
        "reason": latest.get("reason", ""),
    }


def backfill_env_state(params: dict | None = None):
    """Backfill env state for all dates in winner registry."""
    if not WINNER_REGISTRY_PATH.exists():
        return

    df = pd.read_parquet(WINNER_REGISTRY_PATH)
    dates = sorted(df.index)

    all_states = []
    for d in dates:
        winner_ratio = float(df.loc[d, "winner_ratio"])
        winner_quality = float(df.loc[d, "winner_quality"])

        env_state, target_exposure, reason = classify_environment(
            winner_ratio, winner_quality, params
        )

        # Get trend at that point
        hist = df[df.index <= d]
        if len(hist) >= 2:
            recent = hist.tail(5)
            curr = float(recent["winner_ratio"].iloc[-1])
            prev = float(recent["winner_ratio"].iloc[0])
            if curr > prev * 1.2:
                trend = "improving"
            elif curr < prev * 0.8:
                trend = "deteriorating"
            else:
                trend = "stable"
        else:
            trend = "initial"

        all_states.append({
            "date": d,
            "env_state": env_state,
            "target_exposure": target_exposure,
            "winner_ratio": winner_ratio,
            "winner_quality": winner_quality,
            "winner_trend": trend,
            "reason": reason,
        })

    result_df = pd.DataFrame(all_states).set_index("date")
    result_df.to_parquet(ENV_PATH, index=True)
    logger.info(f"EnvLayer backfill: {len(all_states)} dates")


def print_env_report():
    """Print current environment state."""
    env = get_current_env()

    icon = {"NORMAL": "GREEN", "CAUTION": "YELLOW", "DEFENSE": "RED"}

    print("\n" + "=" * 40)
    print(f"  Environment Layer  |  {date.today()}")
    print("=" * 40)
    print(f"  State:       {env['env_state']} ({icon.get(env['env_state'], '?')})")
    print(f"  Exposure:    {env['target_exposure']:.0%}")
    print(f"  Winners:     {env['winner_ratio']:.0%}")
    print(f"  Reason:      {env['reason']}")
    print("=" * 40)
