"""
Position State Machine v1 — 工程框架

V1 目标: 框架跑通，不是分类完美。
        每天自动更新，状态持久化，可查询可审计。

V1 状态定义 (极简，仅基于 holding_days):
  NEW       holding_days <= 2    刚入场
  OBSERVE   holding_days <= 10   观察期 (Day10前)
  MATURE    holding_days <= 30   成熟期
  LEADER    holding_days > 30    长期持有 (>30天未退出)

集成:
  - 从 position_registry 读取最新快照
  - 计算状态标签
  - 写回 registry (新增 state, state_since 列)
  - 在 daily_workflow Step 3b 后调用
"""

from datetime import date, timedelta
import pandas as pd
from loguru import logger

import src.position_registry as _pr
from src.position_registry import SCHEMA_COLUMNS, read_registry

# Extended schema including state columns
EXTENDED_COLUMNS = SCHEMA_COLUMNS + ["state", "state_since"]

# ── Core classification ──

def classify_position(holding_days: int, cum_return: float = 0.0) -> str:
    """
    V1 state classification — minimal, deterministic.

    Returns one of: NEW, OBSERVE, MATURE, LEADER
    """
    if holding_days <= 2:
        return "NEW"
    elif holding_days <= 10:
        return "OBSERVE"
    elif holding_days <= 30:
        return "MATURE"
    else:
        return "LEADER"


def compute_state_since(
    registry_df: pd.DataFrame,
    code: str,
    current_state: str,
    as_of: pd.Timestamp,
) -> pd.Timestamp:
    """
    Find when this position entered the current state.
    Walks back through daily snapshots until state changes or no data.
    """
    if code not in registry_df["code"].values:
        return as_of

    code_data = registry_df[registry_df["code"] == code].sort_index()
    code_data = code_data[code_data.index <= as_of]

    if len(code_data) < 2:
        return as_of

    # Walk back to find first day with same state
    state_since = as_of
    for idx in reversed(code_data.index[:-1]):  # skip current day
        row = code_data.loc[idx]
        prev_state = classify_position(
            int(row["holding_days"]),
            float(row["cum_return"]),
        )
        if prev_state != current_state:
            break
        state_since = idx

    return state_since


# ── Main update function ──

def update_states(snapshot_date: date | None = None) -> pd.DataFrame:
    """
    Compute states for all current positions and persist to registry.

    Args:
        snapshot_date: date of the snapshot to update (default: latest in registry)

    Returns:
        DataFrame of current positions with states
    """
    if not _pr.REGISTRY_PATH.exists():
        logger.warning("StateMachine: registry not found, nothing to update")
        return pd.DataFrame()

    # Read registry
    df = pd.read_parquet(_pr.REGISTRY_PATH)

    # Reset index to get date as column, then work with it
    df = df.reset_index()
    if "index" in df.columns and df["index"].dtype == 'object':
        df = df.rename(columns={"index": "date"})
    df["date"] = pd.to_datetime(df["date"])

    # Find the latest date
    if snapshot_date is None:
        snapshot_date = df["date"].max().date()
    latest_date = pd.Timestamp(snapshot_date)

    # Get latest snapshot
    latest = df[df["date"] == latest_date].copy()
    if latest.empty:
        logger.warning(f"StateMachine: no data for {snapshot_date}")
        return pd.DataFrame()

    # Compute states
    states = []
    for _, row in latest.iterrows():
        hd = int(row["holding_days"])
        cr = float(row["cum_return"])
        code = row["code"]
        state = classify_position(hd, cr)

        # Compute state_since from registry history
        registry_with_index = df.set_index("date")
        state_since = compute_state_since(
            registry_with_index, code, state, latest_date
        )

        states.append({
            "date": latest_date,
            "code": code,
            "state": state,
            "state_since": state_since,
        })

    state_df = pd.DataFrame(states)

    # Merge back into the full registry for the latest date
    # Add state columns to registry if they don't exist
    if "state" not in df.columns:
        df["state"] = None
    if "state_since" not in df.columns:
        df["state_since"] = None

    # Update latest snapshot rows with states
    for _, sr in state_df.iterrows():
        mask = (df["date"] == latest_date) & (df["code"] == sr["code"])
        df.loc[mask, "state"] = sr["state"]
        df.loc[mask, "state_since"] = sr["state_since"]

    # Write back
    df = df.set_index("date").sort_index()
    df = df[EXTENDED_COLUMNS]
    df.to_parquet(_pr.REGISTRY_PATH, index=True)

    # Summary
    counts = state_df["state"].value_counts().to_dict()
    summary_str = ", ".join(f"{s}={c}" for s, c in sorted(counts.items()))
    logger.info(f"StateMachine: updated {len(state_df)} positions @ {snapshot_date} | {summary_str}")

    return state_df


def get_current_states() -> list[dict]:
    """Get current position states for display."""
    if not _pr.REGISTRY_PATH.exists():
        return []

    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if "state" not in df.columns:
        return []

    # Get latest date
    if df.index.name == "date":
        latest_date = df.index.max()
        latest = df[df.index == latest_date]
    else:
        latest_date = pd.to_datetime(df["date"]).max()
        latest = df[pd.to_datetime(df["date"]) == latest_date]

    if latest.empty:
        return []

    result = []
    for _, row in latest.iterrows():
        d10r = row.get("day10_return")
        d10r = float(d10r) if pd.notna(d10r) else None
        exit_sig = row.get("exit_signal")
        exit_sig = str(exit_sig) if pd.notna(exit_sig) and str(exit_sig) not in ("", "None", "nan") else ""
        result.append({
            "code": row["code"],
            "state": row.get("state", "?"),
            "state_since": str(row.get("state_since", ""))[:10] if pd.notna(row.get("state_since")) else "",
            "holding_days": int(row["holding_days"]),
            "cum_return": float(row["cum_return"]),
            "close": float(row["close"]),
            "position_size": int(row["position_size"]),
            "winner_flag": row.get("winner_flag", "?"),
            "day10_return": d10r,
            "exit_signal": exit_sig,
            "target_weight": float(row.get("target_weight", 0)) if pd.notna(row.get("target_weight")) else 0,
        })

    return sorted(result, key=lambda x: x["holding_days"], reverse=True)


def print_state_report():
    """Print current state summary to stdout."""
    positions = get_current_states()
    if not positions:
        print("StateMachine: no positions")
        return

    # Count by state
    from collections import Counter
    counts = Counter(p["state"] for p in positions)

    print("\n" + "=" * 60)
    print(f"  Position State Machine  |  {date.today()}")
    print("=" * 60)
    print(f"  Positions: {len(positions)}")
    print(f"  States:    " + " | ".join(
        f"{s}: {c}" for s, c in sorted(counts.items())
    ))
    print()

    # Display each position
    state_order = {"NEW": 0, "OBSERVE": 1, "MATURE": 2, "LEADER": 3}
    for p in sorted(positions, key=lambda x: state_order.get(x["state"], 99)):
        icon = {"NEW": "●", "OBSERVE": "○", "MATURE": "◆", "LEADER": "★"}.get(p["state"], "?")
        print(f"  {icon} {p['code']} | {p['state']:<8s} | "
              f"held {p['holding_days']:>2d}d | "
              f"return {p['cum_return']:>+.1%} | "
              f"since {p['state_since']}")
    print("=" * 60)


# ── Backfill: compute states for all historical snapshots ──

def backfill_states():
    """Compute states for ALL snapshots in the registry (for replay data)."""
    if not _pr.REGISTRY_PATH.exists():
        logger.warning("StateMachine: no registry to backfill")
        return

    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if df.index.name == "date":
        df = df.reset_index()

    df["date"] = pd.to_datetime(df["date"])

    # Get all unique dates
    dates = sorted(df["date"].unique())

    if "state" not in df.columns:
        df["state"] = None
    if "state_since" not in df.columns:
        df["state_since"] = None

    updated = 0
    for d in dates:
        mask = df["date"] == d
        for idx in df[mask].index:
            row = df.loc[idx]
            hd = int(row["holding_days"])
            cr = float(row["cum_return"])
            state = classify_position(hd, cr)
            df.at[idx, "state"] = state
            # state_since: find transition point
            df.at[idx, "state_since"] = d
            updated += 1

    # Write back
    df = df.set_index("date").sort_index()
    df = df[EXTENDED_COLUMNS]
    df.to_parquet(_pr.REGISTRY_PATH, index=True)
    logger.info(f"StateMachine backfill: {updated} state assignments across {len(dates)} dates")
