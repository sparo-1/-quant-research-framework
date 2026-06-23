"""
Decision Engine v2 — V7 研究成果编码 + Dynamic Holding

Phase 3 + Phase 4: Day10 Confirmation / Winner Classification / Exit Decision /
Capital Allocation + GPT 基金经理视角 Dynamic Holding。

Dynamic Holding (v2):
  持有期不再固定。由 Regime Layer 决定基准，Industry Lifecycle 微调。
  WPI 高 → 长持有, WPI 低 → 短持有。EMERGING 行业延长, DECLINING 行业缩短。

设计原则:
  - 接口固定，阈值可配置
  - 所有阈值集中在 DEFAULT_PARAMS，可通过 config 覆盖
  - 模块间通过 Registry 列通信，不直接依赖
  - Dynamic Holding 可选开关 (use_dynamic_holding)，关闭时回退到固定参数

模块:
  Day10Confirmation  — 入场+10天锁定 day10_return
  WinnerClassifier   — 基于 day10_return 分类 WINNER/NEUTRAL/LOSER
  ExitDecider        — 基于生命周期阶段 + 收益 + 动态持有期判断退出
  CapitalAllocator   — 基于 winner_flag 计算目标仓位权重
  DynamicHolding     — 查询 Regime Layer + Industry Lifecycle 获取动态持有期
"""

from datetime import date, timedelta
import pandas as pd
from loguru import logger

import src.position_registry as _pr
from src.position_registry import SCHEMA_COLUMNS, read_registry

# Extended schema with decision engine columns
DECISION_COLUMNS = ["day10_return", "winner_flag", "exit_signal", "target_weight", "dynamic_holding_max"]

# ── Default parameters (from V7 research, pending long-cycle validation) ──

DEFAULT_PARAMS = {
    # Day10 Confirmation
    "day10_window": 10,          # trading days after entry to lock return
    # Winner Classification
    "winner_threshold": 0.10,    # day10_return > 10% → WINNER
    "loser_threshold": -0.05,    # day10_return < -5%  → LOSER
    # Exit Logic
    "hard_stop": -0.12,          # cum_return ≤ -12% → exit
    "winner_protection_days": 15, # winners protected from exit in first 15d
    "max_holding_days": 45,      # exit if held > 45d and flat (fixed fallback)
    "stale_threshold": 0.03,     # "flat" = abs(cum_return) < 3%
    # Capital Allocation
    "winner_weight": 0.15,       # 15% of capital to winners
    "neutral_weight": 0.08,      # 8% to neutral
    "loser_weight": 0.0,         # 0% to losers (exit candidate)
    "max_positions": 7,
    # Dynamic Holding (v2 — GPT Fund Manager P4)
    "use_dynamic_holding": True,
    "dynamic_holding_fallback_min": 20,
    "dynamic_holding_fallback_max": 180,
}


# ═══════════════════════════════════════════════
# Dynamic Holding (v2 — GPT Fund Manager P4)
# ═══════════════════════════════════════════════

def get_dynamic_holding_limits(
    code: str = "",
    winner_flag: str = "NEUTRAL",
    params: dict | None = None,
) -> tuple[int, int]:
    """
    Get dynamic holding limits for a position.

    Priority chain:
      1. Regime Layer → base (min, max) holding days
      2. Industry Lifecycle → modifier on max
      3. Winner flag → WINNER gets extension, LOSER gets reduction

    Returns (min_holding_days, max_holding_days).
    If any layer fails, falls back to DEFAULT_PARAMS static values.
    Safe to call even when Regime/Industry modules don't have data yet.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    if not p.get("use_dynamic_holding", True):
        return (p["winner_protection_days"], p["max_holding_days"])

    hmin = p["dynamic_holding_fallback_min"]
    hmax = p["dynamic_holding_fallback_max"]

    # Layer 1: Regime baseline
    try:
        from src.regime_layer import get_current_regime
        regime_info = get_current_regime()
        if "error" not in regime_info:
            hmin = regime_info.get("holding_min", hmin)
            hmax = regime_info.get("holding_max", hmax)
    except Exception:
        pass

    # Layer 2: Industry Lifecycle modifier
    industry_modifier = 1.0
    if code:
        try:
            from src.industry_lifecycle import get_code_industry_lifecycle
            il_info = get_code_industry_lifecycle(code)
            if "error" not in il_info:
                industry_modifier = il_info.get("holding_modifier", 1.0)
        except Exception:
            pass

    # Layer 3: Winner flag modifier
    winner_modifier = 1.0
    if winner_flag == "WINNER":
        winner_modifier = 1.2
    elif winner_flag == "LOSER":
        winner_modifier = 0.5

    effective_max = int(hmax * industry_modifier * winner_modifier)
    effective_min = int(hmin * industry_modifier)

    # Safety bounds
    effective_min = max(5, min(effective_min, 90))
    effective_max = max(effective_min + 5, min(effective_max, 720))

    return (effective_min, effective_max)


# ═══════════════════════════════════════════════
# Day10 Confirmation
# ═══════════════════════════════════════════════

def lock_day10_return(registry_df: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
    """
    For each position, when holding_days reaches day10_window,
    lock the cum_return at that day as day10_return.

    Once locked, day10_return never changes.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}
    window = p["day10_window"]

    if "day10_return" not in registry_df.columns:
        registry_df["day10_return"] = None

    # Find all positions that have reached day 10
    for idx in registry_df.index:
        hd = registry_df.at[idx, "holding_days"]
        cr = registry_df.at[idx, "cum_return"]
        current_locked = registry_df.at[idx, "day10_return"]

        # Lock at day 10 if not already locked
        if hd >= window and pd.isna(current_locked):
            registry_df.at[idx, "day10_return"] = cr

    return registry_df


def get_day10_return(code: str) -> float | None:
    """Get the locked day10_return for a position from registry."""
    if not _pr.REGISTRY_PATH.exists():
        return None
    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if "day10_return" not in df.columns:
        return None
    code_rows = df[df["code"] == code].sort_index()
    if code_rows.empty:
        return None
    last = code_rows.iloc[-1]
    val = last.get("day10_return")
    return float(val) if pd.notna(val) else None


# ═══════════════════════════════════════════════
# Winner Classifier
# ═══════════════════════════════════════════════

def classify_winner(day10_return: float | None, cum_return: float, params: dict | None = None) -> str:
    """
    Classify a position as WINNER / NEUTRAL / LOSER.

    Uses day10_return if available (locked), otherwise falls back to cum_return
    for positions that haven't reached day 10 yet.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    # Use day10_return if locked, else use current cum_return
    signal = day10_return if day10_return is not None else cum_return

    if signal > p["winner_threshold"]:
        return "WINNER"
    elif signal < p["loser_threshold"]:
        return "LOSER"
    else:
        return "NEUTRAL"


# ═══════════════════════════════════════════════
# Exit Decider
# ═══════════════════════════════════════════════

def should_exit(
    winner_flag: str,
    holding_days: int,
    cum_return: float,
    code: str = "",
    params: dict | None = None,
) -> tuple[bool, str]:
    """
    Determine if a position should be exited.

    Returns (exit_now: bool, reason: str).
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    # 1. Hard stop — always triggers
    if cum_return <= p["hard_stop"]:
        return True, f"HARD_STOP: return={cum_return:.1%}"

    # 2. Winner protection — don't exit winners in early days
    if winner_flag == "WINNER" and holding_days < p["winner_protection_days"]:
        return False, ""

    # 3. Loser with significant loss — exit
    if winner_flag == "LOSER" and cum_return < -0.08:
        return True, f"LOSER_DEEP: return={cum_return:.1%}"

    # 4. Dynamic holding expiry (v2)
    if p.get("use_dynamic_holding", True):
        _, d_max = get_dynamic_holding_limits(code, winner_flag, params)
    else:
        d_max = p["max_holding_days"]

    if holding_days > d_max:
        if abs(cum_return) < p["stale_threshold"]:
            return True, f"STALE_DYNAMIC: held {holding_days}d > max {d_max}d, return={cum_return:.1%}"
        elif cum_return > 0:
            # Over max but still profitable — warn but don't force exit
            return False, f"OVER_MAX_BUT_PROFITABLE: held {holding_days}d > {d_max}d, return={cum_return:.1%}"

    # 5. Stale position (fixed fallback) — held too long with no return
    if holding_days > p["max_holding_days"] and abs(cum_return) < p["stale_threshold"]:
        return True, f"STALE: held {holding_days}d, return={cum_return:.1%}"

    # 6. Trailing stop — loser that keeps losing
    if winner_flag == "LOSER" and cum_return < p["loser_threshold"] * 2:
        return True, f"LOSER_TRAILING: return={cum_return:.1%}"

    return False, ""


# ═══════════════════════════════════════════════
# Capital Allocator
# ═══════════════════════════════════════════════

def compute_allocation(
    winner_flag: str,
    params: dict | None = None,
) -> float:
    """
    Compute target portfolio weight for a position.

    Returns a weight (0.0 to 1.0) representing target % of total capital.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    weights = {
        "WINNER": p["winner_weight"],
        "NEUTRAL": p["neutral_weight"],
        "LOSER": p["loser_weight"],
    }
    return weights.get(winner_flag, p["neutral_weight"])


# ═══════════════════════════════════════════════
# Main daily update
# ═══════════════════════════════════════════════

def update_decisions(snapshot_date: date | None = None, params: dict | None = None) -> pd.DataFrame:
    """
    Run all decision engine modules for the latest snapshot.

    1. Lock day10_return for positions that reached day 10
    2. Classify each position as WINNER/NEUTRAL/LOSER
    3. Check exit conditions
    4. Compute target allocation

    Writes results back to registry.
    """
    p = {**DEFAULT_PARAMS, **(params or {})}

    if not _pr.REGISTRY_PATH.exists():
        logger.warning("DecisionEngine: registry not found")
        return pd.DataFrame()

    df = pd.read_parquet(_pr.REGISTRY_PATH)

    # Normalize index
    if df.index.name == "date":
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    # Find latest snapshot
    if snapshot_date is None:
        snapshot_date = df["date"].max().date()
    latest_date = pd.Timestamp(snapshot_date)

    # ── Ensure decision columns exist ──
    for col in DECISION_COLUMNS:
        if col not in df.columns:
            df[col] = None

    # ── 1. Lock day10 returns ──
    df = lock_day10_return(df, params)

    # ── 2-4. Process each position in latest snapshot ──
    latest_mask = df["date"] == latest_date
    decisions = []

    for idx in df[latest_mask].index:
        row = df.loc[idx]
        code = row["code"]
        hd = int(row["holding_days"])
        cr = float(row["cum_return"])
        d10r = row.get("day10_return")
        d10r = float(d10r) if pd.notna(d10r) else None

        # Classify winner
        winner_flag = classify_winner(d10r, cr, params)

        # Dynamic holding limit
        _, dh_max = get_dynamic_holding_limits(code, winner_flag, params)

        # Exit check
        exit_now, exit_reason = should_exit(winner_flag, hd, cr, code, params)

        # Allocation
        target_weight = compute_allocation(winner_flag, params)
        if exit_now:
            target_weight = 0.0

        # Write back
        df.at[idx, "winner_flag"] = winner_flag
        df.at[idx, "exit_signal"] = exit_reason if exit_now else None
        df.at[idx, "target_weight"] = target_weight
        df.at[idx, "dynamic_holding_max"] = dh_max

        decisions.append({
            "code": code,
            "holding_days": hd,
            "cum_return": cr,
            "day10_return": d10r,
            "winner_flag": winner_flag,
            "exit_signal": exit_reason if exit_now else "",
            "target_weight": target_weight,
            "dynamic_holding_max": dh_max,
        })

    # Write back to registry
    df = df.set_index("date").sort_index()
    # Keep all existing columns + new ones
    all_cols = [c for c in SCHEMA_COLUMNS if c in df.columns]
    all_cols += ["state", "state_since"] if "state" in df.columns else []
    all_cols += [c for c in DECISION_COLUMNS if c in df.columns]
    df = df[all_cols]
    df.to_parquet(_pr.REGISTRY_PATH, index=True)

    # Summary
    result_df = pd.DataFrame(decisions)
    if not result_df.empty:
        counts = result_df["winner_flag"].value_counts().to_dict()
        exits = result_df[result_df["exit_signal"] != ""]
        summary = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        logger.info(
            f"DecisionEngine: {len(result_df)} positions @ {snapshot_date} | "
            f"{summary} | exits={len(exits)}"
        )
        if len(exits) > 0:
            for _, ex in exits.iterrows():
                logger.warning(f"  EXIT {ex['code']}: {ex['exit_signal']}")

    return result_df


def backfill_decisions(params: dict | None = None):
    """Backfill decision engine across all historical snapshots."""
    if not _pr.REGISTRY_PATH.exists():
        return

    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if df.index.name == "date":
        df = df.reset_index()
    df["date"] = pd.to_datetime(df["date"])

    for col in DECISION_COLUMNS:
        if col not in df.columns:
            df[col] = None

    dates = sorted(df["date"].unique())
    p = {**DEFAULT_PARAMS, **(params or {})}

    for d in dates:
        df = lock_day10_return(df, params)

        mask = df["date"] == d
        for idx in df[mask].index:
            row = df.loc[idx]
            hd = int(row["holding_days"])
            cr = float(row["cum_return"])
            d10r = row.get("day10_return")
            d10r = float(d10r) if pd.notna(d10r) else None

            winner_flag = classify_winner(d10r, cr, params)
            exit_now, exit_reason = should_exit(winner_flag, hd, cr, code, params)
            target_weight = compute_allocation(winner_flag, params)
            if exit_now:
                target_weight = 0.0
            _, dh_max = get_dynamic_holding_limits(code, winner_flag, params)

            df.at[idx, "winner_flag"] = winner_flag
            df.at[idx, "exit_signal"] = exit_reason if exit_now else None
            df.at[idx, "target_weight"] = target_weight
            df.at[idx, "dynamic_holding_max"] = dh_max

    df = df.set_index("date").sort_index()
    all_cols = [c for c in SCHEMA_COLUMNS + ["state", "state_since"] + DECISION_COLUMNS if c in df.columns]
    df = df[all_cols]
    df.to_parquet(_pr.REGISTRY_PATH, index=True)
    logger.info(f"DecisionEngine backfill: {len(dates)} dates processed")


def print_decision_report():
    """Print current decision engine status."""
    if not _pr.REGISTRY_PATH.exists():
        print("DecisionEngine: no registry")
        return

    df = pd.read_parquet(_pr.REGISTRY_PATH)
    if df.index.name == "date":
        latest_date = df.index.max()
        latest = df[df.index == latest_date]
    else:
        latest_date = pd.to_datetime(df["date"]).max()
        latest = df[pd.to_datetime(df["date"]) == latest_date]

    if latest.empty:
        return

    from collections import Counter
    winners = Counter(latest.get("winner_flag", []))

    print("\n" + "=" * 60)
    print(f"  Decision Engine  |  {latest_date.date()}")
    print("=" * 60)
    print(f"  Positions: {len(latest)}")
    print(f"  Winners:   " + " | ".join(f"{k}={v}" for k, v in sorted(winners.items())))

    exits = latest[latest.get("exit_signal", "").notna() & (latest.get("exit_signal", "") != "")]
    if len(exits) > 0:
        print(f"\n  [EXIT SIGNALS]")
        for _, row in exits.iterrows():
            print(f"  !! {row['code']}: {row['exit_signal']}")

    print(f"\n  {'Code':<8s} {'State':<10s} {'Winner':<8s} {'d10Ret':>8s} {'cumRet':>8s} {'Target':>7s} {'Exit':<20s}")
    print(f"  {'-'*70}")
    for _, row in latest.iterrows():
        d10 = f"{float(row['day10_return']):+.1%}" if pd.notna(row.get('day10_return')) else "N/A"
        print(f"  {row['code']:<8s} {str(row.get('state','?')):<10s} "
              f"{str(row.get('winner_flag','?')):<8s} {d10:>8s} "
              f"{float(row['cum_return']):>+7.1%} "
              f"{float(row.get('target_weight',0)):>6.0%} "
              f"{str(row.get('exit_signal','') if pd.notna(row.get('exit_signal')) else ''):<20s}")
    print("=" * 60)
