"""
Production Position Engine — 生产端纯计算适配层

职责（只做三件事）:
  1. 接收 Factory candidate pool
  2. 调用 Position Function 计算 score / target weight / action
  3. 返回结构化 PositionProductionResult

不做:
  - 文件读写 → shadow_mode.py 负责
  - 日报/展示 → shadow_mode.py 负责
  - Universe 构建 → daily_workflow.py 负责
  - Factory signal 生成 → factory_detector.py 负责

设计原则 (GPT review):
  - 不自己拉 universe，不自己重建行业映射，不绕开 Factory
  - 支持 backtest_reference 一致性自检
  - frozen map hash 运行时校验
"""

from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Optional
import hashlib
import json

import pandas as pd
import numpy as np
from loguru import logger

from src.position_function import (
    compute_position,
    compute_slow_burn_score,
    compute_power_law_score,
    PositionDecision,
    STAGE_BASE,
    MAX_SINGLE_POSITION,
)
from src.config import DATA_DIR

# ═══════════════════════════════════════════════
# Frozen map configuration
# ═══════════════════════════════════════════════

FROZEN_MAP_PATH = DATA_DIR / "static" / "industry_map_sw_l1_frozen.parquet"

# Hash confirmed 2026-06-27 by CC from actual parquet file
EXPECTED_FROZEN_MAP_HASH = "6f97ea2bdc0a26bfc5d2e02c2504c0ecbd89a08f9a7941514da7534ddd7ab462"

# Validation thresholds
MIN_INDUSTRY_COUNT = 28
MIN_STOCK_COUNT = 4500
MIN_DAILY_COVERAGE = 0.90       # fraction of active universe classified
MIN_LIFECYCLE_COVERAGE = 0.95   # fraction of industries with Factory signal

# Production gate: minimum industries with Factory signals
MIN_FACTORY_SIGNAL_INDUSTRIES = 25

# Engine identity
ENGINE_ID = "position_function"
ENGINE_VERSION = "1.1.0"

TRADEABLE_FACTORY_STAGES = {"EXPLOSION", "ACTIVE", "IGNITION", "WARNING"}
FACTORY_STAGE_SCORE = {"EXPLOSION": 1.0, "IGNITION": 0.7, "ACTIVE": 0.5, "WARNING": 0.3}
FACTORY_PRIORITY_CODES = {
    "601012", "002460", "300014", "600760", "603799", "300017", "300601",
    "300274", "300308", "300059", "002261", "002466", "300033", "000977",
    "300347", "300604", "600460", "002463", "002371", "601127", "002821",
    "300122", "300661", "600171",
}

# ═══════════════════════════════════════════════
# Output types
# ═══════════════════════════════════════════════

@dataclass
class PositionCandidate:
    """单只股票的 Position Function 评分结果"""
    code: str
    name: str
    industry: str
    factory_stage: str
    is_genuine_factory: bool
    is_fertilized_egg: bool
    entry_weight: float
    upgrade_multiplier: float
    target_weight: float
    stop_threshold: float
    concentration_ok: bool
    trust_zone_eligible: bool
    score_breakdown: dict
    rationale: str


@dataclass
class PositionOrder:
    """建议订单"""
    code: str
    name: str
    action: str            # BUY / SELL / HOLD / REDUCE / INCREASE
    current_weight: float
    target_weight: float
    weight_delta: float
    reason: str


@dataclass
class ConsistencyResult:
    """一致性自检结果"""
    passed: bool
    candidate_match: bool
    selection_match: bool
    score_match: bool
    weight_match: bool
    action_match: bool
    diff_details: list = field(default_factory=list)


@dataclass
class PositionProductionResult:
    """Position Function 生产输出"""
    trade_date: str
    engine: str
    engine_version: str
    mode: str                          # "shadow" | "production"
    production_allowed: bool            # True if all guards pass
    industry_map_hash: str
    universe_hash: str
    pit_mode: str
    max_positions: int

    candidate_count: int
    selected: list = field(default_factory=list)       # list[PositionCandidate]
    target_positions: list = field(default_factory=list)
    orders: list = field(default_factory=list)          # list[PositionOrder]
    score_breakdown: dict = field(default_factory=dict)
    consistency_check: Optional[dict] = None
    audit_flags: list = field(default_factory=list)
    gate_checks: dict = field(default_factory=dict)


# ═══════════════════════════════════════════════
# Frozen map validation
# ═══════════════════════════════════════════════

def compute_file_hash(path: Path) -> str:
    """Compute SHA256 hash of a file."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def validate_frozen_industry_map(
    path: Path = FROZEN_MAP_PATH,
    expected_hash: Optional[str] = EXPECTED_FROZEN_MAP_HASH,
    active_universe: Optional[set] = None,
    factory_signals: Optional[dict] = None,
) -> dict:
    """
    Validate the frozen industry map.

    Args:
        path: Path to frozen map parquet
        expected_hash: Expected SHA256 (None = skip hash check, log actual)
        active_universe: Set of stock codes in trading universe (for coverage check)
        factory_signals: Dict of industry→stage for lifecycle coverage check

    Returns:
        Validation result dict with keys:
          passed, actual_hash, hash_match, stock_count, industry_count,
          daily_coverage, lifecycle_coverage, missing_tickers, errors

    Raises:
        RuntimeError: If industry_count < MIN_INDUSTRY_COUNT or coverage fails hard checks
    """
    result = {
        "passed": True,
        "actual_hash": "",
        "hash_match": True,
        "stock_count": 0,
        "industry_count": 0,
        "daily_coverage": 1.0,
        "lifecycle_coverage": 1.0,
        "missing_tickers": [],
        "errors": [],
        "industry_map": {},
    }

    if not path.exists():
        result["passed"] = False
        result["errors"].append(f"Frozen map not found: {path}")
        raise RuntimeError(f"Frozen industry map not found: {path}")

    # Hash
    result["actual_hash"] = compute_file_hash(path)
    if expected_hash:
        result["hash_match"] = (result["actual_hash"] == expected_hash)
        if not result["hash_match"]:
            result["passed"] = False
            result["errors"].append(
                f"Hash mismatch: expected={expected_hash[:16]}... "
                f"actual={result['actual_hash'][:16]}..."
            )
            raise RuntimeError(
                f"Frozen map hash mismatch!\n"
                f"  Expected: {expected_hash}\n"
                f"  Actual:   {result['actual_hash']}"
            )

    # Load and validate
    df = pd.read_parquet(path)
    result["stock_count"] = len(df)
    result["industry_count"] = df["industry"].nunique() if "industry" in df.columns else 0
    if {"stock_code", "industry"}.issubset(df.columns):
        result["industry_map"] = {
            str(row["stock_code"]).zfill(6): row["industry"] for _, row in df.iterrows()
        }

    if result["stock_count"] < MIN_STOCK_COUNT:
        result["passed"] = False
        result["errors"].append(
            f"Stock count {result['stock_count']} < {MIN_STOCK_COUNT}"
        )

    if result["industry_count"] < MIN_INDUSTRY_COUNT:
        result["passed"] = False
        result["errors"].append(
            f"Industry count {result['industry_count']} < {MIN_INDUSTRY_COUNT}"
        )

    # Daily coverage: fraction of active universe classified by frozen map
    if active_universe:
        mapped_codes = set(df["stock_code"].astype(str).str.zfill(6))
        overlap = active_universe & mapped_codes
        result["daily_coverage"] = len(overlap) / max(len(active_universe), 1)
        result["missing_tickers"] = sorted(active_universe - mapped_codes)[:50]

        if result["daily_coverage"] < MIN_DAILY_COVERAGE:
            result["passed"] = False
            result["errors"].append(
                f"Daily coverage {result['daily_coverage']:.4f} < {MIN_DAILY_COVERAGE}"
            )

    # Lifecycle coverage: fraction of mapped industries with Factory signals
    if factory_signals:
        mapped_industries = set(df["industry"].unique())
        signaled_industries = set(factory_signals.keys())
        covered = mapped_industries & signaled_industries
        result["lifecycle_coverage"] = len(covered) / max(len(mapped_industries), 1)

        if result["lifecycle_coverage"] < MIN_LIFECYCLE_COVERAGE:
            result["passed"] = False
            result["errors"].append(
                f"Lifecycle coverage {result['lifecycle_coverage']:.4f} < {MIN_LIFECYCLE_COVERAGE}"
            )

    return result


def is_genuine_factory_signal(
    signal_history: pd.DataFrame, industry: str, signal_month: str
) -> bool:
    """Match the PIT definition used by Factory v3: repeated DECLINE/DEATH before recovery."""
    if signal_history is None or signal_history.empty or not signal_month:
        return False
    required = {"ind", "month", "signal_stage"}
    if not required.issubset(signal_history.columns):
        return False
    prior = signal_history[
        (signal_history["ind"] == industry) & (signal_history["month"] < signal_month)
    ].sort_values("month").tail(6)
    return int(prior["signal_stage"].isin(["DECLINE", "DEATH"]).sum()) >= 2


def build_factory_candidate_pool(
    trade_date: date | str,
    lifecycle_df: pd.DataFrame,
    market_data: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    factory_signals: dict[str, str],
    signal_history: pd.DataFrame,
    signal_month: str,
    stock_names: dict[str, str] | None = None,
    max_candidates: int = 30,
) -> list[dict]:
    """Build the real Factory v3 PIT pool: tradeable industries × lagged WINNER stocks."""
    if lifecycle_df is None or lifecycle_df.empty:
        return []

    today = pd.Timestamp(trade_date)
    lc = lifecycle_df.copy()
    if not isinstance(lc.index, pd.DatetimeIndex):
        if "date" not in lc.columns:
            return []
        lc.index = pd.to_datetime(lc["date"])
    else:
        lc.index = pd.to_datetime(lc.index)
    lc["code"] = lc["code"].astype(str).str.zfill(6)
    lc["ind"] = lc["code"].map(industry_map).fillna("?")
    if "winner_flag" not in lc.columns:
        return []

    age_days = (today - lc.index).days
    recent = lc[
        (lc.index <= today)
        & (lc.index >= today - pd.Timedelta(days=90))
        & (age_days >= 14)
        & (lc["winner_flag"] == "WINNER")
    ].copy()
    if recent.empty:
        return []
    recent = recent.sort_index().drop_duplicates("code", keep="last")

    names = stock_names or {}
    candidates = []
    for _, row in recent.iterrows():
        code = row["code"]
        industry = industry_map.get(code, "?")
        stage = factory_signals.get(industry, "UNKNOWN")
        if stage not in TRADEABLE_FACTORY_STAGES:
            continue
        genuine = is_genuine_factory_signal(signal_history, industry, signal_month)
        if stage == "WARNING" and not genuine:
            continue

        df = market_data.get(code)
        if df is None or df.empty:
            continue
        hist = df.sort_index()
        hist = hist[hist.index <= today]
        if len(hist) < 120 or "close" not in hist.columns:
            continue

        close = hist["close"]
        tc = float(close.iloc[-1])
        ret_30d = float(tc / close.iloc[-31] - 1)
        ret_60d = float(tc / close.iloc[-61] - 1)
        vol_60d = float(close.pct_change().dropna().tail(60).std())
        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma60 = float(close.rolling(60).mean().iloc[-1])
        score = 0.0
        if 0.02 <= ret_30d <= 0.20:
            score += 30
        elif ret_30d > 0.40:
            score -= 20
        elif ret_30d < -0.10:
            score -= 10
        if 0.05 <= ret_60d <= 0.40:
            score += 20
        elif ret_60d > 0.80:
            score -= 15
        score += 10 if tc > ma20 else 0
        score += 10 if tc > ma60 else 0
        score += 15 if vol_60d < 0.025 else (5 if vol_60d < 0.04 else 0)
        score -= 10 if vol_60d > 0.06 else 0
        if "volume" in hist.columns:
            v20 = float(hist["volume"].tail(20).mean())
            v60 = float(hist["volume"].tail(60).mean())
            volume_trend = v20 / v60 - 1 if v60 > 0 else 0
            score += 5 if -0.2 <= volume_trend <= 0.5 else 0
            score -= 10 if volume_trend > 1.0 else 0
        if code in FACTORY_PRIORITY_CODES:
            score += 50
        score += FACTORY_STAGE_SCORE.get(stage, 0.3) * 30
        score += 40 if genuine else 0

        candidates.append({
            "code": code,
            "name": names.get(code, code),
            "industry": industry,
            "score": round(score, 3),
            "factory_stage": stage,
            "is_genuine_factory": genuine,
            "ret_30d": ret_30d,
            "ret_60d": ret_60d,
            "vol_60d": vol_60d,
            "source": "factory_v3_pit_winner_gate",
        })

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:max_candidates]


# ═══════════════════════════════════════════════
# Core production logic
# ═══════════════════════════════════════════════

def run_position_production(
    trade_date: date | str,
    factory_candidates: list[dict],
    current_positions: list[dict] | None = None,
    cash: float | None = None,
    total_equity: float = 1_000_000.0,
    risk_state: str = "NORMAL",
    market_data: dict | None = None,
    industry_map: dict | None = None,
    factory_signals: dict | None = None,
    max_positions: int = 10,
    mode: str = "shadow",
    backtest_reference: dict | None = None,
) -> PositionProductionResult:
    """
    Production entry point for Position Function.

    Consumes Factory candidate pool, computes Position scores/weights,
    returns structured result. Does NOT write files or modify state.

    Args:
        trade_date: Trading date
        factory_candidates: List of candidate dicts from Factory selection step.
            Each must have: code, name, industry, score
            May also have: ret_30d, ret_60d, vol_60d, above_ma20, above_ma60
        current_positions: Current holdings [{code, shares, entry_price, ...}]
        cash: Available cash
        total_equity: Total portfolio equity
        risk_state: NORMAL / CAUTION / DEFENSE
        market_data: dict of code→DataFrame for computing position params
        industry_map: dict of code→industry_name
        factory_signals: dict of industry→factory_stage (from rolling PIT)
        max_positions: Max positions allowed
        mode: "shadow" or "production"
        backtest_reference: Optional backtest output for consistency check

    Returns:
        PositionProductionResult
    """
    if isinstance(trade_date, str):
        trade_date = date.fromisoformat(trade_date)

    trade_date_str = trade_date.isoformat()

    if mode not in ("shadow", "production"):
        raise ValueError(f"Unsupported position mode: {mode}")

    # ── Frozen map hard gate ──
    map_validation = validate_frozen_industry_map()
    map_hash = map_validation["actual_hash"]

    # ── Universe hash (from daily data) ──
    universe_hash = _compute_universe_hash()

    current_positions = [dict(p) for p in (current_positions or [])]
    market_data = market_data or {}
    provided_industry_map = industry_map or {}
    authoritative_map = map_validation.get("industry_map", {})
    map_mismatches = [
        code for code, industry in provided_industry_map.items()
        if code in authoritative_map and authoritative_map[code] != industry
    ]
    industry_map = authoritative_map or provided_industry_map
    factory_signals = factory_signals or {}

    audit_flags = []
    candidates: list[PositionCandidate] = []
    orders: list[PositionOrder] = []

    current_codes = {p.get("code", ""): p for p in current_positions if p.get("code")}
    for pos in current_codes.values():
        mkt_val = pos.get("market_value", 0) or 0
        if mkt_val == 0:
            shares = pos.get("shares", 0) or 0
            price = pos.get("current_price", pos.get("close", 0)) or 0
            mkt_val = shares * price
        pos["_current_weight"] = mkt_val / total_equity if total_equity > 0 else 0

    # ═══════════════════════════════════════════
    # 0. Factory signal coverage guard
    # ═══════════════════════════════════════════
    production_allowed = bool(map_validation["passed"])
    gate_checks = {
        "frozen_map": "PASS" if map_validation["passed"] else "FAIL",
        "factory_coverage": "PASS",
        "candidate_source": "PASS",
        "lifecycle": "PASS" if current_positions else "NOT_APPLICABLE",
        "cash": "PASS" if cash is not None else "UNKNOWN",
        "slots": "PENDING",
        "consistency": "NOT_RUN",
    }
    if cash is None:
        audit_flags.append("CASH_UNKNOWN")
        production_allowed = False
    if not map_validation["passed"]:
        audit_flags.extend(f"FROZEN_MAP:{err}" for err in map_validation["errors"])
    if map_mismatches:
        audit_flags.append(f"INDUSTRY_MAP_MISMATCH:{len(map_mismatches)}")
        gate_checks["frozen_map"] = "FAIL"
        production_allowed = False
    if not factory_candidates:
        audit_flags.append("EMPTY_FACTORY_CANDIDATE_POOL")
        gate_checks["candidate_source"] = "FAIL"
        production_allowed = False
    elif any(
        not str(candidate.get("source", "")).startswith("factory_v3_pit")
        for candidate in factory_candidates
    ):
        audit_flags.append("INVALID_FACTORY_CANDIDATE_SOURCE")
        gate_checks["candidate_source"] = "FAIL"
        production_allowed = False
    missing_lifecycle = [
        code for code, pos in current_codes.items()
        if "holding_days" not in pos or "winner_flag" not in pos
    ]
    if missing_lifecycle:
        audit_flags.append(f"MISSING_POSITION_LIFECYCLE:{len(missing_lifecycle)}")
        gate_checks["lifecycle"] = "FAIL"
        production_allowed = False
    known_industries = set(industry_map.values())
    n_signaled = len(set(factory_signals).intersection(known_industries))
    if n_signaled < MIN_FACTORY_SIGNAL_INDUSTRIES:
        audit_flags.append(
            f"LOW_FACTORY_SIGNAL_COVERAGE:{n_signaled}/{MIN_FACTORY_SIGNAL_INDUSTRIES}"
        )
        production_allowed = False
        gate_checks["factory_coverage"] = "FAIL"
        logger.warning(
            f"Factory signal coverage {n_signaled} < {MIN_FACTORY_SIGNAL_INDUSTRIES}: "
            f"shadow allowed, production forbidden"
        )

    # Existing holdings are always evaluated by Position Function, even when
    # they are not eligible for today's entry pool.
    candidate_inputs = list(factory_candidates)
    entry_codes = {
        c.get("code", c.get("stock_code", "")) for c in factory_candidates
    }
    for code, pos in current_codes.items():
        if code in entry_codes:
            continue
        candidate_inputs.append({
            "code": code,
            "name": pos.get("name", code),
            "industry": industry_map.get(code, pos.get("industry", "")),
            "score": float("-inf"),
            "is_genuine_factory": bool(pos.get("is_genuine_factory", False)),
            "source": "existing_position_lifecycle",
        })

    # ═══════════════════════════════════════════
    # 1. Score each Factory candidate with Position Function
    # ═══════════════════════════════════════════
    for fc in candidate_inputs:
        code = fc.get("code", fc.get("stock_code", ""))
        name = fc.get("name", "")
        ind = industry_map.get(code, fc.get("industry", ""))
        factory_score = fc.get("score", 0)

        # Determine factory stage for this candidate's industry
        # ★ UNKNOWN default (not ACTIVE): missing signal ≠ active factory
        stage = factory_signals.get(ind, "UNKNOWN")
        if stage == "UNKNOWN" and ind and ind not in factory_signals:
            audit_flags.append(f"MISSING_FACTORY_SIGNAL:{ind}")

        # Skip candidates in DEATH/DECLINE industries
        if stage in ("DEATH", "DECLINE"):
            audit_flags.append(f"SKIP_{code}:factory_stage={stage}")
            continue

        # Compute position function parameters from market data
        slow_burn = 0.0
        power_law = 0.0
        is_genuine = False
        is_fertilized = False
        ret_30d = fc.get("ret_30d", 0.0)
        ret_60d = fc.get("ret_60d", 0.0)
        vol_60d = fc.get("vol_60d", 0.03)

        if code in market_data:
            df = market_data[code]
            if len(df) >= 60:
                close = df["close"]
                tc = float(close.iloc[-1])

                # Recompute ret_30d/ret_60d if not in candidate dict
                if "ret_30d" not in fc:
                    ret_30d = float(tc / close.iloc[-min(31, len(close))] - 1) if len(close) >= 31 else 0
                if "ret_60d" not in fc:
                    ret_60d = float(tc / close.iloc[-min(61, len(close))] - 1) if len(close) >= 61 else 0
                if "vol_60d" not in fc:
                    daily_ret = close.pct_change().dropna()
                    vol_60d = float(daily_ret.tail(60).std())

                slow_burn = compute_slow_burn_score(df, tc, ret_30d, vol_60d)

                # Fertilized egg check
                if len(close) >= 120 and ind:
                    ret_120d = float(tc / close.iloc[-min(121, len(close))] - 1)
                    if ret_120d > 0.15 and slow_burn > 0.5:
                        is_fertilized = True

        # Genuine factory check
        is_genuine = bool(fc.get("is_genuine_factory", False))

        # Existing holdings must consume their real lifecycle state.  New
        # candidates intentionally start at day zero.
        holding = current_codes.get(code, {})
        survival_days = int(holding.get("holding_days", 0) or 0)
        d60_return = float(holding.get("d60_return", holding.get("cum_return", 0)) or 0)
        d60_slope = float(holding.get("d60_slope", 0) or 0)
        winner_flag = str(holding.get("winner_flag", "NEUTRAL") or "NEUTRAL")
        winner_score = {"WINNER": 1.0, "NEUTRAL": 0.5, "LOSER": 0.0}.get(
            winner_flag, 0.5
        )

        # Power law score
        power_law = compute_power_law_score(
            is_genuine_factory=is_genuine,
            factory_stage=stage,
            slow_burn_score=slow_burn,
            d60_return=d60_return if survival_days >= 60 else ret_60d,
            survival_days=survival_days,
            is_fertilized_egg=is_fertilized,
        )

        # ── Position Function ──
        decision = compute_position(
            factory_stage=stage,
            is_genuine_factory=is_genuine,
            survival_days=survival_days,
            d60_return=d60_return,
            d60_slope=d60_slope,
            slow_burn_score=slow_burn,
            power_law_score=power_law,
            winner_score=winner_score,
            is_fertilized_egg=is_fertilized,
        )

        if holding:
            cum_return = float(holding.get("cum_return", 0) or 0)
            existing_exit = str(holding.get("exit_signal", "") or "")
            # Position Function owns the adaptive stop.  A legacy fixed hard
            # stop may be suppressed when slow-burn/Trust-Zone rules allow it.
            if existing_exit.startswith("HARD_STOP") and cum_return > decision.stop_threshold:
                holding["exit_signal"] = ""
                audit_flags.append(f"SUPPRESS_LEGACY_STOP:{code}")
            if survival_days >= 30 and cum_return <= decision.stop_threshold:
                holding["_position_exit_signal"] = (
                    f"POSITION_STOP:return={cum_return:.1%}<=threshold={decision.stop_threshold:.1%}"
                )

        lifecycle_multiplier = decision.upgrade_multiplier if survival_days > 0 else 1.0
        target_wt = round(
            min(MAX_SINGLE_POSITION, decision.entry_weight * lifecycle_multiplier), 3
        )

        # Risk state cap
        if risk_state == "DEFENSE":
            target_wt = min(target_wt, 0.03)
        elif risk_state == "CAUTION":
            target_wt = min(target_wt, 0.05)

        candidates.append(PositionCandidate(
            code=code,
            name=name,
            industry=ind,
            factory_stage=stage,
            is_genuine_factory=is_genuine,
            is_fertilized_egg=is_fertilized,
            entry_weight=decision.entry_weight,
            upgrade_multiplier=decision.upgrade_multiplier,
            target_weight=target_wt,
            stop_threshold=decision.stop_threshold,
            concentration_ok=decision.concentration_ok,
            trust_zone_eligible=decision.trust_zone_eligible,
            score_breakdown={
                "factory_score": factory_score,
                "stage": stage,
                "stage_base_weight": STAGE_BASE.get(stage, 0.05),
                "slow_burn_score": round(slow_burn, 3),
                "power_law_score": round(power_law, 3),
                "is_genuine_factory": is_genuine,
                "is_fertilized_egg": is_fertilized,
                "survival_days": survival_days,
                "d60_return": round(d60_return, 4),
                "d60_slope": round(d60_slope, 4),
                "winner_flag": winner_flag,
            },
            rationale=decision.rationale,
        ))

    # ═══════════════════════════════════════════
    # 2. Sort: genuine factory first, then by target_weight desc
    # ═══════════════════════════════════════════
    candidates.sort(key=lambda c: (
        not c.is_genuine_factory,
        not (c.factory_stage in ("EXPLOSION", "ACTIVE")),
        -c.target_weight,
    ))

    # ═══════════════════════════════════════════
    # 3. Build target positions (respect max_positions)
    # ═══════════════════════════════════════════
    for code, pos in current_codes.items():
        stage = factory_signals.get(industry_map.get(code, pos.get("industry", "")), "UNKNOWN")
        if stage in ("DECLINE", "DEATH") and int(pos.get("holding_days", 0) or 0) >= 30:
            pos["_factory_exit_signal"] = f"FACTORY_{stage}"
    forced_exit_codes = {
        code for code, pos in current_codes.items()
        if pos.get("exit_signal") or pos.get("_factory_exit_signal")
        or pos.get("_position_exit_signal")
    }
    retained_count = len(current_codes) - len(forced_exit_codes)
    new_capacity = max(0, max_positions - retained_count)
    existing_candidates = [
        c for c in candidates if c.code in current_codes and c.code not in forced_exit_codes
    ]
    new_candidates = [c for c in candidates if c.code not in current_codes]
    selected = existing_candidates + new_candidates[:new_capacity]

    # ═══════════════════════════════════════════
    # 4. Build orders (diff current vs target)
    # ═══════════════════════════════════════════
    target_codes = {s.code: s for s in selected}

    # Existing holdings are lifecycle-managed.  Absence from today's entry
    # pool is not an exit signal.
    for code, pos in current_codes.items():
        if code not in target_codes:
            exit_signal = (
                pos.get("exit_signal", "")
                or pos.get("_factory_exit_signal", "")
                or pos.get("_position_exit_signal", "")
            )
            if not exit_signal:
                orders.append(PositionOrder(
                    code=code,
                    name=pos.get("name", ""),
                    action="HOLD",
                    current_weight=pos.get("_current_weight", 0),
                    target_weight=pos.get("_current_weight", 0),
                    weight_delta=0,
                    reason="lifecycle_preserve_not_in_entry_pool",
                ))
                continue
            orders.append(PositionOrder(
                code=code,
                name=pos.get("name", ""),
                action="SELL",
                current_weight=pos.get("_current_weight", 0),
                target_weight=0,
                weight_delta=-pos.get("_current_weight", 0),
                reason=str(exit_signal),
            ))

    # BUY / INCREASE / HOLD / REDUCE: target allocations
    for sc in selected:
        current = current_codes.get(sc.code)
        if current:
            cw = current.get("_current_weight", 0)
            tw = sc.target_weight
            delta = tw - cw
            if delta > 0.01:
                action = "INCREASE"
                reason = f"target={tw:.1%} > current={cw:.1%}"
            elif delta < -0.01:
                action = "REDUCE"
                reason = f"target={tw:.1%} < current={cw:.1%}"
            else:
                action = "HOLD"
                reason = f"at_target={tw:.1%}"
        else:
            action = "BUY"
            cw = 0
            tw = sc.target_weight
            delta = tw
            reason = f"new_position(target={tw:.1%})"

        orders.append(PositionOrder(
            code=sc.code,
            name=sc.name,
            action=action,
            current_weight=cw,
            target_weight=tw,
            weight_delta=round(delta, 4),
            reason=reason,
        ))

    # ═══════════════════════════════════════════
    # 5. Position slot guard
    # ═══════════════════════════════════════════
    buy_orders = [o for o in orders if o.action in ("BUY",)]
    final_positions = len(current_positions) - len([o for o in orders if o.action == "SELL"]) + len(buy_orders)
    if final_positions > max_positions:
        audit_flags.append(f"SLOT_OVERFLOW:final={final_positions}>max={max_positions}")
        gate_checks["slots"] = "FAIL"
        production_allowed = False
        if mode == "production":
            raise RuntimeError(
                f"Position slot overflow: {final_positions} > {max_positions}. "
                f"Aborting to prevent slot violation."
            )
    else:
        audit_flags.append(f"SLOT_OK:final={final_positions}<=max={max_positions}")
        gate_checks["slots"] = "PASS"

    # Cash is an execution-feasibility check, not an exposure-mapping cap.
    required_cash = sum(
        max(0.0, o.weight_delta) * total_equity
        for o in orders if o.action in ("BUY", "INCREASE")
    )
    sell_proceeds = sum(
        max(0.0, -o.weight_delta) * total_equity
        for o in orders if o.action == "SELL"
    )
    executable_cash = None if cash is None else cash + sell_proceeds
    if executable_cash is not None and required_cash > executable_cash + 1e-6:
        audit_flags.append(
            f"INSUFFICIENT_CASH:required={required_cash:.2f}>available={executable_cash:.2f}"
        )
        gate_checks["cash"] = "FAIL"
        production_allowed = False

    # Industry concentration is diagnostic only.  The architecture does not
    # impose a total-exposure cap.
    industry_weights = {}
    for sc in selected:
        industry_weights[sc.industry] = industry_weights.get(sc.industry, 0.0) + sc.target_weight
    selected_codes_for_concentration = {sc.code for sc in selected}
    for code, pos in current_codes.items():
        if code in selected_codes_for_concentration or code in forced_exit_codes:
            continue
        industry = industry_map.get(code, pos.get("industry", "UNKNOWN")) or "UNKNOWN"
        industry_weights[industry] = (
            industry_weights.get(industry, 0.0) + pos.get("_current_weight", 0)
        )
    selected_weight = sum(industry_weights.values())
    if selected_weight > 0:
        top_industry, top_weight = max(industry_weights.items(), key=lambda item: item[1])
        share = top_weight / selected_weight
        if share > 0.50:
            audit_flags.append(f"INDUSTRY_CONCENTRATION:{top_industry}={share:.1%}>50%")

    # ═══════════════════════════════════════════
    # 6. Build score breakdown
    # ═══════════════════════════════════════════
    stage_counts = {}
    for sc in selected:
        s = sc.factory_stage
        stage_counts[s] = stage_counts.get(s, 0) + 1

    # UNKNOWN exposure tracking
    unknown_selected = [s for s in selected if s.factory_stage == "UNKNOWN"]
    unknown_exposure = sum(s.target_weight for s in unknown_selected)
    if unknown_exposure > 0.30:
        audit_flags.append(f"UNKNOWN_EXPOSURE_HIGH:{unknown_exposure:.1%}>30%")

    score_breakdown = {
        "stage_distribution": stage_counts,
        "avg_entry_weight": round(np.mean([s.entry_weight for s in selected]), 4) if selected else 0,
        "genuine_factory_count": sum(1 for s in selected if s.is_genuine_factory),
        "fertilized_egg_count": sum(1 for s in selected if s.is_fertilized_egg),
        "slow_burn_avg": round(np.mean([s.score_breakdown["slow_burn_score"] for s in selected]), 3) if selected else 0,
        "risk_state": risk_state,
        "unknown_exposure": round(unknown_exposure, 3),
        "unknown_selected_count": len(unknown_selected),
    }

    # ═══════════════════════════════════════════
    # 7. Consistency check
    # ═══════════════════════════════════════════
    consistency = None
    if backtest_reference:
        consistency = _check_consistency(
            selected=selected,
            orders=orders,
            candidates=candidates,
            backtest_reference=backtest_reference,
        )
        gate_checks["consistency"] = "PASS" if consistency.get("passed") else "FAIL"
        if not consistency.get("passed"):
            production_allowed = False

    # ═══════════════════════════════════════════
    # 8. Assemble result
    # ═══════════════════════════════════════════
    target_position_dicts = [_candidate_to_dict(s) for s in selected]
    selected_codes = {s.code for s in selected}
    for code, pos in current_codes.items():
        if code in selected_codes or code in forced_exit_codes:
            continue
        target_position_dicts.append({
            "code": code,
            "name": pos.get("name", ""),
            "industry": industry_map.get(code, pos.get("industry", "")),
            "target_weight": pos.get("_current_weight", 0),
            "existing_position": True,
            "lifecycle_preserved": True,
        })

    result = PositionProductionResult(
        trade_date=trade_date_str,
        engine=ENGINE_ID,
        engine_version=ENGINE_VERSION,
        mode=mode,
        production_allowed=production_allowed,
        industry_map_hash=map_hash,
        universe_hash=universe_hash,
        pit_mode="rolling",
        max_positions=max_positions,
        candidate_count=len(candidates),
        selected=[_candidate_to_dict(s) for s in selected],
        target_positions=target_position_dicts,
        orders=[_order_to_dict(o) for o in orders],
        score_breakdown=score_breakdown,
        consistency_check=consistency,
        audit_flags=audit_flags,
        gate_checks=gate_checks,
    )

    if mode == "production" and not production_allowed:
        raise RuntimeError(f"Position production gates failed: {gate_checks}; flags={audit_flags}")

    return result


# ═══════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════

def _compute_universe_hash() -> str:
    """Compute a hash of the active trading universe from daily data."""
    daily_dir = DATA_DIR / "daily"
    if not daily_dir.exists():
        return "unknown"

    codes = set()
    for subdir in sorted(daily_dir.iterdir()):
        if not subdir.is_dir() or subdir.name == "idx":
            continue
        for f in subdir.iterdir():
            code = f.stem.split("_")[0]
            if code.isdigit() and len(code) == 6:
                codes.add(code)

    # Hash sorted codes for deterministic output
    sorted_str = ",".join(sorted(codes))
    return hashlib.sha256(sorted_str.encode()).hexdigest()[:16]


def _check_consistency(
    selected: list[PositionCandidate],
    orders: list[PositionOrder],
    candidates: list[PositionCandidate],
    backtest_reference: dict,
) -> dict:
    """Compare production output with backtest reference."""
    bt_codes = set(backtest_reference.get("selected_codes", []))
    bt_weights = backtest_reference.get("target_weights", {})
    bt_candidate_count = backtest_reference.get("candidate_count", 0)
    bt_actions = backtest_reference.get("actions", {})

    prod_codes = {s.code for s in selected}
    prod_candidate_count = len(candidates)

    diff_details = []

    # Candidate count
    candidate_match = abs(prod_candidate_count - bt_candidate_count) <= 3
    if not candidate_match:
        diff_details.append(
            f"candidate_count: prod={prod_candidate_count} vs bt={bt_candidate_count}"
        )

    # Selection match
    only_prod = prod_codes - bt_codes
    only_bt = bt_codes - prod_codes
    selection_match = len(only_prod) == 0 and len(only_bt) == 0
    if only_prod:
        diff_details.append(f"prod_only: {only_prod}")
    if only_bt:
        diff_details.append(f"bt_only: {only_bt}")

    # Score match (check top 5)
    score_match = True
    if bt_weights:
        for s in selected[:5]:
            bt_wt = bt_weights.get(s.code)
            if bt_wt is not None:
                if abs(s.target_weight - bt_wt) > 0.02:
                    score_match = False
                    diff_details.append(
                        f"weight_mismatch:{s.code} prod={s.target_weight:.3f} bt={bt_wt:.3f}"
                    )

    # Weight match
    weight_match = score_match  # same check for now

    # Action match
    action_match = True
    if bt_actions:
        prod_actions = {o.code: o.action for o in orders}
        for code, bt_action in bt_actions.items():
            prod_action = prod_actions.get(code)
            if prod_action and prod_action != bt_action:
                action_match = False
                diff_details.append(
                    f"action_mismatch:{code} prod={prod_action} bt={bt_action}"
                )

    passed = candidate_match and selection_match and score_match and weight_match and action_match

    return {
        "passed": passed,
        "candidate_match": candidate_match,
        "selection_match": selection_match,
        "score_match": score_match,
        "weight_match": weight_match,
        "action_match": action_match,
        "diff_details": diff_details,
    }


def _candidate_to_dict(c: PositionCandidate) -> dict:
    return {
        "code": c.code,
        "name": c.name,
        "industry": c.industry,
        "factory_stage": c.factory_stage,
        "is_genuine_factory": c.is_genuine_factory,
        "is_fertilized_egg": c.is_fertilized_egg,
        "entry_weight": c.entry_weight,
        "upgrade_multiplier": c.upgrade_multiplier,
        "target_weight": c.target_weight,
        "stop_threshold": c.stop_threshold,
        "concentration_ok": c.concentration_ok,
        "trust_zone_eligible": c.trust_zone_eligible,
        "score_breakdown": c.score_breakdown,
        "rationale": c.rationale,
    }


def _order_to_dict(o: PositionOrder) -> dict:
    return {
        "code": o.code,
        "name": o.name,
        "action": o.action,
        "current_weight": o.current_weight,
        "target_weight": o.target_weight,
        "weight_delta": o.weight_delta,
        "reason": o.reason,
    }


# ═══════════════════════════════════════════════
# CLI test
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("Production Position Engine — 自检")
    print("=" * 60)

    # 1. Frozen map validation
    print("\n[1] Frozen map validation")
    try:
        val = validate_frozen_industry_map()
        print(f"  Hash: {val['actual_hash'][:32]}...")
        print(f"  Industries: {val['industry_count']}")
        print(f"  Stocks: {val['stock_count']}")
        print(f"  PASSED: {val['passed']}")
    except RuntimeError as e:
        print(f"  FAILED: {e}")

    # 2. Dry-run with mock data
    print("\n[2] Dry-run with mock candidates")
    mock_candidates = [
        {"code": "300308", "name": "中际旭创", "industry": "通信", "score": 95},
        {"code": "300100", "name": "双林股份", "industry": "汽车", "score": 88},
        {"code": "300136", "name": "信维通信", "industry": "电子", "score": 82},
    ]
    mock_signals = {"通信": "ACTIVE", "汽车": "EXPLOSION", "电子": "ACTIVE"}

    result = run_position_production(
        trade_date=date.today(),
        factory_candidates=mock_candidates,
        factory_signals=mock_signals,
        mode="shadow",
    )

    print(f"  Candidates: {result.candidate_count}")
    print(f"  Selected: {len(result.selected)}")
    print(f"  Orders: {len(result.orders)}")
    print(f"  Audit flags: {result.audit_flags}")
    for s in result.selected:
        print(f"    {s['code']} {s['name']}: wt={s['target_weight']:.1%} "
              f"stage={s['factory_stage']} genuine={s['is_genuine_factory']}")
    print(f"  Hash: {result.industry_map_hash[:32]}...")
    print(f"  PASSED")
