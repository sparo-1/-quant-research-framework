"""
Decision Journal — 状态→决策→结果 全链路记录

每个交易日写入一条记录：
  - 状态: regime, drift, risk, allowed_exposure
  - 决策: selections, position changes, exit signals
  - 结果: 5天后自动回填 outcome, 10天后 attribution

存储: output/journal/YYYY-MM-DD.json
"""

import json
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional
from loguru import logger


JOURNAL_DIR = Path(__file__).parent.parent / "output" / "journal"


def get_journal_dir() -> Path:
    JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
    return JOURNAL_DIR


def log_decision(
    regime: str = "?",
    drift_direction: str = "stable",
    drift_confidence: str = "low",
    trendiness: float = 0,
    allowed_exposure: float = 0,
    risk_mode: str = "normal",
    risk_overall: str = "unknown",
    breadth_pct: float = 0,
    breadth_trend: str = "unknown",
    leader_exhaustion_red: list = None,
    exit_actions: list = None,
    selections: list = None,
    positions: list = None,
    paper_pnl: float = None,
    drawdown_pct: float = None,
) -> str:
    """
    写入今日决策日志。

    Returns: 日志文件路径
    """
    today = date.today()
    entry = {
        "date": str(today),
        "generated_at": datetime.now().isoformat(),
        "state": {
            "regime": regime,
            "drift_direction": drift_direction,
            "drift_confidence": drift_confidence,
            "trendiness": round(trendiness, 3),
            "allowed_exposure": round(allowed_exposure, 3),
            "risk_mode": risk_mode,
            "risk_overall": risk_overall,
            "drawdown_pct": round(drawdown_pct, 4) if drawdown_pct else None,
        },
        "market": {
            "breadth_pct": round(breadth_pct, 3) if breadth_pct else 0,
            "breadth_trend": breadth_trend,
            "leader_exhaustion_red": leader_exhaustion_red or [],
        },
        "decisions": {
            "exit_actions": exit_actions or [],
            "selections": selections or [],
            "positions": positions or [],
            "paper_pnl": paper_pnl,
        },
        "outcome": None,  # Backfilled after 5 days
    }

    jd = get_journal_dir()
    path = jd / f"{today}.json"
    path.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"DecisionJournal: logged to {path.name}")
    return str(path)


def backfill_outcomes(daily_data: dict = None):
    """
    回填历史记录的 outcome。

    检查 5 天前的日志，如果还没填 outcome，从日线数据计算。
    daily_data: {code: DataFrame} — 可选，不传则从缓存加载
    """
    jd = get_journal_dir()
    today = date.today()

    for f in sorted(jd.glob("*.json")):
        try:
            entry = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue

        entry_date_str = entry.get("date", "")
        if not entry_date_str:
            continue

        try:
            entry_date = datetime.strptime(entry_date_str, "%Y-%m-%d").date()
        except ValueError:
            continue

        days_ago = (today - entry_date).days

        # 5天后填 outcome
        if days_ago >= 5 and entry.get("outcome") is None:
            outcome = _compute_outcome(entry, daily_data)
            if outcome:
                entry["outcome"] = outcome
                f.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")
                logger.info(f"Journal backfill: {entry_date_str} outcome={outcome}")

        # 10天后填 attribution
        if days_ago >= 10 and entry.get("attribution") is None:
            attribution = _compute_attribution(entry)
            if attribution:
                entry["attribution"] = attribution
                f.write_text(json.dumps(entry, ensure_ascii=False, indent=2), encoding="utf-8")


def _compute_outcome(entry: dict, daily_data: dict = None) -> Optional[dict]:
    """
    计算 5 日后的结果。
    Returns: {"pnl_5d": float, "selection_5d_return": float, "hit_rate": float}
    """
    entry_date = entry.get("date", "")
    selections = entry.get("decisions", {}).get("selections", [])

    if not selections:
        return None

    # 尝试从数据加载 5 日 forward return
    try:
        from src.data_fetcher import _load_cache
        from src.config import DAILY_DIR

        target_date = (datetime.strptime(entry_date, "%Y-%m-%d") + timedelta(days=5)).strftime("%Y-%m-%d")

        rets = []
        for s in selections:
            code = s.get("code", "")
            df = _load_cache(code, DAILY_DIR)
            if df is None or df.empty:
                continue
            if not isinstance(df.index, pd.DatetimeIndex):
                import pandas as pd
                df.index = pd.to_datetime(df.index)
            df = df.sort_index()

            entry_ts = pd.Timestamp(entry_date)
            target_ts = pd.Timestamp(target_date)

            if entry_ts not in df.index:
                continue
            # 找最接近 target_date 的收盘价
            future = df[df.index >= entry_ts]
            if len(future) < 5:
                continue

            start_price = float(future["close"].iloc[0])
            end_price = float(future["close"].iloc[min(4, len(future) - 1)])
            rets.append((end_price / start_price - 1))

        if rets:
            import numpy as np
            return {
                "pnl_5d_mean": round(float(np.mean(rets)), 4),
                "pnl_5d_median": round(float(np.median(rets)), 4),
                "hit_rate": round(sum(1 for r in rets if r > 0) / len(rets), 3),
                "n": len(rets),
                "computed_at": datetime.now().isoformat(),
            }
    except Exception as e:
        logger.debug(f"Backfill outcome failed: {e}")

    return None


def _compute_attribution(entry: dict) -> Optional[dict]:
    """
    粗略归因：regime 决策正确性
    """
    outcome = entry.get("outcome", {})
    state = entry.get("state", {})
    if not outcome or not state:
        return None

    mean_ret = outcome.get("pnl_5d_mean", 0)
    regime = state.get("regime", "?")
    exposure = state.get("allowed_exposure", 0)

    # 简单归因标签
    if regime == "混沌市" and mean_ret < -0.02:
        regime_call = "correct"  # 混沌市 + 低暴露 = 正确躲过下跌
    elif regime == "轮动市" and mean_ret > 0:
        regime_call = "correct"  # 轮动市 + alpha 有效
    elif regime == "趋势市" and mean_ret < 0:
        regime_call = "false_trend"  # 趋势市但 forward return 负 → 可能是末端
    elif exposure < 0.3 and mean_ret > 0.03:
        regime_call = "overly_defensive"  # 太保守，错过反弹
    else:
        regime_call = "neutral"

    return {
        "regime_call": regime_call,
        "mean_return_5d": round(mean_ret, 4),
        "computed_at": datetime.now().isoformat(),
    }
