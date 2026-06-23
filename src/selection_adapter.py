"""
Selection Model Adapter v1

Phase 6: 选股模型可插拔接口。
        Registry + State + Decision + Winner + Env 不依赖具体选股实现。

用法:
  from src.selection_adapter import select_candidates

  # Default (V6 Entry Score)
  candidates = select_candidates(daily_data, mode="v6")

  # Manual picks
  candidates = select_candidates(daily_data, mode="manual", picks=["601138","688111"])

  # V7 Day10 Confirmation (future)
  candidates = select_candidates(daily_data, mode="v7")
"""

import pandas as pd


def select_candidates(
    daily_data: dict[str, pd.DataFrame],
    mode: str = "v6",
    top_n: int = 10,
    picks: list[str] | None = None,
    **kwargs,
) -> list[dict]:
    """
    Select candidates using the configured model.

    Args:
        daily_data: {code: DataFrame} PIT daily data
        mode: "v6" (Entry Score), "manual" (user picks), "v7" (future)
        top_n: max candidates to return
        picks: manual stock codes (mode="manual")

    Returns:
        [{"code": "...", "name": "...", "score": ..., "close": ...}, ...]
    """
    if mode == "manual":
        return _select_manual(daily_data, picks or [], top_n)

    elif mode == "v7":
        # Placeholder: V7 Day10 confirmation model
        # This will be implemented when V7 selection logic is ready
        return _select_v6_fallback(daily_data, top_n, **kwargs)

    else:  # "v6" default
        return _select_v6_fallback(daily_data, top_n, **kwargs)


def _select_manual(
    daily_data: dict[str, pd.DataFrame],
    picks: list[str],
    top_n: int,
) -> list[dict]:
    """Manual stock picks with basic data lookup."""
    results = []
    for code in picks:
        if code in daily_data:
            df = daily_data[code].sort_index()
            close = float(df["close"].iloc[-1])
            results.append({
                "code": code,
                "name": code,
                "score": 0,
                "close": close,
                "model": "manual",
            })
    return results[:top_n]


def _select_v6_fallback(
    daily_data: dict[str, pd.DataFrame],
    top_n: int,
    **kwargs,
) -> list[dict]:
    """
    V6 Entry Score fallback — simple momentum ranking.

    This is intentionally simple; the real V6 model in run_select.py
    can be called via subprocess for the full funnel.
    """
    scores = []
    for code, df in daily_data.items():
        df = df.sort_index()
        if len(df) < 30:
            continue
        close = df["close"]
        # Simple trend + momentum score
        ma5 = close.rolling(5).mean().iloc[-1]
        ma20 = close.rolling(20).mean().iloc[-1]
        ret_5d = (close.iloc[-1] / close.iloc[-6] - 1) if len(close) >= 6 else 0
        ret_20d = (close.iloc[-1] / close.iloc[-21] - 1) if len(close) >= 21 else 0

        score = 50
        if close.iloc[-1] > ma5: score += 15
        if close.iloc[-1] > ma20: score += 10
        if ma5 > ma20: score += 10
        score += max(0, min(15, ret_5d * 200))
        score += max(0, min(10, ret_20d * 100))

        scores.append({
            "code": code,
            "name": code,
            "score": round(score, 1),
            "close": float(close.iloc[-1]),
            "model": "v6_simple",
        })

    scores.sort(key=lambda x: x["score"], reverse=True)
    return scores[:top_n]


# ── Available models registry ──

AVAILABLE_MODELS = {
    "v6": "V6 Entry Score (21-factor funnel via run_select.py)",
    "v6_simple": "V6 simplified momentum (inline fallback)",
    "manual": "Manual stock picks",
    "v7": "V7 Day10 Confirmation (placeholder)",
}

DEFAULT_MODEL = "v6_simple"
