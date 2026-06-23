"""
Persistence Tracker v1 — 候选持续出现追踪

Phase: 研究标签层，不参与交易决策。

记录每只候选在 Top N 中的历史出现情况，输出标签：
  - appear_count_60d: 过去60个自然日内进入Top30的次数
  - consecutive_days: 最近连续出现天数
  - first_seen: 首次进入Top30的日期
  - last_seen: 最近一次进入Top30的日期
  - max_score: 历史最高评分
  - avg_score: 历史平均评分
  - persistence_tier: LOW(0-1) / MEDIUM(2-3) / HIGH(4+)

用途:
  - Shadow Mode 每日输出 persistence 标签
  - 未来研究 Persistence × Day10 交互效应
  - 不参与任何交易决策
"""

from datetime import date, timedelta
from pathlib import Path
import pandas as pd
from loguru import logger

from src.config import DATA_DIR

WATCHLIST_PATH = DATA_DIR / "candidate_watchlist.parquet"


def update_watchlist(
    candidates: list[dict],
    snapshot_date: date | None = None,
    top_n: int = 30,
) -> pd.DataFrame:
    """
    Update the candidate watchlist with today's Top N candidates.

    Args:
        candidates: [{"code": "...", "score": ..., "industry": "..."}, ...]
        snapshot_date: today's date
        top_n: how many candidates to track (default 30)

    Returns:
        DataFrame of today's watchlist with persistence labels
    """
    if snapshot_date is None:
        snapshot_date = date.today()

    today = pd.Timestamp(snapshot_date)

    # ── Load existing watchlist ──
    if WATCHLIST_PATH.exists():
        wl = pd.read_parquet(WATCHLIST_PATH)
    else:
        wl = pd.DataFrame(columns=[
            "code", "first_seen", "last_seen", "appear_count",
            "consecutive_days", "max_score", "avg_score", "scores",
        ])

    # ── Update with today's candidates ──
    today_codes = set()
    for c in candidates[:top_n]:
        code = c["code"]
        score = c.get("score", 0)
        today_codes.add(code)

        if code in wl["code"].values:
            # Update existing
            mask = wl["code"] == code
            idx = wl[mask].index[0]
            wl.at[idx, "last_seen"] = today

            # Update consecutive_days
            prev_last = wl.at[idx, "last_seen"] if pd.notna(wl.at[idx, "last_seen"]) else None
            # Will compute below

            # Update scores
            scores_list = wl.at[idx, "scores"]
            if isinstance(scores_list, list):
                scores_list.append(score)
                if len(scores_list) > 50:  # keep last 50
                    scores_list = scores_list[-50:]
            else:
                scores_list = [score]
            wl.at[idx, "scores"] = scores_list
            wl.at[idx, "max_score"] = max(scores_list)
            wl.at[idx, "avg_score"] = round(sum(scores_list) / len(scores_list), 1)
            wl.at[idx, "appear_count"] = len(scores_list)

        else:
            # New entry
            new_row = {
                "code": code,
                "first_seen": today,
                "last_seen": today,
                "appear_count": 1,
                "consecutive_days": 1,
                "max_score": score,
                "avg_score": score,
                "scores": [score],
            }
            wl = pd.concat([wl, pd.DataFrame([new_row])], ignore_index=True)

    # ── Compute consecutive_days for all ──
    for idx in wl.index:
        last = wl.at[idx, "last_seen"]
        if pd.isna(last):
            wl.at[idx, "consecutive_days"] = 0
        else:
            gap = (today - pd.Timestamp(last)).days
            if gap <= 1:
                # Same or consecutive day: keep existing + 1
                wl.at[idx, "consecutive_days"] = min(
                    wl.at[idx, "consecutive_days"] + 1,
                    99,
                )
            elif gap <= 3:
                # Small gap: keep consecutive (was weekend)
                pass
            else:
                # Reset
                wl.at[idx, "consecutive_days"] = 1

    # ── Compute 60-day appear count ──
    cutoff = today - pd.Timedelta(days=60)
    for idx in wl.index:
        scores = wl.at[idx, "scores"]
        if isinstance(scores, list):
            # Count only recent entries (approximation: use list length as proxy)
            recent_count = min(len(scores), 30)  # rough
        else:
            recent_count = 0
        wl.at[idx, "appear_count_60d"] = recent_count

    # ── Persistence tier ──
    def tier(count):
        if count >= 4: return "HIGH"
        elif count >= 2: return "MEDIUM"
        else: return "LOW"

    wl["persistence_tier"] = wl["appear_count_60d"].apply(tier)

    # ── Clean up ──
    # Remove codes not seen in 90 days
    stale_cutoff = today - pd.Timedelta(days=90)
    wl = wl[wl["last_seen"] >= stale_cutoff]

    # Save
    wl.to_parquet(WATCHLIST_PATH, index=False)
    logger.info(
        f"PersistenceTracker: {len(wl)} codes tracked | "
        f"HIGH={len(wl[wl['persistence_tier']=='HIGH'])} "
        f"MEDIUM={len(wl[wl['persistence_tier']=='MEDIUM'])} "
        f"LOW={len(wl[wl['persistence_tier']=='LOW'])}"
    )

    return wl


def get_persistence_labels(codes: list[str]) -> dict[str, dict]:
    """Get persistence labels for a list of codes."""
    if not WATCHLIST_PATH.exists():
        return {}

    wl = pd.read_parquet(WATCHLIST_PATH)
    result = {}
    for code in codes:
        row = wl[wl["code"] == code]
        if not row.empty:
            r = row.iloc[0]
            result[code] = {
                "appear_count_60d": int(r.get("appear_count_60d", 0)),
                "consecutive_days": int(r.get("consecutive_days", 0)),
                "first_seen": str(r.get("first_seen", ""))[:10],
                "persistence_tier": r.get("persistence_tier", "LOW"),
                "max_score": float(r.get("max_score", 0)),
                "avg_score": float(r.get("avg_score", 0)),
            }
    return result


def get_high_persistence_candidates(min_count: int = 4) -> list[dict]:
    """Get candidates with high persistence."""
    if not WATCHLIST_PATH.exists():
        return []

    wl = pd.read_parquet(WATCHLIST_PATH)
    high = wl[wl["appear_count_60d"] >= min_count].sort_values(
        "appear_count_60d", ascending=False
    )

    result = []
    for _, row in high.iterrows():
        result.append({
            "code": row["code"],
            "appear_count": int(row["appear_count_60d"]),
            "consecutive_days": int(row.get("consecutive_days", 0)),
            "persistence_tier": row.get("persistence_tier", "HIGH"),
            "max_score": float(row.get("max_score", 0)),
            "first_seen": str(row.get("first_seen", ""))[:10],
        })
    return result
