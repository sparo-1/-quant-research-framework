"""
Shadow Mode v1 — 记账不交易

P5-C: 每天运行全链路，记录所有决策，不执行实盘交易。
      验证整条链首次同时运行时是否稳定。

输出:
  output/shadow/shadow_YYYYMMDD.json  — 每日快照
  output/shadow/shadow_journal.jsonl  — 追加式决策日志（每行一条事件）

事件类型:
  SELECTION    选股候选
  STATE_CHANGE 生命周期状态变化
  DECISION     决策引擎输出
  WINNER       赢家识别
  ENV          环境切换
  EXIT         退出信号
  ALLOCATION   仓位分配建议
"""

from datetime import date, datetime
from pathlib import Path
import json

from loguru import logger

from src.config import OUTPUT_DIR
from src.position_registry import REGISTRY_PATH, read_registry
from src.state_machine import get_current_states
from src.winner_registry import WINNER_REGISTRY_PATH, compute_daily_stats, get_winner_trend
from src.env_layer import ENV_PATH, get_current_env

SHADOW_DIR = OUTPUT_DIR / "shadow"
JOURNAL_PATH = SHADOW_DIR / "shadow_journal.jsonl"
ACCOUNT = "real"

def set_account(name: str):
    """Switch between 'real' and 'competition' account shadow paths."""
    global ACCOUNT, SHADOW_DIR, JOURNAL_PATH
    ACCOUNT = name
    if name == "competition":
        SHADOW_DIR = OUTPUT_DIR / "shadow" / "sim"
    else:
        SHADOW_DIR = OUTPUT_DIR / "shadow"
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)
    JOURNAL_PATH = SHADOW_DIR / "shadow_journal.jsonl"


def init_shadow_dir():
    """Ensure shadow directory exists."""
    SHADOW_DIR.mkdir(parents=True, exist_ok=True)


def log_event(event_type: str, data: dict):
    """Append one event to the shadow journal."""
    init_shadow_dir()
    event = {
        "timestamp": datetime.now().isoformat(),
        "date": str(date.today()),
        "type": event_type,
        "data": data,
    }
    with open(JOURNAL_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def capture_selection(select_result: dict | None = None, exclude_codes: set | None = None):
    """Log selection candidates. If select_result is None, runs selection directly."""
    if select_result and select_result.get("selections"):
        candidates = select_result["selections"]
        funnel = select_result.get("funnel_stats", {})
    else:
        # Run selection directly (for standalone shadow mode)
        candidates, funnel = _run_selection(exclude_codes or set())

    log_event("SELECTION", {
        "count": len(candidates),
        "top10": [{"code": c.get("code", c.get("stock_code","")),
                    "name": c.get("name",""),
                    "score": c.get("score", c.get("total_score",0)),
                    "industry": c.get("industry","")}
                   for c in candidates[:10]],
        "funnel": funnel,
    })
    logger.info(f"Shadow: selection — {len(candidates)} candidates")

    # ── Persistence tracking (labels only, no trading decisions) ──
    try:
        from src.persistence_tracker import update_watchlist, get_persistence_labels
        update_watchlist(candidates, snapshot_date=date.today())
        labels = get_persistence_labels([c.get("code", c.get("stock_code","")) for c in candidates[:20]])
        for c in candidates:
            code = c.get("code", c.get("stock_code",""))
            if code in labels:
                c["persistence"] = labels[code]
    except Exception as e:
        logger.debug(f"Persistence tracker: {e}")

    return candidates


def _run_selection(exclude_codes: set) -> tuple[list, dict]:
    """Run full-market selection inline, bypassing state.json."""
    from src.config import DATA_DIR
    from src.cache_manager import CacheManager
    from src.data_fetcher import get_industry_mapping
    from src.stock_selector import classify_state, score_trend_continuation, score_bottom_reversal

    cm = CacheManager(DATA_DIR)
    daily_data = {}
    for subdir in (DATA_DIR / "daily").iterdir():
        if subdir.is_dir() and subdir.name != "idx":
            for f in subdir.iterdir():
                code = f.stem.split("_")[0]
                if code.isdigit() and len(code) == 6:
                    df = cm.read_daily(code)
                    if df is not None and not df.empty and len(df) > 60:
                        daily_data[code] = df.sort_index()

    industry_map = get_industry_mapping()
    latest_date = max(d.index.max() for d in daily_data.values())

    candidates = []
    for code, df in daily_data.items():
        if code in exclude_codes: continue
        if latest_date not in df.index: continue
        idx = df.index.get_loc(latest_date)
        if idx < 20: continue
        df_l = df.loc[:latest_date]
        mt = classify_state(code, df_l, None)
        s, details = (score_trend_continuation(df_l) if mt=='trend' else score_bottom_reversal(df_l))
        if s >= 60:
            candidates.append({
                "code": code, "industry": industry_map.get(code,"?"),
                "score": round(s,1), "model": mt,
            })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    # Industry diversify (max 3 per industry)
    diversified = []
    ind_counts = {}
    for c in candidates:
        ind = c["industry"]
        cnt = ind_counts.get(ind, 0)
        if cnt < 3: diversified.append(c); ind_counts[ind] = cnt + 1
        if len(diversified) >= 15: break

    funnel = {
        "input_count": len(daily_data),
        "scored_count": len(candidates),
        "output_count": len(diversified),
    }
    return diversified, funnel


def capture_lifecycle():
    """
    Capture lifecycle transitions by comparing today's states vs yesterday's.

    Reads position_registry to detect state changes.
    """
    if not REGISTRY_PATH.exists():
        return

    states = get_current_states()
    if not states:
        return

    # Log current state for each position
    for p in states:
        log_event("STATE", {
            "code": p["code"],
            "state": p["state"],
            "holding_days": p["holding_days"],
            "cum_return": round(p["cum_return"], 4),
            "winner_flag": p.get("winner_flag", "?"),
            "day10_return": round(p["day10_return"], 4) if p.get("day10_return") is not None else None,
            "exit_signal": p.get("exit_signal", "") if p.get("exit_signal") else "",
            "target_weight": p.get("target_weight", 0),
        })

    # Detect state transitions (compare with yesterday)
    try:
        import pandas as pd
        df = pd.read_parquet(REGISTRY_PATH)
        dates = sorted(df.index.unique())
        if len(dates) >= 2:
            today_d = dates[-1]
            yesterday_d = dates[-2]
            today = df[df.index == today_d]
            yesterday = df[df.index == yesterday_d]

            for _, row in today.iterrows():
                code = row["code"]
                prev = yesterday[yesterday["code"] == code]
                if not prev.empty:
                    old_state = prev.iloc[0].get("state", "?")
                    new_state = row.get("state", "?")
                    if old_state != new_state:
                        log_event("STATE_CHANGE", {
                            "code": code,
                            "from": old_state,
                            "to": new_state,
                            "holding_days": int(row["holding_days"]),
                            "cum_return": round(float(row["cum_return"]), 4),
                        })
                        logger.info(f"Shadow: {code} {old_state}→{new_state} "
                                    f"(d{int(row['holding_days'])})")
    except Exception as e:
        logger.debug(f"Shadow state transition check: {e}")


def capture_winner_status():
    """Log winner registry status."""
    stats = compute_daily_stats()
    if "error" in stats:
        return

    trend = get_winner_trend()
    log_event("WINNER", {
        "total": stats["total_positions"],
        "winner_count": stats["winner_count"],
        "winner_ratio": stats["winner_ratio"],
        "winner_avg_return": stats["winner_avg_return"],
        "loser_count": stats["loser_count"],
        "trend": trend.get("trend", "?"),
        "winner_codes": stats.get("winner_codes", []),
        "loser_codes": stats.get("loser_codes", []),
    })


def capture_env_state():
    """Log environment state."""
    env = get_current_env()
    log_event("ENV", {
        "state": env.get("env_state", "?"),
        "target_exposure": env.get("target_exposure", 0),
        "reason": env.get("reason", ""),
    })


def capture_exit_signals():
    """Log any exit signals from decision engine."""
    states = get_current_states()
    exits = [p for p in states if p.get("exit_signal")]
    if exits:
        for e in exits:
            log_event("EXIT", {
                "code": e["code"],
                "reason": e["exit_signal"],
                "holding_days": e["holding_days"],
                "cum_return": round(e["cum_return"], 4),
            })
            logger.warning(f"Shadow EXIT: {e['code']} — {e['exit_signal']}")


def capture_allocation():
    """Log recommended capital allocation."""
    states = get_current_states()
    if not states:
        return

    alloc = []
    for p in states:
        alloc.append({
            "code": p["code"],
            "target_weight": p.get("target_weight", 0),
            "winner_flag": p.get("winner_flag", "?"),
            "state": p["state"],
            "position_size": p.get("position_size", 0),
            "close": p.get("close", 0),
        })

    log_event("ALLOCATION", {"positions": alloc})

    # Print summary
    total_wt = sum(a["target_weight"] for a in alloc)
    winners = [a for a in alloc if a["winner_flag"] == "WINNER"]
    losers = [a for a in alloc if a["winner_flag"] == "LOSER"]
    logger.info(f"Shadow ALLOCATION: {len(alloc)} pos, total_wt={total_wt:.0%}, "
                f"winners={len(winners)}, losers={len(losers)}")
    for a in alloc:
        flag = "★" if a["winner_flag"] == "WINNER" else ("✗" if a["winner_flag"] == "LOSER" else " ")
        logger.info(f"  {flag} {a['code']} wt={a['target_weight']:.0%} state={a['state']}")


# ── Main shadow capture ──

def run_shadow_capture(
    select_result: dict | None = None,
    position_result: dict | None = None,
):
    """
    Run full shadow capture after daily_workflow steps complete.
    Call this after all pipeline steps (3b-3f) have finished.
    """
    init_shadow_dir()
    today = date.today()

    logger.info("=" * 50)
    logger.info(f"Shadow Mode — {today}")
    logger.info("=" * 50)

    # 1. Selection — generate new entry candidates
    if select_result and select_result.get("selections"):
        capture_selection(select_result)
    else:
        # Standalone: run selection with current holdings excluded
        current_codes = set()
        try:
            states = get_current_states()
            current_codes = {p["code"] for p in states}
        except Exception:
            pass
        capture_selection(exclude_codes=current_codes)

    # 2. Lifecycle (state + transitions)
    capture_lifecycle()

    # 3. Winner status
    capture_winner_status()

    # 4. Environment
    capture_env_state()

    # 5. Exit signals
    capture_exit_signals()

    # 6. Allocation
    capture_allocation()

    # ── Daily snapshot ──
    snapshot = {
        "date": str(today),
        "generated_at": datetime.now().isoformat(),
        "pipeline_version": "V7-shadow-v1",
        "modules": ["selection", "registry", "state_machine", "decision_engine",
                     "winner_registry", "env_layer"],
    }

    # Read env
    try:
        env = get_current_env()
        snapshot["env_state"] = env.get("env_state", "?")
        snapshot["target_exposure"] = env.get("target_exposure", 0)
    except Exception:
        pass

    # Read states
    try:
        states = get_current_states()
        snapshot["positions"] = states
        snapshot["position_count"] = len(states)
    except Exception:
        pass

    snapshot_path = SHADOW_DIR / f"shadow_{today.strftime('%Y%m%d')}.json"
    snapshot_path.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Shadow snapshot: {snapshot_path}")

    return snapshot


def get_shadow_summary(days: int = 7) -> dict:
    """Get summary of recent shadow activity."""
    if not JOURNAL_PATH.exists():
        return {"status": "no_data", "days": 0}

    events = []
    with open(JOURNAL_PATH, encoding="utf-8") as f:
        for line in f:
            try:
                events.append(json.loads(line))
            except Exception:
                pass

    if not events:
        return {"status": "empty", "days": 0}

    recent = events[-days * 20:]  # rough: ~20 events/day
    dates = sorted(set(e["date"] for e in events))

    from collections import Counter
    event_types = Counter(e["type"] for e in events)
    state_changes = [e for e in events if e["type"] == "STATE_CHANGE"]
    exit_signals = [e for e in events if e["type"] == "EXIT"]
    env_changes = [e for e in events if e["type"] == "ENV"]

    return {
        "status": "active",
        "days_tracked": len(dates),
        "first_date": dates[0] if dates else None,
        "last_date": dates[-1] if dates else None,
        "total_events": len(events),
        "event_types": dict(event_types),
        "state_transitions": len(state_changes),
        "exit_signals": len(exit_signals),
        "env_changes": len(env_changes),
    }
