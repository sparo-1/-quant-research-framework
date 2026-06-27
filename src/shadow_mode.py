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
  POSITION     Position Function shadow 结果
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
DAILY_DIR = OUTPUT_DIR / "daily"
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


# ═══════════════════════════════════════════════
# Position Function shadow capture
# ═══════════════════════════════════════════════

def capture_position(
    position_result,
    factory_result: dict | None = None,
    context: dict | None = None,
):
    """
    Capture Position Function shadow output.

    Writes 4 files:
      output/daily/position_signal_YYYYMMDD.json  — main output
      output/daily/position_diff_YYYYMMDD.json     — comparison with Factory
      output/daily/production_audit_YYYYMMDD.json  — audit metadata
      output/daily/position_report_YYYYMMDD.md     — human-readable report

    Also logs POSITION event to shadow journal.

    Args:
        position_result: PositionProductionResult from production_position_engine
        factory_result: Factory select_result dict for diff comparison
        context: Optional context dict (risk_state, operating_mode, etc.)
    """
    init_shadow_dir()
    DAILY_DIR.mkdir(parents=True, exist_ok=True)

    context = context or {}

    pos_dict = _position_result_to_dict(position_result)
    trade_date = str(pos_dict.get("trade_date", date.today()))
    today_str = trade_date.replace("-", "")

    # ═══════════════════════════════════════════
    # 1. position_signal_YYYYMMDD.json
    # ═══════════════════════════════════════════
    signal_path = DAILY_DIR / f"position_signal_{today_str}.json"
    signal_data = {
        "date": today_str,
        "generated_at": datetime.now().isoformat(),
        "engine": pos_dict.get("engine", "position_function"),
        "mode": pos_dict.get("mode", "shadow"),
        "production_allowed": pos_dict.get("production_allowed", False),
        "industry_map_hash": pos_dict.get("industry_map_hash", ""),
        "universe_hash": pos_dict.get("universe_hash", ""),
        "pit_mode": pos_dict.get("pit_mode", "rolling"),
        "max_positions": pos_dict.get("max_positions", 10),
        "selected": pos_dict.get("selected", []),
        "target_positions": pos_dict.get("target_positions", []),
        "orders": pos_dict.get("orders", []),
        "score_breakdown": pos_dict.get("score_breakdown", {}),
        "audit_flags": pos_dict.get("audit_flags", []),
        "gate_checks": pos_dict.get("gate_checks", {}),
    }
    signal_path.write_text(
        json.dumps(signal_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"Position signal: {signal_path}")

    # ═══════════════════════════════════════════
    # 2. position_diff_YYYYMMDD.json
    # ═══════════════════════════════════════════
    diff = _compute_factory_diff(pos_dict, factory_result)
    diff_path = DAILY_DIR / f"position_diff_{today_str}.json"
    diff_path.write_text(
        json.dumps(diff, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"Position diff: {diff_path}  overlap={diff.get('overlap_ratio', 0):.0%}")

    # ═══════════════════════════════════════════
    # 3. production_audit_YYYYMMDD.json
    # ═══════════════════════════════════════════
    audit = _build_production_audit(position_result, context)
    audit_path = DAILY_DIR / f"production_audit_{today_str}.json"
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    logger.info(f"Production audit: {audit_path}")

    # ═══════════════════════════════════════════
    # 4. position_report_YYYYMMDD.md
    # ═══════════════════════════════════════════
    report = _generate_position_report(pos_dict, diff, audit)
    report_path = DAILY_DIR / f"position_report_{today_str}.md"
    report_path.write_text(report, encoding="utf-8")
    logger.info(f"Position report: {report_path}")

    # ═══════════════════════════════════════════
    # 5. Shadow journal event
    # ═══════════════════════════════════════════
    log_event("POSITION", {
        "engine": pos_dict.get("engine", ""),
        "mode": pos_dict.get("mode", ""),
        "candidate_count": pos_dict.get("candidate_count", 0),
        "selected_count": len(pos_dict.get("selected", [])),
        "order_count": len(pos_dict.get("orders", [])),
        "overlap_ratio": diff.get("overlap_ratio", 0),
        "consistency": pos_dict.get("consistency_check", {}),
        "audit_flags": pos_dict.get("audit_flags", []),
    })

    return {
        "signal_path": str(signal_path),
        "diff_path": str(diff_path),
        "audit_path": str(audit_path),
        "report_path": str(report_path),
        "overlap_ratio": diff.get("overlap_ratio", 0),
    }


# ═══════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════

def _position_result_to_dict(pr) -> dict:
    """Normalize PositionProductionResult (or dict) to plain dict."""
    if hasattr(pr, '__dataclass_fields__'):
        # It's a PositionProductionResult dataclass
        d = {}
        for field_name in pr.__dataclass_fields__:
            val = getattr(pr, field_name)
            if hasattr(val, '__dataclass_fields__'):
                val = _position_result_to_dict(val)
            d[field_name] = val
        return d
    if isinstance(pr, dict):
        return pr
    return {}


def _compute_factory_diff(pos_dict: dict, factory_result: dict | None) -> dict:
    """Compare Position Function output with Factory v3 output."""
    if not factory_result:
        return {
            "status": "no_factory_reference",
            "overlap_ratio": 0,
            "position_selected": [],
            "factory_selected": [],
            "overlap": [],
            "added": [],
            "removed": [],
            "weight_changes": [],
        }

    pos_codes = {s.get("code", ""): s for s in pos_dict.get("selected", [])}
    fac_selections = factory_result.get("selections", [])
    # Compare like-for-like top N.  Comparing Position's subset with the full
    # input pool makes overlap tautologically 100%.
    comparable_factory = fac_selections[:len(pos_codes)]
    fac_codes = {s.get("code", ""): s for s in comparable_factory}

    overlap_codes = set(pos_codes.keys()) & set(fac_codes.keys())
    added_codes = set(pos_codes.keys()) - set(fac_codes.keys())
    removed_codes = set(fac_codes.keys()) - set(pos_codes.keys())

    overlap_ratio = len(overlap_codes) / max(len(pos_codes), 1) if pos_codes else 0

    weight_changes = []
    for code in overlap_codes:
        pw = pos_codes[code].get("target_weight", 0)
        fw = 0  # Factory doesn't specify target weights in the same way
        weight_changes.append({
            "code": code,
            "name": pos_codes[code].get("name", ""),
            "position_weight": pw,
            "factory_weight": fw,
        })

    return {
        "status": "ok",
        "overlap_ratio": round(overlap_ratio, 3),
        "position_selected": sorted(pos_codes.keys()),
        "factory_selected": sorted(fac_codes.keys()),
        "overlap": sorted(overlap_codes),
        "added": sorted(added_codes),
        "removed": sorted(removed_codes),
        "weight_changes": sorted(weight_changes, key=lambda w: -w["position_weight"]),
        "position_count": len(pos_codes),
        "factory_count": len(fac_codes),
        "factory_pool_count": len(fac_selections),
    }


def _build_production_audit(position_result, context: dict) -> dict:
    """Build production audit metadata."""
    pos_dict = _position_result_to_dict(position_result)

    return {
        "date": pos_dict.get("trade_date", str(date.today())),
        "engine": pos_dict.get("engine", "position_function"),
        "engine_version": pos_dict.get("engine_version", ""),
        "mode": pos_dict.get("mode", "shadow"),
        "production_allowed": pos_dict.get("production_allowed", False),
        "industry_map_hash": pos_dict.get("industry_map_hash", ""),
        "universe_hash": pos_dict.get("universe_hash", ""),
        "pit_mode": pos_dict.get("pit_mode", "rolling"),
        "max_positions": pos_dict.get("max_positions", 10),
        "data_quality": {
            "frozen_map_ok": pos_dict.get("gate_checks", {}).get("frozen_map") == "PASS",
            "universe_hash": pos_dict.get("universe_hash", ""),
        },
        "risk_mode": context.get("risk_state", "NORMAL"),
        "operating_mode": context.get("operating_mode", "full"),
        "max_positions_check": pos_dict.get("gate_checks", {}).get("slots", "CHECK"),
        "coverage_check": pos_dict.get("gate_checks", {}).get("factory_coverage", "CHECK"),
        "candidate_source_check": pos_dict.get("gate_checks", {}).get("candidate_source", "CHECK"),
        "lifecycle_check": pos_dict.get("gate_checks", {}).get("lifecycle", "CHECK"),
        "cash_check": pos_dict.get("gate_checks", {}).get("cash", "UNKNOWN"),
        "candidate_count": pos_dict.get("candidate_count", 0),
        "selected_count": len(pos_dict.get("selected", [])),
        "consistency": pos_dict.get("consistency_check", {}),
        "audit_flags": pos_dict.get("audit_flags", []),
        "gate_checks": pos_dict.get("gate_checks", {}),
    }


def _generate_position_report(
    pos_dict: dict,
    diff: dict,
    audit: dict,
) -> str:
    """Generate human-readable Markdown report."""
    today_str = pos_dict.get("trade_date", str(date.today()))
    mode = pos_dict.get("mode", "shadow")
    engine = pos_dict.get("engine", "position_function")
    selected = pos_dict.get("selected", [])
    orders = pos_dict.get("orders", [])
    audit_flags = pos_dict.get("audit_flags", [])
    score_bd = pos_dict.get("score_breakdown", {})

    lines = [
        f"# 每日生产建议 — {today_str}",
        "",
        f"- **当前模式**: {mode.upper()}",
        f"- **生产许可**: {'✅ YES' if pos_dict.get('production_allowed') else '❌ NO'}",
        f"- **引擎**: {engine}",
        f"- **行业映射**: {'✅ PASS' if audit.get('data_quality', {}).get('frozen_map_ok') else '❌ FAIL'}",
        f"- **PIT**: ✅ rolling",
        f"- **最大持仓**: {'✅ PASS' if audit.get('max_positions_check') == 'PASS' else '⚠️ CHECK'}",
        f"- **Factory覆盖**: {audit.get('coverage_check', 'CHECK')}",
        f"- **候选来源**: {audit.get('candidate_source_check', 'CHECK')}",
        f"- **持仓生命周期**: {audit.get('lifecycle_check', 'CHECK')}",
        f"- **现金可执行性**: {audit.get('cash_check', 'UNKNOWN')}",
        f"- **候选数**: {pos_dict.get('candidate_count', 0)} | **选中**: {len(selected)}",
        "",
    ]

    # Score breakdown
    if score_bd:
        lines.append("## 评分概览")
        lines.append("")
        lines.append(f"- 风险状态: **{score_bd.get('risk_state', 'NORMAL')}**")
        lines.append(f"- 真工厂: {score_bd.get('genuine_factory_count', 0)} | "
                    f"受精卵: {score_bd.get('fertilized_egg_count', 0)}")
        lines.append(f"- 慢热均分: {score_bd.get('slow_burn_avg', 0)}")
        lines.append(f"- 阶段分布: {score_bd.get('stage_distribution', {})}")
        unk_exp = score_bd.get('unknown_exposure', 0)
        unk_cnt = score_bd.get('unknown_selected_count', 0)
        if unk_cnt > 0:
            lines.append(f"- ⚠️ UNKNOWN 暴露: {unk_exp:.1%} ({unk_cnt}只)")
        lines.append("")

    # Buy orders
    buy_orders = [o for o in orders if o.get("action") in ("BUY", "INCREASE")]
    if buy_orders:
        lines.append("## 建议买入")
        lines.append("")
        lines.append("| 代码 | 名称 | 行业 | 工厂阶段 | 目标仓位 | 原因 |")
        lines.append("|------|------|------|----------|----------|------|")
        for o in buy_orders:
            s = next((s for s in selected if s.get("code") == o.get("code")), {})
            lines.append(
                f"| {o['code']} | {o.get('name', '')} | {s.get('industry', '')} | "
                f"{s.get('factory_stage', '')} | {o['target_weight']:.1%} | "
                f"{s.get('rationale', o.get('reason', ''))[:60]} |"
            )
        lines.append("")

    # Sell orders
    sell_orders = [o for o in orders if o.get("action") in ("SELL", "REDUCE")]
    if sell_orders:
        lines.append("## 建议卖出/减仓")
        lines.append("")
        lines.append("| 代码 | 名称 | 操作 | 原因 |")
        lines.append("|------|------|------|------|")
        for o in sell_orders:
            lines.append(
                f"| {o['code']} | {o.get('name', '')} | {o['action']} | {o.get('reason', '')} |"
            )
        lines.append("")

    # Diff with Factory
    lines.append("## 与 Factory v3 差异")
    lines.append("")
    lines.append(f"- 重合: {len(diff.get('overlap', []))}/{len(selected)} "
                f"({diff.get('overlap_ratio', 0):.0%})")
    if diff.get("added"):
        lines.append(f"- Position 新增: {', '.join(diff['added'][:5])}")
    if diff.get("removed"):
        lines.append(f"- Position 未选 (Factory保留): {', '.join(diff['removed'][:5])}")
    lines.append("")

    # Audit flags
    if audit_flags:
        lines.append("## 审计标记")
        lines.append("")
        for f in audit_flags:
            lines.append(f"- `{f}`")
        lines.append("")

    # Footer
    lines.extend([
        "---",
        f"*Generated by {engine} in {mode} mode at {datetime.now().isoformat()}*",
    ])

    return "\n".join(lines)
