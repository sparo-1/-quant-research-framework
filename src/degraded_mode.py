"""
Operating Mode Manager — 三级降级架构

Full → Degraded → Emergency

数据源健康度决定"系统能跑多快"（operating mode），
市场风险决定"该不该减仓"（risk mode），
两者平行，取最保守的作为最终暴露度上限。

设计原则:
- Full:     ≥2 数据源 healthy, 缓存 < 3 天 → 全功能
- Degraded: ≥1 数据源 healthy, 缓存 < 7 天 → 离线模式，留 80% 上限
- Emergency: 0 数据源 healthy 或缓存 > 7 天 → 只保命

关键: Degraded 不是 Emergency — 系统仍在捕捉 alpha，只是关了在线依赖。
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

ModeT = Literal["full", "degraded", "emergency"]
ROOT = Path(__file__).resolve().parent.parent

# ── 核心判断 ──────────────────────────────────────

def assess_operating_mode(state: dict | None = None) -> tuple[ModeT, dict]:
    """
    评估当前运行模式。
    返回 (mode, diagnosis_dict)

    数据源健康度:
      healthy  = 1.0 分
      degraded = 0.5 分 (部分可用，如盘后 ifind)
      down     = 0.0 分
    能力分 = sum(三源得分), 满分 3.0

    数据新鲜度: 从 Parquet 缓存文件最新修改时间判断（非 state.timestamp）。
    """
    if state is None:
        from src.state_manager import get_state
        state = get_state().load()

    health = state.get("system_health", {})

    # 统计健康数据源（degraded 计 0.5）
    score_map = {"healthy": 1.0, "degraded": 0.5, "down": 0.0}
    capability_score = 0.0
    healthy_count = 0
    source_detail = {}
    for k in ("eastmoney", "ifind", "sina"):
        v = health.get(k, "unknown")
        source_detail[k] = v
        capability_score += score_map.get(v, 0.0)
        if v == "healthy":
            healthy_count += 1

    # 数据新鲜度：从 daily/ 缓存文件最新修改时间判断
    days_stale = _get_data_freshness()

    eastmoney_ok = health.get("eastmoney") == "healthy"

    # 判定
    # Full 需要东财主行情源健康；否则即使有备用源，也只能 degraded。
    if eastmoney_ok and capability_score >= 2.0 and days_stale <= 3:
        mode: ModeT = "full"
        reason = f"eastmoney healthy, capability={capability_score:.1f}/3, data {days_stale}d fresh"
    elif capability_score >= 1.0 and days_stale <= 7:
        mode = "degraded"
        reason = f"capability={capability_score:.1f}/3, data {days_stale}d stale (degraded OK up to 7d)"
    else:
        mode = "emergency"
        if capability_score < 1.0:
            reason = f"capability={capability_score:.1f}/3 < 1.0 → emergency"
        else:
            reason = f"data {days_stale}d stale > 7d limit → emergency"

    diagnosis = {
        "mode": mode,
        "reason": reason,
        "healthy_sources": healthy_count,
        "capability_score": round(capability_score, 1),
        "source_detail": source_detail,
        "days_stale": days_stale,
        "checked_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    return mode, diagnosis


def _get_data_freshness() -> int:
    """
    从本地缓存判断数据新鲜度（天）。
    检查 output/daily/ 最新日报日期 + data/daily/ 最新 parquet 文件修改时间。
    """
    try:
        from datetime import date

        freshness = []

        # 最新日报日期
        daily_output = ROOT / "output" / "daily"
        if daily_output.exists():
            workflow_files = sorted(daily_output.glob("workflow_*.json"), reverse=True)
            if workflow_files:
                # workflow_20260626.json → 提取日期
                stem = workflow_files[0].stem  # workflow_20260626
                date_str = stem.split("_")[-1]  # 20260626
                try:
                    report_dt = datetime.strptime(date_str, "%Y%m%d").date()
                    days = (date.today() - report_dt).days
                    freshness.append(days)
                except ValueError:
                    pass

        # daily/ parquet 最新修改时间
        daily_dir = ROOT / "data" / "daily"
        if daily_dir.exists():
            latest_mtime = 0
            for subdir in daily_dir.iterdir():
                if not subdir.is_dir():
                    continue
                for f in subdir.iterdir():
                    if f.suffix == ".parquet":
                        mtime = f.stat().st_mtime
                        if mtime > latest_mtime:
                            latest_mtime = mtime
            if latest_mtime > 0:
                latest_dt = datetime.fromtimestamp(latest_mtime)
                days = (datetime.now() - latest_dt).days
                freshness.append(days)

        if freshness:
            # 任一可验证数据源新鲜即可支持离线判断；无数据才 emergency。
            return min(freshness)

        return 999  # 无法判断
    except Exception:
        return 999


def get_data_tier_cap(mode: ModeT) -> float:
    """
    数据层对仓位的硬上限。

    设计原则 (GPT review):
    - 数据不完整 = 信息不确定性上升 = alpha variance ↑ → exposure ↓
    - Degraded 不是"换个方式赚钱"，是"在信息劣势下保守操作"
    - 因此 capacity 从 1.0 → 0.65 → 0.10 递减，体现信息质量惩罚
    """
    return {"full": 1.00, "degraded": 0.65, "emergency": 0.10}[mode]


def get_mode_behaviors(mode: ModeT) -> dict:
    """各模式下模块开关"""
    behaviors = {
        "full": {
            "ai_chain": True,
            "factory_signals": True,
            "acceleration_gate": True,
            "exit_system": True,
            "sprint_scan": True,
            "daily_report": True,
            "shadow_mode": True,
        },
        "degraded": {
            "ai_chain": False,          # 需要实时数据
            "factory_signals": True,    # 月度缓存
            "acceleration_gate": True,  # 用缓存日线
            "exit_system": "stale",     # 用上次已知值 + 标记过期
            "sprint_scan": True,        # 缓存日线
            "daily_report": True,
            "shadow_mode": True,
        },
        "emergency": {
            "ai_chain": False,
            "factory_signals": False,
            "acceleration_gate": False,
            "exit_system": True,
            "sprint_scan": False,
            "daily_report": "minimal",
            "shadow_mode": True,
        },
    }
    return behaviors[mode]


def compute_staleness_decay(state: dict | None = None, max_fresh_days: int = 5) -> float:
    """
    信号过期衰减因子。
    - 数据 < 5 天: 1.0 (全权重)
    - 数据 5-10 天: 线性衰减到 0.0
    - 数据 > 10 天: 0.0 (信号完全过期，不参与风险评分)
    """
    days_stale = _get_data_freshness()

    if days_stale <= max_fresh_days:
        return 1.0
    elif days_stale <= max_fresh_days + 5:
        return max(0.0, 1.0 - (days_stale - max_fresh_days) / 5)
    else:
        return 0.0


def update_operating_mode_in_state(sm=None) -> dict:
    """运行模式诊断 → 写入 state.json"""
    if sm is None:
        from src.state_manager import get_state
        sm = get_state()

    state = sm.load()
    mode, diagnosis = assess_operating_mode(state)
    sm.update_section("operating_mode", diagnosis)
    return diagnosis


# ── CLI ───────────────────────────────────────────

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.state_manager import get_state
    sm = get_state()
    state = sm.load()
    mode, diag = assess_operating_mode(state)

    print(f"Operating Mode: {mode.upper()}")
    print(f"  Reason:         {diag['reason']}")
    print(f"  Healthy sources: {diag['healthy_sources']}/3")
    print(f"  Data staleness:  {diag['days_stale']}d")
    print(f"  Data tier cap:   {get_data_tier_cap(mode):.0%}")
    print(f"  Behaviors:")
    for k, v in get_mode_behaviors(mode).items():
        print(f"    {k:20s} → {v}")
