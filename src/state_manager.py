"""
Central State Manager — 统一状态中心

所有模块读写同一个 state.json，解决"系统不知道自己当前状态"的问题。

设计原则:
  1. 单一真相源: 所有状态存在 state.json
  2. 模块只读不写自己的状态，写别人的状态
  3. 盘后诊断 → 更新 state → 影响次日选股
  4. 系统异常 → degraded mode → 功能自动降级

核心状态:
  market_state   — 来自 market_timing (regime, 仓位)
  theme          — 来自 exit_system (主线健康度)
  system_health  — 数据源存活状态
  risk           — 综合风险评估 + 自动建议
  decisions      — 系统自动生成的决策建议
"""

import json
import time
import threading
from pathlib import Path
from datetime import datetime, date
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd
from loguru import logger


STATE_PATH = Path(__file__).parent.parent / "state.json"

DEFAULT_STATE = {
    "schema_version": "0.4",
    "timestamp": "",
    "version": "1.0",
    "market_state": {
        "regime": "unknown",            # trend / range / down
        "composite_score": 0,           # 择时评分 0-100
        "position_pct": 0.30,           # 建议仓位
        "adv_dec_ratio": 0.0,
    },
    "regime_state": {
        "regime": "unknown",            # trend / rotation / chaos (from RegimeClassifier)
        "trendiness_score": 0.5,        # 0-1
        "exposure_scale": 0.5,          # 1.0 / 0.5 / 0.2
        "drift_velocity": 0.0,          # trendiness变化斜率
        "drift_direction": "stable",    # improving / recovering / stable / softening / deteriorating
        "drift_confidence": "low",      # high / medium / low — 基于 R² + 样本量
        "consecutive_days": 0,          # 当前方向持续天数（迟滞机制）
        "confirmed_direction": "stable", # 经过迟滞确认后的方向
        "score_history": [],            # 最近10个 trendiness_score（用于计算drift）
    },
    "theme": {
        "name": "",
        "health_score": 0.0,            # 主线健康度 0-1
        "breadth_pct": 0.0,
        "breadth_trend": "unknown",     # expanding / stable / contracting
        "leader_exhaustion": {
            "any_red": False,
            "red_leaders": [],
            "yellow_leaders": [],
            "avg_follower_pct": 0.0,
        },
        "risk_clusters": {
            "count": 0,
            "concentration": "unknown",  # low / medium / high / extreme
            "avg_correlation": 0.0,
        },
    },
    "system_health": {
        "data_layer": "unknown",         # healthy / degraded / down — 综合数据层状态
        "eastmoney": "unknown",          # healthy / degraded / down
        "sina": "unknown",
        "ifind": "unknown",
        "quote_stream": "unknown",
        "last_check": "",
    },
    "risk": {
        "overall": "unknown",            # low / medium / high / critical
        "mode": "normal",                # normal / cautious / defensive / emergency
        "position_override": None,       # 强制仓位覆盖 (None=不覆盖)
        "theme_override": None,          # 强制主线覆盖
        "warnings": [],
    },
    "decisions": {
        "next_day_weight_adjustment": None,
        "generated_at": "",
        "auto_actions": [],              # 系统自动建议
    },
    "allowed_exposure": 0.50,            # ★ 权威暴露度 = min(regime, risk, drawdown)
    "allowed_exposure_breakdown": {      # 三个约束来源，透明可审计
        "regime_exposure": 0.50,
        "risk_cap": 1.00,
        "drawdown_cap": 1.00,
        "effective": 0.50,
    },
    "risk_budget": {                     # [2.1] 风险预算约束
        "enabled": True,
        "max_theme_exposure": 0.50,      # 单主线暴露上限
        "max_cluster_weight": 0.25,      # 单风险簇权重上限
        "max_single_position": 0.08,     # 单票上限
        "max_positions": 15,             # 最大持仓数
    },
    "drawdown_status": {                 # [2.2] 回撤控制
        "peak_equity": 1_000_000,        # 历史峰值权益
        "current_equity": 1_000_000,     # 当前权益
        "drawdown_pct": 0.0,             # 当前回撤比例
        "tier": "normal",                # normal / yellow(-8%) / red(-15%) / survival(-25%)
        "force_reduce_to": None,         # 强制减仓目标 (由tier决定)
    },
    "candidate_persistence": {           # [P1-7] Policy Inertia — 候选留存追踪
        "codes": {},                     # {code: consecutive_days_in_top_n}
        "updated": "",                   # 上次更新日期
    },
    "portfolio_entries": {               # [Holding Period] — 持仓入口追踪
        "entries": {},                   # {code: {entry_date, entry_score, min_hold_until, optimal_hold_until, exit_tolerance}}
        "updated": "",
    },
    "lifecycle_fields": {                # [P0-6] Continuous structural fields
        "current": {                     # 当前快照
            "fragmentation_score": 0.5,
            "breadth_quality": 0.5,
            "leader_decay": 0.5,
            "coherence": 0.5,
            "rotation_pressure": 0.5,
            "date": "",
        },
        "previous": {                    # 上一快照（用于计算 velocity）
            "fragmentation_score": 0.5,
            "breadth_quality": 0.5,
            "leader_decay": 0.5,
            "coherence": 0.5,
            "rotation_pressure": 0.5,
            "date": "",
        },
        "exposure_velocity": {           # [P1-5] Velocity modifier
            "velocity_modifier": 0.0,
            "direction": "stable",
            "confidence": "low",
        },
    },
    "opportunity_quality": {             # Observation-only — alpha environment assessment
        "score": 0.5,
        "grade": "normal",
        "components": {},
        "interpretation": "",
        "updated": "",
    },
}


class StateManager:
    """统一状态读写"""

    def __init__(self, path: Path = STATE_PATH):
        self.path = path
        self._lock = threading.RLock()  # reentrant: load() → save() called within load's lock
        self._ensure_exists()

    def _ensure_exists(self):
        if not self.path.exists():
            self.save(DEFAULT_STATE)

    def load(self) -> dict:
        with self._lock:
            try:
                with open(self.path, "r", encoding="utf-8") as f:
                    state = json.load(f)
                # 自动补全新增字段（向后兼容）
                updated = False
                for key, default_val in DEFAULT_STATE.items():
                    if key not in state:
                        state[key] = default_val
                        updated = True
                    elif isinstance(default_val, dict):
                        for sub_key, sub_val in default_val.items():
                            if sub_key not in state[key]:
                                state[key][sub_key] = sub_val
                                updated = True
                if updated:
                    self.save(state)
                return state
            except (json.JSONDecodeError, FileNotFoundError):
                logger.warning("state.json corrupted, resetting to default")
                self.save(DEFAULT_STATE)
                return DEFAULT_STATE.copy()

    def save(self, state: dict):
        with self._lock:
            state["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(state, f, ensure_ascii=False, indent=2)

    def summary(self) -> str:
        """返回当前状态的一句话摘要"""
        state = self.load()
        ae = state.get("allowed_exposure", "?")
        regime_s = state.get("regime_state", {})
        regime = regime_s.get("regime", "?") if isinstance(regime_s, dict) else "?"
        drift = regime_s.get("drift_direction", "?") if isinstance(regime_s, dict) else "?"
        risk = state.get("risk", {})
        risk_mode = risk.get("mode", "normal") if isinstance(risk, dict) else "normal"
        dd = state.get("drawdown_status", {})
        dd_tier = dd.get("tier", "normal") if isinstance(dd, dict) else "normal"
        return (f"regime={regime} drift={drift} exposure={ae} "
                f"risk={risk_mode} drawdown={dd_tier}")

    def update(self, section: str, key: str, value):
        """更新某个 section 的某个 key（section 必须是 dict）"""
        state = self.load()
        if section not in state:
            state[section] = {}
        state[section][key] = value
        self.save(state)

    def update_section(self, section: str, data: dict):
        """整体替换某个 section"""
        state = self.load()
        state[section] = data
        self.save(state)

    def get(self, section: str, key: str = None):
        """读取某个 section 或 key"""
        state = self.load()
        if key:
            return state.get(section, {}).get(key)
        return state.get(section, {})

    # ── 便捷方法 ──────────────────────────────

    def update_market(self, regime: str, score: float, position_pct: float,
                      adv_dec: float = 0):
        """更新市场择时状态 (来自 market_timing)"""
        self.update_section("market_state", {
            "regime": regime,
            "composite_score": score,
            "position_pct": position_pct,
            "adv_dec_ratio": adv_dec,
        })

    def update_regime(self, regime_result):
        """更新 RegimeClassifier 结果 + 计算 drift + 迟滞检查 (来自 regime_classifier)"""
        # 读取历史
        current = self.get("regime_state")
        history = current.get("score_history", [])
        prev_direction = current.get("drift_direction", "stable")
        prev_consecutive = current.get("consecutive_days", 0)

        # 追加最新分数
        history.append(regime_result.trendiness_score)
        if len(history) > 10:
            history = history[-10:]

        # 用 compute_drift 计算 drift
        from src.regime_classifier import RegimeClassifier
        velocity, direction, confidence = RegimeClassifier.compute_drift(history)

        # 迟滞机制：drift 方向必须连续 N 天才确认
        # 但 exposure 始终跟随 regime classifier（迟滞只锁方向，不锁仓位）
        persistence_days = 3
        if direction == prev_direction and direction != "stable":
            consecutive = prev_consecutive + 1
        else:
            consecutive = 1

        if consecutive >= persistence_days and confidence != "low":
            confirmed_direction = direction
        else:
            confirmed_direction = current.get("confirmed_direction", "stable")

        # exposure 直接从 regime classifier 取，不受迟滞锁定
        # regime 切换（如轮动→混沌）必须立即反映在 exposure 上
        exposure = regime_result.exposure_scale

        self.update_section("regime_state", {
            "regime": regime_result.regime,
            "trendiness_score": regime_result.trendiness_score,
            "exposure_scale": exposure,
            "drift_velocity": velocity,
            "drift_direction": direction,
            "drift_confidence": confidence,
            "consecutive_days": consecutive,
            "confirmed_direction": confirmed_direction,
            "score_history": history,
        })

        # regime 变了 → 重算权威暴露度
        self.compute_allowed_exposure()

    def update_theme_health(self, breadth_pct: float, breadth_trend: str,
                            red_leaders: list, yellow_leaders: list,
                            follower_pct: float, clusters: int,
                            concentration: str, avg_corr: float):
        """更新主线健康度 (来自 exit_system)"""
        health = 0.0
        if breadth_trend == "expanding":
            health += 0.40
        elif breadth_trend == "contracting":
            health += 0.10
        else:
            health += 0.25

        if not red_leaders:
            health += 0.35
        elif len(red_leaders) <= 1:
            health += 0.15
        else:
            health += 0.05

        if follower_pct > 0.50:
            health += 0.15
        elif follower_pct > 0.30:
            health += 0.08
        health += min(follower_pct * 0.20, 0.10)

        self.update_section("theme", {
            "name": self.get("theme", "name") or "AI产业链",
            "health_score": round(min(health, 1.0), 2),
            "breadth_pct": breadth_pct,
            "breadth_trend": breadth_trend,
            "leader_exhaustion": {
                "any_red": len(red_leaders) > 0,
                "red_leaders": red_leaders,
                "yellow_leaders": yellow_leaders,
                "avg_follower_pct": follower_pct,
            },
            "risk_clusters": {
                "count": clusters,
                "concentration": concentration,
                "avg_correlation": avg_corr,
            },
        })

    def update_system_health(self, eastmoney: str = None, sina: str = None,
                             ifind: str = None, quote_stream: str = None,
                             data_layer: str = None):
        """更新数据源健康状态"""
        current = self.get("system_health")
        if eastmoney is not None:
            current["eastmoney"] = eastmoney
        if sina is not None:
            current["sina"] = sina
        if ifind is not None:
            current["ifind"] = ifind
        if quote_stream is not None:
            current["quote_stream"] = quote_stream
        if data_layer is not None:
            current["data_layer"] = data_layer
        current["last_check"] = datetime.now().strftime("%H:%M:%S")
        self.update_section("system_health", current)
        self._recalc_risk()

    def add_warning(self, warning: str):
        """添加一条风险警告"""
        risk = self.get("risk")
        if warning not in risk["warnings"]:
            risk["warnings"].append(warning)
            # 最多保留20条
            risk["warnings"] = risk["warnings"][-20:]
            self.update_section("risk", risk)

    def clear_warnings(self):
        risk = self.get("risk")
        risk["warnings"] = []
        self.update_section("risk", risk)

    def add_auto_action(self, action: str):
        """添加系统自动建议"""
        decisions = self.get("decisions")
        decisions["auto_actions"].append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "action": action,
        })
        decisions["auto_actions"] = decisions["auto_actions"][-20:]
        self.update_section("decisions", decisions)

    def _recalc_risk(self):
        """
        重新计算市场/主线风险（不含数据源故障）。

        ★ V7 Degraded Mode:
        数据源故障不再直接推高风险评分 — 它通过 operating_mode 控制仓位上限。
        市场风险（regime/theme）和基础设施风险（data health）是两条独立轴。
        """
        from src.degraded_mode import compute_staleness_decay

        risk = self.get("risk")
        market = self.get("market_state")
        theme = self.get("theme")
        health = self.get("system_health")
        state = self.load()

        # ── 过期信号衰减 ──
        # 如果 breadth/leader 数据超过 5 天未更新，权重按线性衰减
        decay = compute_staleness_decay(state, max_fresh_days=5)

        risk_score = 0.0
        risk_detail = {}

        # 市场择时风险
        if market.get("regime") == "down":
            risk_score += 2
            risk_detail["market_regime"] = "down(+2)"
        elif market.get("regime") == "range":
            risk_score += 1
            risk_detail["market_regime"] = "range(+1)"
        else:
            risk_detail["market_regime"] = "ok"

        # 主线健康度风险（带衰减）
        if theme.get("leader_exhaustion", {}).get("any_red"):
            decayed = round(2 * decay, 1)
            risk_score += decayed
            risk_detail["leader_exhaustion"] = f"red×{decay:.1f}(decay={decay:.0%})"
        else:
            risk_detail["leader_exhaustion"] = "ok"

        if theme.get("breadth_trend") == "contracting":
            decayed = round(2 * decay, 1)
            risk_score += decayed
            risk_detail["breadth"] = f"contracting×{decay:.1f}(decay={decay:.0%})"
        elif theme.get("breadth_trend") == "expanding":
            risk_detail["breadth"] = "expanding"
        else:
            risk_detail["breadth"] = "unknown"

        # ── 数据源状态（不计入风险分，单独报告）──
        # 只统计三个主数据源: eastmoney / sina / ifind
        down_sources = sum(1 for k in ("eastmoney", "sina", "ifind")
                          if health.get(k, "unknown") == "down")
        risk_detail["data_sources_down"] = down_sources
        risk_detail["staleness_decay"] = decay

        # ── 定级（仅基于市场风险，不含数据源）──
        if risk_score >= 5:
            risk["overall"] = "critical"
            risk["mode"] = "emergency"
            risk["position_override"] = 0.10
        elif risk_score >= 3:
            risk["overall"] = "high"
            risk["mode"] = "defensive"
            risk["position_override"] = 0.20
        elif risk_score >= 1:
            risk["overall"] = "medium"
            risk["mode"] = "cautious"
            risk["position_override"] = None
        else:
            risk["overall"] = "low"
            risk["mode"] = "normal"
            risk["position_override"] = None

        risk["_detail"] = risk_detail  # 可审计的风险分解
        self.update_section("risk", risk)

        # ── 更新运行模式 + 重算暴露度 ──
        from src.degraded_mode import update_operating_mode_in_state
        update_operating_mode_in_state(self)
        self.compute_allowed_exposure()

    def compute_allowed_exposure(self) -> float:
        """
        ★ Risk Veto Hierarchy — 系统权威暴露度（V7: 四层约束）

        四层约束取最小值:
          allowed_exposure = min(regime_exposure, risk_cap, drawdown_cap, data_tier_cap)

        V7 新增 data_tier_cap:
          - Full: 1.00 (不限制)
          - Degraded: 0.80 (数据部分离线，留 80% 上限)
          - Emergency: 0.10 (数据全面瘫痪，只保命)

        这解决了 "EastMoney down → emergency → 10%仓位" 的误判:
          - 旧逻辑: 数据源故障 = 风险分 +1 → emergency → 10%
          - 新逻辑: 数据源故障 → degraded mode → 80% 上限, 风险模式独立判断
        """
        state = self.load()
        regime = state.get("regime_state", {})
        risk = state.get("risk", {})

        regime_exposure = regime.get("exposure_scale", 0.50)

        # ── P1-5: Exposure Velocity Modifier ──
        velocity = (
            state.get("lifecycle_fields", {})
            .get("exposure_velocity", {})
            .get("velocity_modifier", 0.0)
        )
        adjusted_regime = regime_exposure * (1.0 + velocity)
        adjusted_regime = max(0.05, min(1.0, adjusted_regime))

        # risk.position_override 是上限，None = 不限制 (= 1.0)
        risk_pos = risk.get("position_override")
        risk_cap = float(risk_pos) if risk_pos is not None else 1.00

        # drawdown_cap
        dd_status = state.get("drawdown_status", {})
        dd_tier = dd_status.get("tier", "normal")
        dd_cap_map = {"normal": 1.00, "yellow": 0.70, "red": 0.50, "survival": 0.30}
        drawdown_cap = dd_cap_map.get(dd_tier, 1.00)

        # ── V7: Data Tier Cap（新增）──
        op_mode = state.get("operating_mode", {})
        op_tier = op_mode.get("mode", "degraded")  # 默认为 degraded
        from src.degraded_mode import get_data_tier_cap
        data_tier_cap = get_data_tier_cap(op_tier)

        effective = min(adjusted_regime, risk_cap, drawdown_cap, data_tier_cap)

        breakdown = {
            "regime_exposure": regime_exposure,
            "velocity_modifier": velocity,
            "adjusted_regime": round(adjusted_regime, 4),
            "risk_cap": risk_cap,
            "drawdown_cap": drawdown_cap,
            "data_tier_cap": data_tier_cap,       # V7 新增
            "operating_mode": op_tier,             # V7 新增
            "effective": effective,
        }

        self.update_section("allowed_exposure_breakdown", breakdown)
        self.update_section("allowed_exposure", effective)

        logger.info(
            f"AllowedExposure: min({adjusted_regime:.0%}(regime{velocity:+.0%}), "
            f"risk={risk_cap:.0%}, dd={drawdown_cap:.0%}, data={data_tier_cap:.0%}({op_tier})) "
            f"= {effective:.0%}"
        )

        return effective

    # ── 2.1 风险预算 ────────────────────────────

    def get_risk_budget(self) -> dict:
        """读取风险预算约束"""
        return self.get("risk_budget") or DEFAULT_STATE["risk_budget"]

    def update_risk_budget(self, **kwargs):
        """更新风险预算参数"""
        budget = self.get_risk_budget()
        budget.update(kwargs)
        self.update_section("risk_budget", budget)
        logger.info(f"RiskBudget updated: {kwargs}")

    def check_risk_budget(self, positions: dict[str, dict],
                          clusters: dict[str, list] = None) -> dict:
        """
        检查持仓是否突破风险预算。
        positions: {code: {"weight": 0.05, "name": "xxx"}}
        返回: {"passed": bool, "violations": [...]}
        """
        budget = self.get_risk_budget()
        if not budget.get("enabled", True):
            return {"passed": True, "violations": []}

        violations = []

        # 单票上限
        max_single = budget.get("max_single_position", 0.08)
        for code, pos in positions.items():
            w = pos.get("weight", 0)
            if w > max_single:
                violations.append({
                    "type": "single_position",
                    "code": code,
                    "name": pos.get("name", code),
                    "weight": round(w, 3),
                    "limit": max_single,
                    "message": f"{pos.get('name', code)} 权重{w:.1%} > 上限{max_single:.0%}",
                })

        # 主线暴露
        total_weight = sum(p.get("weight", 0) for p in positions.values())
        max_theme = budget.get("max_theme_exposure", 0.50)
        if total_weight > max_theme:
            violations.append({
                "type": "theme_exposure",
                "weight": round(total_weight, 3),
                "limit": max_theme,
                "message": f"总暴露{total_weight:.1%} > 主线上限{max_theme:.0%}",
            })

        # 风险簇上限
        if clusters:
            max_cluster = budget.get("max_cluster_weight", 0.25)
            for cluster_name, cluster_codes in clusters.items():
                cluster_weight = sum(
                    positions.get(c, {}).get("weight", 0)
                    for c in cluster_codes if c in positions
                )
                if cluster_weight > max_cluster:
                    violations.append({
                        "type": "cluster_weight",
                        "cluster": cluster_name,
                        "weight": round(cluster_weight, 3),
                        "limit": max_cluster,
                        "codes": [c for c in cluster_codes if c in positions],
                        "message": f"{cluster_name} 权重{cluster_weight:.1%} > 簇上限{max_cluster:.0%}",
                    })

        return {
            "passed": len(violations) == 0,
            "violations": violations,
            "budget": budget,
        }

    # ── 2.2 回撤控制 ────────────────────────────

    def update_drawdown(self, current_equity: float):
        """更新回撤状态，自动判定 tier 并更新 drawdown_cap"""
        dd = self.get("drawdown_status") or DEFAULT_STATE["drawdown_status"]
        peak = max(dd.get("peak_equity", current_equity), current_equity)
        drawdown_pct = (current_equity / peak - 1) if peak > 0 else 0

        if drawdown_pct <= -0.25:
            tier, force_to, dd_cap = "survival", 0.30, 0.30
        elif drawdown_pct <= -0.15:
            tier, force_to, dd_cap = "red", 0.50, 0.50
        elif drawdown_pct <= -0.08:
            tier, force_to, dd_cap = "yellow", None, 0.70
        else:
            tier, force_to, dd_cap = "normal", None, 1.00

        self.update_section("drawdown_status", {
            "peak_equity": round(peak, 2),
            "current_equity": round(current_equity, 2),
            "drawdown_pct": round(drawdown_pct, 4),
            "tier": tier,
            "force_reduce_to": force_to,
        })

        # 回撤变了 → 重算权威暴露度
        self.compute_allowed_exposure()

        if tier != "normal":
            logger.warning(
                f"Drawdown: {drawdown_pct:.1%} → tier={tier} "
                f"dd_cap={dd_cap:.0%} force_reduce={force_to}"
            )

    def recompute_peak(self, current_equity: float):
        """更新峰值（新高时调用），不回撤不触发"""
        dd = self.get("drawdown_status") or {}
        peak = dd.get("peak_equity", 0)
        if current_equity > peak:
            self.update_section("drawdown_status", {
                **dd,
                "peak_equity": round(current_equity, 2),
                "current_equity": round(current_equity, 2),
                "drawdown_pct": 0.0,
                "tier": "normal",
                "force_reduce_to": None,
            })

    def recalc_all(self):
        """完整重算所有状态"""
        self._recalc_risk()
        self.compute_allowed_exposure()

    # ── P0-6: Lifecycle Fields ──

    def update_lifecycle(self, fields: dict):
        """
        Update lifecycle structural fields.

        Rotates: current → previous, new data → current.
        Also computes exposure velocity from the delta.
        """
        from src.lifecycle import LifecycleFields, compute_exposure_velocity

        state = self.load()
        lc = state.get("lifecycle_fields", {})

        # Rotate
        prev = lc.get("current", {})
        current = {
            "fragmentation_score": fields.get("fragmentation_score", 0.5),
            "breadth_quality": fields.get("breadth_quality", 0.5),
            "leader_decay": fields.get("leader_decay", 0.5),
            "coherence": fields.get("coherence", 0.5),
            "rotation_pressure": fields.get("rotation_pressure", 0.5),
            "date": fields.get("date", ""),
        }

        # Compute exposure velocity from delta
        curr_obj = LifecycleFields(**current)
        prev_obj = LifecycleFields(**prev)

        regime = state.get("regime_state", {})
        drift_vel = regime.get("drift_velocity", 0.0)
        drift_dir = regime.get("drift_direction", "stable")

        velocity = compute_exposure_velocity(curr_obj, prev_obj, drift_vel, drift_dir)

        self.update_section("lifecycle_fields", {
            "current": current,
            "previous": prev,
            "exposure_velocity": {
                "velocity_modifier": velocity["velocity_modifier"],
                "direction": velocity["direction"],
                "confidence": velocity["confidence"],
            },
        })

        # Recompute allowed exposure with velocity modifier
        self.compute_allowed_exposure()

        logger.info(
            f"Lifecycle: {curr_obj.summary()} | "
            f"velocity={velocity['velocity_modifier']:+.3f} "
            f"({velocity['direction']}/{velocity['confidence']})"
        )

    def get_lifecycle(self) -> dict:
        """Get current lifecycle fields"""
        state = self.load()
        return state.get("lifecycle_fields", {}).get("current", {})

    def get_exposure_velocity(self) -> dict:
        """Get exposure velocity modifier"""
        state = self.load()
        return state.get("lifecycle_fields", {}).get("exposure_velocity", {
            "velocity_modifier": 0.0,
            "direction": "stable",
            "confidence": "low",
        })

    def update_opportunity_quality(self, oq: dict):
        """Update opportunity quality score (observation only)"""
        self.update_section("opportunity_quality", {
            "score": oq.get("score", 0.5),
            "grade": oq.get("grade", "normal"),
            "components": oq.get("components", {}),
            "interpretation": oq.get("interpretation", ""),
            "updated": str(date.today()),
        })

    # ── P1-7: Policy Inertia — candidate persistence tracking ──

    def update_candidate_persistence(self, top_codes: list[str], today_str: str = ""):
        """
        更新候选留存追踪。

        在每日选股后调用，传入今日 Top-N 的股票代码列表。
        - 昨日在列今日也在 → persistence +1
        - 新进入 → persistence = 1
        - 退出 → 重置为 0（清除记录）
        """
        if not today_str:
            today_str = str(date.today())

        state = self.load()
        pers = state.get("candidate_persistence", {"codes": {}, "updated": ""})
        old_codes = pers.get("codes", {})

        # 如果跨天了，重置不在今日列表中的旧记录
        new_codes = {}
        for code in top_codes:
            prev_days = old_codes.get(code, 0)
            new_codes[code] = prev_days + 1

        self.update_section("candidate_persistence", {
            "codes": new_codes,
            "updated": today_str,
        })

    def get_persistence_days(self, code: str) -> int:
        """查询某只股票的连续候选天数"""
        state = self.load()
        pers = state.get("candidate_persistence", {})
        return pers.get("codes", {}).get(code, 0)

    def get_all_persistence(self) -> dict[str, int]:
        """获取全部候选留存记录"""
        state = self.load()
        pers = state.get("candidate_persistence", {})
        return dict(pers.get("codes", {}))

    # ── Holding Period: portfolio entry tracking ──

    def update_portfolio_entries(self, entries: dict[str, dict], today_str: str = ""):
        """
        Update portfolio entry tracking.

        Args:
            entries: {code: {entry_date, entry_score, min_hold_until,
                             optimal_hold_until, exit_tolerance}}
        """
        if not today_str:
            today_str = str(date.today())

        state = self.load()
        old_entries = state.get("portfolio_entries", {}).get("entries", {})

        # Merge: keep existing entries that are still in portfolio,
        # update with new entries
        merged = {}
        for code, info in entries.items():
            if code in old_entries:
                # Preserve original entry date
                info["entry_date"] = old_entries[code].get("entry_date", today_str)
            else:
                info["entry_date"] = today_str
            merged[code] = info

        self.update_section("portfolio_entries", {
            "entries": merged,
            "updated": today_str,
        })

    def get_days_held(self, code: str, today_str: str = "") -> int:
        """Get how many days a stock has been held."""
        if not today_str:
            today_str = str(date.today())
        state = self.load()
        entries = state.get("portfolio_entries", {}).get("entries", {})
        entry_info = entries.get(code, {})
        entry_date_str = entry_info.get("entry_date", today_str)
        try:
            entry_dt = date.fromisoformat(entry_date_str)
            today_dt = date.fromisoformat(today_str)
            return max(0, (today_dt - entry_dt).days)
        except (ValueError, TypeError):
            return 0

    def get_holding_info(self, code: str) -> dict:
        """Get full holding info for a code."""
        state = self.load()
        entries = state.get("portfolio_entries", {}).get("entries", {})
        return entries.get(code, {})
        """一行摘要"""
        state = self.load()
        m = state["market_state"]
        rs = state.get("regime_state", {})
        t = state["theme"]
        r = state["risk"]
        h = state["system_health"]
        parts = [
            f"allowed={state.get('allowed_exposure', 0):.0%}",
            f"market={m['regime']}({m['composite_score']:.0f})",
            f"regime={rs.get('regime','?')}/{rs.get('drift_direction','?')}({rs.get('trendiness_score',0):.2f})",
            f"theme_health={t['health_score']:.0%}",
            f"breadth={t['breadth_trend']}",
            f"risk={r['overall']}({r['mode']})",
        ]
        # 数据源降级
        degraded = [k for k, v in h.items() if v == "down" and isinstance(v, str)]
        if degraded:
            parts.append(f"degraded={','.join(degraded)}")
        # V7: operating mode
        op = state.get("operating_mode", {})
        if op:
            parts.append(f"opmode={op.get('mode','?')}")
        return " | ".join(parts)

    def print_brief(self):
        """打印简洁状态面板"""
        from src.degraded_mode import get_data_tier_cap
        state = self.load()
        m = state["market_state"]
        rs = state.get("regime_state", {})
        t = state["theme"]
        r = state["risk"]
        h = state["system_health"]

        risk_marker = {"critical": "[CRIT]", "high": "[HIGH]",
                       "medium": "[MED]", "low": "[LOW]", "unknown": "[?]"}

        drift_marker = {"deteriorating": "↓", "softening": "↘",
                        "stable": "→", "recovering": "↗", "improving": "↑"}

        print(f"State | {state['timestamp']}")
        ae = state.get("allowed_exposure", 0)
        ae_break = state.get("allowed_exposure_breakdown", {})
        print(f"  ★ Allowed Exposure: {ae:.0%}  "
              f"= min(regime={ae_break.get('adjusted_regime',ae_break.get('regime_exposure',0)):.0%}, "
              f"risk={ae_break.get('risk_cap',1):.0%}, "
              f"dd={ae_break.get('drawdown_cap',1):.0%}, "
              f"data={ae_break.get('data_tier_cap',1):.0%})")
        print(f"  Market:  regime={m['regime']} score={m['composite_score']:.0f} position={m['position_pct']:.0%}")
        if rs:
            d = rs.get("drift_direction", "stable")
            cd = rs.get("confirmed_direction", "stable")
            conf = rs.get("drift_confidence", "low")
            consec = rs.get("consecutive_days", 0)
            conf_icon = {"high": "*", "medium": "~", "low": "?"}.get(conf, "?")
            print(f"  Regime:  {rs.get('regime','?')} trendiness={rs.get('trendiness_score',0):.2f} "
                  f"drift={d} {drift_marker.get(d,'?')}({rs.get('drift_velocity',0):+.4f}) "
                  f"conf={conf}{conf_icon} consec={consec}d "
                  f"confirmed={cd} "
                  f"exposure={rs.get('exposure_scale',0):.0%}")
        print(f"  Theme:   health={t['health_score']:.0%} breadth={t['breadth_trend']}({t['breadth_pct']:.0%})")
        if t.get("leader_exhaustion", {}).get("any_red"):
            reds = t["leader_exhaustion"]["red_leaders"]
            print(f"           leader_exhaustion RED: {reds}")
        print(f"  Risk:    {risk_marker.get(r['overall'], '[?]')} {r['overall']} mode={r['mode']} pos_override={r['position_override']}")
        if r["warnings"]:
            for w in r["warnings"][-3:]:
                print(f"           warn: {w}")
        print(f"  Health:  em={h.get('eastmoney','?')} ifind={h.get('ifind','?')} quote={h.get('quote_stream','?')}")
        # V7: Operating mode display
        op = state.get("operating_mode", {})
        if op:
            mode_icon = {"full": "[FULL]", "degraded": "[DEGRADED]", "emergency": "[EMERG]"}.get(op.get("mode", ""), "[?]")
            print(f"  OpMode:  {mode_icon} {op.get('mode','?').upper()} "
                  f"| sources: {op.get('healthy_sources','?')}/3 "
                  f"| data: {op.get('days_stale','?')}d stale "
                  f"| cap: {get_data_tier_cap(op.get('mode','degraded')):.0%} "
                  f"({op.get('reason','')[:60]})")
        # Risk detail (V7)
        risk_detail = r.get("_detail", {})
        if risk_detail:
            decay = risk_detail.get("staleness_decay", 1.0)
            if decay < 1.0:
                print(f"           signal_decay={decay:.0%} (stale data, risk signals dampened)")
        if state["decisions"].get("auto_actions"):
            print(f"  Actions:")
            for a in state["decisions"]["auto_actions"][-3:]:
                print(f"          [{a['time']}] {a['action']}")


# ── 全局单例 ──────────────────────────────────────

_state_manager: Optional[StateManager] = None


def get_state() -> StateManager:
    global _state_manager
    if _state_manager is None:
        _state_manager = StateManager()
    return _state_manager


# ═══════════════════════════════════════════════════════
# Health Check: 数据源存活检测
# ═══════════════════════════════════════════════════════

def check_eastmoney_health() -> str:
    """检测东财接口是否可用"""
    try:
        import requests
        resp = requests.get(
            "https://push2.eastmoney.com/api/qt/stock/get",
            params={"secid": "1.600519", "fields": "f43"},
            timeout=(3, 5),
        )
        if resp.status_code == 200:
            data = resp.json()
            if data.get("data", {}).get("f43"):
                return "healthy"
        return "degraded"
    except Exception:
        return "down"


def check_ifind_health() -> str:
    """检测 iFinD 是否可用"""
    try:
        from src.ifind_source import ifind_call
        r = ifind_call("stock", "get_stock_info", {"query": "贵州茅台最新股价"})
        if r.get("ok"):
            return "healthy"
        return "degraded"
    except Exception:
        return "down"


def run_health_check(timeout: float = 15.0):
    """运行完整健康检查，更新状态中心。timeout: 总超时秒数"""
    import signal
    sm = get_state()

    def _check_with_timeout(fn, label):
        try:
            return fn()
        except Exception:
            return "down"

    # Global timeout via signal (Unix) or thread (Windows)
    em = sina = ifind = "unknown"

    import platform
    if platform.system() != "Windows":
        # Unix: use signal alarm
        def _handler(signum, frame):
            raise TimeoutError("health check timeout")
        old = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(int(timeout))
        try:
            em = _check_with_timeout(check_eastmoney_health, "eastmoney")
            sina = _check_with_timeout(check_sina_health, "sina")
            from datetime import datetime
            now = datetime.now()
            t = now.hour * 100 + now.minute
            if 1515 <= t or (t < 915 and now.weekday() < 5):
                ifind = _check_with_timeout(check_ifind_health, "ifind")
            else:
                ifind = "degraded"
        except TimeoutError:
            logger.warning(f"Health check timeout ({timeout}s), marking as degraded")
            if em == "unknown":
                em = "degraded"
            if sina == "unknown":
                sina = "degraded"
            if ifind == "unknown":
                ifind = "degraded"
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    else:
        # Windows: use threading with timeout
        import threading
        results = {"em": "unknown", "sina": "unknown", "ifind": "unknown"}

        def _run_checks():
            try:
                results["em"] = _check_with_timeout(check_eastmoney_health, "eastmoney")
            except Exception:
                results["em"] = "degraded"
            try:
                results["sina"] = _check_with_timeout(check_sina_health, "sina")
            except Exception:
                results["sina"] = "degraded"
            try:
                from datetime import datetime
                now = datetime.now()
                t = now.hour * 100 + now.minute
                if 1515 <= t or (t < 915 and now.weekday() < 5):
                    results["ifind"] = _check_with_timeout(check_ifind_health, "ifind")
                else:
                    results["ifind"] = "degraded"
            except Exception:
                results["ifind"] = "degraded"

        t = threading.Thread(target=_run_checks, daemon=True)
        t.start()
        t.join(timeout=timeout)
        if t.is_alive():
            logger.warning(f"Health check timeout ({timeout}s) on Windows, marking degraded")
        em = results.get("em", "degraded")
        sina = results.get("sina", "degraded")
        ifind = results.get("ifind", "degraded")

    dl = check_data_layer(em, sina, ifind)
    logger.info(f"Health: em={em}, sina={sina}, ifind={ifind}, data_layer={dl}")
    sm.update_system_health(
        eastmoney=em,
        sina=sina,
        ifind=ifind,
        quote_stream=em,
        data_layer=dl,
    )
    return em, sina, ifind


def check_sina_health() -> str:
    """检测新浪接口是否可用"""
    try:
        from src.data_sources import SinaDirectSource
        s = SinaDirectSource()
        return "healthy" if s.health_check() else "down"
    except Exception:
        return "down"


def check_data_layer(eastmoney_status: str, sina_status: str,
                     ifind_status: str) -> str:
    """
    综合数据层状态:
      healthy  — 至少2个主要源可用
      degraded — 仅1个主要源可用
      down     — 全部不可用，系统应停止交易
    """
    sources = [eastmoney_status, sina_status, ifind_status]
    healthy_count = sum(1 for s in sources if s == "healthy")
    degraded_count = sum(1 for s in sources if s in ("healthy", "degraded"))

    if healthy_count >= 2:
        return "healthy"
    elif degraded_count >= 1:
        return "degraded"
    else:
        return "down"
