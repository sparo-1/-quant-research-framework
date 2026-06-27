"""
Unified Position Function — 工厂理论 → 仓位映射

将 P7-P13 研究发现的四个理论层编码为可执行仓位决策:

  1. 工厂阶段: EXPLOSION > ACTIVE > IGNITION > WARNING
  2. D60 分叉: 持仓第60天是赢家/输家分离点, 正向斜率 = 加仓信号
  3. 慢热型: 低波动+温和趋势 = 高生存概率, D180+死亡率0%
  4. 幂律结构: Top5%交易贡献82%收益, 集中>分散

设计原则 (GPT review):
  - 不是选股器, 是仓位分配器
  - 赢家越确定 → 仓位非线性增长
  - 慢热型 → 时间给足, 止损放宽
  - 幂律 → 允许 top winners 超过单票上限
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

# ═══════════════════════════════════════════════
# Parameters (可调, 已用回测校准)
# ═══════════════════════════════════════════════

# 工厂阶段基础权重
STAGE_BASE = {
    'EXPLOSION': 0.12,   # 爆发期: 最高权重
    'ACTIVE':    0.08,   # 活跃期: 标准+
    'IGNITION':  0.05,   # 点火期: 试探
    'WARNING':   0.03,   # 预警期: 最小
    'UNKNOWN':   0.03,   # 无足够信号: 低置信中性 (≠ACTIVE, 不给予活跃加分)
}

# D60 分叉参数
D60_BIFURCATION_DAY = 60       # 赢家/输家分离点
D60_SLOPE_UP_THRESHOLD = 0.05  # 正向斜率阈值 (5%+ = 赢家)
D60_SLOPE_DOWN_THRESHOLD = -0.08  # 负向阈值 (-8% = 输家)
SURVIVAL_BOOST_MAX = 0.50      # 生存加成上限

# 慢热型参数
SLOW_BURN_VOL_MAX = 0.025      # 日波动 < 2.5%
SLOW_BURN_RET_RANGE = (0.02, 0.20)  # 30日收益 2-20%
SLOW_BURN_CONFIDENCE_BOOST = 0.20  # 慢热置信加成

# 幂律集中参数
POWER_LAW_THRESHOLD = 0.50     # power law potential > 0.5 = 集中
POWER_LAW_CONCENTRATION = 0.30 # 允许额外 30% 仓位倾斜
MAX_SINGLE_POSITION = 0.15     # 绝对上限 (正常 8% → 幂律 15%)

# 真工厂加成
GENUINE_FACTORY_BOOST = 0.25   # DEATH→WARNING 回溯通过 = 真工厂


@dataclass
class PositionDecision:
    """仓位决策输出"""
    entry_weight: float            # 初始仓位 (0.02-0.15)
    upgrade_multiplier: float      # 持有后加仓倍数 (1.0-2.5x)
    stop_threshold: float          # 动态止损阈值 (-0.10 to -0.25)
    concentration_ok: bool         # 是否允许突破单票上限
    trust_zone_eligible: bool      # 是否可进入 Trust Zone (360d+)
    rationale: str                 # 决策理由


def compute_position(
    factory_stage: str = 'ACTIVE',
    is_genuine_factory: bool = False,
    survival_days: int = 0,
    d60_return: float = 0.0,
    d60_slope: float = 0.0,
    slow_burn_score: float = 0.0,
    power_law_score: float = 0.0,
    winner_score: float = 0.0,
    is_fertilized_egg: bool = False,
) -> PositionDecision:
    """
    统一仓位函数。

    Args:
        factory_stage: EXPLOSION/ACTIVE/IGNITION/WARNING
        is_genuine_factory: 是否真工厂 (DEATH→WARNING 回溯)
        survival_days: 已持仓天数
        d60_return: 持仓约60天时的累计收益
        d60_slope: D60附近的收益轨迹斜率
        slow_burn_score: 慢热评分 0-1
        power_law_score: 幂律潜力 0-1
        winner_score: Winner Engine 评分 0-1
        is_fertilized_egg: 是否受精卵 (先于行业激活)

    Returns:
        PositionDecision with entry_weight, upgrade_multiplier, etc.
    """
    reasons = []

    # ═══════════════════════════════════════════
    # 1. 工厂阶段 → 基础权重
    # ═══════════════════════════════════════════
    base = STAGE_BASE.get(factory_stage, 0.03)  # unknown stages = conservative low weight
    reasons.append(f"stage={factory_stage}({base:.0%})")

    # 真工厂加成
    if is_genuine_factory:
        base *= (1.0 + GENUINE_FACTORY_BOOST)
        reasons.append(f"genuine_factory(+{GENUINE_FACTORY_BOOST:.0%})")

    # 受精卵加成: 比行业信号更早激活 → 更高潜力
    if is_fertilized_egg:
        base *= 1.20
        reasons.append("fertilized_egg(+20%)")

    entry_weight = base

    # ═══════════════════════════════════════════
    # 2. D60 分叉 → 生存验证
    # ═══════════════════════════════════════════
    upgrade_multiplier = 1.0
    trust_zone_eligible = False

    if survival_days >= D60_BIFURCATION_DAY:
        if d60_slope > D60_SLOPE_UP_THRESHOLD:
            # 正向斜率: 确认赢家轨迹
            slope_boost = min(SURVIVAL_BOOST_MAX, d60_slope * 3)
            upgrade_multiplier += slope_boost
            reasons.append(f"D60_up(slope={d60_slope:+.1%},boost=+{slope_boost:.0%})")
        elif d60_slope < D60_SLOPE_DOWN_THRESHOLD:
            # 负向: 输家轨迹
            upgrade_multiplier *= 0.70
            reasons.append(f"D60_down(slope={d60_slope:+.1%},cut=-30%)")
        elif d60_return > 0.10:
            # 斜率平但绝对收益好 → 仍然是好信号
            upgrade_multiplier += 0.15
            reasons.append(f"D60_positive(ret={d60_return:+.1%})")

    # ═══════════════════════════════════════════
    # 3. 慢热型 → 置信度 + 生存保护
    # ═══════════════════════════════════════════
    if slow_burn_score > 0.7:
        upgrade_multiplier += SLOW_BURN_CONFIDENCE_BOOST
        trust_zone_eligible = True  # 慢热型 D360 可进 Trust Zone
        reasons.append(f"slow_burn({slow_burn_score:.2f},trust_zone)")

    # ═══════════════════════════════════════════
    # 4. 幂律结构 → 集中而非分散
    # ═══════════════════════════════════════════
    concentration_ok = False
    if power_law_score > POWER_LAW_THRESHOLD:
        concentration_ok = True
        entry_weight = min(MAX_SINGLE_POSITION, entry_weight * 1.30)
        reasons.append(f"power_law({power_law_score:.2f},concentrate)")

    # Winner 确认 (弱权重, 只做辅助)
    if winner_score > 0.55:
        upgrade_multiplier += 0.10
        reasons.append(f"winner_confirm({winner_score:.2f})")

    # ═══════════════════════════════════════════
    # 5. 止损阈值
    # ═══════════════════════════════════════════
    if survival_days >= 360 and trust_zone_eligible:
        stop_threshold = -0.30  # Trust Zone: 几乎不设硬止损
    elif survival_days >= 180:
        stop_threshold = -0.25
    elif survival_days >= 120:
        stop_threshold = -0.20
    elif survival_days >= 60:
        stop_threshold = -0.15
    else:
        stop_threshold = -0.12

    # 慢热型加持
    if slow_burn_score > 0.7 and survival_days < 180:
        stop_threshold = -0.25  # 慢热豁免

    # ═══════════════════════════════════════════
    # 6. 收尾
    # ═══════════════════════════════════════════
    entry_weight = round(min(MAX_SINGLE_POSITION, max(0.02, entry_weight)), 3)
    upgrade_multiplier = round(max(0.5, min(2.5, upgrade_multiplier)), 2)

    return PositionDecision(
        entry_weight=entry_weight,
        upgrade_multiplier=upgrade_multiplier,
        stop_threshold=stop_threshold,
        concentration_ok=concentration_ok,
        trust_zone_eligible=trust_zone_eligible,
        rationale=' | '.join(reasons),
    )


# ═══════════════════════════════════════════════
# 辅助: 从回测数据计算输入参数
# ═══════════════════════════════════════════════

def compute_slow_burn_score(df_hist, today_close, ret_30d, vol_60d) -> float:
    """
    慢热评分 0-1。
    低波动 + 温和趋势 + 非抛物线 = 高慢热分。
    """
    score = 0.0

    # 1. 低波动
    if vol_60d < 0.015:
        score += 0.40
    elif vol_60d < 0.025:
        score += 0.30
    elif vol_60d < 0.035:
        score += 0.15
    elif vol_60d > 0.06:
        score -= 0.20

    # 2. 温和趋势 (2-20%)
    if 0.02 <= ret_30d <= 0.20:
        score += 0.35
    elif 0 < ret_30d < 0.02:
        score += 0.15
    elif ret_30d > 0.40:
        score -= 0.30  # 抛物线惩罚

    # 3. MA 多头排列
    if len(df_hist) >= 60:
        close = df_hist['close']
        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma60 = float(close.rolling(60).mean().iloc[-1])
        if today_close > ma20 > ma60:
            score += 0.15

    return max(0.0, min(1.0, score))


def compute_power_law_score(
    is_genuine_factory: bool,
    factory_stage: str,
    slow_burn_score: float,
    d60_return: float,
    survival_days: int,
    is_fertilized_egg: bool,
) -> float:
    """
    幂律潜力评分 0-1。
    估计该持仓进入 Top 5% 收益的概率。
    """
    score = 0.0

    if is_genuine_factory:
        score += 0.20
    if factory_stage == 'EXPLOSION':
        score += 0.20
    elif factory_stage == 'ACTIVE':
        score += 0.10
    if slow_burn_score > 0.7:
        score += 0.15
    if is_fertilized_egg:
        score += 0.15
    if survival_days >= 60 and d60_return > 0.05:
        score += 0.20
    if survival_days >= 180:
        score += 0.10

    return min(1.0, score)


# ═══════════════════════════════════════════════
# CLI 测试
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("Position Function — 工厂理论映射测试")
    print("=" * 60)

    # 测试场景
    test_cases = [
        # (factory_stage, is_genuine, survival_days, d60_ret, d60_slope, slow_burn, power_law, winner, fertilized)
        ("EXPLOSION", True, 200, 0.60, 0.15, 0.9, 0.8, 0.6, True,  "理想赢家"),
        ("ACTIVE", True, 60, 0.05, 0.02, 0.8, 0.5, 0.4, False,  "慢热中期"),
        ("ACTIVE", False, 30, -0.05, -0.03, 0.3, 0.2, 0.3, False, "普通入场"),
        ("WARNING", False, 15, -0.12, -0.10, 0.1, 0.1, 0.1, False,"弱信号"),
        ("EXPLOSION", True, 400, 1.50, 0.20, 0.85, 0.9, 0.7, True, "Trust Zone 赢家"),
    ]

    for fs, gf, sd, d60r, d60s, sb, pl, ws, fe, label in test_cases:
        d = compute_position(
            factory_stage=fs, is_genuine_factory=gf,
            survival_days=sd, d60_return=d60r, d60_slope=d60s,
            slow_burn_score=sb, power_law_score=pl,
            winner_score=ws, is_fertilized_egg=fe,
        )
        print(f"\n[{label}]")
        print(f"  entry={d.entry_weight:.1%}  upgrade={d.upgrade_multiplier:.1f}x  "
              f"stop={d.stop_threshold:.0%}  trust={d.trust_zone_eligible}  conc={d.concentration_ok}")
        print(f"  → {d.rationale}")
