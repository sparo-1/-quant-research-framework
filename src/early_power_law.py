"""
Early Power Law Detector v4

v3 回答"市场是什么结构"
v4 回答"市场什么时候变成这个结构"

领先信号:
  1. acceleration divergence: 龙头 vs 中位数收益差
  2. correlation breakdown: 个股相关性突然下降
  3. volume concentration: 成交量向头部集中
  4. winner dispersion: 赢家收益离散度上升
"""

from __future__ import annotations
import numpy as np


def compute_early_pl_score(
    stock_returns: dict[str, float],     # {code: 30d_return}
    stock_volumes: dict[str, float],     # {code: avg_volume}
    cross_corr_current: float = 0.5,     # 当前横截面相关性
    cross_corr_prior: float = 0.5,       # 前一期相关性
    winner_dispersion: float = 0.3,      # 赢家收益标准差
) -> float:
    """
    Early Power Law Score (EPLS) ∈ [0, 1]

    核心: 提前检测市场从 BROAD_BETA → POWER_LAW 的结构转变。
    不是在 POWER_LAW 形成后确认, 而是在 TRANSITION 阶段提前识别。
    """

    # ── 1. Acceleration Divergence ──
    rets = sorted(stock_returns.values(), reverse=True) if stock_returns else []
    if len(rets) >= 20:
        top20 = np.mean(rets[:max(1, len(rets)//5)])
        median = np.median(rets)
        accel_div = (top20 - median) / max(abs(median) + 0.01, 0.01)
        accel_div_norm = min(1.0, max(0.0, accel_div / 2.0))
    else:
        accel_div_norm = 0.3

    # ── 2. Correlation Breakdown ──
    # 相关性突然下降 = 市场从同步走向分化 = 幂律前兆
    corr_drop = max(0, cross_corr_prior - cross_corr_current)
    corr_breakdown = min(1.0, corr_drop / 0.20)  # -0.20 = full signal

    # ── 3. Volume Concentration ──
    vols = sorted(stock_volumes.values(), reverse=True) if stock_volumes else []
    if len(vols) >= 10:
        vol_top5 = sum(vols[:max(1, len(vols)//20)])
        vol_total = sum(vols)
        vol_conc = vol_top5 / vol_total if vol_total > 0 else 0.1
        vol_conc_norm = min(1.0, max(0.0, (vol_conc - 0.05) / 0.25))
    else:
        vol_conc_norm = 0.2

    # ── 4. Winner Dispersion ──
    winner_disp_norm = min(1.0, max(0.0, (winner_dispersion - 0.15) / 0.45))

    # ── Synthesis ──
    epls = round(min(1.0, max(0.0,
        0.30 * accel_div_norm +
        0.30 * corr_breakdown +
        0.20 * vol_conc_norm +
        0.20 * winner_disp_norm
    )), 3)

    return epls


def enhance_power_law_score(
    power_law_score: float,   # v3 输出
    epls: float,              # v4 Early PL Score
) -> tuple[float, float]:
    """
    用 EPLS 增强 v3 的 power_law_score。

    EPLS > 0.65: 提前拉高 (市场即将进入幂律)
    EPLS < 0.30: 不干预 (市场稳定)

    Returns (enhanced_pl_score, adjustment_amount)
    """
    if epls > 0.65:
        # 提前拉升: 不低于 0.60
        enhanced = max(power_law_score, 0.55 + (epls - 0.65) * 1.3)
        adj = enhanced - power_law_score
    elif epls > 0.40:
        # 温和提升
        enhanced = power_law_score + (epls - 0.40) * 0.30
        adj = enhanced - power_law_score
    else:
        enhanced = power_law_score
        adj = 0.0

    enhanced = round(min(1.0, max(0.0, enhanced)), 3)
    adj = round(adj, 3)
    return enhanced, adj


def compute_v4_alpha(
    power_law_score: float,    # v3 output
    epls: float,               # v4 early detection
    trend_strength: float,     # market trend strength
) -> float:
    """
    v4 最终 alpha weight = sigmoid(6 * (pl_score - 0.5 + epls * 0.3)) * confirm

    相比 v3: 加入 epls * 0.3 提前拉高 sigmoid 输入,
    使 alpha_weight 在 TRANSITION 阶段就开始向 Position 倾斜。
    """
    enhanced_pl, _ = enhance_power_law_score(power_law_score, epls)

    # v4 sigmoid: 加入 EPLS 修正项
    sigmoid_input = 6 * (enhanced_pl - 0.5 + epls * 0.3)
    raw = 1.0 / (1.0 + np.exp(-sigmoid_input))

    # Market confirmation
    confirm = 0.5 + 0.5 * trend_strength
    alpha = round(min(1.0, max(0.0, raw * confirm)), 3)

    return alpha


# ═══════════════════════════════════════════════
# CLI Test
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print("Early Power Law Detector v4 — Test")
    print("=" * 50)

    test_cases = [
        # (accel_div_norm, corr_breakdown, vol_conc_norm, winner_disp_norm, label)
    ]
    # Quick test with raw params
    epls1 = compute_early_pl_score(
        {'a': 0.40, 'b': 0.05, 'c': -0.02, 'd': 0.03, 'e': -0.10, 'f': 0.08, 'g': 0.35, 'h': -0.05,
         'i': 0.02, 'j': -0.01, 'k': 0.45, 'l': 0.06, 'm': -0.03, 'n': 0.01, 'o': -0.08,
         'p': 0.12, 'q': 0.55, 'r': 0.07, 's': -0.04, 't': 0.09},
        {'a': 1000000, 'b': 500000, 'c': 200000, 'd': 300000, 'e': 100000,
         'k': 2000000, 'q': 3000000},
        cross_corr_current=0.35, cross_corr_prior=0.55, winner_dispersion=0.55)
    print(f"\n[Power Law Early Signal]")
    print(f"  EPLS = {epls1:.3f}")

    for pl_score in [0.40, 0.50, 0.60]:
        alpha_v3 = 1.0 / (1.0 + np.exp(-6 * (pl_score - 0.5)))
        alpha_v4 = compute_v4_alpha(pl_score, epls1, 0.6)
        print(f"  pl_score={pl_score:.2f}: alpha_v3={alpha_v3:.3f}, alpha_v4={alpha_v4:.3f} "
              f"(delta={alpha_v4 - alpha_v3:+.3f}, EPLS={epls1:.2f})")
