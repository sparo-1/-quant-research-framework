"""
Market Structure Classifier v2 — 概率化市场结构识别

三态:
  POWER_LAW   — 少数股票驱动极端收益 → Position Engine 为主
  TRANSITION  — 正在从分散走向集中 → 混合权重
  BROAD_BETA  — 广泛参与, 稳定上涨 → Factory Engine 为主

核心改进 (v1→v2):
  - 从硬阈值 → 连续 POWER_LAW_SCORE [0-1]
  - 新增 TRANSITION 中间态 (PL_SCORE 0.4-0.55)
  - 放宽 POWER_LAW 触发条件 (不再要求全部信号同时满足)
"""

from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd


@dataclass
class StructureRegime:
    regime: str
    power_law_score: float
    confidence: float
    metrics: dict
    factory_weight: float
    position_weight: float


def classify_market_structure(
    top5_concentration: float,
    industry_hhi: float,
    market_breadth: float,
    volatility_dispersion: float,
    winner_dispersion: float,
) -> StructureRegime:
    """v2: 概率化 POWER_LAW_SCORE。连续函数替代硬阈值。"""

    pl_top5 = min(1.0, max(0.0, top5_concentration / 0.70))
    pl_hhi = min(1.0, max(0.0, (industry_hhi - 0.15) / 0.35))
    pl_breadth = min(1.0, max(0.0, (0.70 - market_breadth) / 0.50))
    pl_vol = min(1.0, max(0.0, (volatility_dispersion - 0.01) / 0.03))
    pl_winner = min(1.0, max(0.0, (winner_dispersion - 0.15) / 0.45))

    power_law_score = round(min(1.0, max(0.0,
        0.35 * pl_top5 + 0.25 * pl_hhi + 0.15 * pl_breadth +
        0.10 * pl_vol + 0.15 * pl_winner)), 3)

    if power_law_score >= 0.55:
        regime = "POWER_LAW"
        factory_weight, position_weight = 0.20, 0.80
    elif power_law_score >= 0.40:
        regime = "TRANSITION"
        t = (power_law_score - 0.40) / 0.15
        position_weight = round(0.30 + t * 0.35, 2)
        factory_weight = round(1.0 - position_weight, 2)
    else:
        regime = "BROAD_BETA"
        t = power_law_score / 0.40
        position_weight = round(0.10 + t * 0.25, 2)
        factory_weight = round(1.0 - position_weight, 2)

    conf = abs(power_law_score - 0.40) * 2.5 if power_law_score > 0.40 else power_law_score / 0.40

    return StructureRegime(
        regime=regime, power_law_score=power_law_score,
        confidence=round(min(1.0, conf), 2),
        metrics={
            'top5_concentration': round(top5_concentration, 3),
            'industry_hhi': round(industry_hhi, 3),
            'market_breadth': round(market_breadth, 3),
            'vol_dispersion': round(volatility_dispersion, 4),
            'winner_dispersion': round(winner_dispersion, 3),
        },
        factory_weight=factory_weight, position_weight=position_weight,
    )


# ═══════════════════════════════════════════════
# Point-in-time metrics (no look-ahead)
# ═══════════════════════════════════════════════

def compute_market_metrics(
    today: pd.Timestamp, stock_cache: dict, codes: list[str],
    im: dict, recent_trade_returns: list[float] = None,
) -> dict:
    breadth_count = breadth_total = 0
    vol_dispersions = []
    ind_returns = {}

    for code in codes:
        if code not in stock_cache: continue
        df = stock_cache[code]
        if df is None or len(df) < 60: continue
        hist = df[df.index <= today]
        if len(hist) < 20: continue
        close = hist['close']
        tc = float(close.iloc[-1])
        ma20 = float(close.rolling(20).mean().iloc[-1])
        breadth_total += 1
        if tc > ma20: breadth_count += 1
        daily_ret = close.pct_change().dropna()
        if len(daily_ret) >= 20:
            vol_dispersions.append(float(daily_ret.tail(20).std()))
        if len(close) >= 31:
            ret_30d = tc / float(close.iloc[-31]) - 1
            ind = im.get(code, '?')
            ind_returns.setdefault(ind, []).append(ret_30d)

    market_breadth = breadth_count / max(breadth_total, 1)

    ind_avg = {k: np.mean(v) for k, v in ind_returns.items() if len(v) >= 3}
    if len(ind_avg) >= 3:
        total_r = sum(abs(r) for r in ind_avg.values())
        industry_hhi = sum((r / total_r) ** 2 for r in ind_avg.values()) if total_r > 0 else 1.0 / len(ind_avg)
    else:
        industry_hhi = 0.3

    vol_dispersion = float(np.std(vol_dispersions)) if len(vol_dispersions) >= 10 else 0.02

    if recent_trade_returns and len(recent_trade_returns) >= 10:
        sr = sorted(recent_trade_returns, reverse=True)
        n5 = max(1, len(sr) // 20)
        top5_c = sum(sr[:n5]) / sum(sr) if sum(sr) > 0 else 0.5
    else:
        top5_c = 0.3 + (1 - market_breadth) * 0.3 + vol_dispersion * 10

    if recent_trade_returns and len(recent_trade_returns) >= 5:
        win_r = [r for r in recent_trade_returns if r > 0]
        winner_dispersion = float(np.std(win_r)) if win_r else 0.3
    else:
        winner_dispersion = 0.3

    return {
        'top5_concentration': min(1.0, max(0.1, top5_c)),
        'industry_hhi': min(1.0, max(0.1, industry_hhi)),
        'market_breadth': market_breadth,
        'volatility_dispersion': vol_dispersion,
        'winner_dispersion': min(1.0, winner_dispersion),
    }
