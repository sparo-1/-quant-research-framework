"""
个股选择引擎 — 双模(A/B) + 出逃(C)

设计:
  State Classifier:
    - 股价 > 20日均线 且 近20日相对行业强度 > 1.0  →  Model A (趋势延续)
    - 否则 →  Model B (底部反转)

  Model A — 趋势延续: 抓已在涨的龙头, 判断"这波趋势健康吗?"
    - 趋势质量 (40%): MA斜率, 回调幅度(斐波那契38.2%), 相对行业强度
    - 量价关系 (35%): 涨时放量>跌时缩量, 回调天数, 量比
    - 资金确认 (25%): 近5日主力方向, 北向/融资
    阈值: >= 60 → 买入/持有

  Model B — 底部反转: 抓即将启动的蓄力股
    - 底部结构 (25%): 距60日高点, 波动率收缩, 盘整天数
    - 量价突破 (35%): 突破强度(>1.5σ), 量比(>1.8x)
    - 资金确认 (25%): 主力净流入, 大单占比
    - 强度质量 (15%): 领涨行业, 连阳天数
    阈值: >= 65 → 买入

  Model C — 出逃判断: 对所有持仓通用
    - 黄色(40分): 趋势减速 → 关注
    - 橙色(60分): 风险显著 → 减仓1/3~1/2
    - 红色(80分): 趋势终结 → 清仓

输入: Module 3 行业排名 → 筛选 Top K 行业 → 行业内选股
输出: 排序后的买入候选 + 持仓出逃预警
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import date
from typing import Optional
import json

import numpy as np
import pandas as pd
from loguru import logger

from src.config import OUTPUT_DIR

EPS = 1e-12


# ============================================================
# 数据模型
# ============================================================

@dataclass
class StockSignal:
    """单只股票的完整信号"""
    stock_code: str
    stock_name: str
    industry: str
    model_type: str          # "trend" / "reversal"
    total_score: float       # 0-100
    rank: int                # 排名
    entry_ready: bool        # 是否达到买入阈值
    # 子维度分（调试用）
    trend_quality: float = 0
    volume_price: float = 0
    capital_flow: float = 0
    strength_quality: float = 0
    bottom_structure: float = 0
    # 预警
    alerts: list[str] = field(default_factory=list)


@dataclass
class ExitSignal:
    """持仓出逃信号"""
    stock_code: str
    stock_name: str
    exit_score: float        # 0-100
    level: str               # yellow / orange / red
    action: str              # 建议操作
    reasons: list[str]       # 触发原因
    tech_deterioration: float = 0
    volume_divergence: float = 0
    capital_exodus: float = 0
    structure_breakdown: float = 0


@dataclass
class SelectionReport:
    """每周选股报告"""
    date: str
    top_industries: list[str]
    buy_candidates: list[StockSignal]     # 按总分排序
    exit_warnings: list[ExitSignal]       # 需要关注的持仓
    summary: str


# ============================================================
# 辅助计算函数
# ============================================================

def _rolling_slope(series: pd.Series, window: int = 20) -> float:
    """计算序列最近 window 的线性斜率"""
    vals = series.dropna().tail(window).values
    if len(vals) < window // 2:
        return 0.0
    x = np.arange(len(vals))
    slope = np.polyfit(x, vals, 1)[0]
    return float(slope / vals.mean()) if vals.mean() != 0 else 0.0


def _max_drawdown_from_peak(close: pd.Series, window: int = 60) -> float:
    """计算最近 window 内从最高点的回撤幅度"""
    recent = close.tail(window)
    peak = recent.max()
    current = recent.iloc[-1]
    return float(current / peak - 1) if peak > 0 else 0.0


def _volatility_contraction(close: pd.Series, window: int = 20, lookback: int = 120) -> float:
    """波动率收缩: 近window标准差 / 近lookback标准差"""
    if len(close) < lookback // 2:
        return 1.0
    recent_std = close.tail(window).pct_change().std()
    long_std = close.tail(lookback).pct_change().std()
    if long_std > 0:
        return float(recent_std / long_std)
    return 1.0


def _consecutive_days(condition: pd.Series, count: int = 2) -> int:
    """计算最近连续满足条件的天数"""
    cnt = 0
    for v in condition.values[::-1]:
        if v:
            cnt += 1
        else:
            break
    return cnt


# ============================================================
# 波动率风控
# ============================================================

def _get_market_risk_level(dates: list[pd.Timestamp]) -> tuple[str, float, float]:
    """
    从CSI500指数近4周数据计算市场风险等级。

    返回: (level, vol_ann, max_dd)
      level: "normal" / "elevated" / "stress"
    """
    from pathlib import Path
    from src.config import DATA_DIR

    idx_path = DATA_DIR / "daily" / "000905_daily.parquet"
    if not idx_path.exists():
        return "normal", 0.0, 0.0

    idx_df = pd.read_parquet(idx_path).sort_index()
    idx_df = idx_df[idx_df.index.isin(dates)]
    if len(idx_df) < 20:
        return "normal", 0.0, 0.0

    close = idx_df["close"].tail(20)
    rets = close.pct_change().dropna()
    if len(rets) < 5:
        return "normal", 0.0, 0.0

    vol_ann = float(rets.std() * np.sqrt(252))
    cum = (1 + rets).cumprod()
    max_dd = float((cum / cum.cummax() - 1).min())

    if vol_ann > 0.28 and max_dd < -0.12:
        return "stress", vol_ann, max_dd
    elif vol_ann > 0.22 and max_dd < -0.08:
        return "elevated", vol_ann, max_dd
    else:
        return "normal", vol_ann, max_dd


# ============================================================
# State Classifier
# ============================================================

def classify_state(
    stock_code: str,
    daily_df: pd.DataFrame,
    industry_returns: pd.Series | None = None,
) -> str:
    """
    判断股票当前状态: "trend" (趋势延续) 或 "reversal" (底部反转)

    条件:
      - 收盘 > 20日均线 → trend 的前提
      - 近20日相对行业强度 > 1.0 → trend (在行业中领涨)
      - 否则 → reversal
    """
    if daily_df.empty or "close" not in daily_df.columns:
        return "reversal"

    close = daily_df["close"]
    if len(close) < 21:
        return "reversal"

    ma20 = close.rolling(20).mean()
    latest = close.iloc[-1]
    ma20_val = ma20.iloc[-1]

    # 条件1: 价格在20日线上方
    above_ma = latest > ma20_val

    # 条件2: 相对行业强度 (近20日)
    if industry_returns is not None:
        stock_ret_20d = float(close.iloc[-1] / close.iloc[-21] - 1) if len(close) >= 21 else 0
        ind_ret_20d = float(industry_returns.iloc[-1]) if not industry_returns.empty else 0
        rel_strength = (1 + stock_ret_20d) / (1 + ind_ret_20d) if (1 + ind_ret_20d) > 0 else 1.0
        above_industry = rel_strength > 1.0
    else:
        above_industry = True

    if above_ma and above_industry:
        return "trend"
    return "reversal"


# ============================================================
# Regime Modulation — 一条轴 morphing (trend ↔ chaos)
# ============================================================

def compute_regime_modulation(
    trendiness: float = 0.5,
    drift_velocity: float = 0.0,
    drift_direction: str = "stable",
    drift_confidence: str = "low",
) -> dict:
    """
    Continuous regime modulation via sigmoid morphing on a SINGLE axis.

    Only two archetypes: trend (blend→1) and chaos (blend→0).
    Rotation is NOT a separate archetype — it's the crossover zone where
    trend and chaos weights naturally intersect.

    Drift adjustment is intentionally capped at ±0.15 to prevent the
    transition-aware system from over-responding to acceleration noise.

    Returns a dict with morphed weights for Model A and Model B,
    plus metadata (effective_trendiness, blend_factor).
    """
    # Drift adjustment: heavily damped, confidence-weighted
    confidence_weight = {"high": 1.0, "medium": 0.5, "low": 0.2}.get(
        drift_confidence, 0.2
    )
    drift_adj = drift_velocity * confidence_weight * 0.15
    drift_adj = max(-0.15, min(0.15, drift_adj))

    effective_t = max(0.0, min(1.0, trendiness + drift_adj))

    # Sigmoid morphing: centered at 0.5, steepness k=8
    blend = 1.0 / (1.0 + np.exp(-8.0 * (effective_t - 0.5)))

    # ── Model A archetype weights ──
    # trend (blend=1): momentum-heavy, current behavior
    # chaos (blend=0): anti-fragile dominance, momentum suppressed
    w_a_trend = {"trend_quality": 0.40, "volume_price": 0.35,
                 "capital_flow": 0.25, "anti_fragile": 0.00}
    w_a_chaos = {"trend_quality": 0.15, "volume_price": 0.20,
                 "capital_flow": 0.15, "anti_fragile": 0.50}

    model_a_weights = {}
    for k in w_a_trend:
        model_a_weights[k] = round(
            w_a_chaos[k] + blend * (w_a_trend[k] - w_a_chaos[k]), 4
        )

    # ── Model B archetype weights ──
    # trend (blend=1): breakout/volume heavy, current behavior
    # chaos (blend=0): bottom_structure + strength_quality up, breakout down
    w_b_trend = {"bottom_structure": 0.25, "volume_breakout": 0.40,
                 "capital_confirmation": 0.20, "strength_quality": 0.15}
    w_b_chaos = {"bottom_structure": 0.35, "volume_breakout": 0.20,
                 "capital_confirmation": 0.15, "strength_quality": 0.30}

    model_b_weights = {}
    for k in w_b_trend:
        model_b_weights[k] = round(
            w_b_chaos[k] + blend * (w_b_trend[k] - w_b_chaos[k]), 4
        )

    # ── Regime label for logging only (not used in logic) ──
    if blend > 0.80:
        regime_label = "趋势市"
    elif blend < 0.20:
        regime_label = "混沌市"
    else:
        regime_label = "轮动市"

    return {
        "effective_trendiness": round(effective_t, 4),
        "blend_factor": round(blend, 4),
        "model_a_weights": model_a_weights,
        "model_b_weights": model_b_weights,
        "regime_label": regime_label,
    }


# ============================================================
# Policy Inertia — boundary-aware persistence memory
# ============================================================

def compute_policy_inertia(
    score: float,
    threshold: float,
    persistence_days: int = 0,
    max_bonus: float = 3.0,
    boundary_zone: float = 5.0,
    persistence_saturate: int = 5,
) -> float:
    """
    Boundary-aware persistence bonus to reduce ranking churn.

    ONLY applies to stocks within `boundary_zone` points of threshold.
    - At the threshold (score == thr): max bonus if persistent
    - Near boundary (±3pts): partial bonus
    - Far from boundary (>5pts): zero — alpha signal dominates

    The bonus is deliberately capped at `max_bonus` (3.0) — enough to
    push a borderline persistent candidate over the threshold, but not
    enough to rescue a clear loser or override a clear winner.

    Returns: inertia_bonus (0.0 to max_bonus)
    """
    if persistence_days <= 0:
        return 0.0

    distance = score - threshold  # positive = above, negative = below
    if abs(distance) > boundary_zone:
        return 0.0

    # Proximity factor: 1.0 at threshold, 0.0 at ±boundary_zone
    proximity = max(0.0, 1.0 - abs(distance) / boundary_zone)

    # Persistence factor: saturates at persistence_saturate days
    persistence_factor = min(persistence_days / persistence_saturate, 1.0)

    return round(proximity * persistence_factor * max_bonus, 2)


# ============================================================
# Holding Period — regime-aware adaptive holding logic
# ============================================================

def compute_holding_profile(
    regime_mod: dict,
    score: float = 60.0,
    model_type: str = "trend",
) -> dict:
    """
    Compute regime-aware holding period recommendation.

    Key insight from P0-5 (friction replay):
      - holding < 10d = negative returns (friction eats all alpha)
      - This is a HARD floor, not a suggestion

    Key insight from P0-1 (transition replay):
      - 混沌市 mean life 29d, self-stick 83% → can hold longer
      - 趋势市 mean life 5d, self-stick 0% → must be nimble
      - friction floor (10d) > trend life (5d) → trend entries MUST
        be exceptionally selective, cannot rely on holding through

    Regime-aware holding windows:
      - 混沌市 (blend→0): anti-fragile needs time, regime persists → 15-20d
      - 趋势市 (blend→1): trends die fast, but friction floor = 10d → 10-12d
      - 轮动市 (blend→0.5): intermediate → 10-15d

    Returns:
        {"min_holding": int, "optimal_holding": int, "max_holding": int,
         "friction_floor": 10, "exit_tolerance": "strict"|"normal"|"lenient"}
    """
    blend = regime_mod.get("blend_factor", 0.5)
    FRICTION_FLOOR = 10  # from P0-5: holding < 10d = negative returns

    # ── Min holding: regime-aware, but NEVER below friction floor ──
    if blend < 0.25:       # 混沌市
        min_holding = max(FRICTION_FLOOR, 15)
        optimal_holding = 20
        max_holding = 30
        exit_tolerance = "lenient"    # allow time for anti-fragile to work
    elif blend < 0.75:     # 轮动市
        min_holding = max(FRICTION_FLOOR, 10)
        optimal_holding = 13
        max_holding = 20
        exit_tolerance = "normal"
    else:                   # 趋势市
        min_holding = FRICTION_FLOOR  # exactly the floor — can't go lower
        optimal_holding = 10
        max_holding = 15
        exit_tolerance = "strict"     # trends die fast, need quick exit when signal turns

    # ── Score-based fine-tuning ──
    # Higher score = stronger conviction = slightly longer holding
    if score >= 80:
        optimal_holding += 2
    elif score < 55:
        min_holding = FRICTION_FLOOR  # weak signal = don't extend holding
        optimal_holding = max(FRICTION_FLOOR, optimal_holding - 3)

    # ── Model-type adjustment ──
    if model_type == "reversal":
        # Reversal plays need more time to develop
        optimal_holding += 2
        max_holding += 3

    return {
        "min_holding": min_holding,
        "optimal_holding": optimal_holding,
        "max_holding": max_holding,
        "friction_floor": FRICTION_FLOOR,
        "exit_tolerance": exit_tolerance,
        "regime_blend": round(blend, 3),
    }


# ============================================================
# Exit Tolerance — regime-aware threshold modulation
# ============================================================

def compute_exit_tolerance(regime_blend: float) -> dict:
    """
    Regime-aware exit threshold modulation.

    ONLY adjusts threshold levels — does NOT change exit logic or add
    new exit rules. This is tolerance morphing, not exit tree expansion.

    Principle:
      - 混沌市: anti-fragile needs time → higher thresholds (lenient)
      - 趋势市: trends die fast → lower thresholds (strict)
      - Blend interpolation between extremes

    Threshold shifts:
      - yellow: base 40, shift range [-3, +5]
      - orange: base 60, shift range [-4, +6]
      - red:    base 80, shift range [-5, +5]

    Returns:
        {"yellow": adjusted_threshold, "orange": ..., "red": ...,
         "shift": float, "stance": "strict"|"normal"|"lenient"}
    """
    # Morph shifts based on blend
    # blend=0 (chaos): positive shift = lenient
    # blend=1 (trend): negative shift = strict
    shift_yellow = int(round(-3.0 + 8.0 * (1.0 - regime_blend)))  # +5 to -3
    shift_orange = int(round(-4.0 + 10.0 * (1.0 - regime_blend)))  # +6 to -4
    shift_red = int(round(-5.0 + 10.0 * (1.0 - regime_blend)))     # +5 to -5

    if regime_blend < 0.25:
        stance = "lenient"
    elif regime_blend > 0.75:
        stance = "strict"
    else:
        stance = "normal"

    return {
        "yellow": 40 + shift_yellow,
        "orange": 60 + shift_orange,
        "red": 80 + shift_red,
        "shift": round(np.mean([shift_yellow, shift_orange, shift_red]), 1),
        "stance": stance,
    }


# ============================================================
# anti_fragile 子因子 — 衡量结构性反脆弱，不是 low beta
# ============================================================

def _score_anti_fragile(daily_df: pd.DataFrame) -> tuple[float, dict]:
    """
    Measure anti-fragile persistence — structures that survive chaos.

    This is NOT low-vol / low-beta. It measures:
      - relative_strength (0.25): leader attribute within industry
      - liquidity_quality (0.25): stable turnover, excludes dead stocks
      - persistence_score (0.25): density of positive days (not magnitude)
      - pullback_resilience (0.15): recovery speed after >3% drawdown
      - trend_efficiency (0.10): return per unit of absolute movement

    Each sub-factor measures a DIFFERENT structural dimension
    to avoid feature aliasing (re-encoding the same latent factor).
    """
    if daily_df.empty or "close" not in daily_df.columns:
        return 50.0, {}

    close = daily_df["close"].astype(float)
    vol = daily_df["volume"].astype(float) if "volume" in daily_df.columns else None
    amount = daily_df["amount"].astype(float) if "amount" in daily_df.columns else None
    n = len(close)

    if n < 20:
        return 50.0, {}

    # ── 1. relative_strength (0.25): leader attribute ──
    # How does this stock perform vs its own recent baseline?
    # Measures relative position, NOT absolute momentum.
    ret_20d = float(close.iloc[-1] / close.iloc[-21] - 1) if n >= 21 else 0.0
    # Compare to a simple equal-weight peer proxy: CSI 500-like ret ~0% baseline
    # Score: flat → 50, +5% → 75, -5% → 25
    rel_score = min(100, max(0, 50 + ret_20d * 500))

    # ── 2. liquidity_quality (0.25): stable turnover ──
    # NOT absolute volume — we want consistent liquidity, not high volume.
    if amount is not None and len(amount) >= 20:
        amt_20 = amount.tail(20)
        avg_amt = float(amt_20.mean())
        std_amt = float(amt_20.std())
        cv_amt = std_amt / (avg_amt + EPS)  # coefficient of variation
        # Lower CV = more stable liquidity. CV < 0.5 → 80+, CV > 1.5 → 20-
        liq_stability = max(0, min(100, 100 - cv_amt * 50))
        # Penalize extremely low absolute amount (< 10M daily = dead stock)
        if avg_amt < 1e7:
            liq_stability *= 0.3
        elif avg_amt < 5e7:
            liq_stability *= 0.7
        liq_score = liq_stability
    else:
        liq_score = 50.0

    # ── 3. persistence_score (0.25): density of positive days ──
    # What fraction of the last 20 days had positive returns?
    # Measures steady accumulation, NOT occasional surges.
    daily_rets = close.pct_change().dropna().tail(20)
    if len(daily_rets) >= 10:
        pos_ratio = float((daily_rets > 0).sum() / len(daily_rets))
        persist_score = pos_ratio * 100  # 50% pos days → 50, 70% → 70
    else:
        persist_score = 50.0

    # ── 4. pullback_resilience (0.15): recovery from shocks ──
    # After a >3% drawdown from a local peak, how many days to recover?
    # Measures structural toughness, NOT drawdown depth.
    cummax = close.tail(60).expanding().max()
    dd = close.tail(60) / cummax - 1
    # Find the most recent significant drawdown
    recent_dd = dd[dd < -0.03]
    if len(recent_dd) > 0:
        dd_bottom_idx = recent_dd.idxmin()  # deepest point
        dd_bottom_date = recent_dd.index[-1]  # most recent significant dd
        # Count days from most recent dd bottom to now
        post_dd = dd[dd.index >= dd_bottom_date]
        recovery_days = len(post_dd)
        # Recovered if current dd < -0.01 (nearly back to peak)
        recovered = float(dd.iloc[-1]) > -0.01
        if recovered and recovery_days <= 5:
            resilience_score = 90.0
        elif recovered and recovery_days <= 10:
            resilience_score = 70.0
        elif recovered:
            resilience_score = 55.0
        elif float(dd.iloc[-1]) > -0.05:
            resilience_score = 40.0  # still in shallow dd
        else:
            resilience_score = 15.0  # deep dd, not recovering
    else:
        resilience_score = 80.0  # no significant drawdown = resilient

    # ── 5. trend_efficiency (0.10): return per unit movement ──
    # (cumulative return) / (sum of absolute daily returns)
    # High efficiency = smooth advance, low efficiency = choppy/noisy.
    # This measures movement QUALITY, not movement STRENGTH.
    if len(daily_rets) >= 10:
        cum_ret = (1 + daily_rets).prod() - 1
        abs_sum = daily_rets.abs().sum()
        if abs_sum > 0.001:
            efficiency = cum_ret / abs_sum
            # efficiency ~0.3 → excellent (smooth uptrend)
            # efficiency ~0 → choppy/flat
            # efficiency negative → downtrend
            eff_score = min(100, max(0, 50 + efficiency * 150))
        else:
            eff_score = 50.0
    else:
        eff_score = 50.0

    # ── Composite ──
    total = (rel_score * 0.25 + liq_score * 0.25 +
             persist_score * 0.25 + resilience_score * 0.15 +
             eff_score * 0.10)

    details = {
        "relative_strength": round(rel_score, 1),
        "liquidity_quality": round(liq_score, 1),
        "persistence": round(persist_score, 1),
        "pullback_resilience": round(resilience_score, 1),
        "trend_efficiency": round(eff_score, 1),
    }
    return min(100, max(0, total)), details


# ============================================================
# Model A: 趋势延续
# ============================================================

def score_trend_continuation(
    daily_df: pd.DataFrame,
    industry_df: pd.DataFrame | None = None,
    regime_mod: dict | None = None,
) -> tuple[float, dict]:
    """
    评估趋势延续的健康度。总分 0-100。

    适用对象: 已经在涨的股票（如科技龙头）。
    核心问题: 这波趋势是否健康，能否继续持有/加仓？

    当 regime_mod 不为 None 时，使用 morphed weights 替代静态权重：
      - 趋势市 (blend→1)：行为完全不变
      - 混沌市 (blend→0)：anti_fragile 占 50% 权重，压制动量
    """
    if daily_df.empty or "close" not in daily_df.columns:
        return 0.0, {}

    close = daily_df["close"].astype(float)
    high = daily_df["high"].astype(float) if "high" in daily_df.columns else close
    low = daily_df["low"].astype(float) if "low" in daily_df.columns else close
    vol = daily_df["volume"].astype(float) if "volume" in daily_df.columns else pd.Series(1, index=close.index)
    n = len(close)

    if n < 20:
        return 0.0, {}

    # ==== A1: 趋势质量 (40%) ====
    # A1a: 20日均线斜率 (15%)
    ma20_slope = _rolling_slope(close, 20)
    ma20_slope_score = min(100, max(0, 50 + ma20_slope * 2000))  # 正斜率得分高

    # A1b: 回调幅度 vs 斐波那契38.2% (15%)
    peak_60d = close.tail(60).max()
    current = close.iloc[-1]
    max_gain = peak_60d / close.tail(60).min() - 1 if close.tail(60).min() > 0 else 0.5
    fib_level = peak_60d * (1 - 0.382 * max_gain)  # 38.2%回调位
    if current > fib_level:
        pullback_score = 80.0 + (current / fib_level - 1) * 50  # 在斐波那契上方，健康
    else:
        pullback_score = max(0, 80 * (current / fib_level))  # 跌破斐波那契，扣分
    pullback_score = min(100, max(0, pullback_score))

    # A1c: 近5日相对行业强度 (10%)
    if industry_df is not None and "close" in industry_df.columns and len(industry_df) >= 5:
        stock_ret_5d = float(close.iloc[-1] / close.iloc[-6] - 1) if n >= 6 else 0
        ind_ret_5d = float(industry_df["close"].iloc[-1] / industry_df["close"].iloc[-6] - 1) if len(industry_df) >= 6 else 0
        rel = (1 + stock_ret_5d) / (1 + ind_ret_5d) if (1 + ind_ret_5d) > 0 else 1.0
        rel_score = min(100, max(0, 50 + (rel - 1) * 200))
    else:
        rel_score = 60.0

    trend_quality = (ma20_slope_score * 0.15 + pullback_score * 0.15 + rel_score * 0.10) / 0.40

    # ==== A2: 量价关系 (35%) ====
    # A2a: 涨日放量 vs 跌日缩量 (15%)
    rets = close.pct_change().dropna().tail(10)
    if len(rets) >= 5:
        up_mask = rets > 0
        up_days_vol = vol.iloc[-len(rets):][up_mask.values].mean() if up_mask.any() else 0
        dn_days_vol = vol.iloc[-len(rets):][~up_mask.values].mean() if (~up_mask).any() else 1
        up_dn_ratio = float(up_days_vol / max(dn_days_vol, 1))
        vol_price_score = min(100, max(0, up_dn_ratio * 50))
    else:
        vol_price_score = 50.0

    # A2b: 缩量回调天数 (10%)
    pullback_days = 0
    for i in range(min(20, n)):
        chg = float(close.iloc[-(i+1)] / close.iloc[-(i+2)] - 1) if n - (i+2) >= 0 else 0
        if chg < 0:
            pullback_days += 1
        else:
            break
    # <=5天回调 = 健康, >10天 = 趋势可能坏了
    pb_days_score = max(0, 100 - pullback_days * 10)

    # A2c: 近3日量比 (10%)
    if n >= 20:
        vol_3d = vol.tail(3).mean()
        vol_20d = vol.tail(20).mean()
        vol_ratio = float(vol_3d / max(vol_20d, 1))
        vol_ratio_score = min(100, max(0, vol_ratio * 60))
    else:
        vol_ratio_score = 50.0

    volume_price = (vol_price_score * 0.15 + pb_days_score * 0.10 + vol_ratio_score * 0.10) / 0.35

    # ==== A3: 资金确认 (25%) ====
    # A3a: 量比趋势 (15%) — 用 vol_ratio 作为代理
    vol_trend_score = vol_ratio_score

    # A3b: 有没有连续缩量 (10%)
    vol_shrink = 0
    for i in range(min(5, n-1)):
        if vol.iloc[-(i+1)] < vol.iloc[-(i+2)]:
            vol_shrink += 1
        else:
            break
    vol_shrink_score = max(0, 100 - vol_shrink * 25)

    capital_flow = (vol_trend_score * 0.15 + vol_shrink_score * 0.10) / 0.25

    # ==== A4: anti_fragile persistence (只在混沌市激活) ====
    chaos_defense_score = 0.0
    chaos_defense_details = {}
    if regime_mod is not None:
        w_a4 = regime_mod["model_a_weights"].get("anti_fragile", 0.0)
        if w_a4 > 0.01:
            chaos_defense_score, chaos_defense_details = _score_anti_fragile(daily_df)

    # ==== 综合 (morphed weights or static) ====
    if regime_mod is not None:
        w = regime_mod["model_a_weights"]
        total = (trend_quality * w["trend_quality"] +
                 volume_price * w["volume_price"] +
                 capital_flow * w["capital_flow"] +
                 chaos_defense_score * w["anti_fragile"])
    else:
        total = trend_quality * 0.40 + volume_price * 0.35 + capital_flow * 0.25

    details = {
        "trend_quality": round(trend_quality, 1),
        "volume_price": round(volume_price, 1),
        "capital_flow": round(capital_flow, 1),
        "ma20_slope": round(ma20_slope, 6),
        "pullback_pct": round(float(current / peak_60d - 1), 4),
        "vol_ratio": round(vol_ratio_score / 60, 2) if vol_ratio_score >= 0 else 0,
    }
    if chaos_defense_details:
        details["anti_fragile"] = chaos_defense_details
    return min(100, max(0, total)), details


# ============================================================
# Model B: 底部反转
# ============================================================

def score_bottom_reversal(
    daily_df: pd.DataFrame,
    industry_df: pd.DataFrame | None = None,
    regime_mod: dict | None = None,
) -> tuple[float, dict]:
    """
    评估底部反转潜力。总分 0-100。

    适用对象: 不在趋势中的股票。
    核心问题: 洗盘是否充分，是否有启动迹象？

    当 regime_mod 不为 None 时，使用 morphed weights：
      - 混沌市 (blend→0)：bottom_structure + strength_quality 权重↑
                          volume_breakout 权重↓（假突破泛滥）
    """
    if daily_df.empty or "close" not in daily_df.columns:
        return 0.0, {}

    close = daily_df["close"].astype(float)
    high = daily_df["high"].astype(float) if "high" in daily_df.columns else close
    low = daily_df["low"].astype(float) if "low" in daily_df.columns else close
    vol = daily_df["volume"].astype(float) if "volume" in daily_df.columns else pd.Series(1, index=close.index)
    n = len(close)

    if n < 20:
        return 0.0, {}

    # ==== B1: 底部结构 (25%) ====
    # B1a: 距60日高点跌幅 (10%)
    dd_from_peak = _max_drawdown_from_peak(close, 60)
    # 跌了3-35%都在可接受范围（震荡市放宽条件）
    if -0.35 <= dd_from_peak <= -0.03:
        dd_score = 70.0 + (abs(dd_from_peak) - 0.03) * 90
    elif dd_from_peak > -0.03:
        dd_score = 60.0  # 没怎么跌，但震荡市可以接受横盘
    else:
        dd_score = max(0, 100 + dd_from_peak * 150)  # 跌太多，扣分

    # B1b: 波动率收缩 (8%)
    vol_contraction = _volatility_contraction(close, 20, 120)
    contract_score = max(0, min(100, (1 - vol_contraction) * 180 + 20))

    # B1c: 底部盘整天数（近30日累积，不要求连续）(7%)
    consolidation_days = 0
    vol_avg = float(vol.tail(30).mean()) if n >= 30 else float(vol.mean())
    for i in range(min(30, n)):
        idx = -(i + 1)
        prev_idx = idx - 1
        if prev_idx >= -n:
            chg = abs(float(close.iloc[idx] / close.iloc[prev_idx] - 1))
            vol_i = float(vol.iloc[idx])
            if chg < 0.02 and vol_i < vol_avg * 0.9:
                consolidation_days += 1
    consol_score = min(100, consolidation_days * 8)  # ~13天满分

    bottom_structure = (dd_score * 0.10 + contract_score * 0.08 + consol_score * 0.07) / 0.25

    # ==== B2: 量价突破 (40%) ====
    # B2a: 突破强度 — 当日涨幅 vs 近20日标准差 (20%)
    rets_20d = close.pct_change().dropna().tail(20)
    if len(rets_20d) >= 10:
        std_20 = rets_20d.std()
        today_ret = rets_20d.iloc[-1]
        if std_20 > 0 and today_ret > 0:
            sigma = today_ret / std_20
            breakout_score = min(100, sigma * 65)  # 1.54σ = 100分 (放宽)
        elif today_ret > 0:
            breakout_score = 55.0
        else:
            breakout_score = max(0, 45 + today_ret * 200)
    else:
        breakout_score = 50.0

    # B2b: 量比 — 今日量 / 20日均量 (15%)
    if n >= 20:
        today_vol = vol.iloc[-1]
        avg_vol_20 = vol.tail(20).mean()
        if avg_vol_20 > 0:
            vol_expansion = float(today_vol / avg_vol_20)
            # 1.2x-3.0x = 健康放量 (放宽下界)
            if 1.2 <= vol_expansion <= 3.0:
                vol_exp_score = 75.0 + (vol_expansion - 1.2) * 14
            elif vol_expansion > 3.0:
                vol_exp_score = max(0, 100 - (vol_expansion - 3.0) * 15)
            else:
                vol_exp_score = max(35, vol_expansion * 60)
        else:
            vol_exp_score = 50.0
    else:
        vol_exp_score = 50.0

    # B2c: 分时强度 (5%)
    if "open" in daily_df.columns:
        o, c, h, l = float(daily_df["open"].iloc[-1]), float(close.iloc[-1]), float(high.iloc[-1]), float(low.iloc[-1])
        if h > l:
            intraday_strength = (c - l) / (h - l)
        else:
            intraday_strength = 0.5
        intraday_score = intraday_strength * 100
    else:
        intraday_score = 60.0

    volume_breakout = (breakout_score * 0.20 + vol_exp_score * 0.15 + intraday_score * 0.05) / 0.40

    # ==== B3: 资金确认 (20%) ====
    # B3a: 量比趋势作为资金代理 (12%)
    fund_score = vol_exp_score

    # B3b: 近5日放量天数 (8%)
    vol_expand_days = 0
    avg_vol = float(vol.tail(20).mean()) if n >= 20 else float(vol.mean())
    for i in range(min(5, n)):
        if n - (i + 1) >= 0:
            v = float(vol.iloc[-(i + 1)])
            if v > avg_vol * 1.0:
                vol_expand_days += 1
    expand_score = min(100, vol_expand_days * 25)

    capital_confirmation = (fund_score * 0.12 + expand_score * 0.08) / 0.20

    # ==== B4: 强度质量 (15%) ====
    # B4a: 是否领涨行业 (9%)
    if industry_df is not None and "close" in industry_df.columns:
        today_stock_ret = float(close.iloc[-1] / close.iloc[-2] - 1) if n >= 2 else 0
        today_ind_ret = float(industry_df["close"].iloc[-1] / industry_df["close"].iloc[-2] - 1) if len(industry_df) >= 2 else 0
        if today_stock_ret > today_ind_ret:
            lead_score = 70.0 + min(30, (today_stock_ret - today_ind_ret) * 500)
        else:
            lead_score = max(0, 50 + (today_stock_ret - today_ind_ret) * 500)
    else:
        lead_score = 60.0

    # B4b: 连阳天数 (6%)
    up_days = _consecutive_days(close.pct_change() > 0, 5)
    up_score = min(100, up_days * 20)

    strength_quality = (lead_score * 0.09 + up_score * 0.06) / 0.15

    # ==== 综合 (morphed weights or static) ====
    if regime_mod is not None:
        w = regime_mod["model_b_weights"]
        total = (bottom_structure * w["bottom_structure"] +
                 volume_breakout * w["volume_breakout"] +
                 capital_confirmation * w["capital_confirmation"] +
                 strength_quality * w["strength_quality"])
    else:
        total = (bottom_structure * 0.25 + volume_breakout * 0.40 +
                 capital_confirmation * 0.20 + strength_quality * 0.15)

    details = {
        "bottom_structure": round(bottom_structure, 1),
        "volume_breakout": round(volume_breakout, 1),
        "capital_confirmation": round(capital_confirmation, 1),
        "strength_quality": round(strength_quality, 1),
        "dd_from_peak": round(dd_from_peak, 4),
        "vol_contraction": round(vol_contraction, 3),
        "vol_expansion": round(vol_expansion, 2) if 'vol_expansion' in dir() else 0,
    }
    return min(100, max(0, total)), details


# ============================================================
# Model C: 出逃判断
# ============================================================

def score_exit_risk(
    daily_df: pd.DataFrame,
    entry_cost: float | None = None,
    days_held: int = 0,
    min_holding: int = 0,
    exit_tolerance: str = "normal",
    exit_thresholds: dict | None = None,
) -> ExitSignal:
    """
    exit_thresholds: optional dict with {'yellow': int, 'orange': int, 'red': int}
    to override the default 40/60/80 thresholds per regime.
    """
    """
    评估持仓的顶部/出逃风险。总分 0-100。

    三级预警:
      黄色 (>=40): 趋势减速 — 标记关注，不做操作
      橙色 (>=60): 风险显著 — 减仓 1/3 ~ 1/2
      红色 (>=80): 趋势终结 — 清仓离场
    """
    if daily_df.empty or "close" not in daily_df.columns:
        return ExitSignal(
            stock_code="", stock_name="",
            exit_score=0, level="normal", action="无操作",
            reasons=["数据不足"],
        )

    close = daily_df["close"].astype(float)
    high = daily_df["high"].astype(float) if "high" in daily_df.columns else close
    low = daily_df["low"].astype(float) if "low" in daily_df.columns else close
    vol = daily_df["volume"].astype(float) if "volume" in daily_df.columns else pd.Series(1, index=close.index)
    n = len(close)

    if n < 20:
        return ExitSignal(
            stock_code="", stock_name="",
            exit_score=0, level="normal", action="无操作",
            reasons=["数据不足"],
        )

    reasons = []

    # ==== C1: 技术恶化 (35%) ====
    # C1a: 跌破20日均线 (15%)
    ma20 = close.rolling(20).mean()
    below_ma20 = float(close.iloc[-1]) < float(ma20.iloc[-1])
    ma20_score = 15.0 if below_ma20 else 0.0
    if below_ma20:
        reasons.append("跌破20日均线")

    # C1b: MACD顶背离 — 价格新高 MACD不新高 (12%)
    ema12 = close.ewm(span=12).mean()
    ema26 = close.ewm(span=26).mean()
    macd = ema12 - ema26
    # 价格近20日创了新高 但 MACD 没创新高
    price_20d_high = close.tail(20).max()
    macd_20d_high = macd.tail(20).max()
    price_new_high = close.iloc[-1] >= price_20d_high * 0.98
    macd_divergence = price_new_high and float(macd.iloc[-1]) < float(macd_20d_high) * 0.90
    macd_score = 12.0 if macd_divergence else 0.0
    if macd_divergence:
        reasons.append("MACD顶背离")

    # C1c: 连续3日不创新高且低点下移 (8%)
    if n >= 5:
        last_3_highs = [float(high.iloc[-(i+1)]) for i in range(3)]
        last_3_lows = [float(low.iloc[-(i+1)]) for i in range(3)]
        no_new_high = all(last_3_highs[i] <= last_3_highs[0] * 1.005 for i in range(1, 3))
        lower_lows = all(last_3_lows[i] <= last_3_lows[i-1] * 1.01 for i in range(1, 3))
        if no_new_high and lower_lows:
            structure_score = 8.0
            reasons.append("高点不创新高+低点下移")
        elif no_new_high:
            structure_score = 4.0
        else:
            structure_score = 0.0
    else:
        structure_score = 0.0

    tech_deterioration = (ma20_score + macd_score + structure_score) / 0.35

    # ==== C2: 量价背离 (30%) ====
    # C2a: 放量滞涨 — 量>1.5倍均量 但涨幅<1% (15%)
    if n >= 20:
        today_vol = float(vol.iloc[-1])
        avg_vol = float(vol.tail(20).mean())
        today_ret = float(close.iloc[-1] / close.iloc[-2] - 1) if n >= 2 else 0
        if today_vol > avg_vol * 1.5 and abs(today_ret) < 0.01:
            vol_stag_score = 15.0
            reasons.append("放量滞涨")
        elif today_vol > avg_vol * 1.5 and today_ret < -0.02:
            vol_stag_score = 12.0  # 放量下跌
            reasons.append("放量下跌")
        else:
            vol_stag_score = 0.0
    else:
        vol_stag_score = 0.0

    # C2b: 反弹缩量 (8%)
    if n >= 5:
        last_ret = float(close.iloc[-1] / close.iloc[-2] - 1) if n >= 2 else 0
        if last_ret > 0:  # 今天是涨的
            today_vol = float(vol.iloc[-1])
            avg_vol_5 = float(vol.tail(5).mean())
            if today_vol < avg_vol_5 * 0.6:
                vol_shrink_rebound_score = 8.0
                reasons.append("反弹缩量")
            else:
                vol_shrink_rebound_score = 0.0
        else:
            vol_shrink_rebound_score = 0.0
    else:
        vol_shrink_rebound_score = 0.0

    # C2c: 高位长上影 (7%)
    if n >= 2:
        o, c, h, l = (
            float(daily_df["open"].iloc[-1]) if "open" in daily_df.columns else close.iloc[-1],
            float(close.iloc[-1]),
            float(high.iloc[-1]),
            float(low.iloc[-1]),
        )
        body = abs(c - o)
        upper_shadow = h - max(c, o)
        if body > 0 and upper_shadow > body * 2:
            today_vol = float(vol.iloc[-1])
            avg_vol_20 = float(vol.tail(20).mean()) if n >= 20 else today_vol
            if today_vol > avg_vol_20:
                shadow_score = 7.0
                reasons.append("高位长上影+放量")
            else:
                shadow_score = 3.0
        else:
            shadow_score = 0.0
    else:
        shadow_score = 0.0

    volume_divergence = (vol_stag_score + vol_shrink_rebound_score + shadow_score) / 0.30

    # ==== C3: 资金出逃 (20%) ====
    # C3a: 连跌放量 — 近5日有3天以上跌且放量 (12%)
    if n >= 5:
        down_vol_days = 0
        for i in range(5):
            idx = -(i+1)
            if idx - 1 >= -n:
                ret_i = float(close.iloc[idx] / close.iloc[idx-1] - 1)
                vol_i = float(vol.iloc[idx])
                avg_vol = float(vol.tail(20).mean()) if n >= 20 else vol_i
                if ret_i < 0 and vol_i > avg_vol:
                    down_vol_days += 1
        outflow_score = min(12, down_vol_days * 4)
    else:
        outflow_score = 0.0
    if outflow_score >= 8:
        reasons.append("连续放量下跌")

    # C3b: 缩量阴跌 (8%)
    if n >= 5:
        down_days = sum(1 for i in range(5) if float(close.iloc[-(i+1)]) < float(close.iloc[-(i+2)]))
        if down_days >= 4:
            stealth_score = 8.0
            reasons.append("缩量阴跌")
        else:
            stealth_score = 0.0
    else:
        stealth_score = 0.0

    capital_exodus = (outflow_score + stealth_score) / 0.20

    # ==== C4: 结构破坏 (15%) ====
    # C4a: 单日跌幅>7%且放量 (8%)
    if n >= 2:
        today_ret = float(close.iloc[-1] / close.iloc[-2] - 1)
        today_vol = float(vol.iloc[-1])
        avg_vol_20 = float(vol.tail(20).mean()) if n >= 20 else today_vol
        if today_ret < -0.07 and today_vol > avg_vol_20 * 1.5:
            crash_score = 8.0
            reasons.append("暴跌>7%+放量")
        elif today_ret < -0.05:
            crash_score = 4.0
        else:
            crash_score = 0.0
    else:
        crash_score = 0.0

    # C4b: 跌破60日均线 (7%)
    ma60 = close.rolling(60).mean()
    if n >= 60:
        below_ma60 = float(close.iloc[-1]) < float(ma60.iloc[-1])
        if below_ma60:
            ma60_score_exit = 7.0
            reasons.append("跌破60日均线")
        else:
            ma60_score_exit = 0.0
    else:
        ma60_score_exit = 0.0

    structure_breakdown = (crash_score + ma60_score_exit) / 0.15

    # ==== 综合 ====
    total = (tech_deterioration * 0.35 + volume_divergence * 0.30 +
             capital_exodus * 0.20 + structure_breakdown * 0.15)
    total = min(100, max(0, total))

    # 定级 — adjustable thresholds
    thr = exit_thresholds or {"yellow": 40, "orange": 60, "red": 80}
    if total >= thr["red"]:
        level, action = "red", "清仓离场"
    elif total >= thr["orange"]:
        level, action = "orange", "减仓1/3~1/2"
    elif total >= thr["yellow"]:
        level, action = "yellow", "标记关注，暂不操作"
    else:
        level, action = "normal", "无操作"

    # ── Minimum holding gate ──
    # Within min_holding, only catastrophic (red) exits are allowed.
    # Sub-red signals are suppressed to prevent friction from eating alpha.
    if days_held > 0 and min_holding > 0 and days_held < min_holding:
        if level != "red":
            # Suppress non-catastrophic exits during minimum holding period
            tolerance_map = {
                "strict": 0.3,    # trend: suppress firmly
                "normal": 0.5,    # rotation: moderate suppression
                "lenient": 0.7,   # chaos: light suppression (let structure play out)
            }
            tolerance = tolerance_map.get(exit_tolerance, 0.5)
            remaining_days = min_holding - days_held
            # Scale exit score down based on remaining days and tolerance
            scaled_score = total * (1.0 - tolerance * min(1.0, remaining_days / min_holding))
            if scaled_score < thr["orange"]:
                level = "normal"
                action = f"持有(最短持有期: {min_holding}d, 已持{days_held}d)"
            elif scaled_score < thr["red"]:
                level = "yellow"
                action = f"关注(最短持有期剩余{remaining_days}d)"
            else:
                level = "orange"
                action = f"减仓(接近最短持有期结束)"

    return ExitSignal(
        stock_code="", stock_name="",
        exit_score=round(total, 1),
        level=level,
        action=action,
        reasons=reasons,
        tech_deterioration=round(tech_deterioration, 1),
        volume_divergence=round(volume_divergence, 1),
        capital_exodus=round(capital_exodus, 1),
        structure_breakdown=round(structure_breakdown, 1),
    )


# ============================================================
# 选股编排
# ============================================================

def select_stocks(
    daily_data: dict[str, pd.DataFrame],
    stock_info: dict[str, str],
    industry_map: dict[str, str],
    top_industries: list[str],
    dates: list[pd.Timestamp],
    industry_momentum: dict[str, pd.Series] | None = None,
    top_n: int = 20,
    model_a_threshold: float = 60.0,
    model_b_threshold: float = 55.0,
    max_per_industry: int = 0,
    regime: str = "range",
) -> SelectionReport:
    """
    在指定行业内选股。根据市场状态自动调节参数。

    参数:
        regime: "trend" / "range" / "down"
          trend → 低阈值+集中持仓（追涨）
          range → 常规阈值+行业分散（当前行为）
          down  → 高阈值+精选（防守）
    """
    if not dates:
        return SelectionReport(date="", top_industries=[], buy_candidates=[], exit_warnings=[], summary="")

    latest = dates[-1]

    # ================================================================
    # Regime-based parameter adjustment
    # ================================================================
    if regime == "trend":
        # 趋势市: 集中持仓，低阈值追强势股
        top_n = min(top_n, 10)
        max_per_industry = 0  # 不限制行业集中度
        model_a_threshold -= 5  # 趋势确认，适度放宽
        model_b_threshold -= 5
    elif regime == "down":
        # 下跌市: 精选防守，高阈值
        top_n = min(top_n, 8)
        max_per_industry = max(max_per_industry, 3) if max_per_industry > 0 else 3
        model_a_threshold += 8
        model_b_threshold += 8

    # 波动率风控: 高波动环境自动提高阈值（叠加在regime调整之上）
    risk_level, vol_ann, max_dd = _get_market_risk_level(dates)
    if risk_level == "stress":
        model_a_threshold += 6
        model_b_threshold += 6
    elif risk_level == "elevated":
        model_a_threshold += 3
        model_b_threshold += 3

    # ── State Center Override: 退出系统 + Regime 反馈 ──
    try:
        from src.state_manager import get_state
        sm = get_state()
        risk_mode = sm.get("risk", "mode")
        pos_override = sm.get("risk", "position_override")
        exposure_scale = sm.get("risk", "exposure_scale") or 1.0
        theme_health = sm.get("theme", "health_score") or 0
        regime_info = sm.get("risk", "regime_detail") or {}
        warnings = sm.get("risk", "warnings") or []

        # ── Regime modulation: single-axis morphing (replaces hard if/else) ──
        trendiness_score = regime_info.get("trendiness_score", 0.5)
        drift_vel = regime_info.get("drift_velocity", 0.0)
        drift_dir = regime_info.get("drift_direction", "stable")
        drift_conf = regime_info.get("drift_confidence", "low")

        regime_mod = compute_regime_modulation(
            trendiness=trendiness_score,
            drift_velocity=drift_vel,
            drift_direction=drift_dir,
            drift_confidence=drift_conf,
        )
        blend = regime_mod["blend_factor"]
        rlabel = regime_mod["regime_label"]

        # Blend-based morphing: continuous threshold/top_n/exposure adjustment
        model_a_threshold += int(12 * (1 - blend))
        model_b_threshold += int(12 * (1 - blend))
        top_n = max(int(top_n * (0.25 + 0.75 * blend)), 3)
        if max_per_industry > 0:
            max_per_industry = max(int(max_per_industry * (0.4 + 0.6 * blend)), 2)
        else:
            max_per_industry = max(int(5 * (0.4 + 0.6 * blend)), 2)
        logger.info(
            f"REGIME [{rlabel}] blend={blend:.2f} eff_t={regime_mod['effective_trendiness']:.3f} "
            f"top_n={top_n} A_thr={model_a_threshold:.0f} B_thr={model_b_threshold:.0f}"
        )

        # ── Risk mode override ──
        if risk_mode == "emergency":
            top_n = min(top_n, 5)
            model_a_threshold += 10
            model_b_threshold += 10
            logger.warning(f"STATE OVERRIDE [emergency]: top_n={top_n} A_thr={model_a_threshold:.0f}")
        elif risk_mode == "defensive":
            top_n = min(top_n, 8)
            model_a_threshold += 5
            model_b_threshold += 5
            logger.info(f"STATE OVERRIDE [defensive]: top_n={top_n} A_thr={model_a_threshold:.0f}")
        elif risk_mode == "cautious":
            model_a_threshold += 2
            model_b_threshold += 2
            logger.info(f"STATE OVERRIDE [cautious]: A_thr={model_a_threshold:.0f}")

        if theme_health < 0.40:
            max_per_industry = max(max_per_industry, 3) if max_per_industry > 0 else 3
            logger.warning(f"STATE OVERRIDE [low theme health={theme_health:.0%}]")

        has_leader_exhaustion = sm.get("theme", "leader_exhaustion") or {}
        if has_leader_exhaustion.get("any_red"):
            model_a_threshold += 3
            model_b_threshold += 3

        if pos_override is not None:
            logger.info(f"STATE OVERRIDE [position]: {pos_override:.0%} cap")

        # ── Risk Budget: 读取约束 ──
        risk_budget = {}
        try:
            risk_budget = sm.get_risk_budget()
            if risk_budget.get("enabled"):
                max_single = risk_budget.get("max_single_position", 0.08)
                logger.info(f"RISK_BUDGET: single<={max_single:.0%} "
                           f"cluster<={risk_budget.get('max_cluster_weight',0.25):.0%} "
                           f"theme<={risk_budget.get('max_theme_exposure',0.50):.0%}")
        except Exception:
            pass
    except Exception:
        pass

    if risk_level != "normal" or regime != "range":
        logger.info(
            f"Regime: {regime} | Risk: {risk_level} (vol={vol_ann:.1%}) → "
            f"A_thresh={model_a_threshold:.0f} B_thresh={model_b_threshold:.0f} "
            f"top_n={top_n} max/ind={max_per_industry}"
        )

    # 过滤: top_industries 为空或含 "*" 时全市场扫描
    if not top_industries or "*" in top_industries:
        focus_codes = set(daily_data.keys())
        logger.info(f"Selecting from {len(focus_codes)} stocks (full market, no industry filter)")
    else:
        focus_codes = {c for c, ind in industry_map.items() if ind in top_industries}
        focus_codes = {c for c in focus_codes if c in daily_data}
        logger.info(f"Selecting from {len(focus_codes)} stocks in {len(top_industries)} industries")

    candidates = []

    for code in sorted(focus_codes):
        df = daily_data[code]
        if df.empty or "close" not in df.columns:
            continue
        if latest not in df.index:
            continue

        df_latest = df.loc[:latest]

        # 行业收益率序列
        ind = industry_map.get(code, "")
        ind_ret = industry_momentum.get(ind) if industry_momentum else None

        # State classification
        model_type = classify_state(code, df_latest, ind_ret)

        # Score
        if model_type == "trend":
            score, details = score_trend_continuation(df_latest, regime_mod=regime_mod)
            threshold = model_a_threshold
        else:
            score, details = score_bottom_reversal(df_latest, regime_mod=regime_mod)
            threshold = model_b_threshold

        # ── Policy Inertia: boundary-aware persistence bonus ──
        inertia_bonus = 0.0
        try:
            from src.state_manager import get_state as _get_sm
            _sm = _get_sm()
            persistence_days = _sm.get_persistence_days(code)
            if persistence_days > 0:
                inertia_bonus = compute_policy_inertia(
                    score, threshold, persistence_days=persistence_days
                )
                if inertia_bonus > 0:
                    score += inertia_bonus
        except Exception:
            pass

        if score >= threshold:
            name = stock_info.get(code, "")
            candidates.append(StockSignal(
                stock_code=code,
                stock_name=name,
                industry=ind,
                model_type=model_type,
                total_score=round(score, 1),
                rank=0,
                entry_ready=True,
                trend_quality=details.get("trend_quality", 0),
                volume_price=details.get("volume_price", details.get("volume_breakout", 0)),
                capital_flow=details.get("capital_flow", details.get("capital_confirmation", 0)),
                strength_quality=details.get("strength_quality", 0),
                bottom_structure=details.get("bottom_structure", 0),
            ))

    # 排序
    candidates.sort(key=lambda x: x.total_score, reverse=True)

    # 跨行业分散: 每行业最多 max_per_industry 只
    if max_per_industry > 0:
        diversified = []
        ind_counts: dict[str, int] = {}
        for c in candidates:
            if ind_counts.get(c.industry, 0) < max_per_industry:
                diversified.append(c)
                ind_counts[c.industry] = ind_counts.get(c.industry, 0) + 1
                if len(diversified) >= top_n:
                    break
        candidates = diversified

    for i, c in enumerate(candidates[:top_n]):
        c.rank = i + 1

    # ── Update candidate persistence for tomorrow's inertia ──
    try:
        from src.state_manager import get_state as _get_sm
        _sm = _get_sm()
        top_codes = [c.stock_code for c in candidates[:top_n]]
        _sm.update_candidate_persistence(top_codes)
    except Exception:
        pass

    report = SelectionReport(
        date=latest.strftime("%Y-%m-%d"),
        top_industries=top_industries,
        buy_candidates=candidates[:top_n],
        exit_warnings=[],
        summary=f"Top {len(top_industries)} industries, {len(candidates)} candidates >= threshold",
    )
    return report


# ============================================================
# 持仓监控
# ============================================================

def check_positions(
    positions: dict[str, dict],
    daily_data: dict[str, pd.DataFrame],
    stock_info: dict[str, str],
    holding_info: dict[str, dict] | None = None,
) -> list[ExitSignal]:
    """
    检查所有持仓是否需要出逃。

    参数:
        positions: {code: {"cost": float, "shares": int, "buy_date": str}}
        holding_info: {code: {days_held, min_holding, exit_tolerance}}
    """
    holding_info = holding_info or {}
    warnings = []
    for code, pos in positions.items():
        if code not in daily_data:
            warnings.append(ExitSignal(
                stock_code=code, stock_name=stock_info.get(code, ""),
                exit_score=100, level="red", action="无法评估(缺失数据)",
                reasons=["无日线数据"],
            ))
            continue

        df = daily_data[code]
        entry_cost = pos.get("cost", None)

        hi = holding_info.get(code, {})
        et = hi.get("exit_thresholds", None)
        signal = score_exit_risk(
            df,
            entry_cost,
            days_held=hi.get("days_held", 0),
            min_holding=hi.get("min_holding", 0),
            exit_tolerance=hi.get("exit_tolerance", "normal"),
            exit_thresholds=et,
        )
        signal.stock_code = code
        signal.stock_name = stock_info.get(code, "")

        if signal.level != "normal":
            warnings.append(signal)

    warnings.sort(key=lambda x: x.exit_score, reverse=True)
    return warnings


# ============================================================
# 持久化
# ============================================================

def save_selection_report(report: SelectionReport, output_dir: Path | None = None):
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR / "selections"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"selection_{report.date}.json"

    data = {
        "date": report.date,
        "top_industries": report.top_industries,
        "summary": report.summary,
        "buy_candidates": [asdict(c) for c in report.buy_candidates],
        "exit_warnings": [asdict(w) for w in report.exit_warnings],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Selection report saved: {path}")
    return path


def format_selection_report(report: SelectionReport) -> str:
    lines = []
    lines.append("=" * 70)
    lines.append(f"  Stock Selection Report  |  {report.date}")
    lines.append(f"  Focus Industries: {', '.join(report.top_industries[:5])}")
    lines.append("=" * 70)

    if report.buy_candidates:
        lines.append(f"  {'#':<3} {'Code':<8} {'Name':<10} {'Ind':<12} {'Model':<8} {'Score':>6}")
        lines.append("  " + "-" * 55)
        for c in report.buy_candidates[:20]:
            lines.append(
                f"  {c.rank:<3} {c.stock_code:<8} {c.stock_name:<10} "
                f"{c.industry:<12} {c.model_type:<8} {c.total_score:>6.1f}"
            )
    else:
        lines.append("  No candidates above threshold.")

    if report.exit_warnings:
        lines.append("\n  --- Exit Warnings ---")
        for w in report.exit_warnings:
            lines.append(f"  [{w.level.upper()}] {w.stock_code} {w.stock_name}: {', '.join(w.reasons)}")

    lines.append("=" * 70)
    return "\n".join(lines)


# ============================================================
# 4.x 选股漏斗 — 全链路自动压缩
# ============================================================

def run_selection_funnel(
    daily_data: dict[str, pd.DataFrame],
    stock_info: dict[str, str],
    industry_map: dict[str, str],
    top_n: int = 30,
    model_a_threshold: float = 55.0,
    model_b_threshold: float = 50.0,
    max_per_industry: int = 5,
) -> dict:
    """
    选股漏斗：全市 → 主线匹配 → 子方向分散 → alpha排序 → ≤30候选

    5000只 → AI产业链 → 子行业分散 → 龙头/跟风识别 → 多因子打分 → watchlist

    Returns:
        {"candidates": [...], "funnel_stats": {...}, "watchlist_path": str}
    """
    from collections import Counter
    from pathlib import Path
    import json

    ROOT = Path(__file__).parent.parent
    today_str = pd.Timestamp.now().strftime("%Y-%m-%d")

    # ── 读取系统状态调整参数 ──
    try:
        from src.state_manager import get_state
        sm = get_state()
        regime_info = sm.get("regime_state") or {}
        risk_mode = sm.get("risk", "mode")
        budget = sm.get_risk_budget() if hasattr(sm, "get_risk_budget") else {}
    except Exception:
        regime_info, risk_mode, budget = {}, "normal", {}

    regime = regime_info.get("regime", "rotation")

    # ── Regime modulation: single-axis morphing ──
    trendiness_score = regime_info.get("trendiness_score", 0.5)
    drift_vel = regime_info.get("drift_velocity", 0.0)
    drift_dir = regime_info.get("drift_direction", "stable")
    drift_conf = regime_info.get("drift_confidence", "low")

    regime_mod = compute_regime_modulation(
        trendiness=trendiness_score,
        drift_velocity=drift_vel,
        drift_direction=drift_dir,
        drift_confidence=drift_conf,
    )
    blend = regime_mod["blend_factor"]
    rlabel = regime_mod["regime_label"]

    # Blend-based morphing
    model_a_threshold += int(10 * (1 - blend))
    model_b_threshold += int(10 * (1 - blend))
    top_n = max(int(top_n * (0.3 + 0.7 * blend)), 8)

    logger.info(
        f"Funnel: regime={rlabel} blend={blend:.2f} eff_t={regime_mod['effective_trendiness']:.3f} "
        f"top_n={top_n} A_thr={model_a_threshold:.0f} B_thr={model_b_threshold:.0f}"
    )

    if risk_mode == "emergency":
        top_n = min(top_n, 10)
        model_a_threshold += 8
    elif risk_mode == "defensive":
        top_n = min(top_n, 15)
        model_a_threshold += 3

    logger.info(
        f"Funnel: regime={regime} risk={risk_mode} top_n={top_n} "
        f"A_thr={model_a_threshold:.0f} B_thr={model_b_threshold:.0f}"
    )

    # ── Layer 1: 行业过滤 — 默认全市场扫描，有行业排名时过滤 ──
    # 可通过 --industries 指定行业，否则全市场
    top_industries = set()
    try:
        from pathlib import Path as _P
        ranking_dir = _P(__file__).parent.parent / "output" / "industry"
        if ranking_dir.exists():
            files = sorted(ranking_dir.glob("ranking_*.json"))
            if files:
                import json as _j
                data = _j.loads(files[-1].read_text(encoding="utf-8"))
                top5 = data.get("top_industries", [])
                if isinstance(top5, list) and top5 and isinstance(top5[0], dict):
                    top_industries = {item["industry"] for item in top5[:5]}
                elif isinstance(top5, list):
                    top_industries = set(top5[:5])
    except Exception:
        pass
    if not top_industries:
        # Full market scan — align with research backtest universe
        focus_codes = list(daily_data.keys())
        logger.info(f"Layer1 [full market]: {len(focus_codes)} stocks (no industry filter)")
    else:
        focus_codes = [c for c, ind in industry_map.items()
                       if ind in top_industries and c in daily_data]
        logger.info(f"Layer1 [industry filter]: {len(focus_codes)} stocks in "
                    f"top industries: {top_industries}")

    # ── Layer 2~4: 行业分散 + 多因子打分 + 排序 ──
    dates = sorted({d for df in daily_data.values()
                    for d in df.index if df is not None and not df.empty})
    if not dates:
        return {"candidates": [], "funnel_stats": {}, "watchlist_path": ""}

    latest = max(dates)

    candidates = []
    for code in focus_codes:
        df = daily_data[code]
        if df is None or df.empty:
            continue

        df_latest = df.loc[:latest]
        ind = industry_map.get(code, "")

        model_type = classify_state(code, df_latest, None)
        if model_type == "trend":
            score, details = score_trend_continuation(df_latest, regime_mod=regime_mod)
            threshold = model_a_threshold
        else:
            score, details = score_bottom_reversal(df_latest, regime_mod=regime_mod)
            threshold = model_b_threshold

        # ── Policy Inertia ──
        try:
            from src.state_manager import get_state as _get_sm2
            _sm2 = _get_sm2()
            persistence_days = _sm2.get_persistence_days(code)
            if persistence_days > 0:
                inertia_bonus = compute_policy_inertia(
                    score, threshold, persistence_days=persistence_days
                )
                if inertia_bonus > 0:
                    score += inertia_bonus
        except Exception:
            pass

        if score >= threshold:
            name = stock_info.get(code, code)
            candidates.append({
                "code": code,
                "name": name,
                "industry": ind,
                "model": model_type,
                "score": round(score, 1),
                "trend_quality": details.get("trend_quality", 0),
                "volume_price": details.get("volume_price",
                              details.get("volume_breakout", 0)),
            })

    # ── Sort by score ──
    candidates.sort(key=lambda x: x["score"], reverse=True)
    logger.info(f"Layer2~4 [scored]: {len(candidates)} above threshold")

    # ── Layer 5: 行业分散 → top_n ──
    final = []
    ind_counts: dict[str, int] = Counter()
    for c in candidates:
        if ind_counts.get(c["industry"], 0) < max_per_industry:
            c["rank"] = len(final) + 1
            final.append(c)
            ind_counts[c["industry"]] = ind_counts.get(c["industry"], 0) + 1
            if len(final) >= top_n:
                break

    logger.info(f"Layer5 [diversified]: {len(final)} candidates (max {max_per_industry}/industry)")

    # ── 统计 ──
    ind_dist = Counter(c["industry"] for c in final)
    model_dist = Counter(c["model"] for c in final)
    avg_score = sum(c["score"] for c in final) / len(final) if final else 0

    funnel_stats = {
        "input_count": len(focus_codes),
        "scored_count": len(candidates),
        "output_count": len(final),
        "threshold_a": model_a_threshold,
        "threshold_b": model_b_threshold,
        "avg_score": round(avg_score, 1),
        "industry_distribution": dict(ind_dist.most_common()),
        "model_distribution": dict(model_dist.most_common()),
        "regime": regime,
        "risk_mode": risk_mode,
    }

    # ── 写入 watchlist_auto.txt ──
    wl_path = ROOT / "data" / "watchlist_auto.txt"
    wl_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Auto-generated watchlist — {today_str}",
        f"# Funnel: {funnel_stats['input_count']} → {funnel_stats['scored_count']} → "
        f"{funnel_stats['output_count']} (regime={regime} risk={risk_mode})",
        "",
    ]
    for c in final:
        lines.append(
            f"{c['code']} {c['name']:<8s} "
            f"#{c['rank']:<2} {c['industry']:<8s} "
            f"{c['model']:<8s} score={c['score']}"
        )
    wl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Watchlist written: {wl_path} ({len(final)} stocks)")

    # ── Update candidate persistence ──
    try:
        from src.state_manager import get_state as _get_sm3
        _sm3 = _get_sm3()
        top_codes = [c["code"] for c in final]
        _sm3.update_candidate_persistence(top_codes)
    except Exception:
        pass

    return {
        "candidates": final,
        "funnel_stats": funnel_stats,
        "watchlist_path": str(wl_path),
    }

