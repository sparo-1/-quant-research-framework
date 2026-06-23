"""
市场择时模块 — 四维评分 + 仓位建议

用法:
  from src.market_timing import compute_market_timing, MarketTimingResult
  result = compute_market_timing(daily_data, index_df=...)
  print(f"仓位建议: {result.position_label} ({result.position_pct:.0%})")
"""

from dataclasses import dataclass, asdict, field
from pathlib import Path
import json

import numpy as np
import pandas as pd
from loguru import logger

from src.config import MARKET_TIMING, DATA_DIR


# ============================================================
# Result type
# ============================================================

@dataclass
class MarketTimingResult:
    date: str
    composite_score: float             # 0-100
    position_label: str                # "重仓" / "半仓" / "轻仓"
    position_pct: float                # e.g. 0.30, 0.50, 0.80
    trend_strength: float              # 0-40
    volume_analysis: float             # 0-25
    market_breadth: float              # 0-20
    volatility_risk: float             # 0-15
    sub_breakdown: dict = field(default_factory=dict)
    risk_warnings: list[str] = field(default_factory=list)
    market_regime: str = ""


# ============================================================
# Loaders
# ============================================================

def _load_csi500() -> pd.DataFrame | None:
    """加载中证500指数日线（支持三种存储路径）"""
    daily_dir = DATA_DIR / "daily"

    # 1. 新缓存: CacheManager 子目录 (idx_000905/idx_000905_*.parquet)
    from src.cache_manager import CacheManager
    cm = CacheManager(DATA_DIR)
    df = cm.read_daily("idx_000905")
    if df is not None and not df.empty:
        return df.sort_index()

    # 2. Flat parquet (旧版)
    for name in ["idx_000905_daily.parquet", "000905_daily.parquet"]:
        p = daily_dir / name
        if p.exists():
            df = pd.read_parquet(p)
            if not df.empty:
                return df.sort_index()

    return None


def _load_major_indices() -> dict[str, pd.DataFrame]:
    """加载三大盘指数（上证/深证/创业板），用于趋势增强"""
    result = {}
    for code in ["000001", "399001", "399006"]:
        p = DATA_DIR / "daily" / f"idx_{code}_daily.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            if not df.empty:
                result[code] = df.sort_index()
    return result


# ============================================================
# Trend Strength Score (0-40)
# ============================================================

def _trend_strength_score(index_close: pd.Series) -> tuple[float, dict]:
    """多时间框架均线评估"""
    if len(index_close) < 60:
        return 20.0, {}

    close = index_close.astype(float)
    ma5 = close.rolling(5).mean()
    ma10 = close.rolling(10).mean()
    ma20 = close.rolling(20).mean()
    ma60 = close.rolling(60).mean()

    latest = close.iloc[-1]

    def clamp(v, lo, hi):
        return max(lo, min(hi, v))

    # Price vs MA20
    pct_20 = (latest / ma20.iloc[-1] - 1) * 100 if pd.notna(ma20.iloc[-1]) else 0
    s1 = clamp(pct_20 * 2, -10, 10)   # ±5% range → ±10

    # Price vs MA60
    pct_60 = (latest / ma60.iloc[-1] - 1) * 100 if pd.notna(ma60.iloc[-1]) else 0
    s2 = clamp(pct_60 * 2, -8, 8)

    # MA5 vs MA20
    r53 = (ma5.iloc[-1] / ma20.iloc[-1] - 1) * 100 if pd.notna(ma5.iloc[-1]) else 0
    s3 = clamp(r53 * 3, -7, 7)

    # MA10 vs MA20
    r103 = (ma10.iloc[-1] / ma20.iloc[-1] - 1) * 100 if pd.notna(ma10.iloc[-1]) else 0
    s4 = clamp(r103 * 3, -5, 5)

    # MA20 slope (5-day lookback)
    if len(ma20) >= 5 and pd.notna(ma20.iloc[-5]):
        ma20_slope = (ma20.iloc[-1] / ma20.iloc[-5] - 1) * 100
        s5 = clamp(ma20_slope * 3, -5, 5)
    else:
        s5 = 0

    # MA60 slope (10-day lookback)
    if len(ma60) >= 10 and pd.notna(ma60.iloc[-10]):
        ma60_slope = (ma60.iloc[-1] / ma60.iloc[-10] - 1) * 100
        s6 = clamp(ma60_slope * 3, -5, 5)
    else:
        s6 = 0

    sub = {
        "price_vs_ma20": round(s1, 1),
        "price_vs_ma60": round(s2, 1),
        "ma5_vs_ma20": round(s3, 1),
        "ma10_vs_ma20": round(s4, 1),
        "ma20_slope": round(s5, 1),
        "ma60_slope": round(s6, 1),
    }
    total = max(0, s1 + s2 + s3 + s4 + s5 + s6)
    return min(40, total), sub


# ============================================================
# Volume Analysis Score (0-25)
# ============================================================

def _volume_analysis_score(index_df: pd.DataFrame) -> tuple[float, dict]:
    """量价关系分析，检测放量下跌/缩量下跌等模式"""
    if len(index_df) < 30 or "volume" not in index_df.columns:
        return 12.5, {}

    vol = index_df["volume"].astype(float).tail(30)
    close = index_df["close"].astype(float).tail(30)
    rets = close.pct_change().dropna()

    # 1. Volume ratio: latest vs 20-day avg (max 5)
    vol_20_avg = vol.iloc[:-1].tail(20).mean()
    if vol_20_avg > 0:
        vol_ratio = vol.iloc[-1] / vol_20_avg
    else:
        vol_ratio = 1.0
    s1 = min(5, max(0, vol_ratio / 3 * 5))

    # 2. Directional volume bias (max 10)
    vol_20 = vol.iloc[-21:-1]
    ret_20 = rets.tail(20)
    # align by position
    n = min(len(vol_20), len(ret_20))
    vol_20 = vol_20.iloc[-n:]
    ret_20 = ret_20.iloc[-n:]
    up_vol = vol_20[ret_20.values > 0].sum()
    dn_vol = vol_20[ret_20.values < 0].sum()
    if dn_vol > 0:
        bias = up_vol / dn_vol
    else:
        bias = 2.0
    if bias > 1.3:
        s2 = 10
    elif bias > 1.0:
        s2 = 7
    elif bias > 0.7:
        s2 = 5
    else:
        s2 = max(0, int(bias * 5))

    # 3. Volume trend: 5-day vs 20-day avg (max 5)
    vol_5_avg = vol.iloc[-6:-1].mean()
    if vol_20_avg > 0:
        s3 = min(5, max(0, (vol_5_avg / vol_20_avg) * 3))
    else:
        s3 = 2.5

    # 4. Climax detection (max 5) — today is outlier?
    if vol_ratio > 1.8:
        today_ret = rets.iloc[-1]
        avg_ret = rets.tail(20).std()
        if avg_ret > 0 and abs(today_ret) > 2 * avg_ret:
            if today_ret > 0:
                s4 = 5  # accumulation climax
            else:
                s4 = 0  # distribution climax → red flag
        else:
            s4 = 1
    elif vol_ratio > 1.3:
        s4 = 3
    else:
        s4 = 2.5

    sub = {
        "vol_vs_avg": round(s1, 1),
        "directional_bias": round(s2, 1),
        "vol_trend": round(s3, 1),
        "climax_detection": round(s4, 1),
    }
    total = s1 + s2 + s3 + s4
    return min(25, max(0, total)), sub


# ============================================================
# Market Breadth Score (0-20)
# ============================================================

def _market_breadth_score(daily_data: dict[str, pd.DataFrame]) -> tuple[float, dict]:
    """市场宽度：涨跌比、站上MA20比例、新高新低比"""
    if not daily_data or len(daily_data) < 50:
        return 10.0, {}  # insufficient data → neutral

    adv, dec = 0, 0
    above_ma20 = 0
    highs_20, lows_20 = 0, 0
    total = 0

    for df in daily_data.values():
        if df is None or df.empty or len(df) < 25:
            continue
        try:
            close = df["close"].astype(float)
            open_p = df["open"].astype(float)
            high = df["high"].astype(float)
            low = df["low"].astype(float)
        except KeyError:
            continue

        total += 1
        last_close = close.iloc[-1]

        # Advance/decline (close vs open today)
        if last_close > open_p.iloc[-1] * 1.001:
            adv += 1
        elif last_close < open_p.iloc[-1] * 0.999:
            dec += 1

        # Above 20-day MA
        ma20 = close.rolling(20).mean()
        if pd.notna(ma20.iloc[-1]) and last_close > ma20.iloc[-1]:
            above_ma20 += 1

        # 20-day highs vs lows
        h20 = high.tail(20).max()
        l20 = low.tail(20).min()
        if last_close >= h20 * 0.98:
            highs_20 += 1
        if last_close <= l20 * 1.02:
            lows_20 += 1

    if total == 0:
        return 10.0, {}

    # 1. Advance/decline ratio (max 8)
    if dec > 0:
        ad_ratio = adv / dec
    else:
        ad_ratio = 2.0 if adv > 0 else 1.0
    s1 = min(8, max(0, (ad_ratio - 0.5) * 4))

    # 2. % above MA20 (max 8)
    pct_above = above_ma20 / total
    if pct_above > 0.7:
        s2 = 8
    elif pct_above > 0.5:
        s2 = 7
    elif pct_above > 0.35:
        s2 = 5
    elif pct_above > 0.2:
        s2 = 3
    else:
        s2 = 1

    # 3. New highs vs lows (max 4)
    denom = max(1, highs_20 + lows_20)
    hl_ratio = (highs_20 - lows_20) / denom
    s3 = min(4, max(0, (hl_ratio + 0.5) * 4))

    sub = {
        "advance_decline": round(s1, 1),
        "pct_above_ma20": round(s2, 1),
        "new_highs_vs_lows": round(s3, 1),
        "total_stocks": total,
        "adv": adv,
        "dec": dec,
    }
    return min(20, max(0, s1 + s2 + s3)), sub


# ============================================================
# Volatility / Risk Score (0-15)
# ============================================================

def _volatility_risk_score(index_close: pd.Series) -> tuple[float, dict]:
    """波动率+回撤风险评分（高分=低风险）"""
    if len(index_close) < 25:
        return 7.5, {}

    close = index_close.astype(float).tail(25)
    rets = close.pct_change().dropna()
    if len(rets) < 5:
        return 7.5, {}

    # 1. Volatility regime (max 6)
    vol_ann = float(rets.std() * np.sqrt(252))
    if vol_ann < 0.18:
        s1 = 6
    elif vol_ann < 0.25:
        s1 = 4
    elif vol_ann < 0.32:
        s1 = 2
    else:
        s1 = 0

    # 2. Max drawdown (max 5)
    cum = (1 + rets).cumprod()
    running_max = cum.cummax()
    dd = (cum / running_max - 1).min()
    dd_pct = float(dd)
    if dd_pct > -0.03:
        s2 = 5
    elif dd_pct > -0.06:
        s2 = 3
    elif dd_pct > -0.10:
        s2 = 1
    else:
        s2 = 0

    # 3. Consecutive down days (max 4)
    consec = 0
    for i in range(len(close) - 1, 0, -1):
        if close.iloc[i] < close.iloc[i - 1]:
            consec += 1
        else:
            break
    if consec <= 1:
        s3 = 4
    elif consec <= 3:
        s3 = 2
    else:
        s3 = 0

    sub = {
        "vol_regime": s1,
        "vol_ann": round(vol_ann, 3),
        "max_drawdown": round(dd_pct, 3),
        "max_dd_score": s2,
        "consecutive_down": s3,
        "consec_days": consec,
    }
    return min(15, max(0, s1 + s2 + s3)), sub


# ============================================================
# Position & Warning Logic
# ============================================================

def _position_recommendation(
    total_score: float,
    sub_scores: dict,
    risk_warnings: list[str],
) -> tuple[str, float, list[str]]:
    """综合评分 → 仓位建议"""
    mapping = MARKET_TIMING["position_mapping"]
    caps = MARKET_TIMING["conservative_caps"]

    pct = 0.5
    label = "半仓"
    for threshold, lbl, val in mapping:
        if total_score >= threshold:
            label = lbl
            pct = val
            break

    # Conservative overrides
    trend_score = sub_scores.get("trend_strength", 20)
    vol_score = sub_scores.get("volatility_risk", 7)
    breadth_score = sub_scores.get("market_breadth", 10)

    if vol_score < 5:
        pct = min(pct, caps["high_vol_cap"])
        risk_warnings.append("高波动环境，强制降低仓位")
    if breadth_score < 5:
        pct = min(pct, caps["poor_breadth_cap"])
        risk_warnings.append("市场宽度不足，限制仓位")
    if trend_score < 8:
        risk_warnings.append("趋势严重走弱")
    if len(risk_warnings) >= 3:
        pct = max(0.1, pct - caps["panic_reduction"])

    return label, pct, risk_warnings


# ============================================================
# Main entry point
# ============================================================

def compute_market_timing(
    daily_data: dict[str, pd.DataFrame] | None = None,
    index_df: pd.DataFrame | None = None,
    dates: list[pd.Timestamp] | None = None,
) -> MarketTimingResult:
    """
    综合市场择时评估。

    Args:
        daily_data: 成分股日线 {code: DataFrame}，用于宽度计算
        index_df: 中证500指数日线，自动加载如果为None
        dates: 计算日期范围

    Returns:
        MarketTimingResult with composite score and position advice
    """
    if daily_data is None:
        daily_data = {}

    # Load CSI500 if not provided
    if index_df is None or index_df.empty:
        index_df = _load_csi500()
    if index_df is None or index_df.empty:
        logger.warning("CSI500数据不可用，择时分析无法进行")
        return MarketTimingResult(
            date="",
            composite_score=50,
            position_label="半仓",
            position_pct=0.50,
            trend_strength=15,
            volume_analysis=10,
            market_breadth=10,
            volatility_risk=5,
        )

    idx_close = index_df["close"]
    if dates is not None:
        idx_close = idx_close[idx_close.index.isin(dates)]

    today = str(idx_close.index[-1].date()) if hasattr(idx_close.index[-1], 'date') else str(idx_close.index[-1])[:10]
    risk_warnings = []

    # Compute four dimensions
    trend, trend_sub = _trend_strength_score(idx_close)
    volume, vol_sub = _volume_analysis_score(index_df)
    breadth, breadth_sub = _market_breadth_score(daily_data)
    vol_risk, risk_sub = _volatility_risk_score(idx_close)

    # Risk warnings from sub-scores
    if risk_sub.get("consec_days", 0) >= 3:
        risk_warnings.append(f"连续下跌{risk_sub['consec_days']}天")
    if risk_sub.get("vol_ann", 0) > 0.28:
        risk_warnings.append(f"年化波动率{risk_sub['vol_ann']:.0%}，处于高波动区间")
    if risk_sub.get("max_drawdown", 0) < -0.08:
        risk_warnings.append(f"20日最大回撤{risk_sub['max_drawdown']:.1%}")
    if vol_sub.get("climax_detection", 2.5) < 1.0:
        risk_warnings.append("检测到放量下跌异常信号")
    if breadth_sub.get("pct_above_ma20", 0) < 2:
        risk_warnings.append("站上20日均线的个股不足20%")

    composite = trend + volume + breadth + vol_risk

    # Detect market regime
    if trend > 28:
        regime = "trend"
    elif trend < 10:
        regime = "down"
    else:
        regime = "range"

    # Position recommendation
    sub_scores = {
        "trend_strength": trend,
        "volume_analysis": volume,
        "market_breadth": breadth,
        "volatility_risk": vol_risk,
    }
    label, pct, risk_warnings = _position_recommendation(
        composite, sub_scores, risk_warnings
    )

    return MarketTimingResult(
        date=today,
        composite_score=round(composite, 1),
        position_label=label,
        position_pct=round(pct, 2),
        trend_strength=round(trend, 1),
        volume_analysis=round(volume, 1),
        market_breadth=round(breadth, 1),
        volatility_risk=round(vol_risk, 1),
        sub_breakdown={
            "trend": trend_sub,
            "volume": vol_sub,
            "breadth": breadth_sub,
            "risk": risk_sub,
        },
        risk_warnings=risk_warnings,
        market_regime=regime,
    )


def save_timing_result(result: MarketTimingResult, output_dir: Path | None = None):
    """保存择时结果到JSON"""
    if output_dir is None:
        output_dir = Path(MARKET_TIMING["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"timing_{result.date}.json"
    path.write_text(
        json.dumps(asdict(result), ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    logger.info(f"择时结果已保存: {path}")
    return path
