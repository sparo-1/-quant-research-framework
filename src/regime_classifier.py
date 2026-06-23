"""
Regime Classifier — 5指标市场环境分类器

目的: 不是预测市场方向，而是判断"当前环境是否适合趋势策略"

5个指标 (全部从日线OHLCV计算):
  1. Breadth persistence  — 强势行业宽度持续性 (权重35%, 最核心)
  2. Leader persistence   — 龙头行业排名稳定性 (权重25%)
  3. Sector concentration  — Top3行业成交集中度 (权重15%)
  4. Breakout follow-through — 突破后延续性 (权重15%)
  5. Cross-sectional spread  — 强弱分化程度 (权重10%)

输出:
  trendiness_score ∈ [0, 1]
  regime: trend (>0.7) / rotation (0.4-0.7) / chaos (<0.4)
  exposure_scale: 1.0 / 0.5 / 0.2
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import datetime, timedelta
from loguru import logger

from src.data_fetcher import _load_cache, get_industry_mapping
from src.config import DAILY_DIR


@dataclass
class RegimeResult:
    date: str
    trendiness_score: float      # 0-1
    regime: str                   # trend / rotation / chaos
    exposure_scale: float         # 1.0 / 0.5 / 0.2
    indicators: dict              # 5个子指标
    interpretation: str
    drift_velocity: float = 0.0   # trendiness变化斜率（正=恢复中，负=恶化中）
    drift_direction: str = "stable"  # improving / recovering / stable / softening / deteriorating
    drift_confidence: str = "low"    # high / medium / low — 基于 R² + 样本量


class RegimeClassifier:
    """
    5指标市场环境分类器
    """

    def __init__(self):
        self.lookback_short = 5
        self.lookback_medium = 10
        self.lookback_long = 20
        self.calibrated = False
        self._p85 = 0.70  # top 15% = 趋势市（默认=旧绝对阈值）
        self._p35 = 0.40  # bottom 35% = 混沌市（默认=旧绝对阈值）

        # 尝试从 state.json 加载已校准的阈值
        try:
            from src.state_manager import get_state
            cal = get_state().get("regime_calibration", {})
            if cal.get("calibrated"):
                self._p85 = cal.get("p85", 0.70)
                self._p35 = cal.get("p35", 0.40)
                self.calibrated = True
        except Exception:
            pass

    def classify(self, daily_data: dict[str, pd.DataFrame],
                 industry_map: dict[str, str],
                 date: pd.Timestamp = None) -> RegimeResult:
        """
        输入: 日线数据 {code: DataFrame}, 行业映射 {code: industry}
        输出: RegimeResult
        """
        if not daily_data:
            return self._empty_result()

        if date is None:
            # Use latest common date
            dates = set()
            for df in daily_data.values():
                if df is not None and not df.empty:
                    dates.update(df.index)
            if not dates:
                return self._empty_result()
            date = max(dates)

        today = date.strftime("%Y-%m-%d") if hasattr(date, "strftime") else str(date)[:10]

        # 1. Breadth persistence (权重 35%)
        breadth = self._breadth_persistence(daily_data, industry_map, date)

        # 2. Leader persistence (权重 25%)
        leader = self._leader_persistence(daily_data, industry_map, date)

        # 3. Sector concentration (权重 15%)
        concentration = self._sector_concentration(daily_data, industry_map, date)

        # 4. Breakout follow-through (权重 15%)
        breakout = self._breakout_follow_through(daily_data, date)

        # 5. Cross-sectional dispersion (权重 10%)
        dispersion = self._cross_sectional_dispersion(daily_data, date)

        # Weighted score
        weights = {
            "breadth_persistence": 0.35,
            "leader_persistence": 0.25,
            "sector_concentration": 0.15,
            "breakout_follow": 0.15,
            "cross_dispersion": 0.10,
        }
        score = (
            breadth * weights["breadth_persistence"] +
            leader * weights["leader_persistence"] +
            concentration * weights["sector_concentration"] +
            breakout * weights["breakout_follow"] +
            dispersion * weights["cross_dispersion"]
        )
        score = round(min(max(score, 0.0), 1.0), 4)

        # Regime classification — 用百分位阈值（已校准）或绝对阈值（默认）
        top_threshold = getattr(self, '_p85', 0.70)
        bot_threshold = getattr(self, '_p35', 0.40)

        if score > top_threshold:
            regime = "趋势市"
            exposure = 1.0
            interp = f"趋势市(>{top_threshold:.2f}): 主线清晰, 强者恒强, 适合集中持仓"
        elif score > bot_threshold:
            regime = "轮动市"
            exposure = 0.50
            interp = f"轮动市({bot_threshold:.2f}-{top_threshold:.2f}): 方向不稳但局部有机会, 降低集中度"
        else:
            regime = "混沌市"
            exposure = 0.20
            interp = f"混沌市(<{bot_threshold:.2f}): 无主线无持续性, 大幅降仓或空仓"

        return RegimeResult(
            date=today,
            trendiness_score=score,
            regime=regime,
            exposure_scale=exposure,
            indicators={
                "breadth_persistence": round(breadth, 4),
                "leader_persistence": round(leader, 4),
                "sector_concentration": round(concentration, 4),
                "breakout_follow": round(breakout, 4),
                "cross_dispersion": round(dispersion, 4),
            },
            interpretation=interp,
        )

    # ── Indicator 1: Breadth Persistence ──────────────

    def _breadth_persistence(self, daily_data, industry_map, date):
        """
        强势行业中上涨家数占比是否持续 >60%
        趋势市: 强者持续强 → 高分
        混沌市: 今天强明天死 → 低分
        """
        if not industry_map:
            return 0.5

        # Group stocks by industry
        ind_stocks = {}
        for code, ind in industry_map.items():
            if code in daily_data:
                ind_stocks.setdefault(ind, []).append(code)

        # For each day in lookback, compute % of industries with breadth > 50%
        persistence_scores = []
        for offset in range(self.lookback_medium, 0, -1):
            d = date - pd.Timedelta(days=offset)
            strong_inds = 0
            total_inds = 0
            for ind, codes in ind_stocks.items():
                adv = 0
                total = 0
                for code in codes:
                    df = daily_data.get(code)
                    if df is None or df.empty:
                        continue
                    if "close" not in df.columns:
                        continue
                    if d not in df.index or len(df) < 2:
                        continue
                    idx = df.index.get_loc(d)
                    if idx < 1:
                        continue
                    total += 1
                    if df["close"].iloc[idx] > df["close"].iloc[idx - 1]:
                        adv += 1
                if total >= 3:
                    total_inds += 1
                    if adv / total > 0.50:
                        strong_inds += 1
            if total_inds > 0:
                persistence_scores.append(strong_inds / total_inds)

        if not persistence_scores:
            return 0.5

        # Score: average breadth + penalty for volatility
        avg_breadth = np.mean(persistence_scores)
        breadth_vol = np.std(persistence_scores) if len(persistence_scores) > 1 else 0
        # High + stable = good. High + volatile = bad (rotation)
        score = avg_breadth * (1 - breadth_vol * 2)
        return max(0, min(1, score))

    # ── Indicator 2: Leader Persistence ───────────────

    def _leader_persistence(self, daily_data, industry_map, date):
        """
        龙头行业排名稳定性
        趋势市: 龙头持续是龙头 → 高分
        混沌市: 龙头每天换 → 低分
        """
        if not industry_map or len(industry_map) < 5:
            return 0.5

        # For each week in lookback, get top-3 industries by average return
        top3_sets = []
        for offset in range(self.lookback_long, 0, -5):  # Every 5 days
            d = date - pd.Timedelta(days=offset)
            ind_rets = {}
            ind_counts = {}
            for code, ind in industry_map.items():
                df = daily_data.get(code)
                if df is None or df.empty or "close" not in df.columns:
                    continue
                if d not in df.index:
                    continue
                idx = df.index.get_loc(d)
                start_idx = max(0, idx - 5)
                if start_idx >= idx:
                    continue
                ret = float(df["close"].iloc[idx] / df["close"].iloc[start_idx] - 1)
                ind_rets[ind] = ind_rets.get(ind, 0) + ret
                ind_counts[ind] = ind_counts.get(ind, 0) + 1

            # Average return per industry
            ind_avg = {ind: ret / ind_counts[ind] for ind, ret in ind_rets.items()
                      if ind_counts.get(ind, 0) >= 3}
            if len(ind_avg) >= 5:
                top3 = set(sorted(ind_avg, key=ind_avg.get, reverse=True)[:3])
                top3_sets.append(top3)

        if len(top3_sets) < 2:
            return 0.5

        # Jaccard similarity between consecutive periods
        similarities = []
        for i in range(1, len(top3_sets)):
            prev = top3_sets[i - 1]
            curr = top3_sets[i]
            sim = len(prev & curr) / len(prev | curr) if prev | curr else 0
            similarities.append(sim)

        avg_sim = np.mean(similarities)
        return avg_sim

    # ── Indicator 3: Sector Concentration ─────────────

    def _sector_concentration(self, daily_data, industry_map, date):
        """
        Top3行业成交额占比
        趋势市: 资金集中 → 高分 (集中度高 = 主线被资金抱团)
        混沌市: 资金散乱 → 低分
        """
        if not industry_map:
            return 0.5

        ind_amount = {}
        for code, ind in industry_map.items():
            df = daily_data.get(code)
            if df is None or df.empty:
                continue
            if "amount" not in df.columns or date not in df.index:
                continue
            amt = float(df.loc[date, "amount"]) if date in df.index else 0
            if amt > 0:
                ind_amount[ind] = ind_amount.get(ind, 0) + amt

        if len(ind_amount) < 5:
            return 0.5

        total = sum(ind_amount.values())
        if total <= 0:
            return 0.5

        top3_share = sum(sorted(ind_amount.values(), reverse=True)[:3]) / total
        # Normalize: 30% concentration = 0.5, 60% = 1.0
        score = min(1.0, max(0.0, (top3_share - 0.20) / 0.40))
        return score

    # ── Indicator 4: Breakout Follow-through ──────────

    def _breakout_follow_through(self, daily_data, date):
        """
        突破后3日继续上涨的比例
        趋势市: breakout有延续性 → 高分
        混沌市: 全是假突破 → 低分
        """
        # Find stocks that broke 20d high 3 days ago
        follow_throughs = []
        for code, df in daily_data.items():
            if df is None or df.empty or "close" not in df.columns:
                continue
            if len(df) < 25:
                continue
            # Look at 3 days ago
            signal_date = date - pd.Timedelta(days=3)
            if signal_date not in df.index or date not in df.index:
                continue
            idx = df.index.get_loc(signal_date)
            if idx < 20:
                continue
            # Check if broke 20d high
            high20 = df["close"].iloc[idx-20:idx].max()
            breakout = df["close"].iloc[idx] >= high20 * 0.98
            if breakout:
                # Did it continue up?
                continue_up = df["close"].iloc[-1] > df["close"].iloc[idx]
                follow_throughs.append(1 if continue_up else 0)

        if len(follow_throughs) < 5:
            return 0.5

        ft_rate = sum(follow_throughs) / len(follow_throughs)
        # 50% follow-through = 0.5, 70% = 1.0
        score = min(1.0, max(0.0, (ft_rate - 0.30) / 0.40))
        return score

    # ── Indicator 5: Cross-sectional Dispersion ───────

    def _cross_sectional_dispersion(self, daily_data, date):
        """
        强股 vs 弱股收益差
        趋势市: 强弱分化明显 → 高分
        混沌市: 大家乱涨乱跌 → 低分
        """
        rets = []
        for code, df in daily_data.items():
            if df is None or df.empty or "close" not in df.columns:
                continue
            if len(df) < 6:
                continue
            if date not in df.index:
                continue
            idx = df.index.get_loc(date)
            if idx < 5:
                continue
            ret = float(df["close"].iloc[idx] / df["close"].iloc[idx-5] - 1)
            rets.append(ret)

        if len(rets) < 30:
            return 0.5

        rets = np.array(rets)
        top_decile = np.percentile(rets, 90)
        bot_decile = np.percentile(rets, 10)
        spread = top_decile - bot_decile

        # Normalize: 5% spread = 0.5, 10%+ spread = 1.0
        score = min(1.0, max(0.0, spread / 0.10))
        return score

    def _empty_result(self) -> RegimeResult:
        return RegimeResult(
            date=datetime.now().strftime("%Y-%m-%d"),
            trendiness_score=0.5,
            regime="unknown",
            exposure_scale=0.5,
            indicators={},
            interpretation="数据不足, 无法分类",
        )

    # ── Percentile Calibration ─────────────────────────

    def calibrate(self, daily_data: dict[str, pd.DataFrame],
                  industry_map: dict[str, str] = None,
                  sample_step: int = 10) -> dict:
        """
        用历史数据计算 trendiness 分布，返回百分位阈值。

        top 15% = 趋势市 / middle 50% = 轮动市 / bottom 35% = 混沌市

        返回: {p85, p35, n_samples, calibrated}
        """
        if not daily_data:
            return {"p85": 0.70, "p35": 0.40, "n_samples": 0, "calibrated": False}

        # 收集所有共同交易日
        all_dates = set()
        for df in daily_data.values():
            if df is not None and not df.empty:
                all_dates.update(df.index)
        dates = sorted(d for d in all_dates if d >= pd.Timestamp("2019-01-01"))
        sample_dates = dates[::sample_step]

        if len(sample_dates) < 10:
            return {"p85": 0.70, "p35": 0.40, "n_samples": len(sample_dates), "calibrated": False}

        scores = []
        for date in sample_dates:
            try:
                result = self.classify(daily_data, industry_map, date=date)
                scores.append(result.trendiness_score)
            except Exception:
                continue

        if len(scores) < 10:
            return {"p85": 0.70, "p35": 0.40, "n_samples": len(scores), "calibrated": False}

        scores_arr = np.array(scores)
        p85 = round(float(np.percentile(scores_arr, 85)), 4)
        p35 = round(float(np.percentile(scores_arr, 35)), 4)

        # 更新实例阈值
        self._p85 = p85
        self._p35 = p35
        self.calibrated = True

        logger.info(f"Percentile calibration: n={len(scores)} p85={p85:.4f} p35={p35:.4f} "
                    f"(old: 0.70/0.40)")

        return {"p85": p85, "p35": p35, "n_samples": len(scores), "calibrated": True}

    # ── Drift Monitor ───────────────────────────────────

    @staticmethod
    def compute_drift(historical_scores: list[float], lookback: int = 5) -> tuple[float, str, str]:
        """
        计算 trendiness 的变化方向、速度和置信度。

        historical_scores: 最近N天的 trendiness_score 列表（按时间升序）
        lookback: 用最近几天算斜率

        返回: (velocity, direction, confidence)
          velocity > 0: trendiness 在上升（恢复/改善）
          velocity < 0: trendiness 在下降（恶化/软化）
          confidence: high / medium / low — 基于 R² + 样本量
        """
        if len(historical_scores) < 3:
            return 0.0, "stable", "low"

        recent = historical_scores[-lookback:] if len(historical_scores) >= lookback else historical_scores
        n = len(recent)

        # 线性回归：斜率 + R²
        x = np.arange(n)
        y = np.array(recent)

        if n < 2:
            return 0.0, "stable", "low"

        coeffs = np.polyfit(x, y, 1)
        slope = coeffs[0]

        # R²：衡量线性拟合质量
        y_pred = np.polyval(coeffs, x)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        # 归一化：用近期均值做分母
        mean_score = np.mean(y)
        if mean_score > 0:
            velocity = slope / mean_score
        else:
            velocity = slope

        velocity = round(float(velocity), 4)

        # 方向分类
        if velocity > 0.03:
            direction = "improving"
        elif velocity > 0.01:
            direction = "recovering"
        elif velocity < -0.03:
            direction = "deteriorating"
        elif velocity < -0.01:
            direction = "softening"
        else:
            direction = "stable"

        # 置信度：基于 R² + 样本量
        if n >= 5 and r_squared > 0.7:
            confidence = "high"
        elif n >= 5 and r_squared > 0.4:
            confidence = "medium"
        elif n >= 3 and r_squared > 0.5:
            confidence = "medium"
        else:
            confidence = "low"

        return velocity, direction, confidence


# ═══════════════════════════════════════════════════════
# 便捷函数
# ═══════════════════════════════════════════════════════

def run_regime_check(daily_data: dict = None) -> RegimeResult:
    """一键运行 regime 检测 + 自动保存到 state.json"""
    classifier = RegimeClassifier()

    if daily_data is None:
        from src.cache_manager import CacheManager
        from src.config import DATA_DIR
        cm = CacheManager(DATA_DIR)
        daily_data = {}
        daily_root = DATA_DIR / "daily"
        if daily_root.exists():
            for subdir in daily_root.iterdir():
                if not subdir.is_dir():
                    continue
                for f in list(subdir.iterdir())[:600]:
                    code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
                    if code.isdigit() and len(code) == 6:
                        df = cm.read_daily(code)
                        if df is not None and not df.empty and len(df) > 20:
                            daily_data[code] = df
        logger.info(f"Loaded {len(daily_data)} stocks for regime check")

    # Get industry mapping for a subset
    industry_map = {}
    codes_sample = list(daily_data.keys())[:200]
    try:
        full_map = get_industry_mapping(codes_sample)
        industry_map = {c: i for c, i in full_map.items() if c in daily_data}
    except Exception:
        pass

    result = classifier.classify(daily_data, industry_map)

    # 首次运行自动百分位校准
    try:
        sm2 = get_state()
        rs2 = sm2.get("regime_state")
        if not rs2.get("calibrated"):
            logger.info("Running percentile calibration...")
            cal = classifier.calibrate(daily_data, industry_map, sample_step=15)
            if cal["calibrated"]:
                sm2.update_section("regime_calibration", cal)
                # 用校准后的阈值重新分类
                result = classifier.classify(daily_data, industry_map)
                logger.info(f"Calibrated: p85={cal['p85']:.4f} p35={cal['p35']:.4f}")
    except Exception as e:
        logger.debug(f"Calibration skipped: {e}")

    # 读取历史分数，计算 drift
    try:
        from src.state_manager import get_state
        sm = get_state()
        current = sm.get("regime_state")
        history = current.get("score_history", [])
        history.append(result.trendiness_score)
        if len(history) > 10:
            history = history[-10:]

        velocity, direction, confidence = RegimeClassifier.compute_drift(history)
        result.drift_velocity = velocity
        result.drift_direction = direction
        result.drift_confidence = confidence

        sm.update_section("regime_state", {
            "regime": result.regime,
            "trendiness_score": result.trendiness_score,
            "exposure_scale": result.exposure_scale,
            "drift_velocity": velocity,
            "drift_direction": direction,
            "drift_confidence": confidence,
            "score_history": history,
        })
    except Exception as e:
        logger.debug(f"Failed to update state.json with regime drift: {e}")

    return result
