"""
P0-6: Lifecycle Detector — continuous structural fields, NOT phase labels.

Five fields that describe market structure without discretization:
  1. fragmentation_score  — within-industry dispersion + cross-industry decorrelation
  2. breadth_quality       — breadth level × momentum × consistency
  3. leader_decay          — how fast top-quintile stocks are being replaced
  4. coherence             — cross-industry return synchronicity
  5. rotation_pressure     — industry rank autocorrelation decay

Principle: output continuous 0-1 values. Never output "early/mid/late" or any
discrete phase label. These are structural observables, not regime tags.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np
import pandas as pd
from loguru import logger


@dataclass
class LifecycleFields:
    """Continuous structural fields. All values in [0, 1]."""
    fragmentation_score: float = 0.5
    breadth_quality: float = 0.5
    leader_decay: float = 0.5
    coherence: float = 0.5
    rotation_pressure: float = 0.5

    # Metadata
    date: str = ""
    n_stocks: int = 0
    n_industries: int = 0

    def to_dict(self) -> dict:
        d = asdict(self)
        # Round all floats
        for k in ["fragmentation_score", "breadth_quality", "leader_decay",
                   "coherence", "rotation_pressure"]:
            d[k] = round(d[k], 4)
        return d

    def summary(self) -> str:
        parts = [
            f"frag={self.fragmentation_score:.2f}",
            f"breadth_q={self.breadth_quality:.2f}",
            f"leader_dcy={self.leader_decay:.2f}",
            f"coherence={self.coherence:.2f}",
            f"rotation_p={self.rotation_pressure:.2f}",
        ]
        return " | ".join(parts)


class LifecycleDetector:
    """
    Computes structural lifecycle fields from daily price data.

    All computations use recent price data only — no forward-looking.
    Each field is independently interpretable and contributes a distinct
    dimension of structural information.
    """

    def __init__(
        self,
        lookback_short: int = 5,
        lookback_medium: int = 20,
        lookback_long: int = 60,
    ):
        self.lookback_short = lookback_short
        self.lookback_medium = lookback_medium
        self.lookback_long = lookback_long

    def detect(
        self,
        daily_data: dict[str, pd.DataFrame],
        industry_map: dict[str, str],
        date: pd.Timestamp,
    ) -> LifecycleFields:
        """
        Compute all 5 lifecycle fields for a given date.

        Args:
            daily_data: {code: DataFrame with 'close' column}
            industry_map: {code: industry_name}
            date: target date (must exist in the data)

        Returns:
            LifecycleFields with all 5 values in [0, 1]
        """
        # Filter stocks with data at this date
        active = {}
        for code, df in daily_data.items():
            if df is None or df.empty or "close" not in df.columns:
                continue
            if date in df.index:
                idx = df.index.get_loc(date)
                if idx >= self.lookback_long:
                    active[code] = df

        if len(active) < 30:
            return LifecycleFields(date=str(date.date()), n_stocks=len(active))

        # ── Compute industry-level returns ──
        ind_returns = self._compute_industry_returns(active, industry_map, date)

        # ── 1. fragmentation_score ──
        fragmentation = self._compute_fragmentation(active, industry_map, date, ind_returns)

        # ── 2. breadth_quality ──
        breadth_q = self._compute_breadth_quality(active, date)

        # ── 3. leader_decay ──
        leader_dcy = self._compute_leader_decay(active, date)

        # ── 4. coherence ──
        coherence = self._compute_coherence(ind_returns)

        # ── 5. rotation_pressure ──
        rotation_p = self._compute_rotation_pressure(active, industry_map, date)

        return LifecycleFields(
            fragmentation_score=fragmentation,
            breadth_quality=breadth_q,
            leader_decay=leader_dcy,
            coherence=coherence,
            rotation_pressure=rotation_p,
            date=str(date.date()),
            n_stocks=len(active),
            n_industries=len(set(industry_map.get(c, "?") for c in active)),
        )

    # ═══════════════════════════════════════════════════
    # Field 1: Fragmentation Score
    # ═══════════════════════════════════════════════════

    def _compute_fragmentation(
        self,
        active: dict,
        industry_map: dict[str, str],
        date: pd.Timestamp,
        ind_returns: dict[str, pd.Series],
    ) -> float:
        """
        Measures how "broken" the market structure is.

        High fragmentation = stocks within same industry diverge wildly,
        and industries move independently of each other.

        Components:
          - within_dispersion: mean of (stock_ret_20d - ind_ret_20d) std per industry
          - cross_correlation: mean pairwise correlation of industry 20d returns
        """
        L = self.lookback_medium

        # ── Within-industry dispersion ──
        ind_stock_rets: dict[str, list[float]] = {}
        for code, df in active.items():
            idx = df.index.get_loc(date)
            if idx >= L:
                ret = float(df["close"].iloc[idx] / df["close"].iloc[idx - L] - 1)
                ind = industry_map.get(code, "unknown")
                if ind not in ind_stock_rets:
                    ind_stock_rets[ind] = []
                ind_stock_rets[ind].append(ret)

        dispersions = []
        for ind, rets in ind_stock_rets.items():
            if len(rets) >= 3:
                dispersions.append(np.std(rets))
        within_disp = np.mean(dispersions) if dispersions else 0.05
        # Normalize: 0.05 → 0.5, 0.15+ → 1.0
        within_norm = min(1.0, within_disp / 0.10)

        # ── Cross-industry correlation ──
        if len(ind_returns) >= 4:
            ret_df = pd.DataFrame(ind_returns)
            corr_matrix = ret_df.corr().values
            # Extract upper triangle (excluding diagonal)
            n = corr_matrix.shape[0]
            if n > 1:
                upper = corr_matrix[np.triu_indices(n, k=1)]
                cross_corr = float(np.mean(np.abs(upper)))
            else:
                cross_corr = 0.3
        else:
            cross_corr = 0.3

        # Fragmentation: high dispersion + low correlation = fragmented
        fragmentation = 0.5 * within_norm + 0.5 * (1.0 - cross_corr)
        return max(0.0, min(1.0, fragmentation))

    # ═══════════════════════════════════════════════════
    # Field 2: Breadth Quality
    # ═══════════════════════════════════════════════════

    def _compute_breadth_quality(
        self,
        active: dict,
        date: pd.Timestamp,
    ) -> float:
        """
        Measures the QUALITY of market breadth, not just the level.

        breadth_quality = level × momentum × consistency
          - level: % of stocks above MA20
          - momentum: how fast breadth is changing (5d delta)
          - consistency: consecutive days of expanding breadth
        """
        L = self.lookback_medium

        # ── Level: % above MA20 ──
        above_ma = 0
        total = 0
        for df in active.values():
            idx = df.index.get_loc(date)
            if idx >= 20:
                close = df["close"]
                ma20 = close.iloc[idx - 19:idx + 1].mean()
                if close.iloc[idx] > ma20:
                    above_ma += 1
                total += 1

        breadth_level = above_ma / max(total, 1)

        # ── Momentum: 5d change in breadth ──
        # Compute breadth 5 days ago
        date_5d_ago = date - pd.Timedelta(days=7)  # ~5 trading days
        # Find nearest date in data
        sample_dates = sorted({d for df in active.values() for d in df.index})
        past_dates = [d for d in sample_dates if d <= date_5d_ago]
        if past_dates:
            prev_date = past_dates[-1]
            above_ma_prev = 0
            total_prev = 0
            for df in active.values():
                if prev_date in df.index:
                    idx_p = df.index.get_loc(prev_date)
                    if idx_p >= 20:
                        close = df["close"]
                        ma20_p = close.iloc[idx_p - 19:idx_p + 1].mean()
                        if close.iloc[idx_p] > ma20_p:
                            above_ma_prev += 1
                        total_prev += 1
            breadth_prev = above_ma_prev / max(total_prev, 1)
            breadth_momentum = breadth_level - breadth_prev
        else:
            breadth_momentum = 0.0

        # Normalize momentum: ±10% → ±1.0
        breadth_momentum_norm = max(-1.0, min(1.0, breadth_momentum * 10))

        # ── Consistency: not easily computed from single snapshot, approximate ──
        # Use the absolute momentum as a consistency proxy
        # (alternating +- would average out)
        consistency = 0.5 + 0.5 * breadth_momentum_norm if breadth_momentum_norm > 0 else 0.5

        # ── Composite ──
        quality = (
            breadth_level * 0.40 +
            (0.5 + 0.5 * breadth_momentum_norm) * 0.30 +
            consistency * 0.30
        )
        return max(0.0, min(1.0, quality))

    # ═══════════════════════════════════════════════════
    # Field 3: Leader Decay
    # ═══════════════════════════════════════════════════

    def _compute_leader_decay(
        self,
        active: dict,
        date: pd.Timestamp,
    ) -> float:
        """
        Measures how quickly market leaders are being replaced.

        High decay = top performers don't stay on top → fragile market.
        Low decay = top performers persist → stable trend.

        Method: compare top quintile (20d return) now vs 5d ago.
        leader_decay = 1 - (overlap / quintile_size)
        """
        L = self.lookback_medium
        S = self.lookback_short

        # ── Current leaders: top 20% by 20d return ──
        current_rets = {}
        for code, df in active.items():
            idx = df.index.get_loc(date)
            if idx >= L:
                ret = float(df["close"].iloc[idx] / df["close"].iloc[idx - L] - 1)
                current_rets[code] = ret

        if len(current_rets) < 20:
            return 0.5

        n_leaders = max(5, len(current_rets) // 5)
        sorted_current = sorted(current_rets.items(), key=lambda x: x[1], reverse=True)
        current_leaders = {c for c, _ in sorted_current[:n_leaders]}

        # ── Leaders from 5d ago ──
        date_past = date - pd.Timedelta(days=7)
        sample_dates = sorted({d for df in active.values() for d in df.index})
        past_dates = [d for d in sample_dates if d <= date_past]
        if not past_dates:
            return 0.5
        prev_date = past_dates[-1]

        past_rets = {}
        for code, df in active.items():
            if prev_date in df.index:
                idx_p = df.index.get_loc(prev_date)
                if idx_p >= L:
                    ret = float(df["close"].iloc[idx_p] / df["close"].iloc[idx_p - L] - 1)
                    past_rets[code] = ret

        if len(past_rets) < 20:
            return 0.5

        sorted_past = sorted(past_rets.items(), key=lambda x: x[1], reverse=True)
        past_leaders = {c for c, _ in sorted_past[:n_leaders]}

        # ── Decay = 1 - survival rate ──
        survivors = len(current_leaders & past_leaders)
        survival_rate = survivors / n_leaders
        decay = 1.0 - survival_rate
        return max(0.0, min(1.0, decay))

    # ═══════════════════════════════════════════════════
    # Field 4: Coherence
    # ═══════════════════════════════════════════════════

    def _compute_coherence(
        self,
        ind_returns: dict[str, pd.Series],
    ) -> float:
        """
        Measures cross-industry return synchronicity.

        High coherence = all industries moving together (trending market).
        Low coherence = industries moving independently (rotation/chaos).

        Formula: mean(|pairwise correlation|) of 20d industry returns.
        """
        if len(ind_returns) < 4:
            return 0.5

        ret_df = pd.DataFrame(ind_returns)
        if ret_df.shape[1] < 2:
            return 0.5

        corr_matrix = ret_df.corr().values
        n = corr_matrix.shape[0]
        if n <= 1:
            return 0.5

        upper = corr_matrix[np.triu_indices(n, k=1)]
        # Use mean of correlations (not absolute) — negative correlation is
        # also informative (sector rotation)
        mean_corr = float(np.mean(upper))

        # Normalize: corr 0.0 → 0.0, corr 0.5 → 0.5, corr 0.8+ → 1.0
        coherence = max(0.0, min(1.0, (mean_corr + 0.3) / 1.1))
        return coherence

    # ═══════════════════════════════════════════════════
    # Field 5: Rotation Pressure
    # ═══════════════════════════════════════════════════

    def _compute_rotation_pressure(
        self,
        active: dict,
        industry_map: dict[str, str],
        date: pd.Timestamp,
    ) -> float:
        """
        Measures how fast industry rankings are changing.

        High pressure = industry ranks are unstable (sector rotation active).
        Low pressure = industry ranks are stable (trend or stasis).

        Formula: 1 - rank_autocorrelation (5d lag)
        """
        L = self.lookback_medium

        # ── Current industry ranks by mean return ──
        ind_rets_current = {}
        for code, df in active.items():
            idx = df.index.get_loc(date)
            if idx >= L:
                ret = float(df["close"].iloc[idx] / df["close"].iloc[idx - L] - 1)
                ind = industry_map.get(code, "unknown")
                if ind not in ind_rets_current:
                    ind_rets_current[ind] = []
                ind_rets_current[ind].append(ret)

        current_means = {ind: np.mean(rets) for ind, rets in ind_rets_current.items()
                        if len(rets) >= 3}
        if len(current_means) < 4:
            return 0.5

        sorted_current = sorted(current_means.items(), key=lambda x: x[1], reverse=True)
        current_ranks = {ind: i for i, (ind, _) in enumerate(sorted_current)}

        # ── Industry ranks 5d ago ──
        date_past = date - pd.Timedelta(days=7)
        sample_dates = sorted({d for df in active.values() for d in df.index})
        past_dates = [d for d in sample_dates if d <= date_past]
        if not past_dates:
            return 0.5
        prev_date = past_dates[-1]

        ind_rets_past = {}
        for code, df in active.items():
            if prev_date in df.index:
                idx_p = df.index.get_loc(prev_date)
                if idx_p >= L:
                    ret = float(df["close"].iloc[idx_p] / df["close"].iloc[idx_p - L] - 1)
                    ind = industry_map.get(code, "unknown")
                    if ind not in ind_rets_past:
                        ind_rets_past[ind] = []
                    ind_rets_past[ind].append(ret)

        past_means = {ind: np.mean(rets) for ind, rets in ind_rets_past.items()
                     if len(rets) >= 3}
        sorted_past = sorted(past_means.items(), key=lambda x: x[1], reverse=True)
        past_ranks = {ind: i for i, (ind, _) in enumerate(sorted_past)}

        # ── Rank correlation (Spearman) ──
        common = set(current_ranks.keys()) & set(past_ranks.keys())
        if len(common) < 4:
            return 0.5

        r_curr = [current_ranks[ind] for ind in common]
        r_past = [past_ranks[ind] for ind in common]
        rank_corr = np.corrcoef(r_curr, r_past)[0, 1]
        if np.isnan(rank_corr):
            rank_corr = 0.0

        # Rotation pressure = 1 - rank autocorrelation
        pressure = 1.0 - max(0.0, rank_corr)
        return max(0.0, min(1.0, pressure))

    # ═══════════════════════════════════════════════════
    # Helpers
    # ═══════════════════════════════════════════════════

    def _compute_industry_returns(
        self,
        active: dict,
        industry_map: dict[str, str],
        date: pd.Timestamp,
    ) -> dict[str, pd.Series]:
        """Compute 20-day industry-level return series for coherence/fragmentation."""
        L = self.lookback_medium
        ind_daily: dict[str, dict[pd.Timestamp, float]] = {}

        for code, df in active.items():
            ind = industry_map.get(code, "unknown")
            idx = df.index.get_loc(date)
            start = max(0, idx - L)
            # Get daily returns for this stock over the lookback
            close_slice = df["close"].iloc[start:idx + 1]
            daily_rets = close_slice.pct_change().dropna()
            for d, r in daily_rets.items():
                if ind not in ind_daily:
                    ind_daily[ind] = {}
                if d not in ind_daily[ind]:
                    ind_daily[ind][d] = []
                ind_daily[ind][d].append(float(r))

        # Aggregate to industry-level daily returns (equal weight)
        ind_series = {}
        for ind, day_dict in ind_daily.items():
            dates_list = sorted(day_dict.keys())
            rets = [np.mean(day_dict[d]) for d in dates_list]
            if len(rets) >= 10:
                ind_series[ind] = pd.Series(rets, index=dates_list)

        return ind_series


# ═══════════════════════════════════════════════════
# P1-5: Exposure Velocity Model
# ═══════════════════════════════════════════════════

def compute_exposure_velocity(
    current: LifecycleFields,
    previous: LifecycleFields,
    drift_velocity: float = 0.0,
    drift_direction: str = "stable",
) -> dict:
    """
    Compute exposure velocity modifier from lifecycle field changes.

    Compares current lifecycle fields to the previous snapshot to determine
    if market structure is improving or deteriorating. Uses this to modulate
    regime exposure BEFORE the min() with risk/drawdown caps.

    Principles:
      - Exposure should lead, not lag
      - Improvement → allow gradual increase (even if regime still "chaos")
      - Deterioration → preemptively reduce (even if regime still "trend")
      - Effect capped at ±15% of regime exposure
      - Heavily smoothed to prevent oscillation

    Returns:
        {"velocity_modifier": float in [-0.15, 0.15],
         "direction": "improving"|"stable"|"deteriorating",
         "confidence": "low"|"medium"|"high",
         "breakdown": {...}}
    """
    # ── Delta scores (positive = improving) ──
    d_frag = previous.fragmentation_score - current.fragmentation_score
    d_breadth = current.breadth_quality - previous.breadth_quality
    d_leader = previous.leader_decay - current.leader_decay
    d_coh = current.coherence - previous.coherence
    d_rotation = previous.rotation_pressure - current.rotation_pressure

    # Composite improvement signal (equal weight)
    improvement_raw = (
        d_frag * 0.20 +      # less fragmentation = good
        d_breadth * 0.20 +   # better breadth = good
        d_leader * 0.20 +    # less leader decay = good
        d_coh * 0.20 +       # more coherence = good (in trend context)
        d_rotation * 0.20    # less rotation pressure = good
    )

    # ── Drift overlay ──
    drift_sign = 1.0 if drift_direction in ("improving", "recovering") else (
        -1.0 if drift_direction in ("deteriorating", "softening") else 0.0
    )
    drift_component = drift_velocity * drift_sign * 5.0  # amplify to comparable scale

    # Combined signal: 70% lifecycle delta + 30% drift
    combined = improvement_raw * 0.70 + drift_component * 0.30

    # ── Heavy smoothing: map to [-0.15, 0.15] ──
    # Use tanh to smoothly saturate
    velocity = float(np.tanh(combined * 3.0) * 0.15)

    # ── Direction and confidence ──
    if abs(velocity) < 0.02:
        direction = "stable"
        confidence = "low"
    elif velocity > 0:
        direction = "improving"
        confidence = "high" if velocity > 0.08 else "medium"
    else:
        direction = "deteriorating"
        confidence = "high" if velocity < -0.08 else "medium"

    return {
        "velocity_modifier": round(velocity, 4),
        "direction": direction,
        "confidence": confidence,
        "breakdown": {
            "delta_fragmentation": round(d_frag, 4),
            "delta_breadth": round(d_breadth, 4),
            "delta_leader_decay": round(d_leader, 4),
            "delta_coherence": round(d_coh, 4),
            "delta_rotation": round(d_rotation, 4),
            "improvement_raw": round(improvement_raw, 4),
            "drift_component": round(drift_component, 4),
        },
    }


# ═══════════════════════════════════════════════════
# Opportunity Quality Score — observation layer only
# ═══════════════════════════════════════════════════

def compute_opportunity_quality(fields: LifecycleFields) -> dict:
    """
    Composite score: how favorable is the current alpha environment?

    This is PURE OBSERVATION — it does NOT drive policy decisions.
    It answers: "if we deploy alpha now, what's the expected realization rate?"

    Components (all from lifecycle fields, no new data):
      - coherence: industries moving together = easier alpha
      - breadth_quality: more stocks participating = richer opportunity set
      - (1 - leader_decay): stable leadership = alpha persists
      - (1 - fragmentation): intact structure = cleaner signals
      - (1 - rotation_pressure): stable rankings = less turnover cost

    Returns:
        {"score": 0-1, "grade": "rich"|"normal"|"poor"|"deployable",
         "components": {...}, "interpretation": str}
    """
    # Each component scored 0-1 (higher = better alpha environment)
    components = {
        "coherence_quality": fields.coherence,
        "breadth_quality": fields.breadth_quality,
        "leadership_stability": 1.0 - fields.leader_decay,
        "structure_integrity": 1.0 - fields.fragmentation_score,
        "ranking_stability": 1.0 - fields.rotation_pressure,
    }

    # Equal-weight composite
    score = float(np.mean(list(components.values())))

    # Grade
    if score >= 0.65:
        grade = "rich"
        interpretation = "alpha environment favorable — high realization probability"
    elif score >= 0.45:
        grade = "normal"
        interpretation = "typical conditions — alpha deployable with standard filtering"
    elif score >= 0.30:
        grade = "poor"
        interpretation = "degraded environment — expect lower hit rate, tighten thresholds"
    else:
        grade = "hostile"
        interpretation = "alpha environment hostile — survival-first, minimize deployment"

    return {
        "score": round(score, 4),
        "grade": grade,
        "components": {k: round(v, 4) for k, v in components.items()},
        "interpretation": interpretation,
    }
