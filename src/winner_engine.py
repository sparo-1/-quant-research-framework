"""
Winner Engine — 右尾收益捕捉系统 (V4 MVP)

识别"趋势赢家路径"：
  breakout detection → acceleration scoring → continuation probability
  → winner_score ∈ [0,1] → convex position multiplier

设计原则 (GPT + CC 双层收敛):
  - B/C 层专用（比赛盘 + Sprint）
  - 不与 A 层 Factory+Time 混合
  - 目标: Power Law / Tail Return，不是 Mean Reversion

输入: price series (OHLCV DataFrame), factory stage
输出: winner_score, winner_stage, position_multiplier, power_law_potential
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional

# ── Types ──────────────────────────────────────

@dataclass
class WinnerDiagnosis:
    """单只股票的 Winner 诊断结果"""
    code: str
    winner_score: float           # 0-1, 综合赢家评分
    winner_stage: str             # EARLY / MID / LATE / NONE
    breakout_score: float         # 突破强度 0-1
    acceleration_score: float     # 加速强度 0-1
    continuation_score: float     # 趋势延续概率 0-1
    momentum_profile: str         # accelerating / steady / decelerating
    position_multiplier: float    # 凸性仓位乘数 (0.5x - 3.0x)
    power_law_potential: float    # 进入 top 5% 收益的概率 0-1
    details: dict = field(default_factory=dict)


# ── Core Engine ───────────────────────────────

def score_winner(
    df,
    code: str = "?",
    factory_stage: str = "?",
    winner_set: set | None = None,
    r5: float = 0,
    r10: float = 0,
    r30: float = 0,
    rsi6: float = 50,
    vol_ratio: float = 1.0,
    hit_20d: bool = False,
    chg: float = 0,
) -> WinnerDiagnosis:
    """
    计算 Winner 综合评分。

    三个维度:
      1. Breakout (突破检测): 新高 + 量确认 + 跳空
      2. Acceleration (加速): r5 vs r10 vs r30 方向 + 量爆发
      3. Continuation (延续性): MA排列 + RSI区间 + 回撤深度

    Returns WinnerDiagnosis with:
      - winner_score: 0-1 综合评分
      - winner_stage: EARLY/MID/LATE/NONE
      - position_multiplier: 凸性仓位乘数
      - power_law_potential: top 5% 概率
    """
    if df is None or len(df) < 20:
        return WinnerDiagnosis(code=code, winner_score=0, winner_stage="NONE",
                               breakout_score=0, acceleration_score=0, continuation_score=0,
                               momentum_profile="steady", position_multiplier=0.5,
                               power_law_potential=0)

    close = df["close"].values
    high = df["high"].values if "high" in df.columns else close
    low = df["low"].values if "low" in df.columns else close
    volume = df["volume"].values if "volume" in df.columns else np.ones(len(close))

    tc = float(close[-1])

    # ── 1. Breakout Detection ──
    h20 = float(np.max(high[-20:]))
    h60 = float(np.max(high[-60:])) if len(high) >= 60 else h20
    h120 = float(np.max(high[-120:])) if len(high) >= 120 else h60

    # 突破级别
    near_20d_high = tc >= h20 * 0.98
    near_60d_high = tc >= h60 * 0.98
    at_20d_high = tc >= h20 * 0.995

    # 量确认
    v5 = float(np.mean(volume[-5:]))
    v20 = float(np.mean(volume[-20:]))
    vol_expansion = v5 / v20 if v20 > 0 else 1.0

    # 突破评分
    breakout_score = 0.0
    if at_20d_high:
        breakout_score += 0.4
    elif near_20d_high:
        breakout_score += 0.2

    if near_60d_high:
        breakout_score += 0.3
    if tc >= h120 * 0.95:
        breakout_score += 0.2

    # 量确认加成
    if vol_expansion >= 2.0:
        breakout_score += 0.15
    elif vol_expansion >= 1.5:
        breakout_score += 0.10
    elif vol_expansion >= 1.2:
        breakout_score += 0.05

    # 跳空加成
    if len(close) >= 2:
        gap = (close[-2] / close[-3] - 1) if len(close) >= 3 else 0
        if gap > 0.03:
            breakout_score += 0.05

    breakout_score = min(1.0, breakout_score)

    # ── 2. Acceleration Scoring ──
    r5_val = r5  # already in percent (15.0 = 15%)
    r10_val = r10
    r30_val = r30

    # 加速判断: r5 > r10 > r30 (短期 > 中期 > 长期 = 正在加速)
    accelerating = r5_val > r10_val > r30_val and r5_val > 5
    steady = r5_val > 0 and r10_val > 0 and not accelerating
    decelerating = r5_val < r10_val or r5_val < 0

    # 动量绝对值 (不管方向)
    abs_momentum = max(r5_val, r10_val, r30_val)
    momentum_level = min(1.0, max(0, abs_momentum / 60))  # 60%+ = level 1.0

    if accelerating:
        momentum_profile = "accelerating"
        accel_base = 0.45 + momentum_level * 0.20
        accel_slope = (r5_val - r30_val) / max(abs(r30_val) + 1, 1)
        accel_base += min(0.25, max(0, accel_slope * 2))
        if vol_expansion > 1.5:
            accel_base += 0.10
        acceleration_score = min(1.0, accel_base)
    elif decelerating:
        momentum_profile = "decelerating"
        # 高位减速 ≠ 弱势。r10>30% 且减速 = LATE stage, 仍给高分
        if abs_momentum > 40:
            acceleration_score = 0.65 + momentum_level * 0.15
        elif abs_momentum > 25:
            acceleration_score = 0.50 + momentum_level * 0.10
        elif abs_momentum > 15:
            acceleration_score = 0.30 + momentum_level * 0.10
        else:
            acceleration_score = max(0.10, momentum_level * 0.5)
        acceleration_score = min(1.0, acceleration_score)
    else:
        momentum_profile = "steady"
        acceleration_score = 0.30 + momentum_level * 0.20
        acceleration_score = min(0.7, acceleration_score)

    # ── 3. Continuation Probability ──
    continuation_score = 0.0

    # MA 排列
    if len(close) >= 20:
        ma5 = float(np.mean(close[-5:]))
        ma10 = float(np.mean(close[-10:]))
        ma20 = float(np.mean(close[-20:]))
        ma_alignment = sum([ma5 > ma10, ma10 > ma20, tc > ma5])
        if ma_alignment == 3:
            continuation_score += 0.35  # 完美多头
        elif ma_alignment == 2:
            continuation_score += 0.25
        elif ma_alignment == 1:
            continuation_score += 0.10
    else:
        ma5 = ma10 = ma20 = 0
        ma_alignment = 0

    # RSI 趋势区间
    if 60 <= rsi6 <= 85:
        continuation_score += 0.25       # 最佳趋势区间
    elif 50 <= rsi6 < 60:
        continuation_score += 0.20       # 温和启动，潜力更大
    elif 85 < rsi6 <= 95:
        continuation_score += 0.15       # 强势，承认动量但扣一点
    elif rsi6 > 95:
        continuation_score += 0.05       # 极端超买，几乎不加

    # 回撤深度：最近从高点回撤了多少
    recent_high = float(np.max(close[-10:]))
    pullback = (recent_high - tc) / recent_high if recent_high > 0 else 0
    if pullback < 0.03:
        continuation_score += 0.20  # 几乎无回撤，强势
    elif pullback < 0.06:
        continuation_score += 0.10
    elif pullback > 0.12:
        continuation_score -= 0.10  # 深回撤，延续性存疑

    # 连续阳线
    if len(close) >= 5:
        up_days = sum(1 for i in range(-5, 0) if i + 1 < 0 and close[i] > close[i - 1])
        if up_days >= 4:
            continuation_score += 0.10

    continuation_score = max(0.0, min(1.0, continuation_score))

    # ── 4. Winner Score Synthesis ──
    # 权重: Acceleration(40%) + Continuation(35%) + Breakout(25%)
    winner_score = (
        acceleration_score * 0.40 +
        continuation_score * 0.35 +
        breakout_score * 0.25
    )

    # Factory 阶段修正（弱 filter，不再决定 alpha 强度）
    factory_modifier = {"EXPLOSION": 1.00, "IGNITION": 0.92, "ACTIVE": 0.85, "WARNING": 0.75}
    fm = factory_modifier.get(factory_stage, 0.85)
    raw_winner = winner_score
    winner_score *= fm

    winner_score = round(min(1.0, winner_score), 3)

    # ── 5. Stage Classification ──
    if winner_score >= 0.55:
        winner_stage = "LATE"      # 赢家已确认
    elif winner_score >= 0.35:
        winner_stage = "MID"       # 正在成为赢家
    elif winner_score >= 0.15:
        winner_stage = "EARLY"     # 刚出现赢家信号
    else:
        winner_stage = "NONE"

    # ── 6. Power Law Potential ──
    # 综合 estimate: top 5% trade 概率
    plp = raw_winner * 0.6  # 基础: winner 分映照
    if accelerating and winner_score > 0.5:
        plp += 0.15
    if breakout_score > 0.7:
        plp += 0.10
    if continuation_score > 0.6 and winner_score > 0.5:
        plp += 0.10
    # RSI 不过热才有空间
    if rsi6 > 95:
        plp *= 0.5
    power_law_potential = round(min(1.0, max(0.0, plp)), 3)

    # ── 7. Convex Position Multiplier ──
    # 标准仓 = 1.0x, 赢家越确定仓位越重（非线性）
    if winner_score >= 0.75:
        position_multiplier = 2.5       # 强赢家: 重仓
    elif winner_score >= 0.60:
        position_multiplier = 1.8       # 确认中: 加仓
    elif winner_score >= 0.45:
        position_multiplier = 1.3       # 形成中: 标准+
    elif winner_score >= 0.30:
        position_multiplier = 1.0       # 初期: 标准
    elif winner_score >= 0.20:
        position_multiplier = 0.7       # 弱信号: 轻仓
    else:
        position_multiplier = 0.5       # 无信号: 最小

    # 加速中 + 刚突破 = 加码
    if accelerating and breakout_score > 0.5:
        position_multiplier = min(3.0, position_multiplier * 1.2)

    position_multiplier = round(position_multiplier, 1)

    return WinnerDiagnosis(
        code=code,
        winner_score=winner_score,
        winner_stage=winner_stage,
        breakout_score=round(breakout_score, 3),
        acceleration_score=round(acceleration_score, 3),
        continuation_score=round(continuation_score, 3),
        momentum_profile=momentum_profile,
        position_multiplier=position_multiplier,
        power_law_potential=power_law_potential,
        details={
            "h20_break": at_20d_high,
            "h60_break": near_60d_high,
            "vol_expansion": round(vol_expansion, 2),
            "ma_alignment": ma_alignment,
            "pullback_pct": round(pullback * 100, 1),
            "factory_modifier": fm,
            "raw_winner": round(raw_winner, 3),
            "r30": round(r30_val, 1),
        },
    )


# ── Sprint Integration Helpers ─────────────────

def scan_winners(sprint_results: list[dict], df_cache: dict | None = None) -> list[dict]:
    """
    对 sprint_hybrid_scan 的结果运行 Winner Engine,
    返回 enhanced results (含 winner_score, position_multiplier 等)。

    sprint_results: list of dict with keys: code, r5, r10, rsi6, vol_ratio, chg, factory, close
    df_cache: optional dict of {code: DataFrame} for full price series
    """
    enhanced = []
    for r in sprint_results:
        code = r["code"]
        df = df_cache.get(code) if df_cache else None

        # 补充 r30
        r30_val = r.get("r30", 0)
        if r30_val == 0 and df is not None and len(df) >= 31:
            c30 = float(df["close"].iloc[-31])
            tc = float(df["close"].iloc[-1])
            r30_val = (tc / c30 - 1) * 100

        # 补充 hit_20d
        hit_20d = r.get("hit_20d", False)
        if not hit_20d and df is not None and len(df) >= 20 and "high" in df.columns:
            h20 = float(df["high"].iloc[-20:].max())
            tc = float(df["close"].iloc[-1])
            hit_20d = tc >= h20 * 0.99

        diag = score_winner(
            df=df,
            code=code,
            factory_stage=r.get("factory", "?"),
            winner_set=None,
            r5=r.get("r5", 0),
            r10=r.get("r10", 0),
            r30=r30_val,
            rsi6=r.get("rsi6", 50),
            vol_ratio=r.get("vol_ratio", 1.0),
            hit_20d=hit_20d,
            chg=r.get("chg", 0),
        )

        # Merge
        r_enhanced = dict(r)
        r_enhanced.update({
            "winner_score": diag.winner_score,
            "winner_stage": diag.winner_stage,
            "position_multiplier": diag.position_multiplier,
            "power_law_potential": diag.power_law_potential,
            "momentum_profile": diag.momentum_profile,
            "breakout_score": diag.breakout_score,
            "acceleration_score": diag.acceleration_score,
            "continuation_score": diag.continuation_score,
            "winner_detail": diag.details,
        })
        enhanced.append(r_enhanced)

    # Re-sort by winner_score then tier
    enhanced.sort(key=lambda x: (
        0 if x["tier"] == "S" else 1 if x["tier"] == "A" else 2,
        -x["winner_score"],
        -x["score"],
    ))
    return enhanced


# ── CLI ────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    print("Winner Engine MVP — 快速诊断")
    print("=" * 60)

    # 测试: 从 sprint 结果读取一只股票
    from src.data_fetcher import _load_cache
    from src.config import DAILY_DIR

    test_codes = ["300285", "600460", "603688", "300604", "688234"]
    for code in test_codes:
        df = _load_cache(code, DAILY_DIR)
        if df is not None and len(df) >= 20:
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df = df.sort_index()

            close = df["close"]
            tc = float(close.iloc[-1])
            r5 = (tc / float(close.iloc[-6]) - 1) * 100 if len(close) >= 6 else 0
            r10 = (tc / float(close.iloc[-11]) - 1) * 100 if len(close) >= 11 else 0
            r30_val = (tc / float(close.iloc[-31]) - 1) * 100 if len(close) >= 31 else 0
            diffs = close.diff()
            g = diffs.clip(lower=0)
            l = -diffs.clip(upper=0)
            rsi6 = 100 - 100 / (1 + float(g.tail(6).mean()) / float(l.tail(6).mean())) if float(l.tail(6).mean()) > 0 else 100
            v5 = float(df["volume"].tail(5).mean())
            v20 = float(df["volume"].tail(20).mean())
            vol_ratio = v5 / v20 if v20 > 0 else 1
            chg = (tc / float(close.iloc[-2]) - 1) * 100

            diag = score_winner(df, code=code, factory_stage="ACTIVE",
                              r5=r5, r10=r10, r30=r30_val, rsi6=rsi6,
                              vol_ratio=vol_ratio, hit_20d=False, chg=chg)
            print(f"\n{code}: score={diag.winner_score:.2f} stage={diag.winner_stage} "
                  f"pos={diag.position_multiplier:.1f}x plp={diag.power_law_potential:.2f} "
                  f"profile={diag.momentum_profile}")
            print(f"  breakout={diag.breakout_score:.2f} accel={diag.acceleration_score:.2f} "
                  f"cont={diag.continuation_score:.2f}")
