#!/usr/bin/env python3
"""
P0.5 实验：Selection Return by Regime

核心问题：Exposure Layer 在压制垃圾信号，还是在压制 Alpha？

方法：
  - 每个交易日：用 t-1 数据做 regime 分类 + 选股 → Top 10 候选
  - 跟踪候选股 5d/10d/20d forward return
  - 按 regime（混沌/轮动/趋势）分组统计
  - 不加 Exposure，不加 Risk Veto，不加仓位——纯看选股质量

如果 Chaos 下 Selection 仍然显著正收益 → 问题在 risk definition（B 路线）
如果 Chaos 下 Selection 也是负收益 → 问题在 exposure calibration（A 路线）

用法:
  python scripts/run_selection_by_regime.py
  python scripts/run_selection_by_regime.py --top-n 10 --step 5
"""

import sys, io, time, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path
from datetime import datetime
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.regime_classifier import RegimeClassifier
from src.stock_selector import (
    compute_regime_modulation, score_trend_continuation,
    score_bottom_reversal, classify_state,
)
from src.cache_manager import CacheManager
from src.config import DATA_DIR
from loguru import logger

ROOT = Path(__file__).parent.parent


# ═══════════════════════════════════════════════
# 数据加载
# ═══════════════════════════════════════════════

def load_universe() -> tuple[dict, dict]:
    """加载全市场日线数据 + 行业映射"""
    cm = CacheManager(DATA_DIR)
    daily_root = DATA_DIR / "daily"

    all_codes = set()
    for subdir in daily_root.iterdir():
        if not subdir.is_dir() or subdir.name == "idx":
            continue
        for f in subdir.iterdir():
            code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
            if code.isdigit() and len(code) == 6:
                all_codes.add(code)

    daily_data = {}
    for code in all_codes:
        df = cm.read_daily(code)
        if df is not None and not df.empty and len(df) > 60:
            if not isinstance(df.index, pd.DatetimeIndex):
                df.index = pd.to_datetime(df.index)
            df = df.sort_index()
            daily_data[code] = df

    from src.data_fetcher import get_industry_mapping
    try:
        industry_map = get_industry_mapping()
    except Exception:
        industry_map = {}

    logger.info(f"Loaded {len(daily_data)} stocks, {len(industry_map)} with industry")
    return daily_data, industry_map


# ═══════════════════════════════════════════════
# 单日选股（不加 Exposure / Risk / Position）
# ═══════════════════════════════════════════════

def daily_select_pure(daily_data: dict, industry_map: dict, signal_date: pd.Timestamp,
                      regime_mod: dict, top_n: int = 10) -> list[dict]:
    """
    纯选股——不加任何 Deployment 层约束。
    返回 Top N 候选（行业分散，每行业最多 3 只）。
    """
    candidates = []

    for code, df in daily_data.items():
        if signal_date not in df.index:
            continue
        idx = df.index.get_loc(signal_date)
        if idx < 20:
            continue
        # 跳过停牌
        if idx >= 20 and df.iloc[idx-20:idx+1]['volume'].tail(20).mean() == 0:
            continue

        df_latest = df.loc[:signal_date]
        model_type = classify_state(code, df_latest, None)

        if model_type == "trend":
            score, _ = score_trend_continuation(df_latest, regime_mod=regime_mod)
        else:
            score, _ = score_bottom_reversal(df_latest, regime_mod=regime_mod)

        if score >= 50:  # 稍低阈值，让更多候选进入
            ind = industry_map.get(code, "")
            candidates.append({
                "code": code,
                "industry": ind,
                "score": round(score, 1),
                "model": model_type,
            })

    candidates.sort(key=lambda x: x["score"], reverse=True)

    # 行业分散（每行业最多 3 只）
    seen_ind = defaultdict(int)
    diversified = []
    for c in candidates:
        ind = c["industry"]
        if seen_ind[ind] < 3:
            diversified.append(c)
            seen_ind[ind] += 1
        if len(diversified) >= top_n:
            break

    return diversified


# ═══════════════════════════════════════════════
# Forward return 计算
# ═══════════════════════════════════════════════

def compute_forward_return(code: str, daily_data: dict, signal_date: pd.Timestamp,
                           horizon_days: int, trading_dates: list) -> float | None:
    """计算 signal_date 之后第 horizon_days 个交易日的累计收益"""
    df = daily_data.get(code)
    if df is None:
        return None

    # 找到 signal_date 在 trading_dates 中的位置
    try:
        sig_pos = trading_dates.index(signal_date)
    except ValueError:
        return None

    fwd_pos = sig_pos + horizon_days
    if fwd_pos >= len(trading_dates):
        return None

    fwd_date = trading_dates[fwd_pos]
    if fwd_date not in df.index or signal_date not in df.index:
        return None

    entry_price = float(df.loc[signal_date, "close"])
    exit_price = float(df.loc[fwd_date, "close"])
    if entry_price <= 0:
        return None

    return (exit_price / entry_price - 1) * 100


# ═══════════════════════════════════════════════
# 主实验
# ═══════════════════════════════════════════════

def run_experiment(
    daily_data: dict,
    industry_map: dict,
    top_n: int = 10,
    sample_step: int = 5,
    start_date: str = "2019-01-02",
    end_date: str = None,
) -> dict:
    """
    核心实验：每个采样日 → regime 分类 + 选股 → 跟踪 forward return → 按 regime 聚合
    """
    # 收集所有交易日
    all_dates = set()
    for df in daily_data.values():
        all_dates.update(df.index)
    trading_dates = sorted(d for d in all_dates
                          if str(d.date()) >= start_date
                          and (end_date is None or str(d.date()) <= end_date))

    # 采样
    sample_dates = trading_dates[::sample_step]
    logger.info(f"Experiment: {len(trading_dates)} trading days, "
                f"{len(sample_dates)} sample dates (step={sample_step}), "
                f"{len(daily_data)} stocks")

    classifier = RegimeClassifier()

    # 结果收集：{regime: {horizon: [returns]}}
    horizons = [5, 10, 20]
    regime_returns = defaultdict(lambda: defaultdict(list))  # regime → horizon → [returns]
    regime_candidate_counts = defaultdict(list)               # regime → [n_candidates per day]
    regime_scores = defaultdict(list)                         # regime → [avg score per day]
    daily_records = []                                        # 每日明细

    for i, date in enumerate(sample_dates):
        # signal_date = 前一个交易日（避免 look-ahead）
        sig_pos = trading_dates.index(date)
        signal_date = trading_dates[sig_pos - 1] if sig_pos > 0 else date

        # ── Regime 分类（用 signal_date 数据）──
        daily_snapshot = {}
        for code, df in daily_data.items():
            if signal_date in df.index:
                daily_snapshot[code] = df.loc[:signal_date]

        try:
            regime_result = classifier.classify(daily_snapshot, industry_map, signal_date)
        except Exception:
            continue

        regime = regime_result.regime
        trendiness = regime_result.trendiness_score

        # ── Regime modulation ──
        regime_mod = compute_regime_modulation(
            trendiness=trendiness,
            drift_velocity=getattr(regime_result, 'drift_velocity', 0.0),
            drift_direction=getattr(regime_result, 'drift_direction', 'stable'),
            drift_confidence=getattr(regime_result, 'drift_confidence', 'low'),
        )

        # ── 选股（纯 Selection，无 Exposure/Risk/Position）──
        candidates = daily_select_pure(
            daily_data, industry_map, signal_date, regime_mod, top_n=top_n
        )

        if not candidates:
            continue

        # ── 跟踪 forward return ──
        for horizon in horizons:
            returns = []
            for c in candidates:
                fwd_ret = compute_forward_return(
                    c["code"], daily_data, signal_date, horizon, trading_dates
                )
                if fwd_ret is not None:
                    returns.append(fwd_ret)

            if returns:
                regime_returns[regime][horizon].extend(returns)

        regime_candidate_counts[regime].append(len(candidates))
        regime_scores[regime].append(np.mean([c["score"] for c in candidates]))

        daily_records.append({
            "date": str(signal_date.date()),
            "regime": regime,
            "trendiness": round(trendiness, 4),
            "n_candidates": len(candidates),
            "avg_score": round(np.mean([c["score"] for c in candidates]), 1),
            "top_codes": ",".join(c["code"] for c in candidates[:5]),
        })

        # 进度
        if (i + 1) % 50 == 0:
            logger.info(f"  [{i+1}/{len(sample_dates)}] {signal_date.date()} "
                       f"regime={regime} trendiness={trendiness:.3f} "
                       f"candidates={len(candidates)}")

    # ── 按 regime 聚合统计 ──
    summary = {}
    for regime in ["混沌市", "轮动市", "趋势市"]:
        if regime not in regime_returns:
            continue

        regime_summary = {"horizons": {}, "meta": {}}

        for horizon in horizons:
            rets = regime_returns[regime].get(horizon, [])
            if not rets:
                continue

            rets_arr = np.array(rets)
            regime_summary["horizons"][horizon] = {
                "n_observations": len(rets_arr),
                "mean_return_pct": round(float(np.mean(rets_arr)), 2),
                "median_return_pct": round(float(np.median(rets_arr)), 2),
                "std_pct": round(float(np.std(rets_arr)), 2),
                "win_rate_pct": round(float((rets_arr > 0).mean() * 100), 1),
                "p25_pct": round(float(np.percentile(rets_arr, 25)), 2),
                "p75_pct": round(float(np.percentile(rets_arr, 75)), 2),
            }

        counts = regime_candidate_counts.get(regime, [])
        scores = regime_scores.get(regime, [])
        regime_summary["meta"] = {
            "n_sample_days": len(counts),
            "avg_candidates_per_day": round(np.mean(counts), 1) if counts else 0,
            "avg_score": round(np.mean(scores), 1) if scores else 0,
            "total_observations": sum(
                regime_summary["horizons"][h]["n_observations"]
                for h in regime_summary["horizons"]
            ),
        }

        summary[regime] = regime_summary

    return {
        "summary": summary,
        "daily_records": daily_records,
        "params": {"top_n": top_n, "sample_step": sample_step, "n_sample_dates": len(sample_dates)},
    }


# ═══════════════════════════════════════════════
# 输出
# ═══════════════════════════════════════════════

def print_report(result: dict):
    summary = result["summary"]
    params = result["params"]

    print()
    print("=" * 80)
    print("  P0.5 实验：Selection Return by Regime")
    print("  纯选股质量 × Regime 分层 — 无 Exposure / Risk / Position")
    print("=" * 80)
    print(f"  采样: {params['n_sample_dates']} 天 (步长={params['sample_step']})")
    print(f"  候选: Top {params['top_n']}")
    print()

    # ── 主表：每个 regime × 每个 horizon 的收益 ──
    regimes_order = ["趋势市", "轮动市", "混沌市"]
    horizons = [5, 10, 20]

    header = f"  {'Regime':<8}"
    for h in horizons:
        header += f" {'%s' % f'{h}d均值':>8} {'%s' % f'{h}d胜率':>8} {'%s' % f'{h}d样本':>8}"
    print(header)
    print("  " + "-" * 78)

    for regime in regimes_order:
        if regime not in summary:
            continue
        s = summary[regime]
        row = f"  {regime:<8}"
        for h in horizons:
            hd = s["horizons"].get(h, {})
            if hd:
                row += f" {hd['mean_return_pct']:>+7.1f}% {hd['win_rate_pct']:>7.0f}% {hd['n_observations']:>7}"
            else:
                row += f" {'--':>8} {'--':>8} {'--':>8}"
        print(row)

    print()
    print("  ── 元数据 ──")
    print(f"  {'Regime':<8} {'采样天数':>8} {'日均候选':>8} {'日均分':>8} {'总观察':>8}")
    print("  " + "-" * 42)
    for regime in regimes_order:
        if regime not in summary:
            continue
        m = summary[regime]["meta"]
        print(f"  {regime:<8} {m['n_sample_days']:>8} {m['avg_candidates_per_day']:>8.1f} "
              f"{m['avg_score']:>8.1f} {m['total_observations']:>8}")

    print()
    print("  ── 诊断 ──")

    # 核心判断
    chaos = summary.get("混沌市", {})
    rotation = summary.get("轮动市", {})
    trend = summary.get("趋势市", {})

    chaos_20d = chaos.get("horizons", {}).get(20, {})
    chaos_10d = chaos.get("horizons", {}).get(10, {})

    if chaos_20d:
        mean_20d = chaos_20d.get("mean_return_pct", 0)
        win_20d = chaos_20d.get("win_rate_pct", 0)

        if mean_20d > 1.0 and win_20d > 50:
            print(f"  ⚠️  混沌市选股 20d 收益 {mean_20d:+.1f}% 胜率 {win_20d:.0f}%")
            print(f"  → Selection Alpha 在混沌市依然存在！")
            print(f"  → 问题在 B 路线：Risk Definition 错了")
            print(f"  → V7 应重新定义「什么是风险」，而非调仓位公式")
        elif mean_20d > 0 and win_20d > 48:
            print(f"  混沌市选股 20d 收益 {mean_20d:+.1f}% 胜率 {win_20d:.0f}%")
            print(f"  → Selection Alpha 在混沌市微弱但存在")
            print(f"  → 偏 B 路线：Risk 可能过度否决")
        else:
            print(f"  混沌市选股 20d 收益 {mean_20d:+.1f}% 胜率 {win_20d:.0f}%")
            print(f"  → Selection Alpha 在混沌市确实衰减")
            print(f"  → 偏 A 路线：Exposure calibration 问题是主要的")

    # 轮动 vs 趋势对比
    rot_20d = rotation.get("horizons", {}).get(20, {})
    trend_20d = trend.get("horizons", {}).get(20, {})
    if rot_20d and trend_20d:
        print()
        print(f"  轮动市 20d: {rot_20d.get('mean_return_pct', 0):+.1f}% "
              f"vs 趋势市 20d: {trend_20d.get('mean_return_pct', 0):+.1f}%")

    print()
    print("=" * 80)


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="P0.5: Selection Return by Regime")
    parser.add_argument("--top-n", type=int, default=10, help="每日候选数")
    parser.add_argument("--step", type=int, default=5, help="采样步长（交易日）")
    parser.add_argument("--start", type=str, default="2019-01-02", help="起始日期")
    parser.add_argument("--end", type=str, default=None, help="结束日期")
    parser.add_argument("--save", action="store_true", help="保存每日明细 CSV")
    args = parser.parse_args()

    t0 = time.time()

    logger.info("Loading universe...")
    daily_data, industry_map = load_universe()

    result = run_experiment(
        daily_data, industry_map,
        top_n=args.top_n,
        sample_step=args.step,
        start_date=args.start,
        end_date=args.end,
    )

    elapsed = time.time() - t0
    logger.info(f"Experiment completed in {elapsed:.1f}s")

    print_report(result)

    if args.save:
        df = pd.DataFrame(result["daily_records"])
        out_path = ROOT / "output" / "selection_by_regime.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
        logger.info(f"Saved: {out_path}")

    return result


if __name__ == "__main__":
    main()
