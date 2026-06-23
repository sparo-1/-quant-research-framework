#!/usr/bin/env python3
"""
Regime Transition Replay — 回答 "市场正在变成什么"

核心问题：
  1. 每个 regime 平均持续多久？
  2. 从当前 regime 转移到其他 regime 的概率是多少？
  3. 每个 regime 的 hazard rate（存活 N 天后退出的概率）？
  4. 转移前有什么典型前兆信号？

输出：transition_matrix.json + 控制台报告
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict, Counter
from loguru import logger

from src.regime_classifier import RegimeClassifier
from src.cache_manager import CacheManager
from src.data_fetcher import get_industry_mapping
from src.config import DATA_DIR, OUTPUT_DIR

logger.add(sys.stderr, level="INFO")

REGIME_ORDER = ["混沌市", "轮动市", "趋势市"]


def load_all_daily_data() -> dict[str, pd.DataFrame]:
    cm = CacheManager(DATA_DIR)
    daily_data = {}
    daily_root = DATA_DIR / "daily"
    if not daily_root.exists():
        logger.error("No daily data directory")
        return daily_data
    for f in daily_root.rglob("*.parquet"):
        code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
        if code.isdigit() and len(code) == 6:
            df = cm.read_daily(code)
            if df is not None and not df.empty and len(df) > 30:
                daily_data[code] = df
    logger.info(f"Loaded {len(daily_data)} stocks")
    return daily_data


def compute_transition_matrix(regime_sequence: list[str]) -> dict:
    """P(next_regime | current_regime)"""
    counts = defaultdict(lambda: defaultdict(int))
    for i in range(len(regime_sequence) - 1):
        current = regime_sequence[i]
        next_r = regime_sequence[i + 1]
        counts[current][next_r] += 1

    matrix = {}
    for current in REGIME_ORDER:
        total = sum(counts[current].values())
        if total == 0:
            matrix[current] = {"to": {}, "total": 0}
            continue
        probs = {}
        for next_r in REGIME_ORDER:
            probs[next_r] = round(counts[current][next_r] / total, 3)
        matrix[current] = {"to": probs, "total": total}
    return matrix


def compute_durations(regime_sequence: list[str]) -> dict:
    """每个 regime 的平均持续时间、中位数、分布"""
    durations = defaultdict(list)
    current_regime = regime_sequence[0]
    current_len = 1

    for r in regime_sequence[1:]:
        if r == current_regime:
            current_len += 1
        else:
            durations[current_regime].append(current_len)
            current_regime = r
            current_len = 1
    durations[current_regime].append(current_len)

    stats = {}
    for regime in REGIME_ORDER:
        d = durations.get(regime, [])
        if not d:
            stats[regime] = {"mean_days": 0, "median_days": 0, "max_days": 0, "count": 0}
        else:
            arr = np.array(d)
            stats[regime] = {
                "mean_days": round(float(arr.mean()), 1),
                "median_days": round(float(np.median(arr)), 1),
                "max_days": int(arr.max()),
                "count": len(arr),
                "p25": round(float(np.percentile(arr, 25)), 1),
                "p75": round(float(np.percentile(arr, 75)), 1),
            }
    return stats


def compute_hazard_rate(regime_sequence: list[str]) -> dict:
    """每个 regime 的 hazard rate: 在第 N 天仍存活后，当天退出的条件概率"""
    # 提取每个 regime 的连续段
    segments = defaultdict(list)
    current_regime = regime_sequence[0]
    current_len = 1

    for r in regime_sequence[1:]:
        if r == current_regime:
            current_len += 1
        else:
            segments[current_regime].append(current_len)
            current_regime = r
            current_len = 1
    segments[current_regime].append(current_len)

    hazard = {}
    for regime in REGIME_ORDER:
        segs = segments.get(regime, [])
        if not segs:
            hazard[regime] = {}
            continue

        max_d = max(segs)
        hazard_curve = {}
        for d in range(1, max_d + 1):
            # 存活到第 d 天的段数
            survived = sum(1 for s in segs if s >= d)
            # 恰好在第 d 天结束的段数
            ended = sum(1 for s in segs if s == d)
            rate = ended / survived if survived > 0 else 0
            hazard_curve[str(d)] = {
                "survived": survived,
                "ended": ended,
                "rate": round(rate, 3),
            }
        hazard[regime] = hazard_curve
    return hazard


def compute_precursors(daily_data, industry_map, regime_sequence: list[str],
                       sample_dates: list, classifier: RegimeClassifier) -> dict:
    """识别转移前的 trendiness 轨迹模式"""
    precursors = defaultdict(lambda: defaultdict(list))

    for i in range(1, len(regime_sequence)):
        prev_r = regime_sequence[i - 1]
        curr_r = regime_sequence[i]
        if prev_r == curr_r:
            continue

        date = sample_dates[i]
        # Get trendiness values for the 10 days leading up to transition
        try:
            result = classifier.classify(daily_data, industry_map, date=date)
            precursors[f"{prev_r}->{curr_r}"]["trendiness_at_transition"].append(
                result.trendiness_score)
        except Exception:
            continue

    summary = {}
    for transition, metrics in precursors.items():
        summary[transition] = {}
        for key, vals in metrics.items():
            if vals:
                summary[transition][key] = {
                    "mean": round(float(np.mean(vals)), 3),
                    "std": round(float(np.std(vals)), 3),
                    "n": len(vals),
                }
    return summary


def print_report(matrix, durations, hazard, regime_counts: dict):
    """可视化报告"""
    print()
    print("=" * 70)
    print("   Regime Transition Analysis")
    print("=" * 70)

    # ── 频率 ──
    total_days = sum(regime_counts.values())
    print(f"\n  [出现频率] total={total_days} days")
    for r in REGIME_ORDER:
        n = regime_counts.get(r, 0)
        bar = "█" * int(n / max(total_days, 1) * 30)
        print(f"  {r:<6s} {n:>4d} ({n/max(total_days,1):5.1%}) {bar}")

    # ── 持续时间 ──
    print(f"\n  [持续时间 (days)]")
    print(f"  {'Regime':<8s} {'Mean':>6s} {'Med':>5s} {'P25':>5s} {'P75':>5s} {'Max':>5s} {'N':>5s}")
    print(f"  " + "-" * 45)
    for r in REGIME_ORDER:
        d = durations.get(r, {})
        print(f"  {r:<8s} {d.get('mean_days',0):>6.1f} {d.get('median_days',0):>5.1f} "
              f"{d.get('p25',0):>5.1f} {d.get('p75',0):>5.1f} {d.get('max_days',0):>5.0f} "
              f"{d.get('count',0):>5.0f}")

    # ── 转移矩阵 ──
    print(f"\n  [转移矩阵 P(next | current)]")
    header = f"  {'From→To':<14s}"
    for r in REGIME_ORDER:
        header += f" {r:<10s}"
    print(header)
    print(f"  " + "-" * 50)
    for current in REGIME_ORDER:
        row = f"  {current:<14s}"
        for next_r in REGIME_ORDER:
            p = matrix.get(current, {}).get("to", {}).get(next_r, 0)
            row += f" {p:.1%}".ljust(11)
        print(row)

    # ── 转移概率解读 ──
    print(f"\n  [关键转移路径]")
    for current in REGIME_ORDER:
        to_probs = matrix.get(current, {}).get("to", {})
        # Most likely next regime
        if to_probs:
            most_likely = max(to_probs, key=to_probs.get)
            p = to_probs[most_likely]
            if p > 0.3:
                print(f"  {current} → {most_likely}: {p:.0%} (最常见)")
            # Stay probability
            stay_p = to_probs.get(current, 0)
            print(f"  {current} → {current}: {stay_p:.0%} (自保持)")

    # ── Hazard rate summary ──
    print(f"\n  [Hazard Rate: 存活N天后退出的条件概率]")
    for r in REGIME_ORDER:
        h = hazard.get(r, {})
        if not h:
            continue
        # Pick key days
        key_days = ["1", "3", "5", "10"]
        parts = []
        for d in key_days:
            if d in h:
                rate = h[d]["rate"]
                parts.append(f"d{d}={rate:.0%}")
        if parts:
            print(f"  {r:<8s} {', '.join(parts)}")

    print()
    print("=" * 70)


def save_results(matrix, durations, hazard, regime_counts, output_path: Path):
    """保存完整结果到 JSON"""
    data = {
        "generated_at": datetime.now().isoformat(),
        "total_days": sum(regime_counts.values()),
        "regime_counts": dict(regime_counts),
        "transition_matrix": matrix,
        "durations": durations,
        "hazard_rate": hazard,
        "interpretation": _generate_interpretation(matrix, durations, hazard),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Saved: {output_path}")


def _generate_interpretation(matrix, durations, hazard) -> str:
    """生成人类可读的解读"""
    lines = []

    for r in REGIME_ORDER:
        d = durations.get(r, {})
        mean_d = d.get("mean_days", 0)
        to_probs = matrix.get(r, {}).get("to", {})

        # Regime character
        if mean_d <= 3:
            lines.append(f"{r}是短命状态(均值{mean_d}天)，通常快速转移到其他状态。")
        elif mean_d >= 10:
            lines.append(f"{r}是持久状态(均值{mean_d}天)，一旦进入容易长期锁定。")

        # Transition tendency
        if to_probs:
            stay = to_probs.get(r, 0)
            if stay > 0.7:
                lines.append(f"{r}自保持率{stay:.0%}，惯性极强。")
            elif stay < 0.4:
                lines.append(f"{r}自保持率仅{stay:.0%}，是过渡状态。")

    return "\n".join(lines)


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--min-date", default="2019-01-01")
    parser.add_argument("--step", type=int, default=5, help="采样间隔(天)")
    parser.add_argument("--save", action="store_true", default=True)
    args = parser.parse_args()

    # Load data
    logger.info("Loading daily data...")
    daily_data = load_all_daily_data()
    if not daily_data:
        logger.error("No data")
        return

    # Industry mapping
    industry_map = {}
    codes_sample = list(daily_data.keys())[:300]
    try:
        full_map = get_industry_mapping(codes_sample)
        industry_map = {c: i for c, i in full_map.items() if c in daily_data}
    except Exception:
        pass

    # Run classifier on every sample date
    classifier = RegimeClassifier()
    dates = sorted({d for df in daily_data.values() for d in df.index})
    dates = [d for d in dates if d >= pd.Timestamp(args.min_date)]
    sample_dates = dates[::args.step]

    regime_sequence = []
    regime_counts = Counter()
    trendiness_trajectory = []

    logger.info(f"Classifying {len(sample_dates)} dates ({sample_dates[0].date()} ~ {sample_dates[-1].date()})")
    for i, date in enumerate(sample_dates):
        if i % max(1, len(sample_dates) // 10) == 0:
            logger.info(f"  {i+1}/{len(sample_dates)} ({date.date()})")
        try:
            result = classifier.classify(daily_data, industry_map, date=date)
            regime_sequence.append(result.regime)
            regime_counts[result.regime] += 1
            trendiness_trajectory.append({
                "date": str(date.date()),
                "regime": result.regime,
                "trendiness": round(result.trendiness_score, 3),
            })
        except Exception:
            continue

    logger.info(f"Regime distribution: {dict(regime_counts)}")

    # Compute
    matrix = compute_transition_matrix(regime_sequence)
    durations = compute_durations(regime_sequence)
    hazard = compute_hazard_rate(regime_sequence)

    # Print
    print_report(matrix, durations, hazard, regime_counts)

    # Save
    if args.save:
        out = OUTPUT_DIR / "transitions" / "transition_analysis.json"
        save_results(matrix, durations, hazard, regime_counts, out)

        # Also save trajectory
        traj_path = OUTPUT_DIR / "transitions" / "regime_trajectory.json"
        traj_path.parent.mkdir(parents=True, exist_ok=True)
        traj_path.write_text(
            json.dumps({"trajectory": trendiness_trajectory}, ensure_ascii=False, indent=2),
            encoding="utf-8")


if __name__ == "__main__":
    main()
