#!/usr/bin/env python3
"""
State Backtest — 验证 regime label 的统计意义

回答核心问题：
  - trend 之后，继续涨的概率是多少？
  - rotation 之后，alpha 还在但波动多大？
  - chaos 之后，breakout 成功率是否暴跌？

输出：每个 regime 的 5/10/20 天 forward return 分布 + 统计摘要
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from collections import defaultdict
from loguru import logger

from src.regime_classifier import RegimeClassifier
from src.cache_manager import CacheManager
from src.data_fetcher import get_industry_mapping
from src.config import DATA_DIR

logger.add(sys.stderr, level="INFO")


def load_all_daily_data() -> dict[str, pd.DataFrame]:
    """加载缓存中所有股票的日线数据"""
    cm = CacheManager(DATA_DIR)
    daily_data = {}
    daily_root = DATA_DIR / "daily"

    if not daily_root.exists():
        logger.error("No daily data directory found")
        return daily_data

    for f in daily_root.rglob("*.parquet"):
        code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
        if code.isdigit() and len(code) == 6:
            df = cm.read_daily(code)
            if df is not None and not df.empty and len(df) > 30:
                daily_data[code] = df

    logger.info(f"Loaded {len(daily_data)} stocks from cache")
    return daily_data


def get_common_dates(daily_data: dict[str, pd.DataFrame],
                     min_date: str = "2019-01-01",
                     max_date: str = None) -> list[pd.Timestamp]:
    """获取所有股票的共同交易日"""
    all_dates = set()
    for df in daily_data.values():
        all_dates.update(df.index)

    dates = sorted(d for d in all_dates
                   if d >= pd.Timestamp(min_date))
    if max_date:
        dates = [d for d in dates if d <= pd.Timestamp(max_date)]
    return dates


def compute_forward_returns(daily_data: dict[str, pd.DataFrame],
                            date: pd.Timestamp,
                            horizon: int) -> dict[str, float]:
    """计算每个股票从 date 开始 horizon 天后的 forward return"""
    fwd_rets = {}
    for code, df in daily_data.items():
        if "close" not in df.columns or date not in df.index:
            continue
        idx = df.index.get_loc(date)
        future_idx = idx + horizon
        if future_idx >= len(df):
            continue
        start_price = df["close"].iloc[idx]
        end_price = df["close"].iloc[future_idx]
        fwd_rets[code] = float(end_price / start_price - 1)
    return fwd_rets


def compute_breakout_success(daily_data: dict[str, pd.DataFrame],
                             date: pd.Timestamp,
                             horizon: int) -> dict[str, bool]:
    """检测 horizon 天内的 breakout follow-through
    返回: {code: True if breakout continued up, False otherwise}
    """
    results = {}
    for code, df in daily_data.items():
        if "close" not in df.columns or date not in df.index:
            continue
        idx = df.index.get_loc(date)
        if idx < 20 or idx + horizon >= len(df):
            continue
        # Check if broke 20d high
        high20 = df["close"].iloc[idx-20:idx].max()
        breakout = df["close"].iloc[idx] >= high20 * 0.98
        if breakout:
            continue_up = df["close"].iloc[idx + horizon] > df["close"].iloc[idx]
            results[code] = continue_up
    return results


def run_backtest(daily_data: dict = None,
                 step: int = 5,
                 progress: bool = True) -> dict:
    """
    主回测流程。

    step: 每隔几天采样一次（避免相邻日高度相关）
    返回: {regime: {horizon_h: {mean_ret, median_ret, win_rate, max_dd, std, n}}}
    """
    if daily_data is None:
        daily_data = load_all_daily_data()

    if not daily_data:
        logger.error("No data loaded")
        return {}

    classifier = RegimeClassifier()
    dates = get_common_dates(daily_data)
    logger.info(f"Common dates: {len(dates)} ({dates[0].date()} ~ {dates[-1].date()})")

    # Get industry mapping
    industry_map = {}
    codes_sample = list(daily_data.keys())[:300]
    try:
        full_map = get_industry_mapping(codes_sample)
        industry_map = {c: i for c, i in full_map.items() if c in daily_data}
    except Exception:
        pass

    horizons = [5, 10, 20]

    # 存储结果: regime -> horizon -> list of metrics
    results = defaultdict(lambda: defaultdict(lambda: {
        "forward_rets": [],
        "breakout_successes": [],
    }))

    regime_counts = defaultdict(int)
    sample_dates = dates[::step]
    total = len(sample_dates)

    for i, date in enumerate(sample_dates):
        if progress and i % max(1, total // 20) == 0:
            logger.info(f"Backtest: {i+1}/{total} ({date.date()})")

        # Classify regime at this date (using only data up to this date)
        try:
            result = classifier.classify(daily_data, industry_map, date=date)
            regime = result.regime
            regime_counts[regime] += 1
        except Exception:
            continue

        # Compute forward returns for each horizon
        for h in horizons:
            if date + pd.Timedelta(days=h * 2) > dates[-1]:
                continue  # Not enough future data

            fwd_rets = compute_forward_returns(daily_data, date, h)
            if fwd_rets:
                results[regime][h]["forward_rets"].extend(fwd_rets.values())

            # Breakout follow-through (only for 5 and 10 day)
            if h <= 10:
                bo_results = compute_breakout_success(daily_data, date, h)
                if bo_results:
                    results[regime][h]["breakout_successes"].extend(bo_results.values())

    # Aggregate statistics
    stats = {}
    for regime in ["趋势市", "轮动市", "混沌市"]:
        stats[regime] = {
            "count": regime_counts.get(regime, 0),
            "pct": regime_counts.get(regime, 0) / max(sum(regime_counts.values()), 1),
        }
        for h in horizons:
            rets = results[regime][h]["forward_rets"]
            if len(rets) < 10:
                stats[regime][f"h{h}"] = {"n": len(rets), "note": "insufficient data"}
                continue

            rets_arr = np.array(rets)
            bo = results[regime][h]["breakout_successes"]
            bo_rate = sum(bo) / len(bo) if bo else None

            stats[regime][f"h{h}"] = {
                "n": len(rets_arr),
                "mean_ret": round(float(np.mean(rets_arr)) * 100, 2),
                "median_ret": round(float(np.median(rets_arr)) * 100, 2),
                "std": round(float(np.std(rets_arr)) * 100, 2),
                "win_rate": round(float(np.mean(rets_arr > 0)) * 100, 1),
                "max_dd": round(float(np.min(rets_arr)) * 100, 2),
                "best": round(float(np.max(rets_arr)) * 100, 2),
                "breakout_ft": round(bo_rate * 100, 1) if bo_rate is not None else None,
            }

    return stats


def print_report(stats: dict):
    """打印可读的报告"""
    print("\n" + "=" * 72)
    print("  市场环境分类器 — 跨周期统计验证")
    print("=" * 72)

    for regime in ["趋势市", "轮动市", "混沌市"]:
        rs = stats.get(regime, {})
        if not rs:
            continue

        label = regime
        count = rs.get("count", 0)
        pct = rs.get("pct", 0) * 100
        print(f"\n  {label}  [{count}天, {pct:.1f}%]")
        print(f"  {'─' * 55}")

        for h in [5, 10, 20]:
            key = f"h{h}"
            hstat = rs.get(key, {})
            if not hstat or "note" in hstat:
                print(f"    {h}日: {hstat.get('note', 'N/A')}")
                continue

            print(f"    {h}日后: "
                  f"均值={hstat['mean_ret']:+.2f}%  "
                  f"中位数={hstat['median_ret']:+.2f}%  "
                  f"胜率={hstat['win_rate']:.0f}%  "
                  f"最大回撤={hstat['max_dd']:+.2f}%  "
                  f"样本={hstat['n']}", end="")
            if hstat.get("breakout_ft") is not None:
                print(f"  突破延续率={hstat['breakout_ft']:.0f}%", end="")
            print()

    # Key insights
    print(f"\n  {'─' * 55}")
    print("  关键发现:")
    print(f"  {'─' * 55}")

    trend_5 = stats.get("趋势市", {}).get("h5", {})
    chaos_5 = stats.get("混沌市", {}).get("h5", {})

    if trend_5 and "mean_ret" in trend_5 and chaos_5 and "mean_ret" in chaos_5:
        alpha_spread = trend_5["mean_ret"] - chaos_5["mean_ret"]
        print(f"  趋势市 vs 混沌市 5日收益差: {alpha_spread:+.2f}%")
        print(f"  -> 市场分类 {'具有' if abs(alpha_spread) > 0.5 else '仅有有限'} 预测力")

    # Risk comparison
    for h in [10, 20]:
        trend_h = stats.get("趋势市", {}).get(f"h{h}", {})
        rot_h = stats.get("轮动市", {}).get(f"h{h}", {})
        chaos_h = stats.get("混沌市", {}).get(f"h{h}", {})
        if all(k in hstat for k in ["mean_ret"] for hstat in [trend_h, rot_h, chaos_h]):
            scores = [("趋势市", trend_h.get("mean_ret", -99)),
                      ("轮动市", rot_h.get("mean_ret", -99)),
                      ("混沌市", chaos_h.get("mean_ret", -99))]
            best = max(scores, key=lambda x: x[1])
            worst = min(scores, key=lambda x: x[1])
            print(f"  {h}日: 最优={best[0]}({best[1]:+.2f}%) "
                  f"最差={worst[0]}({worst[1]:+.2f}%)")

    print()


def save_report(stats: dict, path: Path = None):
    """保存 JSON 报告"""
    if path is None:
        path = Path(__file__).parent.parent / "output" / "stress_test" / "state_backtest.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    import json
    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "stats": stats,
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    logger.info(f"Report saved to {path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="State Backtest")
    parser.add_argument("--step", type=int, default=5, help="采样间隔（天）")
    parser.add_argument("--save", action="store_true", help="保存 JSON 报告")
    args = parser.parse_args()

    logger.info("Loading data...")
    daily_data = load_all_daily_data()
    if not daily_data:
        logger.error("No daily data found. Run download first.")
        sys.exit(1)

    logger.info(f"Running backtest with step={args.step}...")
    stats = run_backtest(daily_data, step=args.step)
    print_report(stats)

    if args.save:
        save_report(stats)
