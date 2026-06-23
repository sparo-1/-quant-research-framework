#!/usr/bin/env python3
"""
系统压力测试 — 三个维度检验模型真实能力

1. 去AI回测: 剔除AI核心龙头, 对比收益变化 → 回答"beta还是alpha"
2. 收益归因: 拆行业beta vs 选股alpha → 回答"钱从哪来"
3. 混沌模拟: 构造轮动+缩量市场 → 回答"换环境会不会崩"
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import numpy as np
import pandas as pd
from collections import defaultdict
from datetime import datetime
from loguru import logger

logger.add(sys.stderr, level="INFO")

from src.config import DAILY_DIR, POOL_DIR, OUTPUT_DIR, INDEX_CODE
from src.data_fetcher import _load_cache, get_industry_mapping
from src.cache_manager import CacheManager
from src.config import DATA_DIR

OUT = OUTPUT_DIR / "stress_test"
OUT.mkdir(parents=True, exist_ok=True)


# ═══════════════════════════════════════════════════════
# Test 1: 去AI回测
# ═══════════════════════════════════════════════════════

# AI核心龙头 (光模块/AI芯片/算力)
AI_CORE = [
    "300308",  # 中际旭创
    "300502",  # 新易盛
    "300394",  # 天孚通信
    "002281",  # 光迅科技
    "688256",  # 寒武纪
    "688041",  # 海光信息
    "601138",  # 工业富联
    "000977",  # 浪潮信息
    "603019",  # 中科曙光
    "688008",  # 澜起科技
    "603986",  # 兆易创新
    "002371",  # 北方华创
    "688111",  # 金山办公
]


def test_remove_ai_core():
    """对比有无AI核心股的收益"""
    logger.info("=" * 60)
    logger.info("TEST 1: AI Core Removal — Beta vs Alpha")
    logger.info("=" * 60)

    # Load existing backtest signals
    signals_path = OUTPUT_DIR / "backtest" / "stock_backtest_signals.csv"
    if not signals_path.exists():
        logger.error("No backtest signals found. Run run_stock_backtest.py first")
        return

    signals = pd.read_csv(signals_path)
    logger.info(f"Loaded {len(signals)} signals")

    # Tag AI core
    signals["is_ai_core"] = signals["code"].astype(str).str.zfill(6).isin(AI_CORE)
    n_ai = signals["is_ai_core"].sum()
    n_total = len(signals)
    logger.info(f"AI core signals: {n_ai}/{n_total} ({n_ai/n_total*100:.1f}%)")

    results = {}
    for horizon in ["fwd_1w", "fwd_2w", "fwd_4w"]:
        col = horizon
        if col not in signals.columns:
            # Try alternate names
            for c in signals.columns:
                if horizon.replace("fwd_", "forward_") in c or horizon in c:
                    col = c
                    break

        all_ret = signals[col].dropna()
        ai_ret = signals[signals["is_ai_core"]][col].dropna()
        non_ai_ret = signals[~signals["is_ai_core"]][col].dropna()

        results[horizon] = {
            "all_mean": all_ret.mean(),
            "all_winrate": (all_ret > 0).mean(),
            "ai_mean": ai_ret.mean(),
            "ai_winrate": (ai_ret > 0).mean(),
            "non_ai_mean": non_ai_ret.mean(),
            "non_ai_winrate": (non_ai_ret > 0).mean(),
            "ai_contribution": ai_ret.sum() / all_ret.sum() if all_ret.sum() != 0 else 0,
        }

    # Print results
    print(f"\n{'='*70}")
    print(f"  AI Core Removal — Return Comparison")
    print(f"{'='*70}")
    print(f"  {'Horizon':<12} {'All':>8} {'AI Core':>8} {'Non-AI':>8} {'AI贡献%':>10}")
    print(f"  {'':-<12} {'':->8} {'':->8} {'':->8} {'':->10}")
    for h, r in results.items():
        print(f"  {h:<12} {r['all_mean']:>7.1%} {r['ai_mean']:>7.1%} {r['non_ai_mean']:>7.1%} {r['ai_contribution']:>9.0%}")

    # Win rate comparison
    print(f"\n  Win Rate Comparison:")
    for h, r in results.items():
        print(f"  {h}: All={r['all_winrate']:.1%} | AI={r['ai_winrate']:.1%} | Non-AI={r['non_ai_winrate']:.1%}")

    # Verdict
    avg_ai_contrib = np.mean([r["ai_contribution"] for r in results.values()])
    print(f"\n  >>> AI Contribution to Total Return: {avg_ai_contrib:.0%}")
    if avg_ai_contrib > 0.60:
        print(f"  >>> VERDICT: HEAVILY BETA-DRIVEN. >60% returns from AI core.")
        print(f"  >>> System alpha contribution is secondary at best.")
    elif avg_ai_contrib > 0.35:
        print(f"  >>> VERDICT: SIGNIFICANT BETA EXPOSURE but some alpha exists.")
    else:
        print(f"  >>> VERDICT: Alpha appears real. AI core not dominant.")
    print(f"{'='*70}\n")

    return results


# ═══════════════════════════════════════════════════════
# Test 2: 收益归因
# ═══════════════════════════════════════════════════════

def test_attribution():
    """拆行业beta vs 选股alpha"""
    logger.info("=" * 60)
    logger.info("TEST 2: Return Attribution — Industry Beta vs Stock Alpha")
    logger.info("=" * 60)

    signals_path = OUTPUT_DIR / "backtest" / "stock_backtest_signals.csv"
    if not signals_path.exists():
        logger.error("No backtest signals found")
        return

    signals = pd.read_csv(signals_path)

    # Find return column
    ret_col = None
    for c in signals.columns:
        if "fwd_1w" in c or "forward_1w" in c:
            ret_col = c
            break
    if ret_col is None:
        logger.error("No forward return column found")
        return

    signals["ret"] = signals[ret_col]
    signals = signals.dropna(subset=["ret"])

    # 1. Overall stats
    overall_mean = signals["ret"].mean()
    overall_std = signals["ret"].std()
    logger.info(f"Overall: mean={overall_mean:.4f}, std={overall_std:.4f}, "
                f"sharpe(weekly)={overall_mean/overall_std:.2f}")

    # 2. Industry-level decomposition
    if "industry" in signals.columns:
        ind_returns = signals.groupby("industry")["ret"].agg(["mean", "std", "count"])
        ind_returns = ind_returns[ind_returns["count"] >= 10]
        ind_returns["sharpe"] = ind_returns["mean"] / ind_returns["std"]

        # Calculate: what if we just picked the average stock in each industry?
        # Industry beta = average industry return
        # Stock alpha = individual stock return - industry average
        industry_avg = signals.groupby("industry")["ret"].transform("mean")
        signals["industry_beta"] = industry_avg
        signals["stock_alpha"] = signals["ret"] - industry_avg

        total_var = signals["ret"].var()
        beta_var = signals["industry_beta"].var()
        alpha_var = signals["stock_alpha"].var()
        cov_term = 2 * signals["industry_beta"].cov(signals["stock_alpha"])

        # Variance decomposition
        print(f"\n{'='*70}")
        print(f"  Return Attribution — Variance Decomposition")
        print(f"{'='*70}")
        print(f"  Total variance:        {total_var:.6f}")
        print(f"  Industry beta:         {beta_var:.6f} ({beta_var/total_var*100:.1f}%)")
        print(f"  Stock alpha:           {alpha_var:.6f} ({alpha_var/total_var*100:.1f}%)")
        print(f"  Covariance:            {cov_term:.6f} ({cov_term/total_var*100:.1f}%)")
        print(f"  (beta+alpha+cov):      {beta_var+alpha_var+cov_term:.6f}")

        # Top/Bottom industries
        print(f"\n  Top Industries by Sharpe:")
        for ind, row in ind_returns.nlargest(5, "sharpe").iterrows():
            print(f"    {ind}: mean={row['mean']:.2%} sharpe={row['sharpe']:.2f} n={int(row['count'])}")
        print(f"\n  Bottom Industries:")
        for ind, row in ind_returns.nsmallest(5, "sharpe").iterrows():
            print(f"    {ind}: mean={row['mean']:.2%} sharpe={row['sharpe']:.2f} n={int(row['count'])}")

        # Alpha concentration
        alpha_by_stock = signals.groupby("code")["stock_alpha"].mean().sort_values()
        print(f"\n  Top 5 Stock Alpha:")
        for code, a in alpha_by_stock.tail(5).items():
            print(f"    {code}: alpha={a:.4f}")
        print(f"  Bottom 5 Stock Alpha:")
        for code, a in alpha_by_stock.head(5).items():
            print(f"    {code}: alpha={a:.4f}")
        print(f"{'='*70}\n")

        return {
            "overall_mean": overall_mean,
            "overall_sharpe": overall_mean / overall_std,
            "beta_share": beta_var / total_var,
            "alpha_share": alpha_var / total_var,
        }


# ═══════════════════════════════════════════════════════
# Test 3: 混沌市场模拟
# ═══════════════════════════════════════════════════════

def test_chaos_simulation():
    """构造恶劣市场环境测试系统抵抗能力"""
    logger.info("=" * 60)
    logger.info("TEST 3: Chaos Market Simulation")
    logger.info("=" * 60)

    cm = CacheManager(DATA_DIR)
    # Get a representative stock
    codes_to_test = ["300308", "600519", "000858", "002230", "601138"]
    daily_data = {}
    for code in codes_to_test:
        df = cm.read_daily(code)
        if df is not None and not df.empty and "close" in df.columns:
            daily_data[code] = df

    if not daily_data:
        logger.error("No daily data available")
        return

    # Pick the stock with most data as base
    base_code = max(daily_data, key=lambda c: len(daily_data[c]))
    base_df = daily_data[base_code]
    base_close = base_df["close"]
    base_returns = base_close.pct_change().dropna()

    logger.info(f"Base stock: {base_code}, {len(base_returns)} daily returns")

    # Scenarios
    scenarios = {}

    # Scenario 1: High-frequency rotation (no persistent trend)
    np.random.seed(42)
    rot_returns = base_returns.copy()
    # Flip direction every 2-5 days (rotation, no follow-through)
    n = len(rot_returns)
    signs = np.ones(n)
    block_len = 2
    for i in range(0, n, block_len):
        if np.random.random() < 0.55:  # 55% chance to flip direction
            signs[i:i+block_len] = -1
        else:
            signs[i:i+block_len] = 1
    rot_returns = np.abs(base_returns.values) * signs[:n] * 0.7  # Reduced magnitude
    scenarios["rotation"] = {
        "desc": "高频轮动: 方向每2-5天翻转, 无持续趋势",
        "returns": rot_returns,
    }

    # Scenario 2: Shrinking volume (liquidity crisis)
    vol_returns = base_returns.copy()
    vol_decay = np.linspace(1.0, 0.3, len(vol_returns))
    vol_returns = base_returns.values * vol_decay + np.random.normal(0, 0.005, len(vol_returns))
    scenarios["volume_shrink"] = {
        "desc": "持续缩量: 波动从1.0降至0.3, 流动性枯竭",
        "returns": vol_returns,
    }

    # Scenario 3: Whipsaw + false breakouts
    np.random.seed(123)
    whip_returns = base_returns.copy()
    n = len(whip_returns)
    # Add random spikes that immediately reverse
    for i in range(0, n, 10):
        idx = i + np.random.randint(0, 8)
        if idx < n:
            whip_returns.iloc[idx] = np.random.choice([0.05, -0.05])  # 5% spike
            if idx + 1 < n:
                whip_returns.iloc[idx + 1] = -whip_returns.iloc[idx] * 0.7  # Partial reversal
    scenarios["whipsaw"] = {
        "desc": "假突破频发: 每10天一次5%假突破+次日反转",
        "returns": whip_returns.values,
    }

    # Scenario 4: Extreme: no trend, high noise (pure random walk with noise)
    np.random.seed(99)
    rw_returns = np.random.normal(0, 0.02, len(base_returns))  # 2% daily noise, zero drift
    scenarios["random_walk"] = {
        "desc": "纯随机游走: 零漂移+2%日波动, 无任何结构",
        "returns": rw_returns,
    }

    # Evaluate: for each scenario, simulate momentum + reversal factor performance
    print(f"\n{'='*70}")
    print(f"  Chaos Simulation — Factor Performance Under Stress")
    print(f"{'='*70}")
    print(f"  {'Scenario':<20} {'Sharpe':>8} {'MaxDD':>8} {'WinRate':>8} {'MomEff':>8} {'RevEff':>8}")
    print(f"  {'':-<20} {'':->8} {'':->8} {'':->8} {'':->8} {'':->8}")

    # Baseline (real data)
    baseline = _eval_factor_perf(base_returns.values)
    print(f"  {'BASELINE (real)':<20} {baseline['sharpe']:>7.2f} {baseline['maxdd']:>7.1%} "
          f"{baseline['winrate']:>7.1%} {baseline['mom_pnl']:>7.1%} {baseline['rev_pnl']:>7.1%}")

    for name, sc in scenarios.items():
        perf = _eval_factor_perf(sc["returns"])
        scenarios[name]["perf"] = perf
        print(f"  {name:<20} {perf['sharpe']:>7.2f} {perf['maxdd']:>7.1%} "
              f"{perf['winrate']:>7.1%} {perf['mom_pnl']:>7.1%} {perf['rev_pnl']:>7.1%}")

    # Summary
    print(f"\n  Stress Test Summary:")
    for name, sc in scenarios.items():
        p = sc["perf"]
        issues = []
        if p["sharpe"] < 0:
            issues.append("Sharpe negative")
        if p["maxdd"] < -0.20:
            issues.append(f"MaxDD {p['maxdd']:.0%} catastrophic")
        if p["mom_pnl"] < -0.10:
            issues.append("Momentum destroyed")
        if p["rev_pnl"] < -0.10:
            issues.append("Reversal destroyed")
        status = "CRITICAL" if len(issues) >= 2 else ("WARNING" if issues else "OK")
        print(f"    [{status}] {sc['desc']}")
        if issues:
            print(f"           Issues: {', '.join(issues)}")

    print(f"{'='*70}\n")
    return scenarios


def _eval_factor_perf(returns: np.ndarray, window: int = 5) -> dict:
    """模拟动量+反转因子在给定收益序列上的表现"""
    rets = np.asarray(returns)
    n = len(rets)

    # Momentum: go long if past 5d return > 0
    mom_signals = np.zeros(n)
    for i in range(window, n):
        past_ret = rets[i-window:i].sum()
        mom_signals[i] = 1 if past_ret > 0 else -1
    mom_pnl = (mom_signals[window:] * rets[window:]).sum()

    # Reversal: go long if past 5d return < 0
    rev_signals = np.zeros(n)
    for i in range(window, n):
        past_ret = rets[i-window:i].sum()
        rev_signals[i] = 1 if past_ret < 0 else -1
    rev_pnl = (rev_signals[window:] * rets[window:]).sum()

    # Stats
    cum = np.cumprod(1 + rets)
    running_max = np.maximum.accumulate(cum)
    drawdown = (cum - running_max) / running_max
    maxdd = drawdown.min()

    sharpe = rets.mean() / rets.std() * np.sqrt(252) if rets.std() > 0 else 0
    winrate = (rets > 0).mean()

    return {
        "sharpe": sharpe,
        "maxdd": maxdd,
        "winrate": winrate,
        "mom_pnl": mom_pnl,
        "rev_pnl": rev_pnl,
    }


# ═══════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="System Stress Tests")
    parser.add_argument("--test", type=str, default="all",
                        choices=["all", "remove_ai", "attribution", "chaos"],
                        help="Which test to run")
    args = parser.parse_args()

    results = {}

    if args.test in ("all", "remove_ai"):
        results["remove_ai"] = test_remove_ai_core()

    if args.test in ("all", "attribution"):
        results["attribution"] = test_attribution()

    if args.test in ("all", "chaos"):
        results["chaos"] = test_chaos_simulation()

    # Save
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = OUT / f"stress_{timestamp}.json"
    # Convert any non-serializable objects
    clean_results = {}
    for k, v in results.items():
        if isinstance(v, dict):
            clean_results[k] = {kk: float(vv) if hasattr(vv, 'item') else vv
                               for kk, vv in v.items()}
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(clean_results, f, ensure_ascii=False, indent=2, default=str)
    logger.info(f"Results saved: {out_file}")


if __name__ == "__main__":
    main()
