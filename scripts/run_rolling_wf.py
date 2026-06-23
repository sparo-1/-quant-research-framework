#!/usr/bin/env python3
"""
R2: 滚动 Walk-Forward — 2年Train→1年Test，5个滚动窗口

回答核心问题：State Machine 在"未见过的市场环境"中是否有效？
特别关注 regime 迁移窗口：趋势→横盘(2021)、横盘→熊市(2022)

窗口:
  2019-2020 → 2021  (趋势→横盘，关键)
  2020-2021 → 2022  (混合→熊市，关键)
  2021-2022 → 2023  (横盘+熊→横盘)
  2022-2023 → 2024  (熊+横盘→趋势恢复)
  2023-2024 → 2025  (横盘+趋势→强趋势)

每窗口对比:
  Baseline WM Only vs WM+15%Limit vs Full State Machine

用法:
  python scripts/run_rolling_wf.py
"""

import sys, io, json, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

# 导入现有回测引擎
from scripts.run_portfolio_replay import (
    load_universe, run_backtest, DEFAULT_CAPITAL, MAX_POSITIONS,
)

from loguru import logger

ROOT = Path(__file__).parent.parent

# ═══════════════════════════════════════════════
# 滚动窗口定义
# ═══════════════════════════════════════════════

WINDOWS = [
    # (train_start, train_end, test_start, test_end, label)
    ("2019-01-02", "2020-12-31", "2021-01-04", "2021-12-31", "2019-20→2021 趋势→横盘"),
    ("2020-01-02", "2021-12-31", "2022-01-04", "2022-12-30", "2020-21→2022 混合→熊市"),
    ("2021-01-04", "2022-12-30", "2023-01-03", "2023-12-29", "2021-22→2023 横熊→横盘"),
    ("2022-01-04", "2023-12-29", "2024-01-02", "2024-12-31", "2022-23→2024 恢复→趋势"),
    ("2023-01-03", "2024-12-31", "2025-01-02", "2025-12-31", "2023-24→2025 趋势→强趋势"),
]

# 三个模型
MODELS = [
    ("Baseline WM", dict(winner_mode=True, fixed_positions=15)),
    ("WM +15%Limit", dict(winner_mode=True, fixed_positions=15,
                          winner_multiplier=1.5, winner_max_pct=0.15)),
    ("Full SM", dict(winner_mode=True, fixed_positions=15,
                     winner_multiplier=1.5, winner_max_pct=0.15,
                     state_machine=True)),
]


def run_one_window(daily_data, industry_map, train_start, train_end,
                   test_start, test_end, model_kwargs, label):
    """跑一个窗口的训练+测试。Train 用于"发现规则"（实际用固定参数），
    Test 用于验证外推。返回两个结果集。"""
    logger.info(f"  Train: {train_start} → {train_end}")
    train_r = run_backtest(
        daily_data, industry_map,
        start_date=train_start, end_date=train_end,
        **model_kwargs,
    )

    logger.info(f"  Test:  {test_start} → {test_end}")
    test_r = run_backtest(
        daily_data, industry_map,
        start_date=test_start, end_date=test_end,
        **model_kwargs,
    )

    return train_r, test_r


def main():
    t0 = time.time()

    logger.info("Loading universe...")
    daily_data, industry_map = load_universe()

    all_results = []

    for train_s, train_e, test_s, test_e, label in WINDOWS:
        logger.info(f"\n{'='*60}")
        logger.info(f"  Window: {label}")
        logger.info(f"{'='*60}")

        window_results = {"window": label, "train_period": f"{train_s[:4]}-{train_e[:4]}",
                          "test_period": f"{test_s[:4]}-{test_e[:4]}"}

        for model_name, kwargs in MODELS:
            logger.info(f"  Model: {model_name}")
            train_r, test_r = run_one_window(daily_data, industry_map,
                                              train_s, train_e, test_s, test_e,
                                              kwargs, label)

            window_results[model_name] = {
                "train": {
                    "total_return_pct": train_r["total_return_pct"],
                    "ann_return_pct": train_r["ann_return_pct"],
                    "sharpe": train_r["sharpe"],
                    "max_drawdown_pct": train_r["max_drawdown_pct"],
                    "win_rate_pct": train_r["win_rate_pct"],
                },
                "test": {
                    "total_return_pct": test_r["total_return_pct"],
                    "ann_return_pct": test_r["ann_return_pct"],
                    "sharpe": test_r["sharpe"],
                    "max_drawdown_pct": test_r["max_drawdown_pct"],
                    "win_rate_pct": test_r["win_rate_pct"],
                },
            }

            # SM vs Baseline gain in test period
            if model_name == "Full SM":
                baseline_test = window_results.get("Baseline WM", {}).get("test", {})
                if baseline_test:
                    sm_gain = test_r["total_return_pct"] - baseline_test["total_return_pct"]
                    sm_sharpe_gain = test_r["sharpe"] - baseline_test["sharpe"]
                    window_results["SM_vs_Baseline_test"] = {
                        "return_gain_pp": round(sm_gain, 1),
                        "sharpe_gain": round(sm_sharpe_gain, 3),
                    }

        all_results.append(window_results)

        # Save intermediate results after each window
        out_path = ROOT / "output" / "rolling_wf.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Window {len(all_results)}/6 saved: {out_path}")

    # ═══════════════════════════════════════════════
    # 输出 (use logger to avoid stdout close issues)
    # ═══════════════════════════════════════════════

    logger.info("=" * 100)
    logger.info("  R2: Rolling Walk-Forward — State Machine Cross-Regime Validation")
    logger.info("=" * 100)

    for wr in all_results:
        wl = wr["window"]
        for model_name, _ in MODELS:
            m = wr.get(model_name, {}).get("test", {})
            if not m:
                continue
            logger.info(f"  {wl:<28} {model_name:<18} "
                       f"Ret={m['total_return_pct']:>+7.1f}%  "
                       f"Sharpe={m['sharpe']:>.3f}  MDD={m['max_drawdown_pct']:>+6.1f}%")
        sm_gain = wr.get("SM_vs_Baseline_test", {})
        if sm_gain:
            logger.info(f"  {'':28} {'SM gain':>18} "
                       f"{sm_gain['return_gain_pp']:>+7.1f}pp  Sharpe {sm_gain['sharpe_gain']:>+7.3f}")

    # Summary
    sm_test_returns = []
    sm_test_sharpes = []
    sm_gains = []
    for wr in all_results:
        sm = wr.get("Full SM", {}).get("test", {})
        if sm:
            sm_test_returns.append(sm["total_return_pct"])
            sm_test_sharpes.append(sm["sharpe"])
        gain = wr.get("SM_vs_Baseline_test", {}).get("return_gain_pp")
        if gain is not None:
            sm_gains.append(gain)

    if sm_test_returns:
        arr_ret = np.array(sm_test_returns)
        arr_sharpe = np.array(sm_test_sharpes)
        logger.info(f"SM Test Return: mean={arr_ret.mean():+.1f}% std={arr_ret.std():.1f}% range=[{arr_ret.min():+.1f}%, {arr_ret.max():+.1f}%]")
        logger.info(f"SM Test Sharpe: mean={arr_sharpe.mean():.3f} std={arr_sharpe.std():.3f} range=[{arr_sharpe.min():.3f}, {arr_sharpe.max():.3f}]")
        logger.info(f"SM vs Baseline gain: mean={np.array(sm_gains).mean():+.1f}pp")
        all_positive = all(g > 0 for g in sm_gains)
        all_s_positive = all(s > 0 for s in sm_test_sharpes)
        logger.info(f"All gains positive: {all_positive} | All Sharpes positive: {all_s_positive}")

    elapsed = time.time() - t0
    logger.info(f"Rolling WF completed in {elapsed:.1f}s")


if __name__ == "__main__":
    main()
