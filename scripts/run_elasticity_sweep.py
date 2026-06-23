"""
V7.0 弹性测试 — 扫描 5 档 Exposure 全量回测

输出:
  output/elasticity_sweep_XX.csv   — 每档净值曲线
  output/elasticity_sweep_diag.csv — 每档 Deployment Stack 诊断
  output/elasticity_sweep_summary.csv — 汇总对比表
"""

import sys
import time
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_portfolio_replay import (
    load_universe, run_backtest, DEFAULT_CAPITAL, MAX_POSITIONS,
)
from run_portfolio_replay import logger as _base_logger
import logging

# 重定向 logger 到 stdout
logger = logging.getLogger("elasticity_sweep")

EXPOSURE_LEVELS = [0.20, 0.30, 0.40, 0.50, 0.60]
LABELS = {
    0.20: "20% (当前Chaos)",
    0.30: "30%",
    0.40: "40%",
    0.50: "50% (当前Rotation)",
    0.60: "60%",
}


def main():
    parser = argparse.ArgumentParser(description="V7.0 弹性测试 — 扫描 Exposure 五档")
    parser.add_argument("--start", type=str, default="2019-01-02")
    parser.add_argument("--end", type=str, default=None)
    parser.add_argument("--max-positions", type=int, default=MAX_POSITIONS)
    parser.add_argument("--levels", type=str, default="0.20,0.30,0.40,0.50,0.60",
                        help="逗号分隔的 exposure 档位")
    parser.add_argument("--skip-adaptive", action="store_true",
                        help="跳过 adaptive baseline")
    args = parser.parse_args()

    levels = [float(x) for x in args.levels.split(",")]

    OUTPUT_DIR = ROOT / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("V7.0 弹性测试 — Exposure 五档全量回测")
    print(f"  日期范围: {args.start} ~ {args.end or '最新'}")
    print(f"  Exposure 档位: {', '.join(f'{l*100:.0f}%' for l in levels)}")
    print(f"  Max Positions: {args.max_positions}")
    print("=" * 80)

    # ── 加载数据（只加载一次）──
    t0 = time.time()
    print("\n[1/2] 加载 Universe...")
    daily_data, industry_map = load_universe()
    n_stocks = len(daily_data)
    all_dates = set()
    for df in daily_data.values():
        all_dates.update(df.index)
    full_dates = sorted(all_dates)
    print(f"  {n_stocks} 只股票, {len(full_dates)} 个交易日, {time.time()-t0:.0f}s")

    # ── 逐档回测 ──
    results = []
    total_runs = len(levels)

    for i, exposure in enumerate(levels):
        label = LABELS.get(exposure, f"{exposure*100:.0f}%")
        print(f"\n[{i+2}/{total_runs+1}]" if i == 0 else f"\n[{i+1}/{total_runs}]")
        print(f"  Exposure = {exposure*100:.0f}% ({label})")
        print(f"  目标仓位 = {int(args.max_positions * exposure)} 只 (最少3)")

        t_start = time.time()
        result = run_backtest(
            daily_data, industry_map,
            capital=DEFAULT_CAPITAL,
            start_date=args.start,
            end_date=args.end,
            max_positions=args.max_positions,
            exposure_override=exposure,
        )
        elapsed = time.time() - t_start

        # 保存净值曲线
        if "equity_curve" in result:
            curve_path = OUTPUT_DIR / f"elasticity_sweep_{int(exposure*100):02d}.csv"
            curve_df = pd.DataFrame(result["equity_curve"])
            curve_df.to_csv(curve_path, index=False, encoding="utf-8-sig")

        # 保存诊断数据
        if "diagnostics" in result:
            diag_path = OUTPUT_DIR / f"elasticity_sweep_diag_{int(exposure*100):02d}.csv"
            diag_df = pd.DataFrame(result["diagnostics"])
            diag_df.to_csv(diag_path, index=False, encoding="utf-8-sig")

        summary = {
            "exposure": exposure,
            "label": label,
            "total_return_pct": result.get("total_return_pct", 0),
            "ann_return_pct": result.get("ann_return_pct", 0),
            "max_drawdown_pct": result.get("max_drawdown_pct", 0),
            "sharpe": result.get("sharpe", 0),
            "calmar": result.get("calmar", 0),
            "n_days": result.get("n_days", 0),
            "elapsed_s": round(elapsed, 0),
        }
        results.append(summary)

        print(f"  ✓ 完成: {summary['total_return_pct']:+.2f}% "
              f"| MDD {summary['max_drawdown_pct']:.1f}% "
              f"| Sharpe {summary['sharpe']:.2f} "
              f"| {elapsed:.0f}s")

    # ── 汇总表 ──
    print("\n" + "=" * 80)
    print("弹性测试汇总")
    print("=" * 80)
    print(f"{'Exposure':>10} {'标签':>20} {'总收益':>10} {'年化':>8} {'MDD':>8} {'Sharpe':>8} {'Calmar':>8}")
    print("-" * 80)
    best_return = max(results, key=lambda x: x["total_return_pct"])
    best_sharpe = max(results, key=lambda x: x["sharpe"])
    best_calmar = max(results, key=lambda x: x["calmar"])

    for r in results:
        markers = []
        if r["exposure"] == best_return["exposure"]:
            markers.append("★收益")
        if r["exposure"] == best_sharpe["exposure"]:
            markers.append("★Sharpe")
        if r["exposure"] == best_calmar["exposure"]:
            markers.append("★Calmar")
        marker_str = " " + ",".join(markers) if markers else ""
        print(f"{r['exposure']:>8.0%} {r['label']:>20} {r['total_return_pct']:>+9.2f}% "
              f"{r['ann_return_pct']:>+7.2f}% {r['max_drawdown_pct']:>7.1f}% "
              f"{r['sharpe']:>7.2f} {r['calmar']:>7.2f}{marker_str}")

    # 保存汇总
    summary_path = OUTPUT_DIR / "elasticity_sweep_summary.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\n汇总已保存: {summary_path}")
    print("=" * 80)

    return results


if __name__ == "__main__":
    main()
