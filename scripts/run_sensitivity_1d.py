#!/usr/bin/env python3
"""
R3: 1D Parameter Sensitivity — 单参数扫描（Short window: 2024-2025, ~2yr, ~504 trading days）

三组扫描:
  --param winner_max_pct  --range 0.08,0.20,0.01  (13 points)
  --param d10_winner      --range 0.07,0.14,0.01  (8 points)
  --param d20_upgrade     --range 0.15,0.30,0.03  (6 points)

用法:
  python scripts/run_sensitivity_1d.py --param winner_max_pct
"""

import sys, io, json, time, argparse
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.run_portfolio_replay import (
    load_universe, run_backtest, DEFAULT_CAPITAL, MAX_POSITIONS,
)
from loguru import logger

ROOT = Path(__file__).parent.parent

# Short window: 2024-2025 (~504 trading days) for speed
SHORT_START = "2024-01-02"
SHORT_END = "2025-12-31"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--param", type=str, required=True,
                        choices=["winner_max_pct", "d10_winner", "d20_upgrade"])
    parser.add_argument("--range", type=str, default=None,
                        help="min,max,step (e.g. 0.08,0.20,0.01)")
    args = parser.parse_args()

    # Default ranges
    ranges = {
        "winner_max_pct": (0.08, 0.20, 0.01),
        "d10_winner": (0.07, 0.14, 0.01),
        "d20_upgrade": (0.15, 0.30, 0.03),
    }
    if args.range:
        parts = args.range.split(",")
        rmin, rmax, rstep = float(parts[0]), float(parts[1]), float(parts[2])
    else:
        rmin, rmax, rstep = ranges[args.param]

    values = np.arange(rmin, rmax + rstep/2, rstep)

    logger.info(f"Loading universe for sensitivity scan: {args.param}")
    daily_data, industry_map = load_universe()

    base_kwargs = dict(
        winner_mode=True, fixed_positions=15,
        winner_multiplier=1.5, winner_max_pct=0.15,
        state_machine=True,
    )

    results = []
    t0 = time.time()

    for i, val in enumerate(values):
        val = round(val, 3)
        kwargs = base_kwargs.copy()
        kwargs[args.param] = val

        logger.info(f"  [{i+1}/{len(values)}] {args.param}={val}")
        r = run_backtest(daily_data, industry_map,
                         start_date=SHORT_START, end_date=SHORT_END,
                         **kwargs)
        results.append({
            "param": args.param,
            "value": val,
            "total_return_pct": r["total_return_pct"],
            "ann_return_pct": r["ann_return_pct"],
            "sharpe": r["sharpe"],
            "max_drawdown_pct": r["max_drawdown_pct"],
            "win_rate_pct": r["win_rate_pct"],
            "n_trades": r["total_trades"],
        })

        # Live output
        logger.info(f"    Return={r['total_return_pct']:+.1f}%  Sharpe={r['sharpe']:.3f}  MDD={r['max_drawdown_pct']:.1f}%")

    elapsed = time.time() - t0
    logger.info(f"Sensitivity scan completed in {elapsed:.1f}s")

    # ═══════════════════════════════════════════════
    # Output
    # ═══════════════════════════════════════════════
    print()
    print(f"={'='*70}")
    print(f"  R3: Sensitivity Scan — {args.param}")
    print(f"  Window: {SHORT_START} → {SHORT_END}")
    print(f"={'='*70}")
    print(f"  {'Value':>8} {'Return':>10} {'Sharpe':>8} {'MDD':>8} {'WinRate':>8} {'Trades':>7}")
    print("  " + "-" * 55)

    for r in results:
        print(f"  {r['value']:>8.3f} {r['total_return_pct']:>+9.1f}% "
              f"{r['sharpe']:>8.3f} {r['max_drawdown_pct']:>+7.1f}% "
              f"{r['win_rate_pct']:>7.1f}% {r['n_trades']:>7}")

    # Find best
    best = max(results, key=lambda x: x["sharpe"])
    print()
    print(f"  Best Sharpe:  {best['value']} → Sharpe {best['sharpe']:.3f}, Return {best['total_return_pct']:+.1f}%")
    print(f"  Default (15%): see above for comparison")

    # Shape: plateau vs spike
    sharpes = [r["sharpe"] for r in results]
    vals = [r["value"] for r in results]
    max_s = max(sharpes)
    min_s = min(sharpes)
    spread = max_s - min_s

    # Check if best is a spike (neighbors > 1 step away are much lower)
    best_idx = sharpes.index(max_s)
    neighbors = []
    if best_idx > 0:
        neighbors.append(sharpes[best_idx - 1])
    if best_idx < len(sharpes) - 1:
        neighbors.append(sharpes[best_idx + 1])

    if neighbors and (max_s - max(neighbors)) > spread * 0.3:
        shape = "SPIKE — 最优值明显高于邻居，可能是过拟合"
    elif spread < 0.15:
        shape = f"PLATEAU — 全区间 Sharpe 变化 < 0.15，参数鲁棒"
    else:
        shape = f"GENTLE CURVE — 有最优但非尖峰，spread={spread:.3f}"

    print(f"  Shape: {shape}")
    print(f"={'='*70}")

    # Save
    out = {
        "param": args.param,
        "window": f"{SHORT_START}-{SHORT_END}",
        "results": results,
        "best": {"value": best["value"], "sharpe": best["sharpe"]},
        "shape": shape,
    }
    out_path = ROOT / "output" / f"sensitivity_{args.param}.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
