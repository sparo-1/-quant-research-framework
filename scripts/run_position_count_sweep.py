"""
Position Count Attribution — 拆开 Capital Allocation 和 Opportunity Capacity

固定持仓数，不限制 exposure，让系统按单票 8% 上限自然部署。

输出:
  output/poscount_sweep_N.csv   — 净值曲线
  output/poscount_sweep_summary.csv — 汇总
"""

import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_portfolio_replay import load_universe, run_backtest, DEFAULT_CAPITAL, MAX_POSITIONS

POSITION_COUNTS = [3, 6, 9, 15]


def main():
    OUTPUT_DIR = ROOT / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Position Count Attribution — 固定持仓数 × 全量回测")
    print(f"  Counts: {POSITION_COUNTS}")
    print(f"  Capital: {DEFAULT_CAPITAL:,.0f}")
    print("=" * 80)

    t0 = time.time()
    print("\n[1/2] Loading universe...")
    daily_data, industry_map = load_universe()
    print(f"  {len(daily_data)} stocks, {time.time()-t0:.0f}s")

    results = []
    for i, count in enumerate(POSITION_COUNTS):
        print(f"\n[{i+2}/{len(POSITION_COUNTS)+1}] Fixed {count} positions")
        t_start = time.time()

        result = run_backtest(
            daily_data, industry_map,
            capital=DEFAULT_CAPITAL,
            start_date="2019-01-02",
            max_positions=count,
            fixed_positions=count,
        )
        elapsed = time.time() - t_start

        curve_path = OUTPUT_DIR / f"poscount_sweep_{count}.csv"
        curve_df = pd.DataFrame(result["equity_curve"])
        curve_df.to_csv(curve_path, index=False, encoding="utf-8-sig")

        summary = {
            "fixed_positions": count,
            "total_return_pct": round(result.get("total_return_pct", 0), 2),
            "ann_return_pct": round(result.get("ann_return_pct", 0), 2),
            "max_drawdown_pct": round(result.get("max_drawdown_pct", 0), 2),
            "sharpe": round(result.get("sharpe", 0), 3),
            "calmar": round(result.get("calmar", 0), 2),
            "n_days": result.get("n_days", 0),
            "elapsed_s": round(elapsed, 0),
        }
        results.append(summary)
        print(f"  Done: {summary['total_return_pct']:+.2f}% | MDD {summary['max_drawdown_pct']:.1f}% "
              f"| Sharpe {summary['sharpe']:.3f} | {elapsed:.0f}s")

    # ── 汇总 ──
    print("\n" + "=" * 80)
    print("Position Count Attribution — 汇总")
    print("=" * 80)
    print(f"{'Positions':>12} {'Total':>9} {'Ann':>7} {'MDD':>7} {'Sharpe':>7} {'Calmar':>7}")
    print("-" * 55)
    for r in results:
        print(f"{r['fixed_positions']:>10}只 {r['total_return_pct']:>+8.2f}% "
              f"{r['ann_return_pct']:>+6.2f}% {r['max_drawdown_pct']:>6.1f}% "
              f"{r['sharpe']:>6.3f} {r['calmar']:>6.2f}")

    summary_path = OUTPUT_DIR / "poscount_sweep_summary.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {summary_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
