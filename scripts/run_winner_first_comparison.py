#!/usr/bin/env python3
"""同一进程内 Baseline SM vs Winner-First 干净对比"""
import sys, io, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.run_portfolio_replay import load_universe, run_backtest
from loguru import logger

ROOT = Path(__file__).parent.parent

def main():
    logger.info("Loading universe (once)...")
    daily_data, industry_map = load_universe()

    base = dict(winner_mode=True, fixed_positions=15,
                winner_multiplier=1.5, winner_max_pct=0.15,
                state_machine=True)

    # Run 1: Baseline
    logger.info("=== Run 1: Baseline SM ===")
    t0 = time.time()
    r1 = run_backtest(daily_data, industry_map, **base)
    t1 = time.time() - t0
    logger.info(f"Baseline done in {t1:.0f}s")

    # Run 2: Winner-First
    logger.info("=== Run 2: Winner-First ===")
    base['winner_first'] = True
    t0 = time.time()
    r2 = run_backtest(daily_data, industry_map, **base)
    t2 = time.time() - t0
    logger.info(f"Winner-First done in {t2:.0f}s")

    # Save JSON FIRST (before any print that might crash)
    cb1 = r1.get('cost_breakdown', {})
    cb2 = r2.get('cost_breakdown', {})
    out = {
        "baseline": {"return": r1["total_return_pct"], "sharpe": r1["sharpe"], "mdd": r1["max_drawdown_pct"],
                      "ann_return": r1["ann_return_pct"], "win_rate": r1["win_rate_pct"],
                      "cost": cb1.get("total_cost", 0), "cost_pct": cb1.get("cost_pct_return", 0)},
        "winner_first": {"return": r2["total_return_pct"], "sharpe": r2["sharpe"], "mdd": r2["max_drawdown_pct"],
                          "ann_return": r2["ann_return_pct"], "win_rate": r2["win_rate_pct"],
                          "cost": cb2.get("total_cost", 0), "cost_pct": cb2.get("cost_pct_return", 0)},
        "delta_return_pp": round(r2["total_return_pct"] - r1["total_return_pct"], 1),
        "delta_sharpe": round(r2["sharpe"] - r1["sharpe"], 3),
    }
    with open(ROOT / "output" / "winner_first_comparison.json", 'w') as f:
        json.dump(out, f, indent=2)
    logger.info("Results saved to output/winner_first_comparison.json")

    # Output via logger only (no print)
    logger.info("=" * 60)
    logger.info(f"Baseline:    Ret={r1['total_return_pct']:+.1f}%  Sharpe={r1['sharpe']:.3f}  MDD={r1['max_drawdown_pct']:.1f}%  Cost/P={cb1.get('cost_pct_return',0):.1f}%")
    logger.info(f"WinnerFirst: Ret={r2['total_return_pct']:+.1f}%  Sharpe={r2['sharpe']:.3f}  MDD={r2['max_drawdown_pct']:.1f}%  Cost/P={cb2.get('cost_pct_return',0):.1f}%")
    logger.info(f"Delta:       {out['delta_return_pp']:+.1f}pp  Sharpe {out['delta_sharpe']:+.3f}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()
