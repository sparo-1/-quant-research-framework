#!/usr/bin/env python3
"""
C. 回测确定性审计 — 同配置连跑5次，验证完全一致
用法: python scripts/run_determinism_audit.py
输出: output/determinism_audit.json
"""
import sys, io, time, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
from scripts.run_portfolio_replay import load_universe, run_backtest
from loguru import logger

ROOT = Path(__file__).parent.parent


def main():
    logger.info("Determinism Audit: 5 identical runs, 1 process, same data")
    daily_data, industry_map = load_universe()

    config = dict(winner_mode=True, fixed_positions=15,
                  winner_multiplier=1.5, winner_max_pct=0.15,
                  state_machine=True)

    results = []
    for i in range(5):
        logger.info(f"Run {i+1}/5...")
        t0 = time.time()
        r = run_backtest(daily_data, industry_map, **config)
        elapsed = time.time() - t0
        results.append({
            "run": i + 1,
            "return": r["total_return_pct"],
            "sharpe": r["sharpe"],
            "mdd": r["max_drawdown_pct"],
            "win_rate": r["win_rate_pct"],
            "trades": r["total_trades"],
            "time_s": round(elapsed),
        })
        logger.info(f"  Ret={r['total_return_pct']:+.1f}% Sharpe={r['sharpe']:.3f} MDD={r['max_drawdown_pct']:.1f}% Trades={r['total_trades']}")

    # Verify consistency
    returns = [r["return"] for r in results]
    sharpes = [r["sharpe"] for r in results]
    mdd = [r["mdd"] for r in results]
    trades = [r["trades"] for r in results]

    ret_std = np.std(returns)
    sharpe_std = np.std(sharpes)
    passed = ret_std < 0.1 and sharpe_std < 0.001

    out = {
        "audit_date": str(__import__('datetime').date.today()),
        "config": "SM + Winner Mode + State Machine, 2019-2026",
        "n_runs": 5,
        "passed": passed,
        "return_std_pp": round(ret_std, 3),
        "sharpe_std": round(sharpe_std, 4),
        "runs": results,
    }

    out_path = ROOT / "output" / "determinism_audit.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=2)

    print()
    print("=" * 60)
    print("  C. Backtest Determinism Audit")
    print("=" * 60)
    label = f"{'Run':<6} {'Return':>10} {'Sharpe':>8} {'MDD':>8} {'Trades':>8}"
    print(f"  {label}")
    for r in results:
        print(f"  {r['run']:<6} {r['return']:>+9.1f}% {r['sharpe']:>8.3f} {r['mdd']:>+7.1f}% {r['trades']:>8}")
    print(f"  Return std: {ret_std:.3f}pp | Sharpe std: {sharpe_std:.4f}")
    print(f"  {'PASS' if passed else 'FAIL'}: {'deterministic' if passed else 'NON-DETERMINISTIC'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
