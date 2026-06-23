"""
P1.5: Single Position Limit Sweep — 赢家仓位上限扫描

核心问题（基金经理视角）：
  赢家究竟应该被配置到多少权重？
  P1 发现了真正的控制变量是 Single Position Limit，不是 Multiplier。

设计:
  - 固定 Winner Mode + 1.5x multiplier
  - 扫描 winner_max_pct: [0.08, 0.10, 0.12, 0.15, 0.20]
  - 0.08 = Baseline (同普通仓位，无额外倾斜)
  - 0.12 = P1已验证的最优点

输出:
  output/limit_sweep_<pct>_equity.csv
  output/limit_sweep_<pct>_trades.csv
  output/limit_sweep_summary.csv

用法:
  python scripts/run_position_limit_sweep.py
  python scripts/run_position_limit_sweep.py --limits 0.08,0.10,0.12,0.15,0.20,0.25
"""

import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_portfolio_replay import load_universe, run_backtest, DEFAULT_CAPITAL, MAX_POSITIONS

LIMITS = [0.08, 0.10, 0.12, 0.15, 0.20]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Single Position Limit 扫描")
    parser.add_argument("--limits", type=str,
                        default="0.08,0.10,0.12,0.15,0.20",
                        help="逗号分隔的上限列表")
    parser.add_argument("--multiplier", type=float, default=1.5,
                        help="Winner加仓倍数 (默认 1.5)")
    parser.add_argument("--start", type=str, default="2019-01-02")
    args = parser.parse_args()

    limits = [float(x.strip()) for x in args.limits.split(",")]
    OUTPUT_DIR = ROOT / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("P1.5: Single Position Limit Sweep")
    print(f"  Limits: {[f'{l*100:.0f}%' for l in limits]}")
    print(f"  Multiplier: {args.multiplier}x")
    print(f"  Mode: Fixed 15 + Winner Mode + {args.multiplier}x Sizing")
    print("=" * 80)

    t0 = time.time()
    print("\n[1/2] Loading universe...")
    daily_data, industry_map = load_universe()
    print(f"  {len(daily_data)} stocks, {time.time() - t0:.0f}s")

    results = []
    total = len(limits)

    for i, limit in enumerate(limits):
        pct_label = f"{limit*100:.0f}%"
        is_baseline = abs(limit - 0.08) < 0.01

        print(f"\n[{i + 2}/{total + 1}] Limit={pct_label}", end="")
        if is_baseline:
            print(" (Baseline — 8% 普通仓位上限)")
        else:
            print(f" (赢家可扩展到 {pct_label})")

        t_start = time.time()

        # limit=0.08 with multiplier=1.5: no room for ADD (can't exceed 8%)
        # So effectively it's the same as 1.0x baseline
        effective_mult = args.multiplier if limit > 0.08 else 1.0

        result = run_backtest(
            daily_data, industry_map,
            capital=DEFAULT_CAPITAL,
            start_date=args.start,
            max_positions=MAX_POSITIONS,
            fixed_positions=15,
            winner_mode=True,
            winner_multiplier=effective_mult,
            winner_max_pct=limit,
        )
        elapsed = time.time() - t_start

        # Save
        tag = f"{limit*100:.0f}pct"
        curve_path = OUTPUT_DIR / f"limit_sweep_{tag}_equity.csv"
        pd.DataFrame(result["equity_curve"]).to_csv(curve_path, index=False, encoding="utf-8-sig")

        trades_path = OUTPUT_DIR / f"limit_sweep_{tag}_trades.csv"
        trades_df = pd.DataFrame(result.get("trade_log", []))
        if not trades_df.empty:
            trades_df.to_csv(trades_path, index=False, encoding="utf-8-sig")

        n_adds = len(trades_df[trades_df["action"] == "ADD"]) if not trades_df.empty else 0

        summary = {
            "limit_pct": round(limit * 100, 0),
            "limit_label": pct_label,
            "total_return_pct": round(result.get("total_return_pct", 0), 2),
            "ann_return_pct": round(result.get("ann_return_pct", 0), 2),
            "max_drawdown_pct": round(result.get("max_drawdown_pct", 0), 2),
            "sharpe": round(result.get("sharpe", 0), 3),
            "calmar": round(result.get("calmar", 0), 2),
            "win_rate_pct": round(result.get("win_rate_pct", 0), 1),
            "avg_hold_days": round(result.get("avg_hold_days", 0), 1),
            "total_trades": result.get("total_trades", 0),
            "n_adds": n_adds,
            "elapsed_s": round(elapsed, 0),
        }
        results.append(summary)

        if not is_baseline and results:
            baseline = results[0]
            delta_return = summary["total_return_pct"] - baseline["total_return_pct"]
            delta_mdd = summary["max_drawdown_pct"] - baseline["max_drawdown_pct"]
            delta_sharpe = summary["sharpe"] - baseline["sharpe"]
            print(f"  {summary['total_return_pct']:+.2f}% (Δ{delta_return:+.1f}pp) | "
                  f"MDD {summary['max_drawdown_pct']:.1f}% (Δ{delta_mdd:+.1f}pp) | "
                  f"Sharpe {summary['sharpe']:.3f} (Δ{delta_sharpe:+.3f}) | "
                  f"ADD={n_adds} | {elapsed:.0f}s")
        else:
            print(f"  {summary['total_return_pct']:+.2f}% | "
                  f"MDD {summary['max_drawdown_pct']:.1f}% | "
                  f"Sharpe {summary['sharpe']:.3f} | {elapsed:.0f}s")

    # ── Summary ──
    print("\n" + "=" * 80)
    print("P1.5: Single Position Limit — 汇总")
    print("=" * 80)

    baseline = results[0] if results else None
    header = (f"{'Limit':>8} {'Total':>10} {'Δ vs 8%':>9} "
              f"{'Ann':>7} {'MDD':>7} {'Δ MDD':>8} "
              f"{'Sharpe':>7} {'Δ Sharpe':>9} {'Calmar':>7} "
              f"{'Win%':>6} {'ADDs':>6}")
    print(header)
    print("-" * len(header))

    for r in results:
        if baseline and abs(r["limit_pct"] - 8.0) > 0.1:
            d_ret = r["total_return_pct"] - baseline["total_return_pct"]
            d_mdd = r["max_drawdown_pct"] - baseline["max_drawdown_pct"]
            d_sharpe = r["sharpe"] - baseline["sharpe"]
            print(f"{r['limit_label']:>8} {r['total_return_pct']:>+9.2f}% {d_ret:>+8.1f}pp "
                  f"{r['ann_return_pct']:>+6.2f}% {r['max_drawdown_pct']:>6.1f}% {d_mdd:>+7.1f}pp "
                  f"{r['sharpe']:>6.3f} {d_sharpe:>+8.3f} {r['calmar']:>6.2f} "
                  f"{r['win_rate_pct']:>5.1f}% {r['n_adds']:>6}")
        else:
            print(f"{r['limit_label']:>8} {r['total_return_pct']:>+9.2f}% {'--':>9} "
                  f"{r['ann_return_pct']:>+6.2f}% {r['max_drawdown_pct']:>6.1f}% {'--':>8} "
                  f"{r['sharpe']:>6.3f} {'--':>9} {r['calmar']:>6.2f} "
                  f"{r['win_rate_pct']:>5.1f}% {r['n_adds']:>6}")

    # Best
    best_sharpe = max(results, key=lambda r: r["sharpe"])
    best_return = max(results, key=lambda r: r["total_return_pct"])
    best_calmar = max(results, key=lambda r: r["calmar"])

    print(f"\n  [BEST] Sharpe:  {best_sharpe['limit_label']} ({best_sharpe['sharpe']:.3f})")
    print(f"  [BEST] Return:  {best_return['limit_label']} ({best_return['total_return_pct']:+.2f}%)")
    print(f"  [BEST] Calmar:  {best_calmar['limit_label']} ({best_calmar['calmar']:.2f})")

    # Shape analysis
    print(f"\n  收益曲线形态: ", end="")
    returns_only = [r["total_return_pct"] for r in results]
    if returns_only[-1] > returns_only[0] * 1.3:
        print("持续上升 → 远未到极限 (情况B)")
    elif returns_only[-1] < returns_only[0] * 0.9:
        print("先升后降 → 存在最优集中度 (情况C)")
    else:
        print("接近饱和 → 12%左右已达最优 (情况A)")

    summary_path = OUTPUT_DIR / "limit_sweep_summary.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {summary_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
