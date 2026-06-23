"""
Winner Sizing — Day10 赢家加仓倍数扫描

核心问题（基金经理视角）：
  给赢家更多钱 — 加多少倍最优？
  1.0x（不加仓 / Baseline）、1.5x、2.0x、2.5x、3.0x

设计:
  - 固定 15 只持仓 + Winner Mode 作为 baseline
  - Day10 赢家 (d10_ret > 10%) 触发追加买入
  - 追加金额 = 当前市值 × (multiplier - 1.0)
  - 单票上限默认 12%（可通过 --winner-max-pct 调整）

输出:
  output/winnersize_<multiplier>_equity.csv     — 净值曲线
  output/winnersize_<multiplier>_trades.csv     — 交易日志
  output/winner_sizing_summary.csv              — 汇总

用法:
  python scripts/run_winner_sizing.py
  python scripts/run_winner_sizing.py --multipliers 1.0,1.5,2.0,3.0
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_portfolio_replay import load_universe, run_backtest, DEFAULT_CAPITAL, MAX_POSITIONS

# 默认扫描倍数（1.0 = Baseline, 不加仓）
WINNER_MULTIPLIERS = [1.0, 1.5, 2.0, 2.5, 3.0]
DEFAULT_WINNER_MAX_PCT = 0.12  # 单票上限


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Day10 赢家加仓倍数扫描")
    parser.add_argument("--multipliers", type=str, default="1.0,1.5,2.0,2.5,3.0",
                        help="逗号分隔的倍数列表 (默认: 1.0,1.5,2.0,2.5,3.0)")
    parser.add_argument("--max-pct", type=float, default=DEFAULT_WINNER_MAX_PCT,
                        help=f"赢家单票上限 (默认: {DEFAULT_WINNER_MAX_PCT})")
    parser.add_argument("--start", type=str, default="2019-01-02",
                        help="起始日期")
    args = parser.parse_args()

    multipliers = [float(x.strip()) for x in args.multipliers.split(",")]
    OUTPUT_DIR = ROOT / "output"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("Winner Sizing — Day10 赢家加仓倍数扫描")
    print(f"  Multipliers: {multipliers}")
    print(f"  Max Single Pct: {args.max_pct}")
    print(f"  Mode: Fixed 15 + Winner Mode + Winner Sizing")
    print(f"  Capital: {DEFAULT_CAPITAL:,.0f}")
    print("=" * 80)

    t0 = time.time()
    print("\n[1/2] Loading universe...")
    daily_data, industry_map = load_universe()
    print(f"  {len(daily_data)} stocks, {time.time() - t0:.0f}s")

    results = []
    total = len(multipliers)

    for i, mult in enumerate(multipliers):
        label = f"{mult:.1f}x"
        is_baseline = abs(mult - 1.0) < 0.01

        print(f"\n[{i + 2}/{total + 1}] Winner Sizing {label}", end="")
        if is_baseline:
            print(" (Baseline — 不加仓)")
        else:
            print(f" (追加 {(mult - 1) * 100:.0f}%)")

        t_start = time.time()

        result = run_backtest(
            daily_data, industry_map,
            capital=DEFAULT_CAPITAL,
            start_date=args.start,
            max_positions=MAX_POSITIONS,
            fixed_positions=15,
            winner_mode=True,
            winner_multiplier=mult,
            winner_max_pct=args.max_pct,
        )
        elapsed = time.time() - t_start

        # 保存净值曲线
        curve_path = OUTPUT_DIR / f"winnersize_{label.replace('.', 'p')}_equity.csv"
        curve_df = pd.DataFrame(result["equity_curve"])
        curve_df.to_csv(curve_path, index=False, encoding="utf-8-sig")

        # 保存交易日志（含 ADD 操作）
        trades_path = OUTPUT_DIR / f"winnersize_{label.replace('.', 'p')}_trades.csv"
        trades_df = pd.DataFrame(result.get("trade_log", []))
        if not trades_df.empty:
            trades_df.to_csv(trades_path, index=False, encoding="utf-8-sig")

        # 统计 ADD 操作次数
        n_adds = len(trades_df[trades_df["action"] == "ADD"]) if not trades_df.empty else 0

        summary = {
            "multiplier": mult,
            "label": label,
            "total_return_pct": round(result.get("total_return_pct", 0), 2),
            "ann_return_pct": round(result.get("ann_return_pct", 0), 2),
            "max_drawdown_pct": round(result.get("max_drawdown_pct", 0), 2),
            "sharpe": round(result.get("sharpe", 0), 3),
            "calmar": round(result.get("calmar", 0), 2),
            "win_rate_pct": round(result.get("win_rate_pct", 0), 1),
            "avg_hold_days": round(result.get("avg_hold_days", 0), 1),
            "total_trades": result.get("total_trades", 0),
            "n_adds": n_adds,
            "n_days": result.get("n_days", 0),
            "elapsed_s": round(elapsed, 0),
        }
        results.append(summary)

        # 计算 vs Baseline 的增量
        if not is_baseline and results:
            baseline = results[0]
            delta_return = summary["total_return_pct"] - baseline["total_return_pct"]
            delta_mdd = summary["max_drawdown_pct"] - baseline["max_drawdown_pct"]
            delta_sharpe = summary["sharpe"] - baseline["sharpe"]
            print(f"  {summary['total_return_pct']:+.2f}% (Δ{delta_return:+.1f}pp vs 1.0x) | "
                  f"MDD {summary['max_drawdown_pct']:.1f}% (Δ{delta_mdd:+.1f}pp) | "
                  f"Sharpe {summary['sharpe']:.3f} (Δ{delta_sharpe:+.3f}) | "
                  f"ADD={n_adds} | {elapsed:.0f}s")
        else:
            print(f"  {summary['total_return_pct']:+.2f}% | "
                  f"MDD {summary['max_drawdown_pct']:.1f}% | "
                  f"Sharpe {summary['sharpe']:.3f} | {elapsed:.0f}s")

    # ── 汇总 ──
    print("\n" + "=" * 80)
    print("Winner Sizing — 汇总 (vs 1.0x Baseline)")
    print("=" * 80)

    baseline = results[0] if results else None
    header = (f"{'Multiplier':>12} {'Total':>9} {'Δ vs 1x':>9} "
              f"{'Ann':>7} {'MDD':>7} {'Δ MDD':>8} "
              f"{'Sharpe':>7} {'Δ Sharpe':>9} {'Calmar':>7} "
              f"{'Win%':>6} {'ADDs':>6}")
    print(header)
    print("-" * len(header))

    for r in results:
        if baseline and abs(r["multiplier"] - 1.0) > 0.01:
            d_ret = r["total_return_pct"] - baseline["total_return_pct"]
            d_mdd = r["max_drawdown_pct"] - baseline["max_drawdown_pct"]
            d_sharpe = r["sharpe"] - baseline["sharpe"]
            print(f"{r['label']:>12} {r['total_return_pct']:>+8.2f}% {d_ret:>+8.1f}pp "
                  f"{r['ann_return_pct']:>+6.2f}% {r['max_drawdown_pct']:>6.1f}% {d_mdd:>+7.1f}pp "
                  f"{r['sharpe']:>6.3f} {d_sharpe:>+8.3f} {r['calmar']:>6.2f} "
                  f"{r['win_rate_pct']:>5.1f}% {r['n_adds']:>6}")
        else:
            print(f"{r['label']:>12} {r['total_return_pct']:>+8.2f}% {'--':>9} "
                  f"{r['ann_return_pct']:>+6.2f}% {r['max_drawdown_pct']:>6.1f}% {'--':>8} "
                  f"{r['sharpe']:>6.3f} {'--':>9} {r['calmar']:>6.2f} "
                  f"{r['win_rate_pct']:>5.1f}% {r['n_adds']:>6}")

    # 找最优
    best_sharpe = max(results, key=lambda r: r["sharpe"])
    best_return = max(results, key=lambda r: r["total_return_pct"])
    best_calmar = max(results, key=lambda r: r["calmar"])

    print(f"\n  [BEST] 最高 Sharpe:  {best_sharpe['label']} ({best_sharpe['sharpe']:.3f})")
    print(f"  [BEST] 最高 Total:   {best_return['label']} ({best_return['total_return_pct']:+.2f}%)")
    print(f"  [BEST] 最高 Calmar:  {best_calmar['label']} ({best_calmar['calmar']:.2f})")

    # 保存汇总
    summary_path = OUTPUT_DIR / "winner_sizing_summary.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {summary_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
