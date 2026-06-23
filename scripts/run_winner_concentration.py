"""
P0.2 Winner Concentration — 不同 Position Count 的 PnL 集中度

Re-runs Fixed 6/9/15 with trade saving, extracts:
  - Top N% of trades → % of total PnL
  - Per-position-type winner contribution distribution
"""

import sys, time, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_portfolio_replay import load_universe, run_backtest, DEFAULT_CAPITAL, MAX_POSITIONS


def analyze_concentration(trade_log: list[dict], label: str):
    """分析赢家集中度"""
    sells = [t for t in trade_log if t.get("action") == "SELL"]
    if not sells:
        return None

    # 按 PnL 排序
    sells_sorted = sorted(sells, key=lambda x: x.get("pnl", 0), reverse=True)
    total_pnl = sum(s.get("pnl", 0) for s in sells_sorted)
    total_positive = sum(s.get("pnl", 0) for s in sells_sorted if s.get("pnl", 0) > 0)
    n_trades = len(sells_sorted)

    if total_pnl == 0:
        return None

    # 累计贡献
    results = {"label": label, "n_trades": n_trades, "total_pnl": round(total_pnl, 0),
               "total_positive_pnl": round(total_positive, 0)}

    for top_pct in [5, 10, 20, 30, 50]:
        n_top = max(1, int(n_trades * top_pct / 100))
        top_pnl = sum(s.get("pnl", 0) for s in sells_sorted[:n_top])
        results[f"top{top_pct}pct_contribution"] = round(top_pnl / total_pnl * 100, 1)

    # Absolute top N
    for top_n in [1, 2, 3, 5, 10]:
        top_pnl = sum(s.get("pnl", 0) for s in sells_sorted[:top_n])
        results[f"top{top_n}_contribution"] = round(top_pnl / total_pnl * 100, 1)

    # Loser contribution
    losers = [s for s in sells_sorted if s.get("pnl", 0) < 0]
    loser_pnl = sum(s.get("pnl", 0) for s in losers)
    results["loser_count"] = len(losers)
    results["loser_pnl_pct"] = round(loser_pnl / total_positive * 100, 1) if total_positive > 0 else 0

    # PnL distribution stats
    pnls = [s.get("pnl", 0) for s in sells_sorted]
    results["pnl_skew"] = round(float(pd.Series(pnls).skew()), 2)
    results["mean_pnl"] = round(np.mean(pnls), 0)
    results["median_pnl"] = round(np.median(pnls), 0)

    return results


def main():
    print("P0.2 Winner Concentration Analysis")
    print("=" * 60)

    # Load once
    t0 = time.time()
    daily_data, industry_map = load_universe()
    print(f"Loaded {len(daily_data)} stocks ({time.time()-t0:.0f}s)")

    results = []
    for count in [3, 6, 9, 15]:
        print(f"\nRunning Fixed {count}...")
        t1 = time.time()

        result = run_backtest(
            daily_data, industry_map,
            capital=DEFAULT_CAPITAL,
            start_date="2019-01-02",
            max_positions=count,
            fixed_positions=count,
        )

        trade_log = result.get("trade_log", [])
        elapsed = time.time() - t1

        conc = analyze_concentration(trade_log, f"Fixed {count}")
        if conc:
            conc["elapsed_s"] = round(elapsed, 0)
            conc["total_return_pct"] = result.get("total_return_pct", 0)
            results.append(conc)
            print(f"  Done: {elapsed:.0f}s, {conc['n_trades']} trades, "
                  f"Top20% contribution: {conc.get('top20pct_contribution', '?')}%")

        # Save trades
        if trade_log:
            out = ROOT / "output" / f"trades_fixed_{count}.csv"
            pd.DataFrame(trade_log).to_csv(out, index=False, encoding="utf-8-sig")

    # Summary table
    print("\n" + "=" * 70)
    print("Winner Concentration Summary")
    print("=" * 70)
    print(f"{'Config':<12} {'TotalRet':>8} {'Top3':>7} {'Top5':>7} {'Top20%':>7} {'Losers%':>8} {'Skew':>6}")
    print("-" * 60)
    for r in results:
        print(f"{r['label']:<12} {r.get('total_return_pct',0):>+7.1f}% "
              f"{r.get('top3_contribution',0):>6.1f}% "
              f"{r.get('top5_contribution',0):>6.1f}% "
              f"{r.get('top20pct_contribution',0):>6.1f}% "
              f"{r.get('loser_pnl_pct',0):>7.1f}% "
              f"{r.get('pnl_skew',0):>5.2f}")

    # Save summary
    summary_path = ROOT / "output" / "winner_concentration_summary.csv"
    pd.DataFrame(results).to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {summary_path}")


if __name__ == "__main__":
    main()
