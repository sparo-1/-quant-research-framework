#!/usr/bin/env python3
"""
R1: Bootstrap 置信区间 — 从回测交易日志和净值曲线计算统计置信度。

用法:
  python scripts/run_bootstrap_ci.py
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent

def main():
    # ── 加载数据 ──
    equity = pd.read_csv(ROOT / "output" / "portfolio_equity.csv")
    trades = pd.read_csv(ROOT / "output" / "portfolio_trades.csv")

    equity["date"] = pd.to_datetime(equity["date"])
    equity = equity.set_index("date")
    equity["daily_return"] = equity["total_value"].pct_change()
    daily_ret = equity["daily_return"].dropna()

    n_days = len(equity)
    n_years = n_days / 252
    capital = 1_000_000
    final_value = equity["total_value"].iloc[-1]
    total_return = (final_value / capital - 1) * 100
    ann_return = ((final_value / capital) ** (1 / n_years) - 1) * 100

    peak = equity["total_value"].cummax()
    drawdown = (equity["total_value"] / peak - 1) * 100
    max_dd = drawdown.min()

    sharpe = (daily_ret.mean() / daily_ret.std()) * np.sqrt(252) if daily_ret.std() > 0 else 0

    # 成本指标
    if "cost_total" in trades.columns:
        total_cost = trades["cost_total"].sum()
    else:
        # estimate from price * shares * rates
        trades["gross"] = trades["price"] * trades["shares"]
        sell_mask = trades["action"] == "SELL"
        total_cost = trades.loc[~sell_mask, "gross"].sum() * 0.00125 + trades.loc[sell_mask, "gross"].sum() * 0.00175

    # 胜率
    sells = trades[trades["action"] == "SELL"]
    win_rate = (sells["pnl"] > 0).mean() * 100 if not sells.empty and "pnl" in sells.columns else 0

    print("=" * 70)
    print("  R1: Bootstrap Confidence Intervals (1000 resamples)")
    print("=" * 70)
    print(f"  Full SM, 2019-2026, capital=1,000,000")
    print()

    # ═══════════════════════════════════════════════
    # Bootstrap: resample daily returns with replacement
    # ═══════════════════════════════════════════════

    n_bootstrap = 1000
    np.random.seed(42)
    daily_vals = daily_ret.values

    boot_returns = []
    boot_sharpes = []
    boot_dds = []
    boot_winrates = []

    for i in range(n_bootstrap):
        # Resample daily returns
        idx = np.random.choice(len(daily_vals), size=len(daily_vals), replace=True)
        sample_rets = daily_vals[idx]

        # Reconstruct equity curve
        sample_equity = capital * np.cumprod(1 + sample_rets)
        sample_equity = np.insert(sample_equity, 0, capital)

        # Metrics
        final = sample_equity[-1]
        total_r = (final / capital - 1) * 100
        boot_returns.append(total_r)

        ann_r = ((final / capital) ** (1 / n_years) - 1) * 100

        # Sharpe
        s = (sample_rets.mean() / sample_rets.std()) * np.sqrt(252) if sample_rets.std() > 0 else 0
        boot_sharpes.append(s)

        # Max DD
        peak = np.maximum.accumulate(sample_equity)
        dd = (sample_equity / peak - 1) * 100
        boot_dds.append(dd.min())

        # Win rate (from trade log — bootstrap trades too for this)
        if len(sells) > 0 and "pnl" in sells.columns:
            sell_idx = np.random.choice(len(sells), size=len(sells), replace=True)
            boot_winrates.append((sells.iloc[sell_idx]["pnl"] > 0).mean() * 100)

    boot_returns = np.array(boot_returns)
    boot_sharpes = np.array(boot_sharpes)
    boot_dds = np.array(boot_dds)

    def ci(arr, pct=95):
        lower = (100 - pct) / 2
        upper = 100 - lower
        return np.percentile(arr, [lower, upper])

    ret_ci = ci(boot_returns)
    sharpe_ci = ci(boot_sharpes)
    dd_ci = ci(boot_dds)

    print(f"  {'Metric':<25} {'Point Est':>10} {'95% CI Lower':>14} {'95% CI Upper':>14}")
    print("  " + "-" * 65)
    print(f"  {'Total Return':<25} {total_return:>+9.1f}% {ret_ci[0]:>+13.1f}% {ret_ci[1]:>+13.1f}%")
    print(f"  {'Annual Return':<25} {ann_return:>+9.1f}% {'':>14} {'':>14}")
    print(f"  {'Sharpe Ratio':<25} {sharpe:>10.3f} {sharpe_ci[0]:>14.3f} {sharpe_ci[1]:>14.3f}")
    print(f"  {'Max Drawdown':<25} {max_dd:>+9.1f}% {dd_ci[0]:>+13.1f}% {dd_ci[1]:>+13.1f}%")

    if len(boot_winrates) > 0:
        wr_ci = ci(np.array(boot_winrates))
        print(f"  {'Win Rate':<25} {win_rate:>9.1f}% {wr_ci[0]:>13.1f}% {wr_ci[1]:>13.1f}%")

    # Cost CI
    print()
    print(f"  Total Cost: {total_cost:,.0f}  ({total_cost / (final_value - capital) * 100:.1f}% of profit)")
    print(f"  Net Return: +{(final_value - total_cost) / capital * 100 - 100:.1f}%")

    # Judgment
    print()
    print("  ── 判定 ──")
    checks = []
    if sharpe_ci[0] > 0.5:
        checks.append(f"Sharpe 95% CI [{sharpe_ci[0]:.3f}, {sharpe_ci[1]:.3f}] 完全 > 0.5 → 统计显著为正")
    elif sharpe_ci[0] > 0:
        checks.append(f"Sharpe 95% CI [{sharpe_ci[0]:.3f}, {sharpe_ci[1]:.3f}] 下限 > 0 → 显著为正，但下限偏低")
    else:
        checks.append(f"Sharpe 95% CI [{sharpe_ci[0]:.3f}, {sharpe_ci[1]:.3f}] 包含 0 → 不显著")

    ret_spread = ret_ci[1] - ret_ci[0]
    checks.append(f"收益CI宽度: {ret_spread:.1f}pp — {'较窄' if ret_spread < 150 else '较宽，样本波动大'}")

    dd_spread = dd_ci[0] - dd_ci[1]  # DD is negative, lower bound is more negative
    checks.append(f"MDD CI: [{dd_ci[0]:.1f}%, {dd_ci[1]:.1f}%]")

    for c in checks:
        print(f"  {c}")

    print("=" * 70)

    # Save
    output = {
        "n_bootstrap": n_bootstrap,
        "metrics": {
            "total_return_pct": {"point": round(total_return, 1), "ci95_lower": round(ret_ci[0], 1), "ci95_upper": round(ret_ci[1], 1)},
            "sharpe": {"point": round(sharpe, 3), "ci95_lower": round(sharpe_ci[0], 3), "ci95_upper": round(sharpe_ci[1], 3)},
            "max_drawdown_pct": {"point": round(max_dd, 1), "ci95_lower": round(dd_ci[0], 1), "ci95_upper": round(dd_ci[1], 1)},
        },
        "boot_distributions": {
            "returns": boot_returns.tolist(),
            "sharpes": boot_sharpes.tolist(),
            "dds": boot_dds.tolist(),
        }
    }
    import json
    out_path = ROOT / "output" / "bootstrap_ci.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()
