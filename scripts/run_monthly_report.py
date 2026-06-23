#!/usr/bin/env python3
"""
月度损益表 — 基金经理视角的回报分解。

用法:
  python scripts/run_monthly_report.py
"""

import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).parent.parent

def main():
    equity = pd.read_csv(ROOT / "output" / "portfolio_equity.csv")
    equity["date"] = pd.to_datetime(equity["date"])
    equity = equity.set_index("date")

    capital = 1_000_000
    final_value = equity["total_value"].iloc[-1]

    # ── 月度收益 ──
    monthly = equity["total_value"].resample("ME").last()
    monthly_ret = monthly.pct_change() * 100

    print("=" * 80)
    print("  月度损益表 — Full State Machine (2019-2026)")
    print("=" * 80)
    print(f"  初始资金: ¥{capital:,.0f}")
    print(f"  终值:     ¥{final_value:,.0f}")
    print(f"  总收益:   +{(final_value/capital - 1)*100:.1f}%")
    print(f"  月份数:   {len(monthly_ret.dropna())}")
    print()

    # ── 统计 ──
    rets = monthly_ret.dropna()
    n_months = len(rets)
    n_positive = (rets > 0).sum()
    n_negative = (rets < 0).sum()

    print(f"  月度统计:")
    print(f"    盈利月份: {n_positive} ({n_positive/n_months*100:.1f}%)")
    print(f"    亏损月份: {n_negative} ({n_negative/n_months*100:.1f}%)")
    print(f"    平均月收益: {rets.mean():+.2f}%")
    print(f"    中位数月收益: {rets.median():+.2f}%")
    print(f"    最佳月: {rets.idxmax().strftime('%Y-%m')} ({rets.max():+.2f}%)")
    print(f"    最差月: {rets.idxmin().strftime('%Y-%m')} ({rets.min():+.2f}%)")
    print(f"    月标准差: {rets.std():.2f}%")
    print(f"    月胜率: {n_positive/n_months*100:.1f}%")
    print()

    # ── 连续亏损 ──
    streak = 0
    max_streak = 0
    max_streak_start = None
    for d, r in rets.items():
        if r < 0:
            if streak == 0:
                streak_start = d
            streak += 1
            if streak > max_streak:
                max_streak = streak
                max_streak_start = streak_start
        else:
            streak = 0
    print(f"  最长连续亏损: {max_streak} 个月 (始于 {max_streak_start.strftime('%Y-%m') if max_streak_start else 'N/A'})")

    # ── 回撤持续时间 ──
    peak = equity["total_value"].cummax()
    drawdown = (equity["total_value"] / peak - 1) * 100

    # Find longest drawdown period
    in_dd = False
    dd_start = None
    max_dd_duration = 0
    current_dd_start = None
    for d, dd in drawdown.items():
        if dd < -0.5 and not in_dd:  # In drawdown
            in_dd = True
            current_dd_start = d
        elif dd > -0.1 and in_dd:  # Recovered
            duration = (d - current_dd_start).days
            if duration > max_dd_duration:
                max_dd_duration = duration
                dd_start = current_dd_start
            in_dd = False
    print(f"  最长回撤持续: {max_dd_duration} 天 ({max_dd_duration/30:.1f} 个月)")
    print()

    # ── 按年汇总 ──
    print(f"  {'年份':<6} {'收益':>10} {'正/负月':>10} {'最佳月':>10} {'最差月':>10}")
    print("  " + "-" * 55)

    for year in range(2019, 2027):
        y_data = rets[rets.index.year == year]
        if len(y_data) == 0:
            continue
        y_ret = (np.prod(1 + y_data/100) - 1) * 100
        pos = (y_data > 0).sum()
        neg = (y_data < 0).sum()
        best_m = y_data.idxmax().strftime('%b') if y_data.max() > 0 else "-"
        worst_m = y_data.idxmin().strftime('%b') if y_data.min() < 0 else "-"
        print(f"  {year:<6} {y_ret:>+9.1f}% {pos:>3}正/{neg:>3}负 "
              f"{best_m:>8}({y_data.max():+.1f}%) {worst_m:>8}({y_data.min():+.1f}%)")

    # ── 滚动 3 月 ──
    roll3 = monthly_ret.rolling(3).sum().dropna()
    print()
    print(f"  最差连续3月: {roll3.idxmin().strftime('%Y-%m')} ({roll3.min():+.2f}%)")
    print(f"  最佳连续3月: {roll3.idxmax().strftime('%Y-%m')} ({roll3.max():+.2f}%)")

    # ── 月度明细表 ──
    print()
    print("  ── 全月明细 ──")
    for d, r in rets.items():
        bar = "+" * int(r/2) if r > 0 else "-" * int(-r/2)
        print(f"  {d.strftime('%Y-%m')}: {r:>+6.2f}% {bar}")

    print("=" * 80)

    # Save
    monthly_df = pd.DataFrame({"return_pct": rets.round(2)})
    monthly_df.to_csv(ROOT / "output" / "monthly_returns.csv", encoding="utf-8-sig")


if __name__ == "__main__":
    main()
