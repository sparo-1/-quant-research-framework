"""
P2: Day10 10-15% Divergence Band — 分歧带分析

核心问题: 两个Day10 +12%的股票，一个变+50%，一个变-5%。为什么？
目标: 在分歧带中找到区分超级赢家和未来输家的额外信号。

分析维度:
  1. Entry Score — 入场时有什么不同？
  2. Day20 Return — 第20天确认了什么？
  3. 持有天数 — 谁活得更久？
  4. 行业分布 — 某些行业的分歧更小？
  5. 年份分布 — 某些年份分歧更大？
  6. 动量/波动率变化 — 从Day10到Day20发生了什么？

输入: output/portfolio_trades.csv (含d10_return, d20_return)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"


def load_trades(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    sells = df[df["action"] == "SELL"].copy()
    if "d10_return" not in sells.columns:
        print("[ERROR] 缺少 d10_return 列")
        sys.exit(1)
    sells["d10_pct"] = sells["d10_return"] * 100
    return sells


def analyze_divergence(sells: pd.DataFrame):
    """核心分析：10-15% 分歧带"""
    # 筛选分歧带
    band = sells[(sells["d10_pct"] >= 10) & (sells["d10_pct"] < 15)].copy()
    print(f"\n分歧带 (10-15%): {len(band)} 笔交易")

    # 按最终结果分组
    band["outcome"] = pd.cut(band["pnl_pct"],
        bins=[float("-inf"), 0, 15, 35, float("inf")],
        labels=["Loser (<0%)", "Moderate (0-15%)", "Winner (15-35%)", "Super (>35%)"])

    print(f"\n{'最终分组':>20} {'笔数':>6} {'占比':>7} {'均PnL':>9} {'均Entry':>9} {'均D10':>8} {'均D20':>9} {'均持':>6}")
    print("-" * 80)

    for label in ["Loser (<0%)", "Moderate (0-15%)", "Winner (15-35%)", "Super (>35%)"]:
        sub = band[band["outcome"] == label]
        n = len(sub)
        if n == 0:
            continue
        mp = sub["pnl_pct"].mean()
        me = sub["entry_score"].mean()
        m10 = sub["d10_pct"].mean()
        md = sub["days_held"].mean()
        m20 = sub["d20_return"].mean() * 100 if "d20_return" in sub.columns and sub["d20_return"].notna().sum() > 3 else 0
        print(f"  {label:>20} {n:>6} {n/len(band)*100:>6.1f}% {mp:>+8.2f}% {me:>8.1f} {m10:>+7.2f}% {m20:>+8.2f}% {md:>5.0f}d")

    # ---- 核心: Entry Score 区分力 ----
    print(f"\n--- Entry Score 区分力 ---")
    super_w = band[band["pnl_pct"] > 35]
    losers = band[band["pnl_pct"] < 0]
    print(f"  Super Winner (>35%): Entry均值={super_w['entry_score'].mean():.1f}, 中位={super_w['entry_score'].median():.1f}")
    print(f"  Loser (<0%):        Entry均值={losers['entry_score'].mean():.1f}, 中位={losers['entry_score'].median():.1f}")
    print(f"  差异: {super_w['entry_score'].mean() - losers['entry_score'].mean():+.1f} 分")

    # ---- Day20 Return 区分力 ----
    if "d20_return" in band.columns:
        print(f"\n--- Day20 Return 区分力 ---")
        for label in ["Super (>35%)", "Winner (15-35%)", "Moderate (0-15%)", "Loser (<0%)"]:
            sub = band[band["outcome"] == label]
            d20 = sub[sub["d20_return"].notna()]
            if len(d20) >= 3:
                print(f"  {label:>20}: D20均值={d20['d20_return'].mean()*100:+.2f}%, "
                      f"D20正%={(d20['d20_return']>0).mean()*100:.0f}%, "
                      f"D20>10%={(d20['d20_return']>0.1).mean()*100:.0f}%")

    # ---- 持有天数 vs 结果 ----
    print(f"\n--- 持有天数 × 结果 ---")
    for label in ["Super (>35%)", "Winner (15-35%)", "Moderate (0-15%)", "Loser (<0%)"]:
        sub = band[band["outcome"] == label]
        if len(sub) >= 3:
            print(f"  {label:>20}: 均持={sub['days_held'].mean():.0f}d, "
                  f"中位={sub['days_held'].median():.0f}d, "
                  f"P25={sub['days_held'].quantile(0.25):.0f}d, "
                  f"P75={sub['days_held'].quantile(0.75):.0f}d")

    # ---- D10 子区间细分 ----
    print(f"\n--- D10子区间 × 最终结果 ---")
    bins = [10, 11, 12, 13, 14, 15]
    for i in range(len(bins) - 1):
        lo, hi = bins[i], bins[i+1]
        sub = band[(band["d10_pct"] >= lo) & (band["d10_pct"] < hi)]
        if len(sub) >= 3:
            super_pct = (sub["pnl_pct"] > 35).mean() * 100
            loser_pct = (sub["pnl_pct"] < 0).mean() * 100
            print(f"  D10 {lo}-{hi}%: n={len(sub):>3} Super={super_pct:>4.0f}% Loser={loser_pct:>4.0f}% 均PnL={sub['pnl_pct'].mean():>+.1f}%")

    # ---- 年度分布 ----
    band["year"] = pd.to_datetime(band["date"]).dt.year
    print(f"\n--- 年度分布 ---")
    for y in sorted(band["year"].unique()):
        sub = band[band["year"] == y]
        if len(sub) >= 3:
            super_pct = (sub["pnl_pct"] > 35).mean() * 100
            loser_pct = (sub["pnl_pct"] < 0).mean() * 100
            print(f"  {int(y)}: n={len(sub):>3} Super={super_pct:>4.0f}% Loser={loser_pct:>4.0f}% 均PnL={sub['pnl_pct'].mean():>+.1f}%")

    return band


def compare_with_clear_winners(sells: pd.DataFrame):
    """对比：分歧带 vs 明确赢家(>15%) vs 明确输家(<10%)"""
    print(f"\n{'='*60}")
    print(f"对比: 分歧带 vs 明确区域")
    print(f"{'='*60}")

    for label, lo, hi in [("Loser (<10%)", float("-inf"), 10),
                           ("Divergence (10-15%)", 10, 15),
                           ("Clear Winner (>15%)", 15, float("inf"))]:
        sub = sells[(sells["d10_pct"] >= lo) & (sells["d10_pct"] < hi)]
        n = len(sub)
        wr = (sub["pnl_pct"] > 0).mean() * 100 if n > 0 else 0
        mp = sub["pnl_pct"].mean() if n > 0 else 0
        super_pct = (sub["pnl_pct"] > 35).mean() * 100 if n > 0 else 0
        loser_pct = (sub["pnl_pct"] < 0).mean() * 100 if n > 0 else 0
        print(f"  {label:>25}: n={n:>4} 胜率={wr:>5.1f}% 均PnL={mp:>+7.2f}% "
              f"Super={super_pct:>4.0f}% Loser={loser_pct:>4.0f}%")

    # Winner (>15%) breakdown
    clear_w = sells[sells["d10_pct"] >= 15]
    print(f"\n  明确赢家(>15%)细分:")
    for lo, hi in [(15, 20), (20, 25), (25, 30), (30, float("inf"))]:
        sub = clear_w[(clear_w["d10_pct"] >= lo) & (clear_w["d10_pct"] < hi)]
        n = len(sub)
        wr = (sub["pnl_pct"] > 0).mean() * 100 if n > 0 else 0
        mp = sub["pnl_pct"].mean() if n > 0 else 0
        label = f"{lo}-{hi}%" if hi != float("inf") else f">{lo}%"
        print(f"    D10 {label:>8}: n={n:>3} 胜率={wr:>5.1f}% 均PnL={mp:>+7.2f}%")


def main():
    parser = argparse.ArgumentParser(description="P2: 10-15% 分歧带分析")
    parser.add_argument("--trades", type=str,
                        default=str(OUTPUT_DIR / "portfolio_trades.csv"))
    args = parser.parse_args()

    trades_path = Path(args.trades)
    if not trades_path.exists():
        print(f"[ERROR] 文件不存在: {trades_path}")
        sys.exit(1)

    sells = load_trades(trades_path)
    print(f"共 {len(sells)} 笔已完结交易")

    analyze_divergence(sells)
    compare_with_clear_winners(sells)


if __name__ == "__main__":
    main()
