"""
Winner Persistence — Day10 赢家半衰期分析

核心问题（基金经理视角）：
  Day10 赢家 (d10_ret > 10%) 的持续性有多强？
  把暂时好运当成长期赢家 — 这是资本配置最大的风险。

分析维度：
  1. Forward Return: Day10 赢家/中性/输家 在 Day15/20/30/40/60 的后续收益
  2. Survival Rate: 各时点仍为正收益的比例
  3. Half-Life: 赢家比例降到 50% 的天数
  4. Reversal Rate: 赢家→输家的反转概率

输入: output/trades_fixed_15_enriched.csv (需含 d10_return 列)
      或任意含 d10_return 的交易日志 CSV

用法:
  python scripts/run_winner_persistence.py                           # 使用默认 trades CSV
  python scripts/run_winner_persistence.py --trades output/xxx.csv   # 指定文件
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = PROJECT_ROOT / "output"
DEFAULT_TRADES = OUTPUT_DIR / "trades_fixed_15_enriched.csv"


def load_trades(path: Path) -> pd.DataFrame:
    """加载交易日志，只保留 SELL 行（含完整 PnL + d10_return）"""
    df = pd.read_csv(path)
    sells = df[df["action"] == "SELL"].copy()
    if "d10_return" not in sells.columns:
        print("[ERROR] 交易日志缺少 d10_return 列。请先用 --winner-mode 重新跑回测。")
        print("  python scripts/run_portfolio_replay.py --fixed-positions 15 --save-trades --winner-mode")
        sys.exit(1)
    return sells


def classify_day10(d10_ret: float) -> str:
    """Day10 三分类"""
    if pd.isna(d10_ret):
        return "no_data"
    if d10_ret > 0.10:
        return "winner"
    if d10_ret < -0.05:
        return "loser"
    return "neutral"


def compute_persistence(sells: pd.DataFrame) -> dict:
    """核心分析：赢家持续性"""
    # 分类
    sells["d10_class"] = sells["d10_return"].apply(classify_day10)

    results = {}

    for label in ["winner", "neutral", "loser"]:
        subset = sells[sells["d10_class"] == label]
        n = len(subset)
        if n == 0:
            results[label] = {"n": 0}
            continue

        # 基础统计
        results[label] = {
            "n": n,
            "pct_of_total": round(n / len(sells) * 100, 1),
            "mean_d10_ret": round(subset["d10_return"].mean() * 100, 2),
            "mean_final_pnl_pct": round(subset["pnl_pct"].mean(), 2),
            "win_rate": round((subset["pnl_pct"] > 0).mean() * 100, 1),
            "mean_days_held": round(subset["days_held"].mean(), 1),
        }

        # 有 d20_return 时做 deeper analysis
        if "d20_return" in sells.columns and subset["d20_return"].notna().sum() > 10:
            d20 = subset[subset["d20_return"].notna()]
            results[label]["n_with_d20"] = len(d20)
            results[label]["mean_d20_ret"] = round(d20["d20_return"].mean() * 100, 2)
            results[label]["d20_positive_pct"] = round((d20["d20_return"] > 0).mean() * 100, 1)

            # 赢家→输家 反转率
            if label == "winner":
                results[label]["reversal_to_loser_pct"] = round(
                    (d20["d20_return"] < -0.05).mean() * 100, 1)
                results[label]["stay_winner_pct"] = round(
                    (d20["d20_return"] > 0.10).mean() * 100, 1)
            # 输家→赢家 逆转率
            if label == "loser":
                results[label]["recovery_to_winner_pct"] = round(
                    (d20["d20_return"] > 0.10).mean() * 100, 1)

    # 按 d10_return 分桶的 forward return
    bins = [float("-inf"), -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20, float("inf")]
    bin_labels = ["<-15%", "-15~-10%", "-10~-5%", "-5~0%", "0~5%", "5~10%", "10~15%", "15~20%", ">20%"]
    sells["d10_bucket"] = pd.cut(sells["d10_return"], bins=bins, labels=bin_labels)

    bucket_stats = []
    for bucket in bin_labels:
        b = sells[sells["d10_bucket"] == bucket]
        if len(b) == 0:
            continue
        row = {
            "bucket": bucket,
            "n": len(b),
            "mean_final_pnl_pct": round(b["pnl_pct"].mean(), 2),
            "win_rate": round((b["pnl_pct"] > 0).mean() * 100, 1),
            "mean_days_held": round(b["days_held"].mean(), 1),
        }
        if "d20_return" in sells.columns and b["d20_return"].notna().sum() > 5:
            d20b = b[b["d20_return"].notna()]
            row["mean_d20_ret"] = round(d20b["d20_return"].mean() * 100, 2)
            row["d20_positive_pct"] = round((d20b["d20_return"] > 0).mean() * 100, 1)
        bucket_stats.append(row)

    results["by_bucket"] = bucket_stats
    return results


def estimate_half_life(sells: pd.DataFrame) -> str:
    """估算赢家半衰期：从 Day10 赢家中，看多久后仍有一半保持正收益"""
    winners = sells[sells["d10_return"] > 0.10]
    if len(winners) < 20:
        return "样本不足"

    # 用 days_held 和 pnl_pct 推断：在不同持有天数上，赢家保持正收益的比例
    day_brackets = [(0, 15), (15, 20), (20, 25), (25, 30), (30, 40), (40, 100)]
    survival = []
    for lo, hi in day_brackets:
        w = winners[(winners["days_held"] >= lo) & (winners["days_held"] < hi)]
        if len(w) >= 5:
            survival.append({
                "day_range": f"{lo}-{hi}d",
                "n": len(w),
                "positive_pct": round((w["pnl_pct"] > 0).mean() * 100, 1),
                "mean_pnl_pct": round(w["pnl_pct"].mean(), 2),
            })

    # 找半衰点：正收益比例首次跌破 50% 的区间
    half_life = "未跌破 50%"
    for s in survival:
        if s["positive_pct"] < 50:
            half_life = s["day_range"]
            break

    return half_life


def print_report(results: dict, half_life: str):
    """终端报告"""
    print()
    print("=" * 72)
    print("  Winner Persistence — Day10 赢家持续性分析")
    print("=" * 72)

    # 三分类总览
    print(f"\n{'Day10 分类':>12}  {'笔数':>6}  {'占比':>7}  {'平均D10':>9}  "
          f"{'最终PnL':>9}  {'胜率':>7}  {'均持':>6}")
    print("-" * 72)
    for label, prefix in [("winner", "[W]"), ("neutral", "[N]"), ("loser", "[L]")]:
        r = results.get(label, {})
        if r.get("n", 0) == 0:
            continue
        print(f"  {prefix} {label:>9}  {r['n']:>6}  {r['pct_of_total']:>6}%  "
              f"{r['mean_d10_ret']:>8}%  {r['mean_final_pnl_pct']:>8}%  "
              f"{r['win_rate']:>6}%  {r['mean_days_held']:>5}d")

        # d20 子统计
        if "n_with_d20" in r:
            print(f"     └─ Day20: n={r['n_with_d20']}, "
                  f"mean_d20={r['mean_d20_ret']}%, "
                  f"positive={r['d20_positive_pct']}%", end="")
            if label == "winner":
                print(f", 持续赢家={r.get('stay_winner_pct', '?')}%, "
                      f"反转为输家={r.get('reversal_to_loser_pct', '?')}%")
            elif label == "loser":
                print(f", 逆转为赢家={r.get('recovery_to_winner_pct', '?')}%")
            else:
                print()

    # 半衰期
    print(f"\n  [HL] 赢家半衰期: {half_life}")
    print(f"     (Day10 赢家中，正收益比例首次跌破 50% 的持有区间)")

    # 按 d10 分桶
    bucket_stats = results.get("by_bucket", [])
    if bucket_stats:
        print(f"\n{'D10分桶':>12}  {'笔数':>6}  {'最终PnL':>9}  {'胜率':>7}  {'均持':>6}", end="")
        if "mean_d20_ret" in bucket_stats[0]:
            print(f"  {'D20均值':>9}  {'D20正%':>8}")
        else:
            print()
        print("-" * 72)
        for b in bucket_stats:
            print(f"  {b['bucket']:>12}  {b['n']:>6}  {b['mean_final_pnl_pct']:>8}%  "
                  f"{b['win_rate']:>6}%  {b['mean_days_held']:>5}d", end="")
            if "mean_d20_ret" in b:
                print(f"  {b['mean_d20_ret']:>8}%  {b['d20_positive_pct']:>7}%")
            else:
                print()

    print()


def main():
    parser = argparse.ArgumentParser(description="Day10 赢家持续性分析")
    parser.add_argument("--trades", type=str, default=str(DEFAULT_TRADES),
                        help="交易日志 CSV 路径")
    parser.add_argument("--save", action="store_true",
                        help="保存分析结果到 CSV")
    args = parser.parse_args()

    trades_path = Path(args.trades)
    if not trades_path.exists():
        print(f"[ERROR] 文件不存在: {trades_path}")
        print("请先运行回测生成交易日志：")
        print("  python scripts/run_portfolio_replay.py --fixed-positions 15 --save-trades --winner-mode")
        sys.exit(1)

    print(f"加载交易日志: {trades_path}")
    sells = load_trades(trades_path)
    print(f"共 {len(sells)} 笔已完结交易")

    results = compute_persistence(sells)
    half_life = estimate_half_life(sells)
    print_report(results, half_life)

    if args.save:
        bucket_stats = results.get("by_bucket", [])
        if bucket_stats:
            out_path = OUTPUT_DIR / "winner_persistence.csv"
            pd.DataFrame(bucket_stats).to_csv(out_path, index=False)
            print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
