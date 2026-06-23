"""
P0+P1: Winner Lifecycle & Strength Curve — Alpha生命周期+强度曲线

问题:
  P0: Day10赢家何时衰老？边际PnL在哪一天转负？
  P1: D10强度是否连续映射到未来收益？

输入: output/portfolio_trades.csv
输出: 终端报告 + lifecycle.csv + strength_curve.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
OUTPUT = ROOT / "output"
TRADES_PATH = OUTPUT / "portfolio_trades.csv"

sells = pd.read_csv(TRADES_PATH)
sells = sells[sells["action"] == "SELL"].copy()
sells["d10_pct"] = sells["d10_return"] * 100

print("=" * 70)
print("P0+P1: Winner Lifecycle & Strength Curve")
print(f"输入: {TRADES_PATH} ({len(sells)} 笔已完结交易)")
print("=" * 70)

# ================================================================
# P0: Winner Lifecycle — 赢家何时衰老？
# ================================================================
print("\n" + "=" * 70)
print("P0: Winner Lifecycle — 赢家生命周期")
print("=" * 70)

winners = sells[sells["d10_pct"] > 10].copy()

# 按持有天数分桶
day_buckets = [(0, 5), (5, 10), (10, 15), (15, 20), (20, 25), (25, 30),
               (30, 35), (35, 40), (40, 50), (50, 60), (60, 80), (80, 120)]
lifecycle = []
for lo, hi in day_buckets:
    sub = winners[(winners["days_held"] >= lo) & (winners["days_held"] < hi)]
    n = len(sub)
    if n >= 3:
        wr = (sub["pnl_pct"] > 0).mean() * 100
        mp = sub["pnl_pct"].mean()
        lifecycle.append({
            "day_range": f"{lo}-{hi}d",
            "lo": lo,
            "n": n,
            "win_rate_pct": round(wr, 1),
            "mean_pnl_pct": round(mp, 2),
        })

df_lc = pd.DataFrame(lifecycle)

# 找拐点: 累计PnL从递增到递减
df_lc["pnl_prev"] = df_lc["mean_pnl_pct"].shift(1)
df_lc["marginal_pnl"] = df_lc["mean_pnl_pct"] - df_lc["pnl_prev"]

print(f"\n  {'持有区间':>10} {'笔数':>6} {'胜率':>7} {'累计PnL':>9} {'边际PnL':>9}")
print("  " + "-" * 50)
peak_pnl = 0
peak_range = ""
for _, r in df_lc.iterrows():
    marker = ""
    if r["mean_pnl_pct"] > peak_pnl:
        peak_pnl = r["mean_pnl_pct"]
        peak_range = r["day_range"]
    if r["day_range"] == peak_range:
        marker = " <-- peak"
    marginal = f"{r['marginal_pnl']:+.2f}%" if not pd.isna(r['marginal_pnl']) else "  --"
    print(f"  {r['day_range']:>10} {r['n']:>6} {r['win_rate_pct']:>6.1f}% {r['mean_pnl_pct']:>+8.2f}% {marginal:>9} {marker}")

print(f"\n  结论: 赢家PnL峰值在 {peak_range}，之后边际递减。")

# ---- 按D10强度分层看Lifecycle ----
print(f"\n--- 按D10强度分层 ---")
for label, lo, hi in [("10-15% (分歧带)", 10, 15),
                       ("15-20% (明确赢家)", 15, 20),
                       ("20-30% (超级赢家)", 20, 30),
                       (">30% (极端赢家)", 30, 999)]:
    sub = winners[(winners["d10_pct"] >= lo) & (winners["d10_pct"] < hi)]
    if len(sub) < 5:
        continue
    # 分组
    peak = 0
    peak_d = ""
    for d_lo, d_hi in [(10, 20), (20, 30), (30, 40), (40, 60), (60, 120)]:
        s = sub[(sub["days_held"] >= d_lo) & (sub["days_held"] < d_hi)]
        if len(s) >= 3:
            mp = s["pnl_pct"].mean()
            if mp > peak:
                peak = mp
                peak_d = f"{d_lo}-{d_hi}d"
    print(f"  {label:>22} (n={len(sub)}): 峰值区间={peak_d}, 峰值PnL={peak:+.2f}%")

# ================================================================
# P1: Winner Strength Curve — D10强度映射未来收益
# ================================================================
print("\n" + "=" * 70)
print("P1: Winner Strength Curve — D10强度 × 未来收益")
print("=" * 70)

bins = list(range(-15, 55, 5))
bin_labels = []
for i in range(len(bins) - 1):
    bin_labels.append(f"{bins[i]}~{bins[i+1]}%")

sells["d10_bucket"] = pd.cut(sells["d10_pct"],
    bins=[float("-inf")] + bins[1:] + [float("inf")],
    labels=["<-15%"] + [f"{bins[i]}~{bins[i+1]}%" for i in range(1, len(bins)-1)] + [">50%"])

# Build the curve
print(f"\n  {'D10区间':>10} {'笔数':>6} {'胜率':>7} {'最终PnL':>9} {'D20均值':>9} {'均持':>6} {'单调?':>8}")
print("  " + "-" * 65)

strength = []
prev_wr = 0
prev_pnl = -999

# Rebuild with finer bins
fine_bins = [-999, -15, -10, -5, 0, 5, 8, 10, 12, 15, 18, 20, 25, 30, 35, 40, 50, 999]
fine_labels = ["<-15%", "-15~-10%", "-10~-5%", "-5~0%", "0~5%", "5~8%", "8~10%",
               "10~12%", "12~15%", "15~18%", "18~20%", "20~25%", "25~30%",
               "30~35%", "35~40%", "40~50%", ">50%"]
sells["fine_bucket"] = pd.cut(sells["d10_pct"], bins=fine_bins, labels=fine_labels)

for bucket in fine_labels:
    sub = sells[sells["fine_bucket"] == bucket]
    n = len(sub)
    if n == 0:
        continue
    wr = (sub["pnl_pct"] > 0).mean() * 100
    mp = sub["pnl_pct"].mean()
    md = sub["days_held"].mean()
    d20 = sub["d20_return"].mean() * 100 if "d20_return" in sub.columns and sub["d20_return"].notna().sum() > 3 else 0
    mono = "UP" if mp > prev_pnl else ("--" if n < 5 else "!!")
    bar = "+" * int(wr / 5) if wr > 40 else "-" * int((100 - wr) / 5)
    print(f"  {bucket:>10} {n:>6} {wr:>6.1f}% {mp:>+8.2f}% {d20:>+8.2f}% {md:>5.0f}d {mono:>8}  {bar}")
    prev_wr = wr
    prev_pnl = mp
    strength.append({"bucket": bucket, "n": n, "win_rate": round(wr, 1),
                     "mean_pnl": round(mp, 2), "mean_d20": round(d20, 2),
                     "mean_days": round(md, 0)})

# Linearity check
print(f"\n  线性检验 (只在正值区间):")
positive_bins = [s for s in strength if s["bucket"] not in ["<-15%", "-15~-10%", "-10~-5%", "-5~0%"] and s["n"] >= 5]
if len(positive_bins) >= 4:
    xs = np.arange(len(positive_bins))
    ys = np.array([s["mean_pnl"] for s in positive_bins])
    r2 = np.corrcoef(xs, ys)[0, 1] ** 2
    print(f"  D10 Bucket Index vs Mean PnL: R2 = {r2:.4f}")
    if r2 > 0.85:
        print(f"  [PASS] Near-linear -> D10 continuously maps to future return. Continuous Sizing viable.")
    elif r2 > 0.60:
        print(f"  [WARN] Monotonic but not strictly linear -> direction correct, need curve fitting.")
    else:
        print(f"  [FAIL] Non-linear -> D10 not continuous. Discrete tiers better.")

# Save
pd.DataFrame(strength).to_csv(OUTPUT / "strength_curve.csv", index=False)
print(f"\nSaved: {OUTPUT / 'strength_curve.csv'}")
print("=" * 70)
