"""
Monte Carlo Parameter Perturbation — State Machine 安全区域测量

核心问题: 参数偏一点，系统会不会崩？
不是找最优参数，是测量参数空间的地形。

8 组随机 (D10, D20, Limit)，每组全周期 State Machine。

输出:
  - 每组: D10/D20/Limit/Return/MDD/Sharpe/Upgrades/Adds
  - 分布: Mean/Std/P10/P50/P90/Min/Max
"""

import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUTPUT_DIR = ROOT / "output"

from run_portfolio_replay import load_universe, run_backtest, DEFAULT_CAPITAL, MAX_POSITIONS

# 8 random seeds for reproducibility
np.random.seed(42)

N_RUNS = 8
D10_RANGE = (0.08, 0.12)
D20_RANGE = (0.15, 0.25)
LIMIT_RANGE = (0.13, 0.17)

# Generate random parameter sets
params = []
for i in range(N_RUNS):
    params.append({
        "d10": round(np.random.uniform(*D10_RANGE), 3),
        "d20": round(np.random.uniform(*D20_RANGE), 3),
        "limit": round(np.random.uniform(*LIMIT_RANGE), 3),
    })

print("=" * 70)
print("Monte Carlo — State Machine 参数空间安全区域")
print(f"  {N_RUNS} 组随机参数")
print(f"  D10: [{D10_RANGE[0]:.0%}, {D10_RANGE[1]:.0%}]")
print(f"  D20: [{D20_RANGE[0]:.0%}, {D20_RANGE[1]:.0%}]")
print(f"  Limit: [{LIMIT_RANGE[0]:.0%}, {LIMIT_RANGE[1]:.0%}]")
print("=" * 70)

t_start = time.time()
print("\nLoading universe...")
daily_data, industry_map = load_universe()
print(f"  {len(daily_data)} stocks, {time.time() - t_start:.0f}s")

RESULTS = []

for i, p in enumerate(params):
    print(f"\n[MC {i+1}/{N_RUNS}] D10={p['d10']:.1%} D20={p['d20']:.1%} Limit={p['limit']:.1%}")
    t0 = time.time()

    result = run_backtest(
        daily_data, industry_map,
        capital=DEFAULT_CAPITAL, max_positions=MAX_POSITIONS,
        fixed_positions=15, winner_mode=True,
        winner_multiplier=1.5, winner_max_pct=p["limit"],
        state_machine=True,
        d10_winner=p["d10"], d20_upgrade=p["d20"],
    )
    elapsed = time.time() - t0

    # Count operations
    trades = pd.DataFrame(result.get("trade_log", []))
    n_adds = len(trades[trades["action"] == "ADD"]) if not trades.empty else 0
    n_upgrades = len(trades[trades["action"] == "ADD_SM"]) if not trades.empty else 0
    n_downgrades = 0  # not directly in trade log, count from diagnostics

    summary = {
        "run": i + 1,
        "d10_winner": p["d10"],
        "d20_upgrade": p["d20"],
        "position_limit": p["limit"],
        "total_return_pct": round(result.get("total_return_pct", 0), 2),
        "ann_return_pct": round(result.get("ann_return_pct", 0), 2),
        "max_drawdown_pct": round(result.get("max_drawdown_pct", 0), 2),
        "sharpe": round(result.get("sharpe", 0), 3),
        "calmar": round(result.get("calmar", 0), 2),
        "n_adds": n_adds,
        "n_upgrades": n_upgrades,
        "elapsed_s": round(elapsed, 0),
    }
    RESULTS.append(summary)
    print(f"  => Return={summary['total_return_pct']:+.2f}% MDD={summary['max_drawdown_pct']:.1f}% "
          f"Sharpe={summary['sharpe']:.3f} ADDs={n_adds} UP={n_upgrades} | {elapsed:.0f}s")

# ====== Statistics ======
df = pd.DataFrame(RESULTS)
sharpes = df["sharpe"].values
returns = df["total_return_pct"].values

print("\n" + "=" * 70)
print("Monte Carlo — 结果汇总")
print("=" * 70)

print(f"\n{'Run':>4} {'D10':>7} {'D20':>7} {'Limit':>7} {'Return':>9} {'MDD':>7} {'Sharpe':>7} {'ADDs':>6} {'UP':>6}")
print("-" * 75)
for _, r in df.iterrows():
    print(f"{r['run']:>4} {r['d10_winner']:>6.1%} {r['d20_upgrade']:>6.1%} {r['position_limit']:>6.1%} "
          f"{r['total_return_pct']:>+8.2f}% {r['max_drawdown_pct']:>6.1f}% {r['sharpe']:>6.3f} "
          f"{r['n_adds']:>6} {r['n_upgrades']:>6}")

print(f"\n--- Sharpe 分布 ---")
print(f"  Mean:  {sharpes.mean():.3f}")
print(f"  Std:   {sharpes.std():.3f}")
print(f"  P10:   {np.percentile(sharpes, 10):.3f}")
print(f"  P50:   {np.percentile(sharpes, 50):.3f}")
print(f"  P90:   {np.percentile(sharpes, 90):.3f}")
print(f"  Min:   {sharpes.min():.3f}")
print(f"  Max:   {sharpes.max():.3f}")
print(f"  Range: {sharpes.max() - sharpes.min():.3f}")

print(f"\n--- Return 分布 ---")
print(f"  Mean:  {returns.mean():.1f}%")
print(f"  Std:   {returns.std():.1f}%")
print(f"  P10:   {np.percentile(returns, 10):.1f}%")
print(f"  Min:   {returns.min():.1f}%")

print(f"\n--- Capital Allocation 指标 ---")
print(f"  ADDs Mean: {df['n_adds'].mean():.0f}")
print(f"  ADDs Std:  {df['n_adds'].std():.0f}")
print(f"  UP Mean:   {df['n_upgrades'].mean():.0f}")
print(f"  UP Std:    {df['n_upgrades'].std():.0f}")

# Verdict
print(f"\n--- 判定 ---")
if sharpes.std() < 0.05 and sharpes.min() > 0.90:
    print("  ✅ 安全区域宽 — 框架对参数不敏感")
elif sharpes.std() < 0.10 and sharpes.min() > 0.80:
    print("  ⚠️ 中等敏感 — 框架基本稳定，参数需谨慎")
else:
    print("  ❌ 高度敏感 — 框架依赖特定参数，生产化风险大")

df.to_csv(OUTPUT_DIR / "monte_carlo_summary.csv", index=False, encoding="utf-8-sig")
print(f"\nSaved: {OUTPUT_DIR / 'monte_carlo_summary.csv'}")
print(f"总耗时: {(time.time() - t_start)/60:.0f} 分钟")
