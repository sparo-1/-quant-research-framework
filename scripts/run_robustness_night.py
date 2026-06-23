"""
Robustness Night — State Machine V1 压力测试

6个回测, ~5小时:
  1-2. Walk Forward (2019-2022 Train → 2023-2026 Test)
  3-4. Threshold Perturbation (13%/17%)
  5-6. Capacity Test (Fixed10/Fixed25)
"""

import sys, time
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUTPUT_DIR = ROOT / "output"

from run_portfolio_replay import load_universe, run_backtest, DEFAULT_CAPITAL, MAX_POSITIONS

RESULTS = []


def run(label, **kwargs):
    t0 = time.time()
    # Only pass max_positions if not already in kwargs
    params = dict(capital=DEFAULT_CAPITAL, max_positions=MAX_POSITIONS)
    params.update(kwargs)
    result = run_backtest(daily_data, industry_map, **params)
    elapsed = time.time() - t0
    s = {
        "label": label,
        "total_return_pct": round(result.get("total_return_pct", 0), 2),
        "ann_return_pct": round(result.get("ann_return_pct", 0), 2),
        "max_drawdown_pct": round(result.get("max_drawdown_pct", 0), 2),
        "sharpe": round(result.get("sharpe", 0), 3),
        "calmar": round(result.get("calmar", 0), 2),
        "elapsed_s": round(elapsed, 0),
    }
    RESULTS.append(s)
    print(f"  => {label}: {s['total_return_pct']:+.2f}% | MDD {s['max_drawdown_pct']:.1f}% | "
          f"Sharpe {s['sharpe']:.3f} | {elapsed:.0f}s")
    return result


print("=" * 70)
print("Robustness Night — State Machine V1")
t0 = time.time()

print("\nLoading universe...")
daily_data, industry_map = load_universe()
print(f"  {len(daily_data)} stocks, {time.time() - t0:.0f}s")

# ====== 1. Walk Forward ======
print("\n" + "=" * 70)
print("1. Walk Forward Test")
print("=" * 70)

# Train period
print("\n[WF1] Train 2019-2022 Full SM")
run("WF_Train_SM", start_date="2019-01-02", end_date="2022-12-31",
    fixed_positions=15, winner_mode=True,
    winner_multiplier=1.5, winner_max_pct=0.15, state_machine=True)

print("\n[WF2] Train 2019-2022 WM Only (基准)")
run("WF_Train_WM", start_date="2019-01-02", end_date="2022-12-31",
    fixed_positions=15, winner_mode=True)

# Test period
print("\n[WF3] Test 2023-2026 Full SM")
run("WF_Test_SM", start_date="2023-01-01", end_date="2026-06-01",
    fixed_positions=15, winner_mode=True,
    winner_multiplier=1.5, winner_max_pct=0.15, state_machine=True)

print("\n[WF4] Test 2023-2026 WM Only (基准)")
run("WF_Test_WM", start_date="2023-01-01", end_date="2026-06-01",
    fixed_positions=15, winner_mode=True)

# ====== 2. Threshold ======
print("\n" + "=" * 70)
print("2. Threshold Perturbation (全周期)")
print("=" * 70)

for limit in [0.13, 0.17]:
    print(f"\n[TH] Limit={limit*100:.0f}%")
    run(f"Threshold_{limit*100:.0f}pct", start_date="2019-01-02",
        fixed_positions=15, winner_mode=True,
        winner_multiplier=1.5, winner_max_pct=limit, state_machine=True)

# ====== 3. Capacity ======
print("\n" + "=" * 70)
print("3. Capacity Test")
print("=" * 70)

for count in [10, 25]:
    print(f"\n[CAP] Fixed {count}")
    run(f"Capacity_Fixed{count}", start_date="2019-01-02",
        fixed_positions=count, max_positions=count,
        winner_mode=True, winner_multiplier=1.5,
        winner_max_pct=0.15, state_machine=True)

# ====== Summary ======
print("\n" + "=" * 70)
print("Robustness Night — 汇总")
print("=" * 70)

# Merge with existing results
existing = [
    {"label": "Existing_WM_Only", "total_return_pct": 287.83, "max_drawdown_pct": -27.0, "sharpe": 0.982, "calmar": 0.78},
    {"label": "Existing_WM_15pct", "total_return_pct": 324.10, "max_drawdown_pct": -28.5, "sharpe": 0.994, "calmar": 0.79},
    {"label": "Existing_Full_SM", "total_return_pct": 331.87, "max_drawdown_pct": -26.2, "sharpe": 1.023, "calmar": 0.87},
]

all_results = existing + RESULTS
df = pd.DataFrame(all_results)

# Print key comparisons
print("\n--- Ablation (全周期) ---")
for r in all_results:
    if "Existing" in r["label"] or "Threshold" in r["label"]:
        print(f"  {r['label']:>25}: {r['total_return_pct']:>+8.2f}% MDD {r['max_drawdown_pct']:>+5.1f}% Sharpe {r['sharpe']:.3f}")

print("\n--- Walk Forward ---")
for r in all_results:
    if "WF_" in r["label"]:
        print(f"  {r['label']:>25}: {r['total_return_pct']:>+8.2f}% MDD {r['max_drawdown_pct']:>+5.1f}% Sharpe {r['sharpe']:.3f}")

print("\n--- Threshold Sensitivity ---")
for r in all_results:
    if "Threshold" in r["label"]:
        print(f"  {r['label']:>25}: {r['total_return_pct']:>+8.2f}% MDD {r['max_drawdown_pct']:>+5.1f}% Sharpe {r['sharpe']:.3f}")

print("\n--- Capacity ---")
for r in all_results:
    if "Capacity" in r["label"]:
        print(f"  {r['label']:>25}: {r['total_return_pct']:>+8.2f}% MDD {r['max_drawdown_pct']:>+5.1f}% Sharpe {r['sharpe']:.3f}")

df.to_csv(OUTPUT_DIR / "robustness_night_summary.csv", index=False, encoding="utf-8-sig")
print(f"\nSaved: {OUTPUT_DIR / 'robustness_night_summary.csv'}")
print(f"总耗时: {(time.time()-t0)/60:.0f} 分钟")
