"""Min Hold Sweep — Fixed 6, vary min_hold 0/20/30/40"""
import sys, time
from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from run_portfolio_replay import load_universe, run_backtest, DEFAULT_CAPITAL

daily_data, industry_map = load_universe()
print(f"Loaded {len(daily_data)} stocks")

for min_hold in [0, 20, 30, 40]:
    label = f"Fixed15_minhold_{min_hold}d"
    t0 = time.time()
    print(f"\nMin Hold = {min_hold}d...")

    result = run_backtest(daily_data, industry_map, capital=DEFAULT_CAPITAL,
                           start_date="2019-01-02", max_positions=6,
                           fixed_positions=15, min_hold_override=min_hold)

    ret = result["total_return_pct"]
    mdd = result["max_drawdown_pct"]
    shp = result["sharpe"]
    ann = result["ann_return_pct"]
    cal = result.get("calmar", ann/abs(mdd/100) if mdd else 0)

    print(f"  {label}: ret={ret:+.1f}%, ann={ann:+.1f}%, mdd={mdd:.1f}%, sharpe={shp:.3f}, calmar={cal:.1f}, {time.time()-t0:.0f}s")

    # Save
    if "equity_curve" in result:
        pd.DataFrame(result["equity_curve"]).to_csv(
            ROOT / "output" / f"{label}_equity.csv", index=False, encoding="utf-8-sig")
    if "trade_log" in result:
        pd.DataFrame(result["trade_log"]).to_csv(
            ROOT / "output" / f"{label}_trades.csv", index=False, encoding="utf-8-sig")

print("\nDONE")
