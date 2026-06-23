"""Night Research Pack — MinHold Sweep + Exit-Free combo"""
import sys, time
from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from run_portfolio_replay import load_universe, run_backtest, DEFAULT_CAPITAL

daily_data, industry_map = load_universe()
print(f"Loaded {len(daily_data)} stocks")

# P4: MinHold 10/15/25
for min_hold in [10, 15, 25]:
    t0 = time.time()
    print(f"\n[P4] MinHold={min_hold}d...")
    result = run_backtest(daily_data, industry_map, capital=DEFAULT_CAPITAL,
                           start_date="2019-01-02", max_positions=15,
                           fixed_positions=15, min_hold_override=min_hold)
    ret = result["total_return_pct"]
    mdd = result["max_drawdown_pct"]
    shp = result["sharpe"]
    ann = result["ann_return_pct"]
    cal = result.get("calmar", ann/abs(mdd/100) if mdd else 0)
    print(f"  MinHold={min_hold}d: ret={ret:+.1f}%, ann={ann:+.1f}%, mdd={mdd:.1f}%, sharpe={shp:.3f}, calmar={cal:.1f}, {time.time()-t0:.0f}s")
    pd.DataFrame(result["equity_curve"]).to_csv(
        ROOT / "output" / f"night_minhold_{min_hold}d_equity.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(result["trade_log"]).to_csv(
        ROOT / "output" / f"night_minhold_{min_hold}d_trades.csv", index=False, encoding="utf-8-sig")

print("\n[P4] MinHold Sweep complete")
print("\n[DONE] Night Pack finished")
