#!/usr/bin/env python3
"""
Monkey-patch run_portfolio_replay.py's daily_select to add persistence bonus,
then run the ORIGINAL engine with its full WF+Env+Winner logic.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
ROOT = Path(__file__).parent.parent

import json, time, pandas as pd
from loguru import logger

# Load pre-computed Top 30
top30_df = pd.read_parquet(ROOT / 'data' / 'daily_top30_full.parquet')
daily_top30 = {}
for d, group in top30_df.groupby('date'):
    daily_top30[pd.Timestamp(d)] = set(group['code'].values)
logger.info(f"Top 30 loaded: {len(daily_top30)} days")

# Load stock data to get trading days (for prior date lookup)
from src.config import DATA_DIR
from src.cache_manager import CacheManager
cm = CacheManager(DATA_DIR)
all_codes = set()
for subdir in (DATA_DIR / 'daily').iterdir():
    if subdir.is_dir() and subdir.name != 'idx':
        for f in subdir.iterdir():
            code = f.stem.split('_')[0]
            if code.isdigit() and len(code)==6: all_codes.add(code)
daily_data_tmp = {}
for code in sorted(all_codes):
    df = cm.read_daily(code)
    if df is not None and not df.empty and len(df) > 120:
        if not isinstance(df.index, pd.DatetimeIndex): df.index = pd.to_datetime(df.index)
        daily_data_tmp[code] = df.sort_index()
trading_days = sorted(set(d for d in next(iter(daily_data_tmp.values())).index
    if pd.Timestamp('2019-01-02') <= d <= pd.Timestamp('2026-06-04')))

# Monkey-patch with persistence bonus
PERSISTENCE_BONUS = 0  # global, set before each run

import scripts.run_portfolio_replay as engine
original_daily_select = engine.daily_select

def patched_daily_select(daily_data, industry_map, date, regime_mod, exclude_codes, top_n=30):
    candidates = []
    prior_dates = [pd for pd in trading_days if pd < date and (date - pd).days <= 60]
    for code, df in daily_data.items():
        if code in exclude_codes: continue
        if date not in df.index: continue
        idx = df.index.get_loc(date)
        if idx < 20: continue
        if idx >= 20 and df.iloc[idx-20:idx]['volume'].mean() == 0: continue
        df_latest = df.loc[:date]
        model_type = engine.classify_state(code, df_latest, None)
        if model_type == "trend":
            score, _ = engine.score_trend_continuation(df_latest, regime_mod=regime_mod)
        else:
            score, _ = engine.score_bottom_reversal(df_latest, regime_mod=regime_mod)
        # Persistence bonus
        if PERSISTENCE_BONUS > 0:
            persistence = sum(1 for pd in prior_dates if code in daily_top30.get(pd, set()))
            score += persistence * PERSISTENCE_BONUS
        if score >= 55:
            ind = industry_map.get(code, "")
            candidates.append({"code": code, "industry": ind, "score": round(score, 1), "model": model_type})
    candidates.sort(key=lambda x: x["score"], reverse=True)
    seen = __import__('collections').defaultdict(int)
    diversified = []
    for c in candidates:
        ind = c["industry"]
        if seen[ind] < 5: diversified.append(c); seen[ind] += 1
        if len(diversified) >= top_n: break
    return diversified

# Replace
engine.daily_select = patched_daily_select

t0 = time.time()

# P0 Baseline
PERSISTENCE_BONUS = 0
logger.info("=== P0: Original V7 engine (baseline) ===")
from src.data_fetcher import get_industry_mapping
industry_map_full = get_industry_mapping()

r0 = engine.run_backtest(
    daily_data=daily_data_tmp,
    industry_map=industry_map_full,
    capital=150_000, max_positions=7,
    winner_mode=True, winner_first=True, environment_layer=True,
)
# P4 Bonus
PERSISTENCE_BONUS = 1
logger.info("=== P4: Original V7 + persistence bonus ===")
r4 = engine.run_backtest(
    daily_data=daily_data_tmp,
    industry_map=industry_map_full,
    capital=150_000, max_positions=7,
    winner_mode=True, winner_first=True, environment_layer=True,
)

# Map result fields
def extract(r):
    return {
        "ret": round(r.get("total_return_pct", 0), 1),
        "dd": round(r.get("max_drawdown_pct", 0), 1),
        "sharpe": round(r.get("sharpe", 0), 3),
        "trades": r.get("total_trades", 0),
    }

p0 = extract(r0)
p4 = extract(r4)

print("\n" + "=" * 65)
print(f"  ORIGINAL V7 ENGINE (WF+Env+Winner) + PERSISTENCE")
print("=" * 65)
print(f"  P0 Baseline:  Ret={p0['ret']:+.1f}% DD={p0['dd']:.1f}% Sharpe={p0['sharpe']:.3f} Trades={p0['trades']}")
print(f"  P4 Bonus:     Ret={p4['ret']:+.1f}% DD={p4['dd']:.1f}% Sharpe={p4['sharpe']:.3f} Trades={p4['trades']}")
print(f"  P4 vs P0:     {p4['ret']-p0['ret']:+.1f}pp")
print(f"  Original V7 optimal: +348.0% (WF+Env)")
print("=" * 65)

(ROOT / 'output' / 'v7_original_final.json').write_text(
    json.dumps({"baseline": p0, "bonus": p4, "delta": p4['ret']-p0['ret']}, indent=2))
logger.info(f"Time: {time.time()-t0:.0f}s")
