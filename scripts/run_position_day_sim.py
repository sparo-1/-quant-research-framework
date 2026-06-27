#!/usr/bin/env python3
"""
Position Function Day Simulation — 每日只看前一日数据，生成推荐，跟踪前向收益

回答核心问题:
  Position 是否系统性追高？
  推荐后的前向收益是否仍然为正？
  与 Factory 的每日差异是什么？

用法: python scripts/run_position_day_sim.py --start 2024-09-24 --end 2026-06-26
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse, time, json
from datetime import date, timedelta
from collections import defaultdict

import pandas as pd
import numpy as np
from loguru import logger

from src.config import DATA_DIR
from src.cache_manager import CacheManager
from src.factory_detector import (
    build_pit_signal_maps, get_available_signal_month,
)
from src.position_function import (
    compute_position, compute_slow_burn_score, compute_power_law_score,
    STAGE_BASE,
)
from src.production_position_engine import (
    run_position_production, validate_frozen_industry_map,
    EXPECTED_FROZEN_MAP_HASH,
)

PRIORITY_CODES = {'601012','002460','300014','600760','603799','300017','300601',
                  '300274','300308','300059','002261','002466','300033','000977',
                  '300347','300604','600460','002463','002371','601127',
                  '002821','300122','300661','600171'}

STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'ACTIVE': 0.7, 'IGNITION': 0.5, 'WARNING': 0.3}

# ═══════════════════════════════════════════════

def load_pit_data():
    """Load all infrastructure: frozen map, lifecycle, daily data index"""
    cm = CacheManager(DATA_DIR)

    # Frozen map
    fm = pd.read_parquet(DATA_DIR / "static" / "industry_map_sw_l1_frozen.parquet")
    industry_map = {}
    for _, row in fm.iterrows():
        industry_map[str(row['stock_code']).zfill(6)] = row['industry']

    # Lifecycle + Factory signals
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    lc['ind'] = lc['code'].map(industry_map).fillna('?')
    state_map, signal_available, _signals = build_pit_signal_maps(lc, industry_map)

    # Stock universe
    all_codes = set()
    daily_root = DATA_DIR / "daily"
    for subdir in daily_root.iterdir():
        if not subdir.is_dir() or subdir.name == "idx":
            continue
        for f in subdir.iterdir():
            code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
            if code.isdigit() and len(code) == 6:
                all_codes.add(code)

    # Trading dates
    sample_df = cm.read_daily("000001")
    all_dates = sorted(sample_df.index.tolist()) if sample_df is not None else []

    return cm, industry_map, state_map, signal_available, all_codes, all_dates


def get_factory_signals_for_date(dt, state_map, signal_available):
    """Get rolling PIT factory signals available on a given date."""
    ts = pd.Timestamp(dt)
    signal_month = get_available_signal_month(ts, signal_available)
    return state_map.get(signal_month, {}) if signal_month else {}


def build_candidates_for_date(dt, cm, industry_map, factory_signals, all_codes):
    """Build Factory-aware candidate pool for a single date (PIT)."""
    candidates = []

    for code in all_codes:
        df = cm.read_daily(code)
        if df is None or df.empty:
            continue
        df = df.sort_index()
        df = df[df.index <= pd.Timestamp(dt)]
        if len(df) < 60:
            continue

        close = df['close']
        tc = float(close.iloc[-1])

        ret_30d = (tc / close.iloc[-min(31, len(close))] - 1) if len(close) >= 31 else 0
        ret_60d = (tc / close.iloc[-min(61, len(close))] - 1) if len(close) >= 61 else 0
        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma60 = float(close.rolling(60).mean().iloc[-1])
        daily_ret = close.pct_change(fill_method=None).dropna()
        vol_60d = float(daily_ret.tail(60).std())

        ind = industry_map.get(code, '?')
        stage = factory_signals.get(ind, 'UNKNOWN')

        # Skip DEATH/DECLINE
        if stage in ('DEATH', 'DECLINE'):
            continue

        score = 0
        if 0.02 <= ret_30d <= 0.20: score += 30
        elif ret_30d > 0.40: score -= 20
        if tc > ma20: score += 10
        if tc > ma60: score += 10
        if vol_60d < 0.025: score += 15
        if code in PRIORITY_CODES: score += 50
        score += STAGE_WEIGHTS.get(stage, 0.3) * 30

        if score >= 40:
            candidates.append({
                'code': code, 'name': '', 'industry': ind, 'score': score,
                'ret_30d': ret_30d, 'ret_60d': ret_60d, 'vol_60d': vol_60d,
                'price': tc, 'ma20': ma20, 'ma60': ma60,
            })

    candidates.sort(key=lambda x: x['score'], reverse=True)
    return candidates[:30]


def compute_position_picks(candidates, factory_signals, cm):
    """Run Position Function scoring on a candidate list."""
    picks = []
    for c in candidates:
        code = c['code']
        df = cm.read_daily(code)
        if df is None:
            continue
        df = df.sort_index()
        tc = c['price']

        # Use precomputed or recompute
        ret_30d = c.get('ret_30d', 0)
        ret_60d = c.get('ret_60d', 0)
        vol_60d = c.get('vol_60d', 0.03)

        slow_burn = compute_slow_burn_score(df, tc, ret_30d, vol_60d)
        ind = c['industry']
        stage = factory_signals.get(ind, 'UNKNOWN')

        is_fertilized = False
        close = df['close']
        if len(close) >= 120:
            ret_120d = (tc / close.iloc[-min(121, len(close))] - 1)
            if ret_120d > 0.15 and slow_burn > 0.5:
                is_fertilized = True

        power_law = compute_power_law_score(
            is_genuine_factory=False, factory_stage=stage,
            slow_burn_score=slow_burn, d60_return=ret_60d,
            survival_days=0, is_fertilized_egg=is_fertilized,
        )

        decision = compute_position(
            factory_stage=stage, is_genuine_factory=False,
            survival_days=0, d60_return=0, d60_slope=0,
            slow_burn_score=slow_burn, power_law_score=power_law,
            winner_score=0, is_fertilized_egg=is_fertilized,
        )

        picks.append({
            'code': code, 'industry': ind, 'stage': stage,
            'price': tc,
            'ret_30d': ret_30d, 'ret_60d': ret_60d,
            'target_weight': decision.entry_weight,
            'slow_burn': round(slow_burn, 3),
            'fertilized': is_fertilized,
            'rationale': decision.rationale,
        })

    # Sort: genuine/high-stage > target_weight
    picks.sort(key=lambda p: (
        not (p['stage'] in ('EXPLOSION', 'ACTIVE')),
        -p['target_weight'],
    ))
    return picks[:10]


def compute_forward_return(code, entry_date, entry_price, cm, horizon_days=[5, 10, 20]):
    """Compute forward returns from entry_date at given horizons."""
    df = cm.read_daily(code)
    if df is None or df.empty:
        return {f'd{h}': None for h in horizon_days}

    df = df.sort_index()
    entry_ts = pd.Timestamp(entry_date)

    result = {}
    for h in horizon_days:
        target_date = entry_ts + pd.Timedelta(days=h + 5)  # +5 buffer for weekends
        future = df[(df.index > entry_ts) & (df.index <= target_date)]
        if len(future) > 0:
            exit_price = float(future['close'].iloc[-1])
            result[f'd{h}'] = round(exit_price / entry_price - 1, 4)
        else:
            result[f'd{h}'] = None
    return result


# ═══════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2024-09-24")
    parser.add_argument("--end", default="2026-06-26")
    parser.add_argument("--step", type=int, default=5, help="Run every N trading days")
    parser.add_argument("--top-n", type=int, default=5, help="Top N picks to track")
    args = parser.parse_args()

    print("=" * 70)
    print("Position Function Day Simulation")
    print(f"  {args.start} ~ {args.end}, step={args.step}d, top-{args.top_n}")
    print("=" * 70)

    t0 = time.time()
    cm, industry_map, state_map, signal_available, all_codes, all_dates = load_pit_data()
    print(f"  Loaded: {len(all_codes)} stocks, {len(all_dates)} trading days, "
          f"{len(state_map)} signal months")

    # Filter dates
    start_ts = pd.Timestamp(args.start)
    end_ts = pd.Timestamp(args.end)
    sim_dates = [d for d in all_dates if start_ts <= d <= end_ts]
    sim_dates = sim_dates[::args.step]
    print(f"  Simulating: {len(sim_dates)} days")

    # ── Day-by-day simulation ──
    daily_log = []
    all_pick_codes = set()

    for i, dt in enumerate(sim_dates):
        dt_str = dt.strftime("%Y-%m-%d")

        # PIT factory signals
        factory_signals = get_factory_signals_for_date(dt, state_map, signal_available)
        n_signaled = len(factory_signals)

        # Build candidates
        candidates = build_candidates_for_date(dt, cm, industry_map, factory_signals, all_codes)

        # Position picks
        pos_picks = compute_position_picks(candidates, factory_signals, cm)

        # Factory picks (top by score)
        factory_picks = sorted(candidates, key=lambda x: x['score'], reverse=True)[:args.top_n]

        # Overlap
        pos_codes = {p['code'] for p in pos_picks[:args.top_n]}
        fac_codes = {f['code'] for f in factory_picks}
        overlap = pos_codes & fac_codes
        overlap_ratio = len(overlap) / max(len(pos_codes), 1)

        # Forward returns for Position picks
        for p in pos_picks[:args.top_n]:
            fwd = compute_forward_return(p['code'], dt_str, p['price'], cm)
            p.update(fwd)
            all_pick_codes.add(p['code'])

        # Stage distribution
        stage_dist = {}
        for p in pos_picks[:args.top_n]:
            s = p['stage']
            stage_dist[s] = stage_dist.get(s, 0) + 1

        day_record = {
            'date': dt_str,
            'n_signaled': n_signaled,
            'n_candidates': len(candidates),
            'pos_picks': pos_picks[:args.top_n],
            'factory_picks': factory_picks,
            'overlap': sorted(overlap),
            'overlap_ratio': round(overlap_ratio, 3),
            'stage_dist': stage_dist,
        }
        daily_log.append(day_record)

        if i % 20 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(sim_dates)}] {dt_str}: "
                  f"signals={n_signaled}, candidates={len(candidates)}, "
                  f"overlap={overlap_ratio:.0%}, "
                  f"top={pos_picks[0]['code'] if pos_picks else '?'} "
                  f"({elapsed:.0f}s)")

    # ── Aggregate stats ──
    print()
    print("=" * 70)
    print("AGGREGATE RESULTS")
    print("=" * 70)

    # Overall overlap
    overlaps = [d['overlap_ratio'] for d in daily_log]
    avg_overlap = np.mean(overlaps) if overlaps else 0
    print(f"\n  Avg Factory overlap: {avg_overlap:.1%}")

    # Stage distribution over time
    print(f"\n  Stage distribution (daily avg):")
    stage_total = defaultdict(int)
    for d in daily_log:
        for s, c in d['stage_dist'].items():
            stage_total[s] += c
    total_picks = sum(stage_total.values())
    for s in ['EXPLOSION', 'ACTIVE', 'IGNITION', 'QUIET', 'WARNING', 'DORMANT', 'UNKNOWN', 'DECLINE', 'DEATH']:
        cnt = stage_total.get(s, 0)
        if cnt > 0:
            print(f"    {s}: {cnt} picks ({cnt/max(total_picks,1):.1%})")

    # Forward return stats
    print(f"\n  Forward return stats (Position picks):")
    for horizon in ['d5', 'd10', 'd20']:
        all_fwd = []
        for d in daily_log:
            for p in d['pos_picks'][:args.top_n]:
                val = p.get(horizon)
                if val is not None:
                    all_fwd.append(val)
        if all_fwd:
            avg = np.mean(all_fwd)
            win = sum(1 for v in all_fwd if v > 0) / len(all_fwd)
            print(f"    {horizon}: avg={avg:+.2%}, win_rate={win:.0%}, n={len(all_fwd)}")

    # Entry RSI / momentum stats
    ret_30d_all = []
    for d in daily_log:
        for p in d['pos_picks'][:args.top_n]:
            ret_30d_all.append(p.get('ret_30d', 0))
    if ret_30d_all:
        avg_entry_r30 = np.mean(ret_30d_all)
        high_r30 = sum(1 for r in ret_30d_all if r > 0.20) / len(ret_30d_all)
        print(f"\n  Entry momentum (r30d): avg={avg_entry_r30:+.1%}, "
              f">20%={high_r30:.0%}")

    # Concentration
    print(f"\n  Unique stocks picked: {len(all_pick_codes)}")

    # ── Save ──
    output = {
        'config': {'start': args.start, 'end': args.end, 'step': args.step, 'top_n': args.top_n},
        'summary': {
            'n_days': len(daily_log),
            'avg_overlap': avg_overlap,
            'stage_distribution': dict(stage_total),
            'avg_entry_r30': avg_entry_r30 if ret_30d_all else 0,
        },
        'daily': daily_log[:50],  # keep first 50 days for inspection
    }

    out_path = Path(__file__).parent.parent / "output" / "position_day_sim.json"
    out_path.write_text(json.dumps(output, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n  Saved: {out_path}")

    elapsed = time.time() - t0
    print(f"\n  Total: {elapsed:.0f}s ({len(sim_dates)} days)")
    print("=" * 70)


if __name__ == "__main__":
    main()
