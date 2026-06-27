#!/usr/bin/env python3
"""
Consistency Audit — 生产端 vs 回测端 同一天输出对比

验证: production_position_engine on 2026-06-26
      must match backtest engine on 2026-06-26 within tolerance.

用法: python scripts/consistency_audit_20260626.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from datetime import date, datetime
import json
import pandas as pd
import numpy as np
from loguru import logger

from src.config import DATA_DIR, DAILY_DIR
from src.data_fetcher import get_industry_mapping
from src.cache_manager import CacheManager
from src.factory_detector import (
    build_pit_signal_maps, get_available_signal_month,
    compute_monthly_metrics,
)
from src.position_function import (
    compute_position, compute_slow_burn_score, compute_power_law_score,
    PositionDecision,
)
from src.production_position_engine import (
    run_position_production, validate_frozen_industry_map,
    EXPECTED_FROZEN_MAP_HASH, build_factory_candidate_pool,
)

TEST_DATE = "2026-06-26"

# ═══════════════════════════════════════════════
# 1. Frozen map validation
# ═══════════════════════════════════════════════

def step1_validate_frozen_map():
    print("=" * 70)
    print("STEP 1: Frozen map validation")
    print("=" * 70)

    cm = CacheManager(DATA_DIR)
    active_codes = set()
    daily_root = DATA_DIR / "daily"
    if daily_root.exists():
        for subdir in daily_root.iterdir():
            if not subdir.is_dir() or subdir.name == "idx":
                continue
            for f in subdir.iterdir():
                code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
                if code.isdigit() and len(code) == 6:
                    active_codes.add(code)

    val = validate_frozen_industry_map(active_universe=active_codes)

    print(f"  Hash: {val['actual_hash']}")
    print(f"  Hash match: {val['hash_match']}")
    print(f"  Industries: {val['industry_count']} (min 28)")
    print(f"  Stocks: {val['stock_count']} (min 4500)")
    print(f"  Daily coverage: {val['daily_coverage']:.4f} (min 0.90)")
    print(f"  PASSED: {val['passed']}")

    if not val["passed"]:
        for err in val["errors"]:
            print(f"  ERROR: {err}")
        return False, val

    return True, val


# ═══════════════════════════════════════════════
# 2. Factory signals (rolling PIT)
# ═══════════════════════════════════════════════

def step2_factory_signals():
    print()
    print("=" * 70)
    print("STEP 2: Factory signals (rolling PIT)")
    print("=" * 70)

    lifecycle_path = DATA_DIR / "winner_lifecycle.parquet"
    if not lifecycle_path.exists():
        print("  SKIP: winner_lifecycle.parquet not found")
        return {"factory_signals": {}, "signals": pd.DataFrame(),
                "signal_month": None, "lifecycle": pd.DataFrame(), "industry_map": {}}

    lc = pd.read_parquet(lifecycle_path)
    lc.index = pd.to_datetime(lc.index)
    # Use frozen map for code→industry mapping (not legacy get_industry_mapping)
    frozen_df = pd.read_parquet(DATA_DIR / "static" / "industry_map_sw_l1_frozen.parquet")
    frozen_map = {}
    for _, row in frozen_df.iterrows():
        frozen_map[str(row['stock_code']).zfill(6)] = row['industry']
    lc['ind'] = lc['code'].map(frozen_map).fillna('?')
    state_map, signal_available, signals = build_pit_signal_maps(lc, frozen_map)
    test_dt = pd.Timestamp(TEST_DATE)
    signal_month = get_available_signal_month(test_dt, signal_available)

    print(f"  Test date: {TEST_DATE}")
    print(f"  Signal month: {signal_month}")
    print(f"  Total signal months: {len(signal_available)}")

    factory_signals = state_map.get(signal_month, {}) if signal_month else {}
    print(f"  Industries with signals: {len(factory_signals)}")

    # Show stage distribution
    from collections import Counter
    stage_dist = Counter(factory_signals.values())
    for stage, count in sorted(stage_dist.items()):
        print(f"    {stage}: {count} industries")

    return {
        "factory_signals": factory_signals,
        "signals": signals,
        "signal_month": signal_month,
        "lifecycle": lc,
        "industry_map": frozen_map,
    }


# ═══════════════════════════════════════════════
# 3. Load market data and candidates
# ═══════════════════════════════════════════════

def step3_load_candidates(factory_context):
    print()
    print("=" * 70)
    print("STEP 3: Load market data & build candidates")
    print("=" * 70)

    cm = CacheManager(DATA_DIR)

    # Use frozen map for code→industry (consistent with production engine)
    frozen_df = pd.read_parquet(DATA_DIR / "static" / "industry_map_sw_l1_frozen.parquet")
    frozen_map = {}
    for _, row in frozen_df.iterrows():
        frozen_map[str(row['stock_code']).zfill(6)] = row['industry']

    # Collect all available stocks
    all_codes = set()
    daily_root = DATA_DIR / "daily"
    for subdir in daily_root.iterdir():
        if not subdir.is_dir() or subdir.name == "idx":
            continue
        for f in subdir.iterdir():
            code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
            if code.isdigit() and len(code) == 6:
                all_codes.add(code)

    # Load daily data for all codes
    print(f"  Loading data for {len(all_codes)} stocks...")
    market_data = {}
    loaded = 0
    for code in all_codes:
        df = cm.read_daily(code)
        if df is not None and not df.empty and len(df) > 60:
            # Filter to <= test date
            df = df.sort_index()
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.set_index('date')
            df = df[df.index <= pd.Timestamp(TEST_DATE)]
            if len(df) > 60:
                market_data[code] = df
                loaded += 1

    print(f"  Loaded: {loaded} stocks with valid data")
    print(f"  Industry coverage: {len(set(frozen_map.get(c, '?') for c in market_data))} industries")

    # The production side now consumes the same PIT Factory contract used by
    # the backtest: tradeable Factory industries × lagged WINNER observations.
    top_candidates = build_factory_candidate_pool(
        trade_date=TEST_DATE,
        lifecycle_df=factory_context["lifecycle"],
        market_data=market_data,
        industry_map=factory_context["industry_map"],
        factory_signals=factory_context["factory_signals"],
        signal_history=factory_context["signals"],
        signal_month=factory_context["signal_month"] or "",
        max_candidates=30,
    )

    print(f"  Factory PIT candidates: {len(top_candidates)}")
    print(f"  Top 5:")
    for c in top_candidates[:5]:
        print(f"    {c['code']}: score={c['score']:.0f} ind={c['industry']} "
              f"r30={c['ret_30d']:+.1%} vol={c['vol_60d']:.3f}")

    return top_candidates, market_data


# ═══════════════════════════════════════════════
# 4. Production engine on 6/26
# ═══════════════════════════════════════════════

def step4_production_engine(candidates, factory_signals, market_data):
    print()
    print("=" * 70)
    print("STEP 4: Production engine on 2026-06-26")
    print("=" * 70)

    # Run production
    result = run_position_production(
        trade_date=TEST_DATE,
        factory_candidates=candidates,
        current_positions=[],
        total_equity=1_000_000,
        risk_state="NORMAL",
        market_data=market_data,
        industry_map={},
        factory_signals=factory_signals,
        mode="shadow",
    )

    print(f"  Mode: {result.mode}")
    print(f"  Engine: {result.engine} v{result.engine_version}")
    print(f"  Candidates: {result.candidate_count}")
    print(f"  Selected: {len(result.selected)}")
    print(f"  Orders: {len(result.orders)}")
    print(f"  Audit flags: {result.audit_flags}")
    print(f"  Hash: {result.industry_map_hash[:32]}...")
    print(f"  Universe: {result.universe_hash}")

    print(f"\n  Score breakdown:")
    bd = result.score_breakdown
    print(f"    Stage distribution: {bd.get('stage_distribution', {})}")
    print(f"    Avg entry weight: {bd.get('avg_entry_weight', 0):.3f}")
    print(f"    Genuine factory: {bd.get('genuine_factory_count', 0)}")
    print(f"    Fertilized eggs: {bd.get('fertilized_egg_count', 0)}")
    print(f"    Slow burn avg: {bd.get('slow_burn_avg', 0)}")

    print(f"\n  Top 5 selections:")
    for s in result.selected[:5]:
        print(f"    {s['code']} {s['name']}: wt={s['target_weight']:.1%} "
              f"stage={s['factory_stage']} genuine={s['is_genuine_factory']} "
              f"slow_burn={s['score_breakdown']['slow_burn_score']:.2f}")

    return result


# ═══════════════════════════════════════════════
# 5. Backtest reference (single-date extraction)
# ═══════════════════════════════════════════════

def step5_backtest_reference(candidates, factory_signals, market_data):
    """
    Run backtest logic for just 2026-06-26 to get reference output.
    Uses the same scoring/computation as backtest_position_function.py.
    """
    print()
    print("=" * 70)
    print("STEP 5: Backtest reference on 2026-06-26")
    print("=" * 70)

    STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'ACTIVE': 0.7, 'IGNITION': 0.5, 'WARNING': 0.3}

    bt_candidates = []
    for c in candidates[:50]:  # top 50
        code = c['code']
        df = market_data.get(code)
        if df is None:
            continue

        close = df['close']
        tc = float(close.iloc[-1])

        ret_30d = c.get('ret_30d', 0)
        ret_60d = c.get('ret_60d', 0)
        vol_60d = c.get('vol_60d', 0)

        slow_burn = compute_slow_burn_score(df, tc, ret_30d, vol_60d)
        ind = c['industry']
        stage = factory_signals.get(ind, 'UNKNOWN')

        is_fertilized = False
        if len(close) >= 120:
            ret_120d = (tc / close.iloc[-min(121, len(close))] - 1)
            if ret_120d > 0.15 and slow_burn > 0.5:
                is_fertilized = True

        is_genuine = bool(c.get('is_genuine_factory', False))
        power_law = compute_power_law_score(
            is_genuine_factory=is_genuine,
            factory_stage=stage,
            slow_burn_score=slow_burn,
            d60_return=ret_60d,
            survival_days=0,
            is_fertilized_egg=is_fertilized,
        )

        decision = compute_position(
            factory_stage=stage,
            is_genuine_factory=is_genuine,
            survival_days=0,
            d60_return=0,
            d60_slope=0,
            slow_burn_score=slow_burn,
            power_law_score=power_law,
            winner_score=0,
            is_fertilized_egg=is_fertilized,
        )

        bt_candidates.append({
            'code': code,
            'industry': ind,
            'stage': stage,
            'score': c['score'],
            'target_weight': decision.entry_weight,
            'slow_burn': slow_burn,
            'power_law': power_law,
            'is_fertilized': is_fertilized,
            'is_genuine_factory': is_genuine,
            'rationale': decision.rationale,
        })

    # Independent implementation of the production ordering contract.
    bt_candidates.sort(key=lambda x: (
        not x['is_genuine_factory'],
        not (x['stage'] in ('EXPLOSION', 'ACTIVE')),
        -x['target_weight'],
    ))
    bt_selected = bt_candidates[:10]

    print(f"  Backtest candidates: {len(bt_candidates)}")
    print(f"  Selected: {len(bt_selected)}")
    print(f"\n  Top 5:")
    for c in bt_selected[:5]:
        print(f"    {c['code']}: wt={c['target_weight']:.1%} "
              f"stage={c['stage']} score={c['score']:.0f}")

    return bt_selected


# ═══════════════════════════════════════════════
# 6. Compare
# ═══════════════════════════════════════════════

def step6_compare(prod_result, bt_selected):
    print()
    print("=" * 70)
    print("STEP 6: Consistency comparison")
    print("=" * 70)

    prod_codes = {s['code']: s for s in prod_result.selected}
    bt_codes = {s['code']: s for s in bt_selected}

    overlap = set(prod_codes.keys()) & set(bt_codes.keys())
    only_prod = set(prod_codes.keys()) - set(bt_codes.keys())
    only_bt = set(bt_codes.keys()) - set(prod_codes.keys())

    print(f"\n  Selection overlap: {len(overlap)}/{len(prod_codes)} "
          f"({len(overlap)/max(len(prod_codes),1):.0%})")
    if only_prod:
        print(f"  Production only: {sorted(only_prod)[:10]}")
    if only_bt:
        print(f"  Backtest only: {sorted(only_bt)[:10]}")

    # Weight comparison
    weight_diffs = []
    for code in overlap:
        pw = prod_codes[code]['target_weight']
        bw = bt_codes[code]['target_weight']
        if abs(pw - bw) > 0.005:
            weight_diffs.append((code, pw, bw))

    print(f"\n  Weight diffs > 0.5%: {len(weight_diffs)}")
    for code, pw, bw in sorted(weight_diffs, key=lambda x: -abs(x[1]-x[2]))[:5]:
        print(f"    {code}: prod={pw:.3f} bt={bw:.3f} diff={pw-bw:+.3f}")

    # Summary
    selection_pass = bool(prod_codes) and set(prod_codes) == set(bt_codes)
    weight_pass = len(weight_diffs) <= 3
    overall = selection_pass and weight_pass

    print(f"\n  ── VERDICT ──")
    print(f"  Selection match (10/10 exact): PASS" if selection_pass else f"  Selection match (10/10 exact): FAIL")
    print(f"  ({len(overlap)}/{len(prod_codes)})")
    print(f"  Weight match (<=3 diffs): PASS ({len(weight_diffs)} diffs)" if weight_pass else f"  Weight match (<=3 diffs): FAIL ({len(weight_diffs)} diffs)")
    print(f"  OVERALL: PASS" if overall else f"  OVERALL: FAIL")

    # Save detailed report
    report = {
        "test_date": TEST_DATE,
        "overall_pass": overall,
        "selection_pass": selection_pass,
        "weight_pass": weight_pass,
        "overlap": sorted(overlap),
        "only_production": sorted(only_prod),
        "only_backtest": sorted(only_bt),
        "weight_diffs": [{"code": c, "prod_wt": pw, "bt_wt": bw} for c, pw, bw in weight_diffs],
        "production_selected": sorted(prod_codes.keys()),
        "backtest_selected": sorted(bt_codes.keys()),
    }

    report_path = Path(__file__).parent.parent / "output" / "daily" / "consistency_audit_20260626.json"
    import json
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n  Report saved: {report_path}")

    return overall


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

if __name__ == "__main__":
    print(f"Consistency Audit — {TEST_DATE}")
    print(f"Started: {datetime.now().isoformat()}")
    print()

    # Step 1
    ok, val = step1_validate_frozen_map()
    if not ok:
        print("\nABORTED: Frozen map validation failed")
        sys.exit(1)

    # Step 2
    factory_context = step2_factory_signals()
    factory_signals = factory_context["factory_signals"]
    if not factory_signals:
        print("\nWARNING: No factory signals, using defaults")

    # Step 3
    candidates, market_data = step3_load_candidates(factory_context)

    # Step 4
    prod_result = step4_production_engine(candidates, factory_signals, market_data)

    # Step 5
    bt_selected = step5_backtest_reference(candidates, factory_signals, market_data)

    # Step 6
    overall = step6_compare(prod_result, bt_selected)

    print()
    print("=" * 70)
    if overall:
        print("CONSISTENCY AUDIT: PASSED")
    else:
        print("CONSISTENCY AUDIT: FAILED  -- review diff above")
    print("=" * 70)
