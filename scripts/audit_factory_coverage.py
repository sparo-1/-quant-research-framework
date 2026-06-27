#!/usr/bin/env python3
"""
Factory Signal Coverage Audit
==============================
解释为什么 frozen map 有 31 个行业，但 Factory 信号只覆盖 9 个行业。

输出:
  1. factory signal 文件路径和 signal_month
  2. 31 industries 的信号状态矩阵
  3. DORMANT/WARNING/IGNITION/ACTIVE/EXPLOSION/DECLINE/DEATH 分布
  4. 缺失原因逐行业分析
  5. 行业名称标准化检查
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from collections import Counter
from datetime import date

from src.config import DATA_DIR
from src.data_fetcher import get_industry_mapping
from src.factory_detector import (
    build_pit_signal_maps, get_available_signal_month,
    compute_monthly_metrics, SIGNAL_STAGES, DEFAULT_PARAMS,
)

def banner(title):
    print()
    print("=" * 70)
    print(f"  {title}")
    print("=" * 70)

# ═══════════════════════════════════════════════
# 1. Load frozen map industries
# ═══════════════════════════════════════════════
banner("1. FROZEN MAP — 31 industries")

frozen_path = DATA_DIR / "static" / "industry_map_sw_l1_frozen.parquet"
frozen_df = pd.read_parquet(frozen_path)
frozen_industries = sorted(frozen_df['industry'].unique())
frozen_set = set(frozen_industries)

print(f"  File: {frozen_path}")
print(f"  Industries: {len(frozen_industries)}")
for i, ind in enumerate(frozen_industries, 1):
    count = (frozen_df['industry'] == ind).sum()
    print(f"  {i:2d}. {ind} ({count} stocks)")

# ═══════════════════════════════════════════════
# 2. Load winner_lifecycle and get factory signals
# ═══════════════════════════════════════════════
banner("2. WINNER LIFECYCLE → FACTORY SIGNALS")

lifecycle_path = DATA_DIR / "winner_lifecycle.parquet"
if not lifecycle_path.exists():
    print("  ERROR: winner_lifecycle.parquet not found!")
    sys.exit(1)

print(f"  File: {lifecycle_path}")

lc = pd.read_parquet(lifecycle_path)
lc.index = pd.to_datetime(lc.index)
print(f"  Rows: {len(lc)}")
print(f"  Date range: {lc.index.min().date()} ~ {lc.index.max().date()}")

# Map codes to industries using frozen map
code_to_ind = {}
for _, row in frozen_df.iterrows():
    code = str(row['stock_code']).zfill(6)
    code_to_ind[code] = row['industry']

lc['ind'] = lc['code'].map(code_to_ind).fillna('?')
lifecycle_industries = sorted(lc[lc['ind'] != '?']['ind'].unique())
lifecycle_set = set(lifecycle_industries)

print(f"  Industries in lifecycle data: {len(lifecycle_industries)}")
print(f"  Stocks mapped to frozen industries: {(lc['ind'] != '?').sum()}/{len(lc)}")

# Check unmapped codes
unmapped = lc[lc['ind'] == '?']['code'].unique()
if len(unmapped) > 0:
    print(f"  Unmapped codes: {len(unmapped)} (first 20: {sorted(unmapped)[:20]})")

# ═══════════════════════════════════════════════
# 3. Build PIT signals for 2026-06-26
# ═══════════════════════════════════════════════
banner("3. PIT FACTORY SIGNALS (2026-06-26)")

im = dict(code_to_ind)  # code → industry
state_map, signal_available, signals_df = build_pit_signal_maps(lc, im)

test_dt = pd.Timestamp("2026-06-26")
signal_month = get_available_signal_month(test_dt, signal_available)

print(f"  Test date: 2026-06-26")
print(f"  Signal month: {signal_month}")
print(f"  Signal available months: {len(signal_available)}")
print(f"  Latest signal month: {max(signal_available) if signal_available else 'N/A'}")

# Show signal history for last 6 months
print(f"\n  Last 6 months of signal availability:")
recent = sorted(signal_available)[-6:]
for m in recent:
    st_map = state_map.get(m, {})
    n_ind = len(st_map)
    stages = Counter(st_map.values())
    print(f"    {m}: {n_ind} industries, stages={dict(stages)}")

# Current signals
current_signals = state_map.get(signal_month, {}) if signal_month else {}
print(f"\n  Current signals ({signal_month}): {len(current_signals)} industries")
for ind, stage in sorted(current_signals.items()):
    print(f"    {ind}: {stage}")

# ═══════════════════════════════════════════════
# 4. Coverage analysis: 31 frozen vs signaled
# ═══════════════════════════════════════════════
banner("4. COVERAGE ANALYSIS — 31 frozen vs signaled")

signaled_set = set(current_signals.keys())

print(f"\n  {'Industry':<16} {'In Frozen':>8} {'In Lifecycle':>12} {'Has Signal':>10} {'Stage':>10}")
print(f"  {'-'*16} {'-'*8} {'-'*12} {'-'*10} {'-'*10}")

coverage = {"with_signal": [], "no_signal": [], "not_in_lifecycle": []}

for ind in frozen_industries:
    in_lc = "YES" if ind in lifecycle_set else "NO"
    has_sig = "YES" if ind in signaled_set else "NO"
    stage = current_signals.get(ind, "-")

    if ind in signaled_set:
        coverage["with_signal"].append(ind)
    elif ind in lifecycle_set:
        coverage["no_signal"].append(ind)
    else:
        coverage["not_in_lifecycle"].append(ind)

    print(f"  {ind:<16} {'YES':>8} {in_lc:>12} {has_sig:>10} {stage:>10}")

print(f"\n  Summary:")
print(f"    With signal:     {len(coverage['with_signal'])} industries")
print(f"    In lifecycle, no signal: {len(coverage['no_signal'])} industries")
print(f"    Not in lifecycle at all: {len(coverage['not_in_lifecycle'])} industries")

# ═══════════════════════════════════════════════
# 5. Why no signal? Deep dive
# ═══════════════════════════════════════════════
banner("5. ROOT CAUSE — Why only 9 industries have signals?")

# Check 5a: Industry name mismatch
print("\n  [5a] Industry name check — frozen vs lifecycle data")
print(f"  Frozen industries: {sorted(frozen_set)[:10]}...")
print(f"  Lifecycle industries: {sorted(lifecycle_set)[:10]}...")

only_frozen = frozen_set - lifecycle_set
only_lifecycle = lifecycle_set - frozen_set
overlap = frozen_set & lifecycle_set

print(f"\n  Overlap: {len(overlap)} industries")
if only_frozen:
    print(f"  Only in frozen (missing from lifecycle): {len(only_frozen)}")
    for ind in sorted(only_frozen)[:15]:
        print(f"    - {ind}")
if only_lifecycle:
    print(f"  Only in lifecycle (not in frozen): {len(only_lifecycle)}")
    for ind in sorted(only_lifecycle)[:15]:
        print(f"    - {ind}")

# Check 5b: Why industries in lifecycle have no signal?
print(f"\n  [5b] Industries in lifecycle but no signal for {signal_month}:")
for ind in sorted(coverage["no_signal"]):
    # Check monthly metrics for this industry
    ind_data = lc[lc['ind'] == ind]
    ind_months = sorted(set(d.strftime("%Y-%m") for d in ind_data.index))

    # Check signal history for this industry
    sig_history = []
    for m in sorted(signal_available)[-12:]:
        st = state_map.get(m, {}).get(ind, "-")
        sig_history.append(f"{m}={st}")

    print(f"    {ind}: {len(ind_data)} lifecycle records, "
          f"{len(ind_months)} months of data")
    print(f"      Recent signals: {' | '.join(sig_history[-6:])}")

    # Check entries threshold
    if signal_month:
        month_data = ind_data[ind_data.index.strftime("%Y-%m") == signal_month]
        if len(month_data) > 0:
            winners = (month_data['winner_flag'] == 'WINNER').sum()
            print(f"      {signal_month}: {len(month_data)} entries, {winners} winners")
            if len(month_data) < DEFAULT_PARAMS['min_entries_for_signal']:
                print(f"      → BELOW min_entries threshold ({DEFAULT_PARAMS['min_entries_for_signal']})")
        else:
            print(f"      → NO entries in {signal_month}")

# Check 5c: Industries not in lifecycle at all
print(f"\n  [5c] Industries NOT in lifecycle data at all:")
for ind in sorted(coverage["not_in_lifecycle"]):
    # Check if there are stocks in frozen map for this industry
    ind_stocks = frozen_df[frozen_df['industry'] == ind]['stock_code'].tolist()
    # Check if any of these stocks have daily data
    daily_root = DATA_DIR / "daily"
    has_daily = 0
    for code in ind_stocks[:50]:  # sample first 50
        code_str = str(code).zfill(6)
        prefix = code_str[:3]
        f = daily_root / prefix / f"{code_str}_daily.parquet"
        if f.exists():
            has_daily += 1
    print(f"    {ind}: {len(ind_stocks)} stocks in frozen, "
          f"~{has_daily}/{min(50, len(ind_stocks))} have daily data, "
          f"0 lifecycle records")

# ═══════════════════════════════════════════════
# 6. Stage distribution
# ═══════════════════════════════════════════════
banner("6. STAGE DISTRIBUTION (all industries, all history)")

# Get the latest 6 months of stage distribution
all_stages_all_time = Counter()
for m in sorted(signal_available)[-24:]:
    st_map = state_map.get(m, {})
    for ind, stage in st_map.items():
        all_stages_all_time[stage] += 1

print(f"\n  Last 24 months stage distribution (industry-months):")
for stage in SIGNAL_STAGES:
    count = all_stages_all_time.get(stage, 0)
    print(f"    {stage}: {count}")

# Latest month distribution
latest_stages = Counter(current_signals.values())
print(f"\n  {signal_month} stage distribution:")
for stage in SIGNAL_STAGES:
    count = latest_stages.get(stage, 0)
    print(f"    {stage}: {count}")

# ═══════════════════════════════════════════════
# 7. Recommendations
# ═══════════════════════════════════════════════
banner("7. RECOMMENDATIONS")

n_signaled = len(coverage["with_signal"])
n_total = len(frozen_industries)

print(f"\n  Factory signal coverage: {n_signaled}/{n_total} industries")
print(f"  Shadow allowed: YES (always)")
print(f"  Production allowed: {'YES' if n_signaled >= 25 else 'NO — need >= 25 industries'}")

if n_signaled < 25:
    print(f"\n  ROOT CAUSE ANALYSIS:")
    if len(coverage["not_in_lifecycle"]) > 0:
        print(f"    1. {len(coverage['not_in_lifecycle'])} industries have ZERO lifecycle data")
        print(f"       → winner_lifecycle.parquet was built from CSI 800 snapshot")
        print(f"       → These industries may have no winners in CSI 800 history")
        print(f"       → Need to expand lifecycle computation to full A-shares")

    if len(coverage["no_signal"]) > 0:
        print(f"    2. {len(coverage['no_signal'])} industries have lifecycle data but no signal")
        print(f"       → May be below entries threshold or all DORMANT")

    print(f"\n  ACTION:")
    print(f"    1. Rebuild winner_lifecycle.parquet from full A-shares (5195 stocks)")
    print(f"    2. Or accept current coverage and keep production forbidden")
    print(f"    3. CC to add factory_signal_coverage_guard to production_position_engine.py")

print()
print("=" * 70)
print("AUDIT COMPLETE")
print("=" * 70)
