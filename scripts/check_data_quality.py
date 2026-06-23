#!/usr/bin/env python3
"""快速检查数据质量——用源池(3个通道自动切换)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_sources import get_source_pool

pool = get_source_pool()
codes = ['688008', '688111', '688012', '688036', '688041', '600519']
results = {}

print("Testing data uniqueness (multi-source pool)...\n")
for c in codes:
    df = pool.fetch_daily(c, '2026-05-06', '2026-05-14')
    if not df.empty and len(df) >= 3:
        prices = [round(float(x), 2) for x in df['close'].tail(5)]
        results[c] = prices
        print(f"  {c}: {prices}")
    else:
        print(f"  {c}: FAIL (all sources exhausted)")

unique = len(set(tuple(v) for v in results.values()))
print(f"\nUnique series: {unique}/{len(results)} (from {len(results)} stocks)")

if unique >= len(results):
    print("ALL CLEAN - data is ready")
else:
    print("DATA CLONED - run: python scripts/download_data.py")

print(f"\nSource status:")
for s in pool.sources:
    print(f"  {s.name}: {pool.circuit_breaker.status(s.name)}")
