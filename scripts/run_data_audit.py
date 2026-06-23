#!/usr/bin/env python3
"""
A. 数据完整性审计 — 扫描全量缓存，统计各维度健康度
用法: python scripts/run_data_audit.py
"""
import sys, io, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
import pandas as pd
import numpy as np
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.cache_manager import CacheManager
from src.config import DATA_DIR, DAILY_DIR
from loguru import logger

ROOT = Path(__file__).parent.parent


def main():
    cm = CacheManager(DATA_DIR)

    # Scan all stocks
    all_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if not subdir.is_dir() or subdir.name == "idx":
            continue
        for f in subdir.iterdir():
            code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
            if code.isdigit() and len(code) == 6:
                all_codes.add(code)

    codes = sorted(all_codes)
    logger.info(f"Scanning {len(codes)} stocks...")

    stats = {
        "audit_date": str(date.today()),
        "total_codes": len(codes),
        "valid": 0,         # Has data, >= 60 rows, last date recent
        "stale": 0,          # Last date < 30 days ago
        "empty": 0,          # No data at all
        "short": 0,          # < 60 rows
        "corrupt": 0,        # Read error
        "by_year": {},       # Year-by-year coverage
        "date_range": {"min": None, "max": None},
        "sample_details": [],  # First 20 issues
    }

    total_dates = set()

    for i, code in enumerate(codes):
        try:
            df = cm.read_daily(code)
        except Exception:
            stats["corrupt"] += 1
            if len(stats["sample_details"]) < 20:
                stats["sample_details"].append({"code": code, "issue": "corrupt"})
            continue

        if df is None or df.empty:
            stats["empty"] += 1
            if len(stats["sample_details"]) < 20:
                stats["sample_details"].append({"code": code, "issue": "empty"})
            continue

        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index, errors="coerce")

        if len(df) < 60:
            stats["short"] += 1
            continue

        stats["valid"] += 1
        last_date = df.index.max().date()
        if stats["date_range"]["max"] is None or str(last_date) > stats["date_range"]["max"]:
            stats["date_range"]["max"] = str(last_date)
        if stats["date_range"]["min"] is None or str(df.index.min().date()) < stats["date_range"]["min"]:
            stats["date_range"]["min"] = str(df.index.min().date())

        # Year coverage
        for yr in df.index.year.unique():
            yr = int(yr)
            stats["by_year"][yr] = stats["by_year"].get(yr, 0) + 1

        # Stale check
        days_behind = (date.today() - last_date).days
        if days_behind > 30:
            stats["stale"] += 1

        if (i + 1) % 200 == 0:
            logger.info(f"  {i+1}/{len(codes)} scanned")

    # Percentages
    total = len(codes)
    print()
    print("=" * 60)
    print("  A. Data Integrity Audit")
    print("=" * 60)
    print(f"  Audit Date:  {stats['audit_date']}")
    print(f"  Total Codes: {total}")
    print(f"  Valid:       {stats['valid']} ({stats['valid']/total*100:.1f}%)")
    print(f"  Stale (>30d):{stats['stale']} ({stats['stale']/total*100:.1f}%)")
    print(f"  Empty:       {stats['empty']}")
    print(f"  Short (<60r):{stats['short']}")
    print(f"  Corrupt:     {stats['corrupt']}")
    print(f"  Date Range:  {stats['date_range']['min']} ~ {stats['date_range']['max']}")
    print()
    print("  Year Coverage (stock count):")
    for yr in sorted(stats["by_year"].keys()):
        cnt = stats["by_year"][yr]
        bar = "#" * (cnt // 50)
        print(f"    {yr}: {cnt:>5} {bar}")
    print()
    if stats["sample_details"]:
        print("  Sample Issues:")
        for d in stats["sample_details"]:
            print(f"    {d['code']}: {d['issue']}")
    print("=" * 60)

    out_path = ROOT / "output" / "data_audit.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    logger.info(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
