#!/usr/bin/env python3
"""
B. 数据一致性审计 — 抽样 100 只股票，记录 hash，可跨时间验证
用法: python scripts/run_consistency_audit.py
"""
import sys, io, json, hashlib
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
from pathlib import Path
import pandas as pd
import random
from datetime import date

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.cache_manager import CacheManager
from src.config import DATA_DIR, DAILY_DIR
from loguru import logger

ROOT = Path(__file__).parent.parent


def df_hash(df: pd.DataFrame) -> str:
    """DataFrame 内容 hash，用于验证数据一致性"""
    h = hashlib.sha256()
    # Hash all numeric columns by date
    cols = [c for c in ["open", "high", "low", "close", "volume", "amount", "turnover"] if c in df.columns]
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    # Sort by index for deterministic hash
    df = df.sort_index()
    for c in cols:
        values = df[c].fillna(0).values
        h.update(values.tobytes())
    return h.hexdigest()[:16]


def main():
    codes = []
    for subdir in DAILY_DIR.iterdir():
        if not subdir.is_dir() or subdir.name == "idx":
            continue
        for f in subdir.iterdir():
            code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
            if code.isdigit() and len(code) == 6:
                codes.append(code)

    # Deterministic sample: every 50th code from sorted list
    codes = sorted(set(codes))
    sample = codes[::50][:100]

    logger.info(f"Sampling {len(sample)} of {len(codes)} stocks")

    cm = CacheManager(DATA_DIR)
    records = []
    issues = []

    for code in sample:
        try:
            df = cm.read_daily(code)
        except Exception as e:
            issues.append({"code": code, "error": str(e)})
            continue

        if df is None or df.empty:
            issues.append({"code": code, "error": "empty"})
            continue

        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)

        h = df_hash(df)
        records.append({
            "code": code,
            "rows": len(df),
            "first_date": str(df.index.min().date()),
            "last_date": str(df.index.max().date()),
            "hash": h,
            "columns": [c for c in df.columns if c in ["open","high","low","close","volume","amount","turnover"]],
        })

    result = {
        "audit_date": str(date.today()),
        "sample_size": len(sample),
        "recorded": len(records),
        "issues": len(issues),
        "records": records,
        "issue_details": issues,
    }

    # Save for future comparison
    out_path = ROOT / "output" / "consistency_audit.json"
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2, ensure_ascii=False)

    print("=" * 60)
    print("  B. Data Consistency Audit")
    print("=" * 60)
    print(f"  Sample: {len(sample)} of {len(codes)} stocks")
    print(f"  Recorded: {len(records)}")
    print(f"  Issues: {len(issues)}")
    if issues:
        for i in issues[:10]:
            print(f"    {i['code']}: {i['error']}")
    print(f"  Hashes saved: {out_path}")
    print(f"  Next run: compare hashes to verify no drift")
    print("=" * 60)


if __name__ == "__main__":
    main()
