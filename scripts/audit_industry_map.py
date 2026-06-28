#!/usr/bin/env python3
"""Audit industry mapping universe and code-format consistency."""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DAILY_DIR, DATA_DIR
from src.data_fetcher import industry_map_quality


def normalize_code(value) -> str | None:
    text = str(value)
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) >= 6:
        return digits[-6:]
    return None


def daily_codes() -> set[str]:
    codes = set()
    for f in DAILY_DIR.rglob("*.parquet"):
        stem = f.stem
        code = normalize_code(stem.split("_")[0])
        if code:
            codes.add(code)
    return codes


def lifecycle_codes() -> set[str]:
    path = DATA_DIR / "winner_lifecycle.parquet"
    if not path.exists():
        return set()
    df = pd.read_parquet(path, columns=["code"])
    return {c for c in (normalize_code(v) for v in df["code"].dropna().unique()) if c}


def audit(path: Path) -> dict:
    df = pd.read_csv(path, dtype=str)
    quality = industry_map_quality(df)
    map_codes = {c for c in (normalize_code(v) for v in df["stock_code"]) if c}
    d_codes = daily_codes()
    lc_codes = lifecycle_codes()
    mapped_daily = map_codes & d_codes
    mapped_lifecycle = map_codes & lc_codes
    unmapped_daily = sorted(d_codes - map_codes)
    unmapped_lifecycle = sorted(lc_codes - map_codes)

    return {
        "path": str(path),
        **quality,
        "daily_tickers": len(d_codes),
        "lifecycle_tickers": len(lc_codes),
        "mapped_daily_tickers": len(mapped_daily),
        "mapped_lifecycle_tickers": len(mapped_lifecycle),
        "daily_missing_rate": round(len(unmapped_daily) / len(d_codes), 4) if d_codes else None,
        "lifecycle_missing_rate": round(len(unmapped_lifecycle) / len(lc_codes), 4) if lc_codes else None,
        "daily_code_examples": sorted(d_codes)[:10],
        "lifecycle_code_examples": sorted(lc_codes)[:10],
        "unmapped_daily_examples": unmapped_daily[:20],
        "unmapped_lifecycle_examples": unmapped_lifecycle[:20],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--map", default=str(DATA_DIR / "industry" / "industry_map.csv"))
    parser.add_argument("--out", default=str(DATA_DIR.parent / "output" / "final_audit" / "industry_map_audit.json"))
    args = parser.parse_args()

    result = audit(Path(args.map))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
