#!/usr/bin/env python3
"""Build a frozen SW L1 industry map for production backtests."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import DATA_DIR


ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = ROOT / "data" / "static"
QUARANTINE_DIR = ROOT / "data" / "quarantine"
DEFAULT_OUT = STATIC_DIR / "industry_map_sw_l1_frozen.parquet"
DEFAULT_AUDIT = ROOT / "output" / "final_audit" / "frozen_industry_map_audit.json"


def normalize_code(value) -> str | None:
    text = str(value)
    digits = "".join(ch for ch in text if ch.isdigit())
    if len(digits) >= 6:
        return digits[-6:]
    return None


def map_hash(df: pd.DataFrame) -> str:
    payload = "\n".join(
        f"{r.stock_code},{r.industry}" for r in df.sort_values("stock_code").itertuples()
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def daily_codes() -> set[str]:
    codes = set()
    daily_dir = DATA_DIR / "daily"
    for f in daily_dir.rglob("*.parquet"):
        code = normalize_code(f.stem.split("_")[0])
        if code:
            codes.add(code)
    return codes


def lifecycle_codes() -> set[str]:
    path = DATA_DIR / "winner_lifecycle.parquet"
    if not path.exists():
        return set()
    df = pd.read_parquet(path, columns=["code"])
    return {c for c in (normalize_code(v) for v in df["code"].dropna().unique()) if c}


def fetch_sw_l1_map(sleep_s: float = 0.4) -> tuple[pd.DataFrame, list[dict]]:
    import akshare as ak

    sw = ak.sw_index_first_info()
    rows = []
    errors = []
    for _, ind_row in sw.iterrows():
        raw_code = str(ind_row["行业代码"])
        symbol = raw_code.replace(".SI", "")
        industry = str(ind_row["行业名称"])
        expected = int(ind_row.get("成份个数", 0) or 0)
        try:
            time.sleep(sleep_s)
            cons = ak.index_component_sw(symbol=symbol)
            if cons is None or cons.empty:
                errors.append({"industry": industry, "symbol": symbol, "error": "empty"})
                continue
            stock_col = "证券代码" if "证券代码" in cons.columns else cons.columns[0]
            name_col = "证券简称" if "证券简称" in cons.columns else None
            count = 0
            for _, stock_row in cons.iterrows():
                code = normalize_code(stock_row[stock_col])
                if not code:
                    continue
                rows.append({
                    "stock_code": code,
                    "industry": industry,
                    "sw_code": raw_code,
                    "stock_name": str(stock_row[name_col]) if name_col else "",
                    "source": "akshare.index_component_sw",
                })
                count += 1
            if expected and count < expected * 0.9:
                errors.append({
                    "industry": industry,
                    "symbol": symbol,
                    "error": f"partial {count}/{expected}",
                })
        except Exception as exc:
            errors.append({"industry": industry, "symbol": symbol, "error": repr(exc)})

    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates("stock_code", keep="last").sort_values("stock_code")
    return df, errors


def audit(df: pd.DataFrame, errors: list[dict]) -> dict:
    d_codes = daily_codes()
    lc_codes = lifecycle_codes()
    map_codes = set(df["stock_code"]) if not df.empty else set()
    daily_mapped = d_codes & map_codes
    lifecycle_mapped = lc_codes & map_codes
    return {
        "total_tickers": int(df["stock_code"].nunique()) if not df.empty else 0,
        "industry_count": int(df["industry"].nunique()) if not df.empty else 0,
        "map_hash": map_hash(df) if not df.empty else None,
        "per_industry_count": df["industry"].value_counts().sort_index().to_dict() if not df.empty else {},
        "daily_tickers": len(d_codes),
        "daily_mapped": len(daily_mapped),
        "daily_missing_rate": round((len(d_codes - map_codes) / len(d_codes)), 4) if d_codes else None,
        "daily_unmapped_examples": sorted(d_codes - map_codes)[:50],
        "lifecycle_tickers": len(lc_codes),
        "lifecycle_mapped": len(lifecycle_mapped),
        "lifecycle_missing_rate": round((len(lc_codes - map_codes) / len(lc_codes)), 4) if lc_codes else None,
        "lifecycle_unmapped_examples": sorted(lc_codes - map_codes)[:50],
        "errors": errors,
    }


def passes(a: dict) -> bool:
    daily_ok = a["daily_tickers"] == 0 or (1 - a["daily_missing_rate"]) >= 0.95
    lifecycle_ok = a["lifecycle_tickers"] == 0 or (1 - a["lifecycle_missing_rate"]) >= 0.95
    return a["industry_count"] >= 28 and daily_ok and lifecycle_ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--audit", default=str(DEFAULT_AUDIT))
    parser.add_argument("--sleep", type=float, default=0.4)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()

    df, errors = fetch_sw_l1_map(sleep_s=args.sleep)
    result = audit(df, errors)

    audit_path = Path(args.audit)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if passes(result) or args.allow_partial:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out, index=False)
        csv_out = out.with_suffix(".csv")
        df.to_csv(csv_out, index=False, encoding="utf-8-sig")
        print(f"WROTE {out}")
        print(f"WROTE {csv_out}")
    else:
        QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
        ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
        q = QUARANTINE_DIR / f"industry_map_sw_l1_failed_{ts}.csv"
        if not df.empty:
            df.to_csv(q, index=False, encoding="utf-8-sig")
            print(f"QUARANTINED {q}")
        print("FAILED_QUALITY_GATE")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not (passes(result) or args.allow_partial):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
