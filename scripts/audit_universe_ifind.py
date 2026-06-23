#!/usr/bin/env python3
"""
Stage 0A: Universe Audit via iFinD

拉取全部 806 只股票的上市日期，与本地 parquet 数据对比：
1. 本地 first_appearance_year vs iFinD IPO date
2. 识别：真实新 IPO vs 本地数据缺失
3. 输出审计报告
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import time
import re
from collections import defaultdict
from datetime import datetime

from src.ifind_source import ifind_call
from src.config import DAILY_DIR

def get_all_local_codes() -> list[str]:
    """Get all unique stock codes from local parquet files."""
    codes = set()
    for y in range(2013, 2027):
        for prefix in ["000", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689"]:
            year_dir = DAILY_DIR / prefix
            if not year_dir.exists():
                continue
            for f in year_dir.glob(f"*_{y}.parquet"):
                code = f.stem.rsplit("_", 1)[0]
                codes.add(code)
    return sorted(codes)


def get_local_first_year() -> dict[str, int]:
    """Get first available year per code from local data."""
    code_years = defaultdict(set)
    for y in range(2013, 2027):
        for prefix in ["000", "002", "003", "300", "301", "600", "601", "603", "605", "688", "689"]:
            year_dir = DAILY_DIR / prefix
            if not year_dir.exists():
                continue
            for f in year_dir.glob(f"*_{y}.parquet"):
                code = f.stem.rsplit("_", 1)[0]
                code_years[code].add(y)
    return {code: min(years) for code, years in code_years.items()}


def query_ipo_dates(codes: list[str], batch_size: int = 40) -> dict[str, str]:
    """
    Query iFinD for IPO dates. Returns {code: 'YYYYMMDD'}.
    """
    results = {}
    total = len(codes)

    for i in range(0, total, batch_size):
        batch = codes[i:i + batch_size]
        query_str = ",".join(batch)
        batch_num = i // batch_size + 1

        try:
            resp = ifind_call("stock", "get_stock_summary", {"query": query_str})
            if not resp.get("ok"):
                print(f"  Batch {batch_num}: API error at {i}")
                continue

            text = resp["data"]["result"]["content"][0]["text"]
            data = json.loads(text)

            if data.get("code") != 1:
                print(f"  Batch {batch_num}: iFinD error at {i}")
                continue

            inner = data["data"].get("text", "")
            if not inner:
                print(f"  Batch {batch_num}: empty response at {i}")
                continue

            # Parse markdown: ONLY first table (7 cols) has IPO date at col[5]
            # Second table has different structure (incorporation date at col[3])
            for line in inner.split("\n"):
                line = line.strip()
                if not line.startswith("|") or "---" in line:
                    continue
                cols = [c.strip() for c in line.split("|")]
                cols = [c for c in cols if c]
                # First table rows have exactly 7 non-empty columns
                if len(cols) != 7:
                    continue
                code_match = re.match(r'(\d{6})\.(SZ|SH|BJ)', cols[0])
                if not code_match:
                    continue
                code = code_match.group(1)
                ipo_date = cols[5]
                if re.match(r'\d{8}', ipo_date):
                    results[code] = ipo_date

            print(f"  Batch {batch_num}: {len(batch)} queried, got {len(results)} dates so far ({i+len(batch)}/{total})")
            time.sleep(0.3)  # rate limit

        except Exception as e:
            print(f"  Batch {batch_num}: exception: {e}")

    return results


def main():
    print("=" * 60)
    print("  Stage 0A: iFinD Universe Audit")
    print(f"  {datetime.now().strftime('%Y-%m-%d %H:%M')}")
    print("=" * 60)

    # Get local data
    all_codes = get_all_local_codes()
    local_first = get_local_first_year()
    print(f"Local: {len(all_codes)} unique codes")
    print(f"Local years: {min(local_first.values())} - {max(local_first.values())}")

    # Query iFinD
    print(f"\nQuerying iFinD for {len(all_codes)} stocks (batch_size=5)...")
    ipo_dates = query_ipo_dates(all_codes, batch_size=5)

    if not ipo_dates:
        print("ERROR: No IPO dates retrieved from iFinD")
        return

    print(f"\nRetrieved {len(ipo_dates)} IPO dates from iFinD")

    # Compare
    missing_from_ifind = [c for c in all_codes if c not in ipo_dates]
    print(f"Missing from iFinD: {len(missing_from_ifind)} codes")
    if missing_from_ifind:
        print(f"  First 10: {missing_from_ifind[:10]}")

    # Compare local first_year vs iFinD IPO year
    local_only_2019_plus = {c: y for c, y in local_first.items() if y >= 2019}
    true_ipos = []
    missing_data = []

    for code, local_year in local_only_2019_plus.items():
        ipo_str = ipo_dates.get(code)
        if ipo_str is None:
            missing_data.append(code)
            continue
        ipo_year = int(ipo_str[:4])
        if ipo_year >= 2019:
            true_ipos.append(code)  # genuinely listed after 2019
        else:
            missing_data.append(code)  # existed before 2019 but local data starts late

    print(f"\n=== PIT Audit Results ===")
    print(f"Codes with local first_year >= 2019: {len(local_only_2019_plus)}")
    print(f"  True new IPOs (iFinD confirms 2019+): {len(true_ipos)}")
    print(f"  Missing historical data (existed before 2019): {len(missing_data)}")

    if missing_data:
        print(f"\n  Missing data examples (first 15):")
        for code in missing_data[:15]:
            ipo = ipo_dates.get(code, "?")
            local_y = local_first.get(code, "?")
            print(f"    {code}: iFinD IPO={ipo}, local first={local_y}")

    # Summary
    print(f"\n=== Final Assessment ===")
    print(f"Total codes:                    {len(all_codes)}")
    print(f"iFinD IPO dates retrieved:      {len(ipo_dates)}")
    print(f"True IPOs (listed 2019+):       {len(true_ipos)}")
    print(f"Missing historical data:        {len(missing_data)}")
    print(f"Pre-2019 stocks with full data: {len(all_codes) - len(true_ipos) - len(missing_data)}")

    # Save results
    output = {
        "audit_date": datetime.now().strftime("%Y-%m-%d"),
        "total_codes": len(all_codes),
        "ifind_ipo_count": len(ipo_dates),
        "true_ipos_2019_plus": true_ipos,
        "missing_historical_data": missing_data,
        "ipo_dates": ipo_dates,
    }
    out_path = Path(__file__).parent.parent / "output" / "universe_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"\nSaved to: {out_path}")

    return output


if __name__ == "__main__":
    main()
