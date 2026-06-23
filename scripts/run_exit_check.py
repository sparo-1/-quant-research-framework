#!/usr/bin/env python3
"""
Exit System Diagnosis — one-click check on theme health

Usage:
  python scripts/run_exit_check.py             # Full diagnosis
  python scripts/run_exit_check.py --breadth   # Breadth only
  python scripts/run_exit_check.py --leaders   # Leader exhaustion only
  python scripts/run_exit_check.py --corr      # Correlation panel only
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.exit_system import (
    run_exit_diagnosis, BreadthMonitor, LeaderExhaustionDetector,
    CorrelationPanel, load_theme_config,
)

logger.add(sys.stderr, level="INFO")


def load_holdings() -> dict[str, str]:
    holdings = {}
    for wl_file in ["watchlist_ai_chain.txt", "watchlist.txt"]:
        p = Path(__file__).parent.parent / wl_file
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            code = line[:6] if len(line) >= 6 else line
            name = line[7:].strip() if len(line) > 7 else ""
            holdings[code] = name
    return holdings


def icon(w: str) -> str:
    m = {"red": "[RED]", "yellow": "[YLW]", "": "[OK]", "critical": "[CRIT]", "high": "[HIGH]", "medium": "[MED]", "low": "[LOW]"}
    return m.get(w, "[?]")


def print_breadth():
    config = load_theme_config()
    bm = BreadthMonitor(config)
    signal = bm.compute_breadth()
    if not signal:
        print("Cannot compute breadth (insufficient data)")
        return
    print(f"\n{'='*50}")
    print(f"  Breadth: {signal.theme}")
    print(f"{'='*50}")
    print(f"  Above MA20: {signal.breadth_pct:.1%}")
    print(f"  Above 10d high: {signal.above_10d:.1%}")
    print(f"  Above 20d high: {signal.above_20d:.1%}")
    print(f"  Advance/Decline: {signal.adv_count}/{signal.dec_count} ({signal.total} stocks)")
    print(f"  Trend: {signal.trend}")
    print(f"  Warning: {icon(signal.warning)} {signal.warning or 'none'}")
    print(f"{'='*50}\n")


def print_leaders():
    config = load_theme_config()
    led = LeaderExhaustionDetector(config)
    signals = led.detect()
    if not signals:
        print("No leader exhaustion signals")
        return
    print(f"\n{'='*50}")
    print(f"  Leader Exhaustion Detection")
    print(f"{'='*50}")
    for s in signals:
        print(f"  {icon(s.warning)} {s.leader_name}({s.leader_code})")
        print(f"     Exhaustion score: {s.exhaustion_score:.0f}/100")
        print(f"     Follower 10d breakout: {s.follower_pct_10d:.0%}")
        print(f"     Volume diffusion: {s.volume_diffusion:.2f}")
    print(f"{'='*50}\n")


def print_correlation():
    config = load_theme_config()
    holdings = {}
    for wl in config["themes"].get(config["current_theme"], {}).get("watchlist_files", []):
        p = Path(__file__).parent.parent / wl
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                code = line[:6]
                name = line[7:].strip() if len(line) > 7 else ""
                holdings[code] = name

    cp = CorrelationPanel(holdings)
    report = cp.compute()
    print(f"\n{'='*50}")
    print(f"  Correlation Panel")
    print(f"{'='*50}")
    print(f"  Stocks: {report.n_stocks}")
    print(f"  Independent risk clusters: {report.n_clusters}")
    print(f"  Avg correlation: {report.avg_correlation:.2f}")
    print(f"  Concentration risk: {report.concentration_risk}")
    print()
    for name, cluster in report.clusters.items():
        print(f"  [{name}] weight={cluster['weight_pct']}% intra_corr={cluster['avg_intra_corr']:.2f}")
        for s in cluster["stocks"]:
            print(f"    - {s}")
    print(f"{'='*50}\n")


def print_full():
    config = load_theme_config()
    holdings = load_holdings()
    report = run_exit_diagnosis(holdings)

    print(f"\n{'='*60}")
    print(f"  EXIT SYSTEM DIAGNOSIS  [{report.timestamp}]")
    print(f"  Theme: {report.theme}  |  Risk: {icon(report.overall_risk)} {report.overall_risk}")
    print(f"{'='*60}")

    if report.breadth:
        b = report.breadth
        print(f"\n  [Breadth] {icon(b.warning)}")
        print(f"    Above MA20: {b.breadth_pct:.1%} | Trend: {b.trend}")
        print(f"    Above 10d high: {b.above_10d:.1%} | Above 20d high: {b.above_20d:.1%}")
        print(f"    A/D: {b.adv_count}/{b.dec_count}/{b.total}")

    if report.leader_exhaustion:
        print(f"\n  [Leader Exhaustion]")
        for s in report.leader_exhaustion:
            print(f"    {icon(s.warning)} {s.leader_name}({s.leader_code}) score={s.exhaustion_score:.0f} | follower_breakout={s.follower_pct_10d:.0%}")
    else:
        print(f"\n  [Leader Exhaustion] No signals")

    if report.correlation:
        c = report.correlation
        print(f"\n  [Risk Clusters]")
        print(f"    {c.n_stocks} stocks -> {c.n_clusters} independent risk factors | avg_corr={c.avg_correlation:.2f} | concentration={c.concentration_risk}")
        for name, cluster in c.clusters.items():
            print(f"    {name}: {cluster['weight_pct']}%  ({len(cluster['codes'])} stocks)")

    print(f"\n  [Summary] {report.summary}")
    print(f"{'='*60}\n")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Exit System Diagnosis")
    parser.add_argument("--breadth", action="store_true")
    parser.add_argument("--leaders", action="store_true")
    parser.add_argument("--corr", action="store_true")
    args = parser.parse_args()

    daily_files = list(Path(__file__).parent.parent.glob("data/daily/*/*.parquet"))
    if len(daily_files) < 10:
        print("WARNING: Insufficient daily data (< 10 stocks). Run: python scripts/download_ifind.py --watchlist first")
        return

    if args.breadth:
        print_breadth()
    elif args.leaders:
        print_leaders()
    elif args.corr:
        print_correlation()
    else:
        print_full()


if __name__ == "__main__":
    main()
