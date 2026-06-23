#!/usr/bin/env python3
"""
Factory Startup Signal Pipeline — 赢家工厂启动信号检测

用法:
  python scripts/run_factory_detect.py              # 全量回测 + 当前信号
  python scripts/run_factory_detect.py --industry 电子  # 单行业
  python scripts/run_factory_detect.py --backtest   # 仅验证已知工厂
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import pandas as pd
import numpy as np
from src.data_fetcher import get_industry_mapping
from src.factory_detector import (
    compute_monthly_metrics, detect_signals, get_active_alerts,
    backtest_factories, print_alerts, print_backtest_report, DEFAULT_PARAMS
)
from loguru import logger


def main():
    parser = argparse.ArgumentParser(description="Factory Startup Signal Pipeline")
    parser.add_argument("--lifecycle", default="data/winner_lifecycle.parquet")
    parser.add_argument("--industry", help="Filter to single industry")
    parser.add_argument("--backtest", action="store_true", help="Only run backtest validation")
    parser.add_argument("--alerts", action="store_true", help="Show current active alerts")
    parser.add_argument("--timeline", type=int, default=0, help="Show N-month timeline for industry")
    args = parser.parse_args()

    # Load data
    lc_path = Path(args.lifecycle)
    if not lc_path.exists():
        logger.error(f"Lifecycle data not found: {lc_path}")
        sys.exit(1)

    logger.info(f"Loading {lc_path}")
    df = pd.read_parquet(lc_path)
    im = get_industry_mapping()

    # Compute monthly metrics
    logger.info("Computing monthly industry metrics...")
    monthly = compute_monthly_metrics(df, im)

    # Detect signals
    logger.info("Detecting factory startup signals...")
    signals = detect_signals(monthly)

    # Filter to industry if requested
    if args.industry:
        signals = signals[signals['ind'] == args.industry]

    # Backtest validation
    if args.backtest or not args.industry:
        bt = backtest_factories(signals if not args.industry else
                                detect_signals(compute_monthly_metrics(df, im)))
        print_backtest_report(bt)

    # Current alerts
    if args.alerts or (not args.backtest and not args.timeline):
        alerts = get_active_alerts(signals)
        print_alerts(alerts)

    # Timeline
    if args.timeline > 0:
        ind = args.industry or '电子'
        timeline = signals[signals['ind'] == ind].sort_values('month').tail(args.timeline)
        print(f'\n{"="*70}')
        print(f'  SIGNAL TIMELINE: {ind} (last {args.timeline} months)')
        print(f'{"="*70}')
        print(f'  {"Month":<10s} {"Entries":>7s} {"WinRate":>8s} {"540d+":>7s} {"Stage":<12s}')
        print(f'  {"-"*50}')
        for _, row in timeline.iterrows():
            print(f'  {row["month"]:<10s} {int(row["entries"]):>6,d}  {row["win_rate"]:>6.1%}  '
                  f'{int(row["d540_candidates"]):>5,d}  {row["signal_stage"]:<12s}')

    # Save full signal results
    out_path = Path("output/factory_signals.parquet")
    signals.to_parquet(out_path, index=False)
    logger.info(f"Saved full signal data to {out_path}")


if __name__ == "__main__":
    main()
