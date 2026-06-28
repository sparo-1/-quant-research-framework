#!/usr/bin/env python3
"""
State Center — 全系统状态一览 + 健康检查

Usage:
  python scripts/run_state.py              # 查看当前全系统状态
  python scripts/run_state.py --health     # 运行健康检查并更新状态
  python scripts/run_state.py --sync       # 运行完整诊断 + 同步状态
  python scripts/run_state.py --watch      # 持续监控状态变化
"""

import sys
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.state_manager import get_state, run_health_check, check_eastmoney_health

logger.add(sys.stderr, level="INFO")


def cmd_show():
    """显示当前状态"""
    sm = get_state()
    sm.print_brief()


def cmd_health():
    """健康检查"""
    print("Running health check...")
    em, sina, ifind = run_health_check()
    sm = get_state()
    print(f"  EastMoney: {em}")
    print(f"  Sina:      {sina}")
    print(f"  iFinD:     {ifind}")
    sm.print_brief()


def cmd_sync():
    """完整诊断 + 同步状态"""
    from src.exit_system import run_exit_diagnosis

    print("Running exit system diagnosis...")
    holdings = {}
    for wl_file in ["watchlist_ai_chain.txt", "watchlist.txt"]:
        p = Path(__file__).parent.parent / wl_file
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                code = line[:6] if len(line) >= 6 else line
                name = line[7:].strip() if len(line) > 7 else ""
                holdings[code] = name

    report = run_exit_diagnosis(holdings)
    print(f"  Breadth: {report.breadth.breadth_pct:.0%} ({report.breadth.trend})" if report.breadth else "  Breadth: N/A")
    print(f"  Leader exhaustion: {len(report.leader_exhaustion)} signals")
    print(f"  Clusters: {report.correlation.n_clusters} (concentration={report.correlation.concentration_risk})" if report.correlation else "  Clusters: N/A")
    print(f"  Overall risk: {report.overall_risk}")
    print(f"  Summary: {report.summary}")
    print()

    # Market timing
    print("Running market timing...")
    try:
        sm = get_state()
        from src.market_timing import compute_market_timing, _load_csi500
        from src.cache_manager import CacheManager
        from src.config import DATA_DIR as _DATA_DIR
        csi500 = _load_csi500()
        if csi500 is not None and not csi500.empty:
            breadth_data = {}
            cm = CacheManager(_DATA_DIR)
            daily_root = _DATA_DIR / "daily"
            if daily_root.exists():
                for subdir in daily_root.iterdir():
                    if not subdir.is_dir():
                        continue
                    for f in list(subdir.iterdir())[:500]:
                        code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
                        if len(code) == 6 and code not in breadth_data:
                            df = cm.read_daily(code)
                            if df is not None and not df.empty:
                                breadth_data[code] = df
            if len(breadth_data) >= 50:
                result = compute_market_timing(daily_data=breadth_data, index_df=csi500)
                sm.update_market(
                    regime=result.market_regime if hasattr(result, 'market_regime') else "unknown",
                    score=result.composite_score,
                    position_pct=result.position_pct,
                    adv_dec=result.market_breadth / 20 if hasattr(result, 'market_breadth') else 0,
                )
                print(f"  Regime: {result.market_regime if hasattr(result, 'market_regime') else '?'}, Score: {result.composite_score:.0f}/100, Position: {result.position_pct:.0%}")
                if result.risk_warnings:
                    for w in result.risk_warnings[:3]:
                        sm.add_warning(f"择时: {w}")
                        print(f"  Warning: {w}")
            else:
                print("  Insufficient breadth data, skipping")
        else:
            print("  CSI500 data unavailable, skipping")
    except Exception as e:
        print(f"  Market timing failed: {e}")

    # Regime classification
    print("Running regime classification...")
    try:
        from src.regime_classifier import run_regime_check
        result = run_regime_check(breadth_data if 'breadth_data' in dir() else None)
        sm = get_state()
        sm.update("market_state", "regime", result.regime)
        sm.update("market_state", "trendiness_score", result.trendiness_score)
        sm.update("risk", "exposure_scale", result.exposure_scale)
        sm.update("risk", "regime_detail", {
            "score": result.trendiness_score,
            "regime": result.regime,
            "exposure": result.exposure_scale,
            "indicators": result.indicators,
            "interpretation": result.interpretation,
        })
        print(f"  Regime: {result.regime} (trendiness={result.trendiness_score:.2f}, exposure={result.exposure_scale:.0%})")
        print(f"  {result.interpretation}")
        if result.regime == "chaos":
            sm.add_warning(f"CHAOS MARKET: exposure reduced to {result.exposure_scale:.0%}")
            sm.add_auto_action("CHAOS regime detected: reduce all positions to 20% max")
        elif result.regime == "rotation":
            sm.add_auto_action("ROTATION regime: reduce position concentration, lower holding period")
    except Exception as e:
        print(f"  Regime classification failed: {e}")

    # Health check
    run_health_check()

    # V7: Recalculate risk with Degraded Mode logic
    sm = get_state()
    try:
        sm._recalc_risk()
    except Exception as e:
        print(f"  Risk recalc failed: {e}")
    sm.print_brief()


def cmd_watch():
    """持续监控状态"""
    sm = get_state()
    print("Watching system state (Ctrl+C to stop)...")
    print()
    try:
        while True:
            print(f"\033[2J\033[H")  # Clear screen
            sm = get_state()
            sm.print_brief()
            print(f"\n{'='*50}")
            print("Refreshing in 10s... (Ctrl+C to stop)")
            time.sleep(10)
    except KeyboardInterrupt:
        print("\nStopped.")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="State Center")
    parser.add_argument("--health", action="store_true", help="Run health check")
    parser.add_argument("--sync", action="store_true", help="Run full diagnosis + sync")
    parser.add_argument("--watch", action="store_true", help="Continuous state monitor")
    args = parser.parse_args()

    if args.health:
        cmd_health()
    elif args.sync:
        cmd_sync()
    elif args.watch:
        cmd_watch()
    else:
        cmd_show()


if __name__ == "__main__":
    main()
