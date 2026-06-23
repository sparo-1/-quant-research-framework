#!/usr/bin/env python3
"""
盘中实时监测 — 持续运行，告警触发时才通知你

用法:
  python scripts/run_monitor.py                          # 用 watchlist.txt
  python scripts/run_monitor.py --codes 600519,000001    # 手动指定
  python scripts/run_monitor.py --interval 30            # 30秒轮询
  python scripts/run_monitor.py --once                   # 只跑一次, 输出快照

原理:
  每分钟拉取分钟K线 → 计算RSI/布林带/均线/量比
  → 触发告警条件 → 保存JSON → 你收到通知
  → 99%时间静默运行, 0 token消耗

停止: Ctrl+C
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import signal
import time
import json
from datetime import datetime, timedelta
from typing import Optional

import pandas as pd
from loguru import logger

from src.config import DAILY_DIR, OUTPUT_DIR, DATA_DIR
from src.data_fetcher import _load_cache
from src.data_sources import get_source_pool
from src.intraday_monitor import (
    compute_snapshot, check_alerts, monitor_stocks,
    save_alerts, format_alerts,
    IntradayAlert,
)
from src.notifier import push_batch

# 全局开关
_running = True

# 交易时段配置
MORNING_START = 8, 0    # 8:00
MORNING_END = 11, 30    # 11:30
AFTERNOON_START = 13, 0  # 13:00
SESSION_WARMUP = 90       # 开盘后等90秒让API稳定
AFTERNOON_END = 15, 0    # 15:00


def is_trading_time(now: datetime) -> bool:
    """检查是否在交易监控时段内（周一到周五）"""
    if now.weekday() >= 5:
        return False
    t = (now.hour, now.minute)
    return (MORNING_START <= t < MORNING_END) or (AFTERNOON_START <= t < AFTERNOON_END)


def seconds_until_next_session(now: datetime) -> float:
    """计算距离下一个交易时段的秒数"""
    if now.weekday() >= 5:
        days_until_monday = 7 - now.weekday()
        next_open = now.replace(hour=8, minute=0, second=0, microsecond=0) + \
                    timedelta(days=days_until_monday)
        return (next_open - now).total_seconds()

    t = (now.hour, now.minute)
    if t < MORNING_START:
        next_open = now.replace(hour=8, minute=0, second=0, microsecond=0)
        return (next_open - now).total_seconds()
    elif MORNING_END <= t < AFTERNOON_START:
        next_open = now.replace(hour=13, minute=0, second=0, microsecond=0)
        return (next_open - now).total_seconds()
    elif t >= AFTERNOON_END:
        tomorrow = now.replace(hour=8, minute=0, second=0, microsecond=0) + \
                   timedelta(days=1)
        if tomorrow.weekday() >= 5:
            days_until_monday = 7 - tomorrow.weekday()
            tomorrow += timedelta(days=days_until_monday)
        return (tomorrow - now).total_seconds()
    return 0


def _signal_handler(sig, frame):
    global _running
    _running = False
    logger.info("Shutting down monitor...")


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


def load_watchlist_from_file(path: Path) -> dict[str, str]:
    """从 watchlist.txt 加载关注列表"""
    if not path.exists():
        return {}
    codes = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        code = line[:6] if len(line) >= 6 else line
        name = line[7:].strip() if len(line) > 7 else ""
        codes[code] = name
    return codes


def fetch_minute_batch(
    codes: list[str],
    source_pool,
    max_retries: int = 1,
    warmup: bool = False,
) -> dict[str, pd.DataFrame]:
    """批量拉取分钟数据，尊重源池限流状态"""
    results = {}
    today = datetime.now().strftime("%Y%m%d")
    consecutive_failures = 0

    for code in codes:
        try:
            df = source_pool.fetch_minute(code, today)
            if df is not None and not df.empty:
                results[code] = df
                consecutive_failures = 0
            else:
                consecutive_failures += 1
        except Exception as e:
            consecutive_failures += 1
            if consecutive_failures <= 3:
                logger.debug(f"Minute fetch failed {code}: {e}")
            continue

        # 开盘预热期或连续失败时加大间隔
        if warmup:
            time.sleep(3.0)
        elif consecutive_failures >= 5:
            time.sleep(2.0)
        else:
            source_pool.rate_limiter.wait()  # 尊重限流器状态

    return results


def load_daily_cache(codes: list[str]) -> dict[str, pd.DataFrame]:
    """加载日线缓存（用于均线/VWAP参考）"""
    results = {}
    for code in codes:
        df = _load_cache(code, DAILY_DIR)
        if df is not None and not df.empty:
            results[code] = df
    return results


def run_once(
    watchlist: dict[str, str],
    source_pool,
    verbose: bool = True,
) -> list[IntradayAlert]:
    """执行一轮监测"""
    codes = list(watchlist.keys())
    if not codes:
        return []

    # 拉数据
    daily_cache = load_daily_cache(codes[:50])  # 前50只
    minute_data = fetch_minute_batch(codes, source_pool)

    if not minute_data:
        if verbose:
            logger.warning("No minute data fetched (market may be closed)")
        return []

    # 监测
    alerts = monitor_stocks(watchlist, minute_data, daily_cache)

    if verbose:
        # 始终打印快照(非告警模式)
        if not alerts:
            # 静默
            pass
        else:
            print(format_alerts(alerts))

    return alerts


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Intraday monitor")
    parser.add_argument("--codes", type=str, help="Comma-separated stock codes")
    parser.add_argument("--watchlist", type=str, default="watchlist.txt",
                        help="Watchlist file")
    parser.add_argument("--interval", type=int, default=60,
                        help="Polling interval in seconds")
    parser.add_argument("--once", action="store_true",
                        help="Run once and exit")
    parser.add_argument("--quiet", action="store_true",
                        help="Only output alerts")
    args = parser.parse_args()

    # ---- Load watchlist ----
    if args.codes:
        watchlist = {c.strip(): "" for c in args.codes.split(",")}
    else:
        watchlist_path = Path(args.watchlist)
        if not watchlist_path.is_absolute():
            watchlist_path = Path(__file__).parent.parent / args.watchlist
        watchlist = load_watchlist_from_file(watchlist_path)

    if not watchlist:
        logger.error("No watchlist. Use --codes or edit watchlist.txt")
        return

    logger.info(f"Monitoring {len(watchlist)} stocks every {args.interval}s")
    if not args.quiet:
        print(f"  Watchlist: {', '.join(list(watchlist.keys())[:10])}"
              f"{'...' if len(watchlist) > 10 else ''}")

    # ---- Source pool ----
    source_pool = get_source_pool()
    alerts_dir = OUTPUT_DIR / "alerts"

    # ---- Run ----
    if args.once:
        alerts = run_once(watchlist, source_pool, verbose=not args.quiet)
        if alerts:
            path = save_alerts(alerts, alerts_dir)
            push_batch("盘中告警", [a.__dict__ for a in alerts])
            if not args.quiet and path:
                print(f"\n  Alerts saved: {path}")
        return

    # ---- Continuous loop (session-aware) ----
    logger.info("Monitor started. Sessions: 8:00-11:30, 13:00-15:00 (Mon-Fri)")
    logger.info(f"Session warmup: {SESSION_WARMUP}s delay after open for API stabilization")
    consecutive_errors = 0
    was_trading = False
    warmup_this_round = False

    def wait_or_sleep(seconds: float):
        """分段等待，支持 Ctrl+C 中断"""
        while seconds > 0 and _running:
            time.sleep(min(seconds, 1))
            seconds -= 1

    while _running:
        now = datetime.now()
        in_trading = is_trading_time(now)

        if not in_trading:
            was_trading = False
            wait_sec = seconds_until_next_session(now)
            if wait_sec > 0:
                next_time = now + timedelta(seconds=wait_sec)
                logger.info(f"Outside trading hours. Next session: {next_time.strftime('%m-%d %H:%M')} "
                            f"(waiting {wait_sec/60:.0f} min)")
                wait_or_sleep(wait_sec)
                continue

        # 刚进入交易时段 → 预热 + 重置熔断
        if not was_trading:
            logger.info(f"Session opened. Warming up {SESSION_WARMUP}s for API...")
            wait_or_sleep(SESSION_WARMUP)
            source_pool.circuit_breaker._failures.clear()
            source_pool.circuit_breaker._open_until.clear()
            source_pool.rate_limiter._consecutive_rate_limits = 0
            source_pool.rate_limiter._slow_until = 0.0
            was_trading = True
            warmup_this_round = True
            logger.info("Warmup done, circuit breakers reset.")

        try:
            alerts = run_once(watchlist, source_pool, verbose=False)
            if alerts:
                print(format_alerts(alerts))
                path = save_alerts(alerts, alerts_dir)
                push_batch("盘中告警", [a.__dict__ for a in alerts])
                if path:
                    print(f"  Saved: {path}\n")

            consecutive_errors = 0
            warmup_this_round = False
        except Exception as e:
            consecutive_errors += 1
            logger.error(f"Monitor error ({consecutive_errors}): {e}")
            if consecutive_errors > 10:
                logger.error("Too many errors, stopping")
                break
            time.sleep(5)
            continue

        # Wait for next cycle (check session boundary every second)
        for _ in range(args.interval):
            if not _running:
                break
            time.sleep(1)
            # 在每个 cycle 中途检查是否已到休市时间
            if not is_trading_time(datetime.now()):
                break

    logger.info("Monitor stopped.")


if __name__ == "__main__":
    main()
