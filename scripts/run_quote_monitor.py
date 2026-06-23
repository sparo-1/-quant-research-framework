#!/usr/bin/env python3
"""
Quote流盘中监控 — 轻量实时行情驱动, 本地分钟聚合, 市场行为告警

用法:
  python scripts/run_quote_monitor.py                    # 用 watchlist_ai_chain.txt
  python scripts/run_quote_monitor.py --interval 6       # 6秒轮询
  python scripts/run_quote_monitor.py --once             # 单次快照
  python scripts/run_quote_monitor.py --no-push          # 不推送, 仅打印

与旧 run_monitor.py 的区别:
  - fetch_realtime() 替代 fetch_minute() ← 不再触发风控
  - 本地 tick buffer 合成分钟线
  - 市场行为告警 (急涨急跌/放量/VWAP) 替代技术指标 (RSI/布林带)
  - 状态机去重 (不是推送层 dedup)
"""

import sys
import time
import signal
import random
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.data_sources import get_source_pool
from src.quote_monitor import QuoteMonitor, QuoteAlert
from src.notifier import push_batch

logger.add(sys.stderr, level="INFO")

# 全局开关
_running = True


def _signal_handler(sig, frame):
    global _running
    _running = False
    logger.info("收到停止信号, 正在退出...")


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


def load_watchlist(path: str) -> dict[str, str]:
    """加载 watchlist 文件, 返回 {code: name}"""
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).parent.parent / path
    if not p.exists():
        logger.error(f"Watchlist not found: {p}")
        return {}
    codes = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        code = line[:6] if len(line) >= 6 else line
        name = line[7:].strip() if len(line) > 7 else ""
        codes[code] = name
    return codes


def format_alert(a: QuoteAlert) -> str:
    """格式化单条告警"""
    emoji_map = {"red": "🔴", "orange": "🟠", "yellow": "🟡"}
    emoji = emoji_map.get(a.level, "⚪")
    lines = [
        f"{emoji} [{a.alert_type}] {a.stock_name}({a.stock_code}) - {a.message}",
        f"   价格={a.price:.2f} | 涨幅={a.change_pct:+.2f}% | {a.suggestion}",
        f"   指标: {a.indicators}",
    ]
    return "\n".join(lines)


def run_loop(args):
    """持续轮询模式"""
    watchlist = {}
    # 支持多个 watchlist 合并
    for wl_file in args.watchlist.split(","):
        wl_file = wl_file.strip()
        wl = load_watchlist(wl_file)
        watchlist.update(wl)

    if not watchlist:
        logger.error("Watchlist 为空")
        return

    logger.info(f"Quote监控启动: {len(watchlist)} 只, 每 {args.interval}s 轮询")
    logger.info(f"告警模式: 急涨急跌/放量/VWAP偏离/连续拉升回撤")
    logger.info(f"数据源: EastMoney realtime quote (轻接口, 不触发风控)")

    source_pool = get_source_pool()
    monitor = QuoteMonitor(watchlist, source_pool, poll_interval=args.interval)
    monitor.load_daily_cache()

    alerts_saved = []
    cycle = 0
    errors = 0

    while _running:
        t_start = time.time()
        cycle += 1

        try:
            # 1. 拉取行情
            quotes = monitor.fetch_all_quotes()
            if not quotes:
                errors += 1
                if errors <= 3:
                    logger.warning(f"第{cycle}轮: 行情为空")
                time.sleep(args.interval * 2)  # 放慢
                continue

            errors = 0

            # 2. 处理 tick
            monitor.process_ticks(quotes)

            # 3. 合成分钟线 (每5轮=约30秒合一次)
            if cycle % 5 == 0:
                monitor.aggregate_minute()

            # 4. 异常检测
            alerts = monitor.detect_anomalies()

            # 5. 输出 + 推送
            if alerts:
                print(f"\n{'='*50}")
                print(f"  [{datetime.now().strftime('%H:%M:%S')}] 第{cycle}轮 发现 {len(alerts)} 条告警:")
                for a in alerts:
                    print(format_alert(a))
                print(f"{'='*50}\n")

                if not args.no_push:
                    push_batch("Quote监控告警", [a.__dict__ for a in alerts])

                alerts_saved.extend(alerts)

            # 6. 静默心跳
            if cycle % 50 == 0:
                snapshot = monitor.snapshot(5)
                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] 心跳 #{cycle}, "
                      f"活跃={len(quotes)}只, 告警累计={len(alerts_saved)}")
                print(snapshot.to_string(index=False))
                print()

            # 7. 重置状态
            monitor.reset_all_states()

        except KeyboardInterrupt:
            break
        except Exception as e:
            errors += 1
            logger.error(f"第{cycle}轮异常: {e}")
            if errors > 20:
                logger.error("连续错误过多, 退出")
                break
            time.sleep(5)
            continue

        # 等待下一轮 (随机抖动, 避免固定节奏被识别)
        elapsed = time.time() - t_start
        jitter = random.uniform(-1.5, 1.5)
        wait = max(args.interval - elapsed + jitter, 1.0)
        time.sleep(wait)

    logger.info(f"监控停止. 共{cycle}轮, 告警{len(alerts_saved)}条")


def run_once(args):
    """单次快照模式"""
    watchlist = {}
    for wl_file in args.watchlist.split(","):
        wl_file = wl_file.strip()
        wl = load_watchlist(wl_file)
        watchlist.update(wl)
    if not watchlist:
        return

    source_pool = get_source_pool()
    monitor = QuoteMonitor(watchlist, source_pool)
    monitor.load_daily_cache()

    logger.info(f"拉取 {len(watchlist)} 只行情...")
    quotes = monitor.fetch_all_quotes()
    if not quotes:
        logger.error("行情为空 (网络问题或IP被封)")
        return

    monitor.process_ticks(quotes)
    monitor.aggregate_minute()
    alerts = monitor.detect_anomalies()

    # 输出快照
    snapshot = monitor.snapshot(20)
    print(f"\n{'='*60}")
    print(f"  Quote监控快照  [{datetime.now().strftime('%H:%M:%S')}]")
    print(f"  活跃: {len(quotes)}/{len(watchlist)}只")
    print(f"{'='*60}")
    print(snapshot.to_string(index=False))

    if alerts:
        print(f"\n  发现 {len(alerts)} 条告警:")
        for a in alerts:
            print(format_alert(a))

    print(f"\n  数据源健康:", source_pool.health_report())


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Quote流盘中监控")
    parser.add_argument("--watchlist", type=str,
                        default="watchlist_ai_chain.txt,watchlist.txt",
                        help="Watchlist文件, 逗号分隔多个")
    parser.add_argument("--interval", type=float, default=6.0,
                        help="轮询间隔(秒), 默认6")
    parser.add_argument("--once", action="store_true",
                        help="单次快照后退出")
    parser.add_argument("--no-push", action="store_true",
                        help="不推送告警")
    args = parser.parse_args()

    if args.once:
        run_once(args)
    else:
        run_loop(args)


if __name__ == "__main__":
    main()
