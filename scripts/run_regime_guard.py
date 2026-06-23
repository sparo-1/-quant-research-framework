#!/usr/bin/env python3
"""
Regime Guard — 低频环境感知，6只龙头每3分钟检测主线是否突变

不是 quote monitor (秒级 tick 是多余的)
不是 intraday alert (我们不做高频)
这是: 用最少请求判断"环境有没有变"

用法:
  python scripts/run_regime_guard.py              # 持续运行
  python scripts/run_regime_guard.py --once       # 单次检测
  python scripts/run_regime_guard.py --interval 300  # 5分钟间隔
"""

import sys
import time
import signal
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import urllib.request
from loguru import logger

logger.add(sys.stderr, level="INFO")

_running = True

def _signal_handler(sig, frame):
    global _running
    _running = False

signal.signal(signal.SIGINT, _signal_handler)

# ═══════════════════════════════════════════════
# 主线龙头 (6只proxy覆盖AI链核心)
# ═══════════════════════════════════════════════

PROXY_STOCKS = {
    "300308": "中际旭创",   # 光模块龙头 (AI链核心情绪指标)
    "688256": "寒武纪",      # AI芯片龙头 (半导体情绪)
    "601138": "工业富联",    # 算力服务器 (需求端指标)
}


def fetch_quote(code: str) -> dict | None:
    """拉取单只股票实时行情, 最保守的方式"""
    market = "1" if code.startswith("6") else "0"
    url = f"https://push2.eastmoney.com/api/qt/stock/get?secid={market}.{code}&fields=f43,f58,f170,f47,f48,f50,f167,f169"
    req = urllib.request.Request(url, headers={
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        "Referer": "https://quote.eastmoney.com/",
        "Accept": "application/json",
    })
    try:
        resp = urllib.request.urlopen(req, timeout=10)
        d = json.loads(resp.read()).get("data", {})
        if d and d.get("f43"):
            return {
                "code": code,
                "name": d.get("f58", ""),
                "price": float(d["f43"]),
                "chg_pct": float(d.get("f170", 0)) / 100.0,
                "volume": float(d.get("f47", 0)),
                "amount": float(d.get("f48", 0)),
                "vol_ratio": float(d.get("f50", 0)) / 100.0 if d.get("f50") else 0,
                "turnover": float(d.get("f167", 0)) / 100.0 if d.get("f167") else 0,
                "amplitude": float(d.get("f169", 0)) / 100.0 if d.get("f169") else 0,
            }
    except Exception as e:
        logger.debug(f"fetch failed {code}: {e}")
    return None


def fetch_all(sleep_between: float = 15.0) -> dict[str, dict]:
    """拉取全部龙头, 每只间隔sleep_between秒"""
    results = {}
    for code in list(PROXY_STOCKS.keys()):
        q = fetch_quote(code)
        if q:
            results[code] = q
        else:
            logger.warning(f"{code} fetch failed, may be rate-limited")
        if code != list(PROXY_STOCKS.keys())[-1]:
            time.sleep(sleep_between)
    return results


def check_regime_change(quotes: dict[str, dict]) -> dict:
    """
    用6只龙头判断环境是否突变。
    返回: {healthy: bool, signals: [...], summary: str}
    """

    if not quotes:
        return {"healthy": True, "signals": [], "summary": "无数据"}

    signals = []
    pct_chgs = [q["chg_pct"] for q in quotes.values()]
    vols = [q["vol_ratio"] for q in quotes.values()]

    # 1. 极端涨跌: 任一龙头涨跌幅>8%
    for code, q in quotes.items():
        if abs(q["chg_pct"]) > 8.0:
            direction = "暴涨" if q["chg_pct"] > 0 else "暴跌"
            signals.append(f"[{'RED' if abs(q['chg_pct'])>10 else 'YLW'}] {q['name']} {direction} {q['chg_pct']:+.1f}%")

    # 2. 方向分裂: 一半涨一半跌且差值>5%
    if len(pct_chgs) >= 4:
        up = sum(1 for p in pct_chgs if p > 0)
        down = len(pct_chgs) - up
        if up >= 2 and down >= 2:
            gap = max(pct_chgs) - min(pct_chgs)
            if gap > 8:
                signals.append(f"[YLW] 龙头方向分裂: {up}涨{down}跌, 极差{gap:.1f}%")

    # 3. 缩量: 多只龙头量比<0.5
    low_vol = sum(1 for v in vols if v < 0.5)
    if low_vol >= 4:
        signals.append(f"[YLW] 大面积缩量: {low_vol}/6只量比<0.5")

    # 4. 放量滞涨: 量比>3但涨幅<1%
    for code, q in quotes.items():
        if q["vol_ratio"] > 3.0 and abs(q["chg_pct"]) < 1.0:
            signals.append(f"[YLW] {q['name']} 放量滞涨: vol_ratio={q['vol_ratio']:.1f} chg={q['chg_pct']:+.1f}%")

    healthy = len([s for s in signals if "[RED]" in s]) == 0
    summary = f"{len(quotes)}只在线 | {len(signals)}个异常" if signals else f"{len(quotes)}只在线 | 无异常"

    return {"healthy": healthy, "signals": signals, "summary": summary}


def print_snapshot(quotes: dict[str, dict], check: dict):
    """打印当前快照"""
    now = datetime.now().strftime("%H:%M:%S")
    print(f"\n[{now}] Regime Guard — {check['summary']}")
    for code, q in sorted(quotes.items(), key=lambda x: x[1]["chg_pct"], reverse=True):
        arrow = "+" if q["chg_pct"] > 0 else ""
        print(f"  {q['name']:<6} {q['price']:>8.2f} ({arrow}{q['chg_pct']:.2f}%) vol={q['vol_ratio']:.1f}")
    if check["signals"]:
        for s in check["signals"]:
            print(f"  >> {s}")
    print()


def run_once():
    print("Regime Guard — single check...")
    quotes = fetch_all(sleep_between=20.0)
    check = check_regime_change(quotes)
    print_snapshot(quotes, check)

    # Sync to state
    if quotes:
        try:
            from src.state_manager import get_state
            sm = get_state()
            leader_status = {}
            for code, q in quotes.items():
                leader_status[code] = {
                    "price": q["price"], "chg_pct": q["chg_pct"],
                    "vol_ratio": q["vol_ratio"],
                }
            sm.update("theme", "leader_snapshot", leader_status)
            if check["signals"]:
                for s in check["signals"]:
                    sm.add_warning(f"RegimeGuard: {s}")
        except Exception:
            pass


def run_loop(args):
    logger.info(f"Regime Guard: {len(PROXY_STOCKS)} proxies every {args.interval}s")
    logger.info(f"Proxies: {', '.join(PROXY_STOCKS.values())}")
    logger.info(f"Strategy: {args.interval}s cycle, ~{60/args.interval * 15:.0f}s per fetch")

    cycle = 0
    while _running:
        cycle += 1
        t0 = time.time()

        try:
            quotes = fetch_all(sleep_between=15.0)
            if len(quotes) >= 3:
                check = check_regime_change(quotes)
                if cycle == 1 or check["signals"] or cycle % 10 == 0:
                    print_snapshot(quotes, check)
            else:
                logger.warning(f"Cycle {cycle}: only {len(quotes)}/6 fetched — rate limited?")

        except KeyboardInterrupt:
            break
        except Exception as e:
            logger.error(f"Cycle {cycle} error: {e}")

        elapsed = time.time() - t0
        wait = max(args.interval - elapsed, 10)
        time.sleep(wait)

    logger.info(f"Regime Guard stopped. {cycle} cycles.")


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Regime Guard")
    parser.add_argument("--interval", type=float, default=180.0,
                        help="检测间隔(秒), 默认180(3分钟)")
    parser.add_argument("--once", action="store_true",
                        help="单次检测")
    args = parser.parse_args()

    if args.once:
        run_once()
    else:
        run_loop(args)


if __name__ == "__main__":
    main()
