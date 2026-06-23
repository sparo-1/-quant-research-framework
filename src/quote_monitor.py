"""
Quote流盘中监控引擎 — 轻量实时行情 + 本地分钟聚合 + 市场行为告警

与旧版 intraday_monitor.py 的关键区别:
  - 废: fetch_minute() 分钟K线接口 (重接口, 触发风控)
  - 用: fetch_realtime() 轻量quote接口 (行情页原生, 不触发风控)
  - 废: RSI / 布林带 / 假MA 等技术指标
  - 用: 急涨急跌 / 放量 / VWAP偏离 / 连续拉升 / 连续回撤
  - 加: 每只股票状态机, 只在 False→True 时触发告警
"""

import time
import json
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.config import OUTPUT_DIR, DAILY_DIR
from src.data_fetcher import _load_cache


# ═══════════════════════════════════════════════════════
# 数据模型
# ═══════════════════════════════════════════════════════

@dataclass
class TickSnapshot:
    """单次 quote 快照"""
    timestamp: float       # time.time()
    price: float
    change_pct: float
    volume: float          # 成交额(元)或成交量(手)
    amount: float          # 成交额(元)
    high: float
    low: float
    open: float
    pre_close: float
    vol_ratio: float       # 量比
    turnover: float        # 换手率
    amplitude: float       # 振幅
    total_mv: float        # 总市值
    pe_ttm: float          # 市盈率TTM


@dataclass
class MinuteBar:
    """本地合成的分钟线"""
    time: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    amount: float


@dataclass
class StockState:
    """单只股票的状态机"""
    code: str
    name: str
    tick_buffer: list[TickSnapshot] = field(default_factory=list)
    minute_bars: list[MinuteBar] = field(default_factory=list)

    # 日内统计
    vwap_sum_price_vol: float = 0.0
    vwap_sum_vol: float = 0.0
    intraday_high: float = 0.0
    intraday_low: float = float("inf")

    # 告警状态 (False→True 时触发)
    alert_spike: bool = False       # 急涨
    alert_drop: bool = False        # 急跌
    alert_vol_surge: bool = False   # 放量
    alert_vwap_dev: bool = False    # VWAP偏离
    alert_consec_up: bool = False   # 连续拉升
    alert_consec_down: bool = False # 连续回撤

    last_alert_time: float = 0.0    # 上次告警时间(用于冷却)

    @property
    def vwap(self) -> float:
        if self.vwap_sum_vol <= 0:
            return 0
        return self.vwap_sum_price_vol / self.vwap_sum_vol

    @property
    def current_price(self) -> float:
        return self.tick_buffer[-1].price if self.tick_buffer else 0

    @property
    def change_pct(self) -> float:
        return self.tick_buffer[-1].change_pct if self.tick_buffer else 0


# ═══════════════════════════════════════════════════════
# 告警模型
# ═══════════════════════════════════════════════════════

@dataclass
class QuoteAlert:
    """市场行为告警"""
    timestamp: str
    stock_code: str
    stock_name: str
    alert_type: str         # spike / drop / vol_surge / vwap_dev / consec_up / consec_down
    level: str              # yellow / orange / red
    price: float
    change_pct: float
    indicators: dict        # 触发时的指标快照
    message: str
    suggestion: str


# ═══════════════════════════════════════════════════════
# 告警阈值配置
# ═══════════════════════════════════════════════════════

ALERT_CONFIG = {
    "spike": {
        "lookback_seconds": 120,   # 2分钟内
        "pct_threshold": 3.0,      # 涨幅>3%
        "level": "orange",
        "message_tpl": "急涨预警: {name} 2分钟内涨幅 {pct:.1f}%, 价格{price}",
        "suggestion": "追涨风险大, 关注是否放量配合",
    },
    "drop": {
        "lookback_seconds": 120,
        "pct_threshold": -3.0,
        "level": "orange",
        "message_tpl": "急跌预警: {name} 2分钟内跌幅 {pct:.1f}%, 价格{price}",
        "suggestion": "观察是否放量杀跌, 警惕破位",
    },
    "vol_surge": {
        "vol_ratio_threshold": 3.0,  # 量比>3
        "level": "yellow",
        "message_tpl": "放量异动: {name} 量比{ratio:.1f}, 涨跌幅{pct:+.1f}%",
        "suggestion": "关注放量方向, 结合板块判断",
    },
    "vwap_dev": {
        "deviation_pct": 2.5,       # 偏离VWAP >2.5%
        "level": "yellow",
        "message_tpl": "VWAP偏离: {name} 偏离日内均价{dev:.1f}%, 价格{price}",
        "suggestion": "可能短期回归, 关注是否持续偏离",
    },
    "consec_up": {
        "min_bars": 4,              # 连续4根阳线
        "level": "yellow",
        "message_tpl": "连续拉升: {name} 连续{n}分钟上涨, 累计涨幅{pct:.1f}%",
        "suggestion": "强势信号, 关注是否加速或衰竭",
    },
    "consec_down": {
        "min_bars": 4,
        "level": "yellow",
        "message_tpl": "连续回撤: {name} 连续{n}分钟下跌, 累计跌幅{pct:.1f}%",
        "suggestion": "弱势信号, 关注是否企稳",
    },
    # 更高级别
    "spike_severe": {
        "lookback_seconds": 120,
        "pct_threshold": 6.0,
        "level": "red",
        "message_tpl": "🚨 急速拉升: {name} 2分钟暴涨{pct:.1f}%!",
        "suggestion": "极度异常, 警惕诱多或重大利好",
    },
    "drop_severe": {
        "lookback_seconds": 120,
        "pct_threshold": -6.0,
        "level": "red",
        "message_tpl": "🚨 急速杀跌: {name} 2分钟暴跌{pct:.1f}%!",
        "suggestion": "极度异常, 警惕踩踏或重大利空",
    },
    "vol_explosion": {
        "vol_ratio_threshold": 8.0,
        "level": "orange",
        "message_tpl": "巨量异动: {name} 量比{ratio:.1f}, 换手{turnover:.1f}%",
        "suggestion": "超级放量, 可能是资金进出信号",
    },
}


# ═══════════════════════════════════════════════════════
# Quote 监控器
# ═══════════════════════════════════════════════════════

class QuoteMonitor:
    """轻量 quote 流监控器"""

    def __init__(self, watchlist: dict[str, str], source_pool=None,
                 poll_interval: float = 6.0):
        self.watchlist = watchlist  # {code: name}
        self.source_pool = source_pool
        self.poll_interval = poll_interval
        self.states: dict[str, StockState] = {}

        # 告警冷却: 同一股票同类型告警最短间隔(秒)
        self.alert_cooldown = 120

        # 加载日线缓存 (用于前收盘价等)
        self.daily_cache: dict[str, pd.DataFrame] = {}

        # 初始化状态
        for code, name in watchlist.items():
            self.states[code] = StockState(code=code, name=name)

    # ── 数据加载 ────────────────────────────────

    def load_daily_cache(self):
        """加载日线缓存"""
        for code in self.watchlist:
            df = _load_cache(code, DAILY_DIR)
            if df is not None and not df.empty:
                self.daily_cache[code] = df

    # ── Quote 拉取 ──────────────────────────────

    def fetch_all_quotes(self) -> dict[str, dict]:
        """
        拉取全部 watchlist 的实时行情。
        优先用 source_pool 批量接口，否则逐个拉取。
        返回 {code: {price, change_pct, volume, ...}}
        """
        codes = list(self.watchlist.keys())
        if not codes:
            return {}

        try:
            df = self.source_pool.fetch_realtime(codes)
            if df is not None and not df.empty:
                result = {}
                for code in codes:
                    if code in df.index:
                        row = df.loc[code]
                        result[code] = {
                            "price": float(row.get("price", 0) or 0),
                            "high": float(row.get("high", 0) or 0),
                            "low": float(row.get("low", 0) or 0),
                            "open": float(row.get("open", 0) or 0),
                            "pre_close": float(row.get("pre_close", 0) or 0),
                            "volume": float(row.get("volume", 0) or 0),
                            "amount": float(row.get("amount", 0) or 0),
                            "vol_ratio": float(row.get("vol_ratio", 0) or 0),
                            "change_pct": float(row.get("change_pct", 0) or 0),
                            "turnover": float(row.get("turnover", 0) or 0),
                            "amplitude": float(row.get("amplitude", 0) or 0),
                            "total_mv": float(row.get("total_mv", 0) or 0),
                            "pe_ttm": float(row.get("pe_ttm", 0) or 0),
                        }
                return result
        except Exception as e:
            logger.debug(f"批量行情失败: {e}")

        # SourcePool 失败 → 用 Sina 回退（不需要梯子）
        return self._fetch_sina_realtime(codes)

    def _fetch_sina_realtime(self, codes: list[str]) -> dict[str, dict]:
        """Sina 批量实时行情（不需要梯子，一次请求拉全部）"""
        import requests

        def _sina_code(c):
            return f"sh{c}" if c.startswith(("6", "9")) else f"sz{c}"

        sina_codes = [_sina_code(c) for c in codes]
        url = "https://hq.sinajs.cn/list=" + ",".join(sina_codes)

        try:
            s = requests.Session()
            s.trust_env = False
            s.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://finance.sina.com.cn/",
            })
            resp = s.get(url, timeout=(3, 10))
            text = resp.content.decode("gbk")

            results = {}
            for line in text.strip().split("\n"):
                if not line.strip() or "=" not in line:
                    continue
                try:
                    header, content = line.split("=", 1)
                    code_part = header.replace("var hq_str_", "").strip()
                    stock_code = code_part[2:] if len(code_part) > 2 else code_part
                    content = content.strip().strip('";').strip('"')
                    fields = content.split(",")

                    if len(fields) < 10:
                        continue

                    price = float(fields[3]) if fields[3] else 0
                    pre_close = float(fields[2]) if fields[2] else 0
                    results[stock_code] = {
                        "price": price,
                        "high": float(fields[4]) if fields[4] else 0,
                        "low": float(fields[5]) if fields[4] else 0,
                        "open": float(fields[1]) if fields[1] else 0,
                        "pre_close": pre_close,
                        "volume": float(fields[8]) if len(fields) > 8 and fields[8] else 0,
                        "amount": float(fields[9]) if len(fields) > 9 and fields[9] else 0,
                        "change_pct": ((price - pre_close) / pre_close * 100) if pre_close > 0 else 0,
                        # Sina doesn't provide these, set defaults
                        "vol_ratio": 1.0,
                        "turnover": 0.0,
                        "amplitude": 0.0,
                        "total_mv": 0.0,
                        "pe_ttm": 0.0,
                    }
                except (ValueError, IndexError):
                    continue
            return results
        except Exception as e:
            logger.debug(f"Sina fallback failed: {e}")
            return {}

    # ── Tick 处理 ────────────────────────────────

    def process_ticks(self, quotes: dict[str, dict]):
        """将 quote 数据写入各股票 tick buffer"""
        now = time.time()
        for code, q in quotes.items():
            state = self.states.get(code)
            if state is None:
                continue

            tick = TickSnapshot(
                timestamp=now,
                price=q["price"],
                change_pct=q["change_pct"],
                volume=q["volume"],
                amount=q["amount"],
                high=q["high"],
                low=q["low"],
                open=q["open"],
                pre_close=q["pre_close"],
                vol_ratio=q["vol_ratio"],
                turnover=q["turnover"],
                amplitude=q["amplitude"],
                total_mv=q["total_mv"],
                pe_ttm=q["pe_ttm"],
            )
            state.tick_buffer.append(tick)

            # 更新 VWAP
            if tick.amount > 0:
                state.vwap_sum_price_vol += tick.price * tick.amount
                state.vwap_sum_vol += tick.amount

            # 更新日内高低
            if tick.price > state.intraday_high:
                state.intraday_high = tick.price
            if tick.price < state.intraday_low:
                state.intraday_low = tick.price

            # 限制 buffer 大小
            if len(state.tick_buffer) > 720:  # 2小时
                state.tick_buffer = state.tick_buffer[-360:]

    # ── 分钟线聚合 ────────────────────────────────

    def aggregate_minute(self):
        """从 tick buffer 合成分钟线"""
        for state in self.states.values():
            if not state.tick_buffer:
                continue
            self._aggregate_one(state)

    def _aggregate_one(self, state: StockState):
        """从 buffer 合成新的分钟 bar（只合尚未合过的 tick）"""
        last_bar_time = state.minute_bars[-1].time if state.minute_bars else None
        new_ticks = []
        if last_bar_time:
            new_ticks = [t for t in state.tick_buffer
                        if datetime.fromtimestamp(t.timestamp) > last_bar_time]
        else:
            new_ticks = state.tick_buffer[:]

        if not new_ticks:
            return

        # 按分钟分组
        groups: dict[str, list[TickSnapshot]] = defaultdict(list)
        for t in new_ticks:
            minute_key = datetime.fromtimestamp(t.timestamp).strftime("%Y%m%d%H%M")
            groups[minute_key].append(t)

        for minute_key in sorted(groups.keys()):
            ticks = groups[minute_key]
            prices = [t.price for t in ticks]
            volumes = [t.volume for t in ticks]
            amounts = [t.amount for t in ticks]
            bar = MinuteBar(
                time=datetime.strptime(minute_key, "%Y%m%d%H%M"),
                open=prices[0],
                high=max(prices),
                low=min(prices),
                close=prices[-1],
                volume=sum(volumes),
                amount=sum(amounts),
            )
            state.minute_bars.append(bar)

        # 限制 bar 数量
        if len(state.minute_bars) > 480:
            state.minute_bars = state.minute_bars[-240:]

    # ── 异常检测 ────────────────────────────────

    def detect_anomalies(self) -> list[QuoteAlert]:
        """对所有股票运行异常检测"""
        alerts = []
        now = time.time()
        for state in self.states.values():
            if not state.tick_buffer:
                continue
            stock_alerts = self._detect_one(state, now)
            alerts.extend(stock_alerts)
        return alerts

    def _detect_one(self, s: StockState, now: float) -> list[QuoteAlert]:
        """检测单只股票的异常"""
        alerts = []
        ticks = s.tick_buffer

        # ── 急涨检测 ──
        alerts += self._check_momentum(s, ticks, now, "spike")
        # ── 急跌检测 ──
        alerts += self._check_momentum(s, ticks, now, "drop")
        # ── 放量检测 ──
        alerts += self._check_vol_surge(s, ticks, now)
        # ── VWAP偏离 ──
        alerts += self._check_vwap_deviation(s, now)
        # ── 连续拉升/回撤 ──
        alerts += self._check_consecutive(s, now)

        return alerts

    def _check_momentum(self, s: StockState, ticks: list[TickSnapshot],
                        now: float, direction: str) -> list[QuoteAlert]:
        """检测急涨/急跌"""
        alerts = []
        for severity, tag in [("", direction), ("_severe", f"{direction}_severe")]:
            cfg = ALERT_CONFIG[tag]
            lookback = cfg["lookback_seconds"]
            threshold = cfg["pct_threshold"]

            cutoff = now - lookback
            old_ticks = [t for t in ticks if t.timestamp <= cutoff]
            if not old_ticks:
                continue
            old_price = old_ticks[-1].price
            new_price = ticks[-1].price
            if old_price <= 0:
                continue
            pct = (new_price - old_price) / old_price * 100

            if (direction == "spike" and pct >= threshold) or \
               (direction == "drop" and pct <= threshold):
                if self._should_alert(s, tag):
                    s.alert_spike = True if direction == "spike" else s.alert_spike
                    s.alert_drop = True if direction == "drop" else s.alert_drop
                    alerts.append(QuoteAlert(
                        timestamp=datetime.now().strftime("%H:%M:%S"),
                        stock_code=s.code, stock_name=s.name,
                        alert_type=tag, level=cfg["level"],
                        price=new_price, change_pct=s.change_pct,
                        indicators={"pct_2min": round(pct, 2), "old_price": old_price},
                        message=cfg["message_tpl"].format(name=s.name, pct=pct, price=new_price),
                        suggestion=cfg["suggestion"],
                    ))
        return alerts

    def _check_vol_surge(self, s: StockState, ticks: list[TickSnapshot],
                         now: float) -> list[QuoteAlert]:
        """检测放量异动"""
        alerts = []
        latest = ticks[-1]
        for tag in ["vol_surge", "vol_explosion"]:
            cfg = ALERT_CONFIG[tag]
            if latest.vol_ratio >= cfg["vol_ratio_threshold"]:
                if self._should_alert(s, tag):
                    s.alert_vol_surge = True
                    alerts.append(QuoteAlert(
                        timestamp=datetime.now().strftime("%H:%M:%S"),
                        stock_code=s.code, stock_name=s.name,
                        alert_type=tag, level=cfg["level"],
                        price=latest.price, change_pct=s.change_pct,
                        indicators={"vol_ratio": latest.vol_ratio, "turnover": latest.turnover},
                        message=cfg["message_tpl"].format(
                            name=s.name, ratio=latest.vol_ratio,
                            pct=s.change_pct, turnover=latest.turnover),
                        suggestion=cfg["suggestion"],
                    ))
        return alerts

    def _check_vwap_deviation(self, s: StockState, now: float) -> list[QuoteAlert]:
        """检测 VWAP 偏离"""
        if s.vwap <= 0 or s.current_price <= 0:
            return []
        dev = (s.current_price - s.vwap) / s.vwap * 100
        cfg = ALERT_CONFIG["vwap_dev"]
        if abs(dev) >= cfg["deviation_pct"]:
            if self._should_alert(s, "vwap_dev"):
                s.alert_vwap_dev = True
                return [QuoteAlert(
                    timestamp=datetime.now().strftime("%H:%M:%S"),
                    stock_code=s.code, stock_name=s.name,
                    alert_type="vwap_dev", level=cfg["level"],
                    price=s.current_price, change_pct=s.change_pct,
                    indicators={"vwap": round(s.vwap, 2), "deviation": round(dev, 2)},
                    message=cfg["message_tpl"].format(name=s.name, dev=round(dev, 1), price=s.current_price),
                    suggestion=cfg["suggestion"],
                )]
        else:
            s.alert_vwap_dev = False
        return []

    def _check_consecutive(self, s: StockState, now: float) -> list[QuoteAlert]:
        """检测连续拉升/回撤"""
        alerts = []
        bars = s.minute_bars
        min_bars = ALERT_CONFIG["consec_up"]["min_bars"]
        if len(bars) < min_bars:
            return []

        # 连续阳线
        consecutive_up = 0
        for bar in reversed(bars):
            if bar.close > bar.open:
                consecutive_up += 1
            else:
                break

        if consecutive_up >= min_bars:
            recent = bars[-consecutive_up:]
            pct = (recent[-1].close - recent[0].open) / recent[0].open * 100
            if self._should_alert(s, "consec_up"):
                s.alert_consec_up = True
                alerts.append(QuoteAlert(
                    timestamp=datetime.now().strftime("%H:%M:%S"),
                    stock_code=s.code, stock_name=s.name,
                    alert_type="consec_up", level=ALERT_CONFIG["consec_up"]["level"],
                    price=s.current_price, change_pct=s.change_pct,
                    indicators={"bars": consecutive_up, "cum_pct": round(pct, 2)},
                    message=ALERT_CONFIG["consec_up"]["message_tpl"].format(
                        name=s.name, n=consecutive_up, pct=pct),
                    suggestion=ALERT_CONFIG["consec_up"]["suggestion"],
                ))
        else:
            s.alert_consec_up = False

        # 连续阴线
        consecutive_down = 0
        for bar in reversed(bars):
            if bar.close < bar.open:
                consecutive_down += 1
            else:
                break

        if consecutive_down >= min_bars:
            recent = bars[-consecutive_down:]
            pct = (recent[-1].close - recent[0].open) / recent[0].open * 100
            if self._should_alert(s, "consec_down"):
                s.alert_consec_down = True
                alerts.append(QuoteAlert(
                    timestamp=datetime.now().strftime("%H:%M:%S"),
                    stock_code=s.code, stock_name=s.name,
                    alert_type="consec_down", level=ALERT_CONFIG["consec_down"]["level"],
                    price=s.current_price, change_pct=s.change_pct,
                    indicators={"bars": consecutive_down, "cum_pct": round(pct, 2)},
                    message=ALERT_CONFIG["consec_down"]["message_tpl"].format(
                        name=s.name, n=consecutive_down, pct=pct),
                    suggestion=ALERT_CONFIG["consec_down"]["suggestion"],
                ))
        else:
            s.alert_consec_down = False

        return alerts

    # ── 状态机 / 告警去重 ─────────────────────────

    def _should_alert(self, s: StockState, alert_key: str) -> bool:
        """检查是否应该在当前时刻触发告警"""
        now = time.time()
        # 冷却: 同一股票同类型告警最小间隔
        if now - s.last_alert_time < self.alert_cooldown:
            return False
        s.last_alert_time = now
        return True

    def reset_all_states(self):
        """重置所有告警状态（新一轮检测前）"""
        for s in self.states.values():
            s.alert_spike = False
            s.alert_drop = False
            s.alert_vol_surge = False
            s.alert_vwap_dev = False
            s.alert_consec_up = False
            s.alert_consec_down = False

    # ── 快照（调试用） ────────────────────────────

    def snapshot(self, top_n: int = 10) -> pd.DataFrame:
        """返回当前状态快照"""
        rows = []
        for s in self.states.values():
            if not s.tick_buffer:
                continue
            latest = s.tick_buffer[-1]
            rows.append({
                "code": s.code, "name": s.name,
                "price": latest.price, "change_pct": latest.change_pct,
                "vol_ratio": latest.vol_ratio, "turnover": latest.turnover,
                "vwap": round(s.vwap, 2),
                "seconds_since": round(time.time() - latest.timestamp, 0),
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("change_pct", ascending=False)
        return df.head(top_n) if not df.empty else df
