"""
多源数据层 — 源池 + 熔断器 + 指数退避 + 直接HTTP逃生舱

架构:
  SourcePool
    ├── CircuitBreaker (per-source failure tracking)
    ├── RateLimiter (token bucket, per-source)
    ├── RetryPolicy (exponential backoff)
    └── [DataSource, DataSource, ...]
          ├── SinaDirectSource (直接HTTP, 新浪实时+日线, 不受东财IP限制)
          ├── EastMoneyDirect (直接HTTP, 零第三方依赖)
          ├── AdataSource (adata库, 内部自动切换源)
          └── AKShareSource (akshare, 保留兼容)

外部接口保持与现有 data_fetcher.py 兼容。
"""

import time
import random
import socket
import json
import threading
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date

import requests
import pandas as pd
import numpy as np
from loguru import logger

# ============================================================
# 全局网络超时
# ============================================================
socket.setdefaulttimeout(15)

_orig_request = requests.Session.request

def _patched_request(self, method, url, **kw):
    kw.setdefault("timeout", (5, 15))  # (connect, read)
    return _orig_request(self, method, url, **kw)

requests.Session.request = _patched_request


# ============================================================
# 熔断器
# ============================================================

@dataclass
class CircuitBreaker:
    """每个数据源独立的熔断器"""

    failure_threshold: int = 6     # 分钟线容错更高
    cooldown_seconds: float = 120  # 2分钟（原5分钟太长）
    extended_cooldown_seconds: float = 600  # 10分钟
    extended_threshold: int = 10

    _failures: dict[str, int] = field(default_factory=dict)
    _last_failure_time: dict[str, float] = field(default_factory=dict)
    _open_until: dict[str, float] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def is_open(self, source_name: str) -> bool:
        """熔断是否开启（True=跳过该源）"""
        with self._lock:
            until = self._open_until.get(source_name, 0)
            if until > time.time():
                return True
            # 冷却期过了，半开状态（允许一次尝试）
            return False

    def record_success(self, source_name: str):
        with self._lock:
            self._failures[source_name] = 0
            self._open_until.pop(source_name, None)

    def record_failure(self, source_name: str):
        with self._lock:
            self._failures[source_name] = self._failures.get(source_name, 0) + 1
            f = self._failures[source_name]
            if f >= self.extended_threshold:
                cooldown = self.extended_cooldown_seconds
            elif f >= self.failure_threshold:
                cooldown = self.cooldown_seconds
            else:
                return  # 还没到阈值，不熔断
            self._open_until[source_name] = time.time() + cooldown
            logger.warning(
                f"Circuit OPEN: {source_name} ({f} failures, cooldown={cooldown:.0f}s)"
            )

    def status(self, source_name: str) -> str:
        with self._lock:
            if self.is_open(source_name):
                remain = self._open_until.get(source_name, 0) - time.time()
                return f"OPEN ({remain:.0f}s)"
            return f"CLOSED (failures={self._failures.get(source_name, 0)})"


# ============================================================
# 请求限速器
# ============================================================

@dataclass
class RateLimiter:
    """自适应限速器 — 检测到限流后自动降速"""
    base_min: float = 0.5
    base_max: float = 1.2
    slow_min: float = 3.0
    slow_max: float = 6.0
    _last_request: float = field(default=0.0)
    _consecutive_rate_limits: int = field(default=0)
    _slow_until: float = field(default=0.0)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def wait(self):
        with self._lock:
            now = time.time()
            elapsed = now - self._last_request

            # 是否处于降速模式
            if now < self._slow_until:
                min_int, max_int = self.slow_min, self.slow_max
            else:
                min_int, max_int = self.base_min, self.base_max

            if elapsed < min_int:
                sleep_time = min_int - elapsed + random.uniform(0, max_int - min_int)
                time.sleep(sleep_time)
            self._last_request = time.time()

    def report_rate_limit(self):
        """检测到限流时调用，进入降速模式"""
        with self._lock:
            self._consecutive_rate_limits += 1
            duration = min(60 * self._consecutive_rate_limits, 600)  # 最长10分钟
            self._slow_until = time.time() + duration

    def report_success(self):
        with self._lock:
            self._consecutive_rate_limits = max(0, self._consecutive_rate_limits - 1)


# ============================================================
# 重试策略
# ============================================================

def retry_with_backoff(
    func,
    max_retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    source_name: str = "",
):
    """指数退避重试，max_retries次后仍失败则抛出"""
    last_exc = None
    for attempt in range(max_retries):
        try:
            return func()
        except (requests.RequestException, socket.timeout, ConnectionError, OSError) as e:
            last_exc = e
            if attempt < max_retries - 1:
                delay = min(base_delay * (2 ** attempt) + random.uniform(0, 0.5), max_delay)
                logger.debug(f"{source_name} retry {attempt+1}/{max_retries}, delay={delay:.1f}s: {e}")
                time.sleep(delay)
        except Exception as e:
            # 非网络错误不重试
            raise e
    raise last_exc


# ============================================================
# 数据源抽象
# ============================================================

class DataSource(ABC):
    name: str = "base"
    priority: int = 99  # 越小越优先

    @abstractmethod
    def fetch_daily(self, stock_code: str, start: str, end: str) -> pd.DataFrame:
        """获取日线 OHLCV"""
        ...

    @abstractmethod
    def fetch_minute(self, stock_code: str, date_str: str) -> pd.DataFrame:
        """获取分钟K线"""
        ...

    @abstractmethod
    def fetch_realtime(self, stock_codes: list[str]) -> pd.DataFrame:
        """批量获取实时报价"""
        ...

    def health_check(self) -> bool:
        """快速健康检查"""
        return True


# ============================================================
# 东方财富直接HTTP源（逃生舱：零第三方依赖）
# ============================================================

class EastMoneyDirectSource(DataSource):
    """
    直接调用东方财富 HTTP API，不依赖任何第三方金融库。

    优点:
      - 零依赖（只用 requests + pandas）
      - 东方财富是A股数据最全的免费源
      - 接口稳定，极少变动

    缺点:
      - 需要自己解析JSON
      - 没有内置复权计算（我们用前复权接口直接拿）
    """

    name = "eastmoney_direct"
    priority = 2

    KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    REALTIME_URL = "https://push2.eastmoney.com/api/qt/stock/get"
    REALTIME_BATCH_URL = "https://push2.eastmoney.com/api/qt/clist/get"
    SESSION = None

    @classmethod
    def _session(cls) -> requests.Session:
        if cls.SESSION is None:
            s = requests.Session()
            s.trust_env = False  # 不走系统代理，东财API需直连
            s.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
                "Referer": "https://quote.eastmoney.com/",
                "Accept": "*/*",
                "Accept-Language": "zh-CN,zh;q=0.9",
            })
            cls.SESSION = s
        return cls.SESSION

    @staticmethod
    def _market_code(code: str) -> str:
        """股票代码 -> 东方财富市场标识"""
        if code.startswith(("6", "9")):
            return f"1.{code}"
        return f"0.{code}"

    def fetch_daily(self, stock_code: str, start: str, end: str) -> pd.DataFrame:
        """日K线，前复权"""
        secid = self._market_code(stock_code)
        params = {
            "secid": secid,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": "101",  # 日线
            "fqt": "1",    # 前复权
            "beg": start.replace("-", ""),
            "end": end.replace("-", ""),
            "lmt": "10000",
        }
        resp = self._session().get(self.KLINE_URL, params=params, timeout=(5, 15))
        resp.raise_for_status()
        data = resp.json()

        if data.get("data") is None or data["data"].get("klines") is None:
            return pd.DataFrame()

        klines = data["data"]["klines"]
        if not klines:
            return pd.DataFrame()

        rows = [line.split(",") for line in klines]
        df = pd.DataFrame(rows, columns=[
            "date", "open", "close", "high", "low",
            "volume", "amount", "amplitude", "pct_chg", "change", "turnover",
        ])
        for col in ["open", "high", "low", "close", "volume", "amount", "turnover"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        return df[["open", "high", "low", "close", "volume", "amount", "turnover"]]

    def fetch_minute(self, stock_code: str, date_str: str = "") -> pd.DataFrame:
        """1分钟K线"""
        secid = self._market_code(stock_code)
        today = date_str or date.today().strftime("%Y%m%d")
        params = {
            "secid": secid,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": "1",   # 1分钟
            "fqt": "0",   # 不复权
            "beg": today,
            "end": today,
            "lmt": "10000",
        }
        resp = self._session().get(self.KLINE_URL, params=params, timeout=(5, 15))
        resp.raise_for_status()
        data = resp.json()

        if data.get("data") is None or data["data"].get("klines") is None:
            return pd.DataFrame()

        klines = data["data"]["klines"]
        if not klines:
            return pd.DataFrame()

        rows = [line.split(",") for line in klines]
        df = pd.DataFrame(rows, columns=[
            "time", "open", "close", "high", "low",
            "volume", "amount", "_a", "_b", "_c", "_d",
        ])
        for col in ["open", "high", "low", "close", "volume", "amount"]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time").sort_index()
        return df[["open", "high", "low", "close", "volume", "amount"]]

    def fetch_realtime(self, stock_codes: list[str]) -> pd.DataFrame:
        """批量实时报价（用板块接口一次性拉多只股票）"""
        if not stock_codes:
            return pd.DataFrame()

        # 东方财富批量接口：用 clist API
        secids = ",".join(self._market_code(c) for c in stock_codes[:50])
        params = {
            "pn": "1",
            "pz": str(len(stock_codes)),
            "po": "1",
            "np": "1",
            "fltt": "2",
            "invt": "2",
            "fid": "f3",
            "fs": f"b:DLMJ,m:0+t:6,m:0+t:13,m:0+t:80,m:1+t:2,m:1+t:23",
            "fields": "f2,f3,f4,f5,f6,f7,f8,f9,f10,f12,f14,f15,f16,f17,f18,f20,f21",
        }
        # 这个接口对股票列表支持不好，改用逐个获取但合并为少量并发
        # 实际生产环境应该用更专门的批量接口
        return self._fetch_realtime_sequential(stock_codes)

    def _fetch_realtime_sequential(self, stock_codes: list[str]) -> pd.DataFrame:
        """顺序获取实时报价（东财单票接口很快）"""
        rows = []
        for code in stock_codes:
            try:
                secid = self._market_code(code)
                params = {
                    "secid": secid,
                    "fields": "f43,f44,f45,f46,f47,f48,f50,f57,f58,f60,f116,f117,f162,f167,f169,f170",
                }
                resp = self._session().get(
                    self.REALTIME_URL, params=params, timeout=(3, 8)
                )
                resp.raise_for_status()
                d = resp.json().get("data", {})
                if d:
                    rows.append({
                        "stock_code": code,
                        "price": d.get("f43", np.nan),
                        "high": d.get("f44", np.nan),
                        "low": d.get("f45", np.nan),
                        "open": d.get("f46", np.nan),
                        "volume": d.get("f47", np.nan),
                        "amount": d.get("f48", np.nan),
                        "vol_ratio": d.get("f50", np.nan),
                        "pre_close": d.get("f60", np.nan),
                        "total_mv": d.get("f116", np.nan),
                        "circ_mv": d.get("f117", np.nan),
                        "pe_ttm": d.get("f162", np.nan),
                        "turnover": d.get("f167", np.nan),
                        "amplitude": d.get("f169", np.nan),
                    })
            except Exception as e:
                logger.debug(f"实时报价失败 {code}: {e}")
                continue
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).set_index("stock_code")

    def health_check(self) -> bool:
        try:
            resp = self._session().get(
                self.REALTIME_URL,
                params={"secid": "1.600519", "fields": "f43"},
                timeout=(3, 5),
            )
            return resp.status_code == 200
        except Exception:
            return False


# ============================================================
# 新浪直接HTTP源（实时行情稳定，不受东财IP限制）
# ============================================================

class SinaDirectSource(DataSource):
    """
    直接调用新浪 HTTP API，零第三方依赖。

    优点:
      - hq.sinajs.cn 批量实时报价，不受东财IP限制
      - 单次请求可拉 50+ 只股票
      - 日线 JSON API 稳定

    缺点:
      - 需要处理 GBK 编码
      - 实时数据字段固定，不如东财丰富
    """

    name = "sina_direct"
    priority = 2

    REALTIME_URL = "https://hq.sinajs.cn/list="
    DAILY_URL = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
    SESSION = None

    @classmethod
    def _session(cls) -> requests.Session:
        if cls.SESSION is None:
            s = requests.Session()
            s.trust_env = False
            s.headers.update({
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                "Referer": "https://finance.sina.com.cn/",
                "Accept": "*/*",
            })
            cls.SESSION = s
        return cls.SESSION

    @staticmethod
    def _sina_code(code: str) -> str:
        """股票代码 -> 新浪标识 (sh600519 / sz000001)"""
        if code.startswith(("6", "9")):
            return f"sh{code}"
        return f"sz{code}"

    def _decode_gbk(self, response: requests.Response) -> str:
        """解码 GBK 响应"""
        try:
            return response.content.decode("gbk")
        except Exception:
            response.encoding = "utf-8"
            return response.text

    def fetch_daily(self, stock_code: str, start: str, end: str) -> pd.DataFrame:
        """日K线，不指定日期范围则拉最近1000条"""
        symbol = self._sina_code(stock_code)
        params = {
            "symbol": symbol,
            "scale": "240",
            "ma": "no",
            "datalen": "2000",
        }
        resp = self._session().get(self.DAILY_URL, params=params, timeout=(5, 15))
        resp.raise_for_status()
        data = resp.json()

        if not data or not isinstance(data, list):
            return pd.DataFrame()

        rows = []
        for item in data:
            rows.append({
                "date": item.get("day", ""),
                "open": float(item.get("open", np.nan)),
                "high": float(item.get("high", np.nan)),
                "low": float(item.get("low", np.nan)),
                "close": float(item.get("close", np.nan)),
                "volume": float(item.get("volume", 0)),
            })

        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()

        # 按日期范围过滤
        if start:
            df = df[df.index >= pd.Timestamp(start)]
        if end:
            df = df[df.index <= pd.Timestamp(end)]

        # 尝试从 volume 推算 amount（粗略估计，新浪日线 API 无成交额字段）
        if "amount" not in df.columns:
            df["amount"] = (df["volume"] * df["close"] * 0.01).round(2)
        if "turnover" not in df.columns:
            df["turnover"] = np.nan

        keep = [c for c in ["open", "high", "low", "close", "volume", "amount", "turnover"] if c in df.columns]
        return df[keep] if keep else df

    def fetch_minute(self, stock_code: str, date_str: str = "") -> pd.DataFrame:
        """新浪分钟线数据有限，回退到其他源"""
        raise NotImplementedError("sina minute: use EastMoneyDirect or AKShare fallback")

    def fetch_realtime(self, stock_codes: list[str]) -> pd.DataFrame:
        """批量实时报价 — 新浪核心优势：一次请求拉多只股票"""
        if not stock_codes:
            return pd.DataFrame()

        sina_codes = [self._sina_code(c) for c in stock_codes]
        url = self.REALTIME_URL + ",".join(sina_codes)

        resp = self._session().get(url, timeout=(5, 15))
        resp.raise_for_status()
        text = self._decode_gbk(resp)

        rows = []
        for line in text.strip().split("\n"):
            if not line.strip() or "=" not in line:
                continue
            try:
                # 格式: var hq_str_sh600519="name,open,prev_close,price,...";
                header, content = line.split("=", 1)
                # 提取股票代码
                code_part = header.replace("var hq_str_", "").strip()
                # 反向映射: sh600519 -> 600519
                stock_code = code_part[2:] if len(code_part) > 2 else code_part

                # 去掉引号和分号
                content = content.strip().strip('";').strip('"')
                fields = content.split(",")

                if len(fields) < 10:
                    continue

                price = self._to_float(fields[3])
                pre_close = self._to_float(fields[2])

                rows.append({
                    "stock_code": stock_code,
                    "name": fields[0],
                    "open": self._to_float(fields[1]),
                    "pre_close": pre_close,
                    "price": price,
                    "high": self._to_float(fields[4]),
                    "low": self._to_float(fields[5]),
                    "volume": self._to_float(fields[8]),
                    "amount": self._to_float(fields[9]),
                    "change_pct": round((price - pre_close) / pre_close * 100, 2) if pre_close > 0 else 0,
                })
            except (ValueError, IndexError) as e:
                logger.debug(f"新浪实时解析失败: {line[:80]}: {e}")
                continue

        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).set_index("stock_code")

    def _to_float(self, val: str) -> float:
        try:
            return float(val) if val else np.nan
        except ValueError:
            return np.nan

    def health_check(self) -> bool:
        try:
            resp = self._session().get(
                self.REALTIME_URL + "sh600519",
                timeout=(3, 5),
            )
            return resp.status_code == 200 and len(resp.content) > 100
        except Exception:
            return False


# ============================================================
# Adata 源（多源自动切换，推荐首选）
# ============================================================

class AdataSource(DataSource):
    """
    adata 库内部已做多源自动切换（同花顺/东财/新浪/腾讯），
    这里主要做统一接口适配 + 熔断包装。
    """

    name = "adata"
    priority = 1

    def __init__(self):
        self._available = None

    def _check_available(self) -> bool:
        if self._available is None:
            try:
                import adata
                self._available = True
            except ImportError:
                logger.warning("adata not installed, using fallback sources")
                self._available = False
        return self._available

    def fetch_daily(self, stock_code: str, start: str, end: str) -> pd.DataFrame:
        if not self._check_available():
            raise RuntimeError("adata not available")
        import adata

        start_dt = pd.Timestamp(start)
        end_dt = pd.Timestamp(end) if end else pd.Timestamp.now()

        df = adata.stock.market.get_market(
            stock_code=stock_code,
            start_date=start_dt.strftime("%Y-%m-%d"),
            end_date=end_dt.strftime("%Y-%m-%d"),
            k_type=1,  # 日线
        )
        if df is None or df.empty:
            return pd.DataFrame()

        col_map = {
            "open": "open", "high": "high", "low": "low", "close": "close",
            "volume": "volume", "amount": "amount",
        }
        if "turnover_ratio" in df.columns:
            col_map["turnover_ratio"] = "turnover"
        elif "turnover" in df.columns:
            col_map["turnover"] = "turnover"

        result = pd.DataFrame()
        date_col = "trade_date" if "trade_date" in df.columns else df.columns[0]
        result["date"] = pd.to_datetime(df[date_col])
        for src, dst in col_map.items():
            if src in df.columns:
                result[dst] = pd.to_numeric(df[src], errors="coerce")
        result = result.set_index("date").sort_index()
        return result

    def fetch_minute(self, stock_code: str, date_str: str = "") -> pd.DataFrame:
        # adata 的分钟线支持因版本而异，回退到东财直接HTTP
        raise NotImplementedError("adata minute: use EastMoneyDirect fallback")

    def fetch_realtime(self, stock_codes: list[str]) -> pd.DataFrame:
        if not self._check_available():
            raise RuntimeError("adata not available")
        import adata

        rows = []
        for code in stock_codes:
            try:
                info = adata.stock.market.get_market(stock_code=code, k_type=1, start_date=date.today().strftime("%Y-%m-%d"))
                if info is not None and not info.empty:
                    row = info.iloc[-1]
                    rows.append({
                        "stock_code": code,
                        "price": float(row.get("close", np.nan)),
                        "high": float(row.get("high", np.nan)),
                        "low": float(row.get("low", np.nan)),
                        "open": float(row.get("open", np.nan)),
                        "volume": float(row.get("volume", np.nan)),
                        "amount": float(row.get("amount", np.nan)),
                    })
            except Exception:
                continue
        if not rows:
            return pd.DataFrame()
        return pd.DataFrame(rows).set_index("stock_code")

    def health_check(self) -> bool:
        if not self._check_available():
            return False
        try:
            import adata
            df = adata.stock.market.get_market(stock_code="000001", k_type=1, start_date=date.today().strftime("%Y-%m-%d"))
            return df is not None and not df.empty
        except Exception:
            return False


# ============================================================
# AKShare 源（保留兼容）
# ============================================================

class AKShareSource(DataSource):
    """保留原有 akshare 调用，作为源之一"""

    name = "akshare"
    priority = 3

    def fetch_daily(self, stock_code: str, start: str, end: str) -> pd.DataFrame:
        import akshare as ak
        symbol_sina = f"sh{stock_code}" if stock_code.startswith("6") else f"sz{stock_code}"
        df = ak.stock_zh_a_daily(
            symbol=symbol_sina,
            start_date=start.replace("-", ""),
            end_date=end.replace("-", "") if end else "20991231",
            adjust="qfq",
        )
        if df is None or df.empty:
            return pd.DataFrame()

        cn_map = {
            "日期": "date", "开盘": "open", "收盘": "close",
            "最高": "high", "最低": "low", "成交量": "volume",
            "成交额": "amount", "换手率": "turnover",
        }
        if "date" not in df.columns and df.index.name != "date":
            df = df.reset_index()
        for old, new in cn_map.items():
            if old in df.columns:
                df = df.rename(columns={old: new})
        if "date" not in df.columns:
            date_candidates = [c for c in df.columns if "date" in c.lower()]
            if date_candidates:
                df = df.rename(columns={date_candidates[0]: "date"})
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        keep = [c for c in ["open", "high", "low", "close", "volume", "amount", "turnover"] if c in df.columns]
        for c in keep:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df[keep]

    def fetch_minute(self, stock_code: str, date_str: str = "") -> pd.DataFrame:
        import akshare as ak
        symbol = stock_code
        period = "1"
        df = ak.stock_zh_a_hist_min_em(symbol=symbol, period=period)
        if df is None or df.empty:
            return pd.DataFrame()
        col_map = {
            "时间": "time", "开盘": "open", "收盘": "close",
            "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount",
        }
        for old, new in col_map.items():
            if old in df.columns:
                df = df.rename(columns={old: new})
        if "time" in df.columns:
            df["time"] = pd.to_datetime(df["time"])
            df = df.set_index("time")
        return df.sort_index()

    def fetch_realtime(self, stock_codes: list[str]) -> pd.DataFrame:
        # AKShare 实时接口不稳定，让它失败触发 fallback
        raise NotImplementedError("akshare realtime: use EastMoneyDirect fallback")

    def health_check(self) -> bool:
        try:
            import akshare
            return True
        except ImportError:
            return False


# ============================================================
# 源池 —— 核心调度器
# ============================================================

class SourcePool:
    """
    多源池，自动故障转移。

    IMPORTANT: __init__ is PURE — no network, no health check.
    First _try_sources() call auto-initializes with short timeout.
    Call initialize() explicitly for full health probing.
    """

    def __init__(self, sources: list[DataSource] | None = None):
        self._initialized = False
        if sources is None:
            self._source_classes: list[tuple[type, int]] = []
            try:
                from src.ifind_source import iFinDSource
                self._source_classes.append((iFinDSource, 10))
            except Exception:
                pass
            self._source_classes.append((AdataSource, 40))
            self._source_classes.append((SinaDirectSource, 30))
            self._source_classes.append((EastMoneyDirectSource, 50))
            self._source_classes.append((AKShareSource, 60))
            self.sources = []
        else:
            self.sources = sorted(sources, key=lambda s: s.priority)
            self._initialized = True
            self._source_classes = []
        self.circuit_breaker = CircuitBreaker()
        self.rate_limiter = RateLimiter()

    def _ensure_init(self):
        """Auto-initialize with short timeout on first use. Non-blocking."""
        if not self._initialized:
            self.initialize(timeout=3.0)

    def initialize(self, timeout: float = 10.0) -> bool:
        """
        Explicit initialization — probe data sources with timeout.

        Returns True if at least one source is healthy.
        Must be called before _try_sources().
        """
        if self._initialized:
            return len(self.sources) > 0

        import threading
        results = {}

        def _probe():
            instanced = []
            for cls, pri in self._source_classes:
                try:
                    src = cls()
                    # Check health only for high-priority sources
                    if pri <= 30:
                        healthy = src.health_check()
                    else:
                        healthy = True  # trust lower-priority sources
                    if healthy:
                        instanced.append(src)
                except Exception:
                    continue
            results["sources"] = instanced

        t = threading.Thread(target=_probe, daemon=True)
        t.start()
        t.join(timeout=timeout)

        if "sources" in results and results["sources"]:
            self.sources = sorted(results["sources"], key=lambda s: s.priority)
        else:
            # Fallback: instantiate all without health check
            fallback = []
            for cls, pri in self._source_classes:
                try:
                    fallback.append(cls())
                except Exception:
                    continue
            self.sources = sorted(fallback, key=lambda s: s.priority)

        self._initialized = True
        logger.info(f"SourcePool initialized: {len(self.sources)} sources, "
                    f"names={[s.name for s in self.sources]}")
        return len(self.sources) > 0

    def _try_sources(
        self,
        method_name: str,
        *args,
        max_retries: int = 2,
        **kwargs,
    ) -> pd.DataFrame:
        """按优先级尝试所有源，直到成功或全部失败。per-source 硬超时 8s"""
        self._ensure_init()
        import concurrent.futures
        errors = []
        for source in self.sources:
            if self.circuit_breaker.is_open(source.name):
                continue

            self.rate_limiter.wait()
            try:
                method = getattr(source, method_name)

                def _call():
                    return method(*args, **kwargs)

                # Hard timeout: 8s per source, prevent 60s SSL hangs
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                    future = executor.submit(
                        lambda: retry_with_backoff(
                            _call, max_retries=max_retries,
                            base_delay=1.0, max_delay=10,
                            source_name=source.name,
                        )
                    )
                    try:
                        df = future.result(timeout=8)
                    except concurrent.futures.TimeoutError:
                        errors.append(f"{source.name}: timeout(8s)")
                        self.circuit_breaker.record_failure(source.name)
                        continue

                if df is not None and not df.empty:
                    self.circuit_breaker.record_success(source.name)
                    self.rate_limiter.report_success()
                    return df
                else:
                    errors.append(f"{source.name}: empty result")
            except NotImplementedError:
                continue
            except Exception as e:
                err_str = str(e)
                # 检测限流信号
                if any(kw in err_str.lower() for kw in ("remote disconnected", "connection aborted", "remote end closed", "429", "too many requests")):
                    self.rate_limiter.report_rate_limit()
                    logger.debug(f"{source.name}: rate limited, slowing down")
                self.circuit_breaker.record_failure(source.name)
                errors.append(f"{source.name}: {e}")

        source_states = ", ".join(
            f"{s.name}[{self.circuit_breaker.status(s.name)}]" for s in self.sources
        )
        logger.error(f"All sources exhausted: {method_name}, states: {source_states}, errors: {errors[:3]}")
        return pd.DataFrame()

    def fetch_daily(self, stock_code: str, start: str, end: str) -> pd.DataFrame:
        return self._try_sources("fetch_daily", stock_code, start, end)

    def fetch_minute(self, stock_code: str, date_str: str = "") -> pd.DataFrame:
        return self._try_sources("fetch_minute", stock_code, date_str)

    def fetch_realtime(self, stock_codes: list[str]) -> pd.DataFrame:
        return self._try_sources("fetch_realtime", stock_codes)

    def batch_fetch_daily(
        self,
        stock_codes: list[str],
        start: str,
        end: str,
        batch_size: int = 20,
        batch_pause: float = 2.0,
    ) -> dict[str, pd.DataFrame]:
        """分批拉取日线，批次间暂停，降低被封风险"""
        results = {}
        total = len(stock_codes)
        for i in range(0, total, batch_size):
            batch = stock_codes[i:i + batch_size]
            logger.info(f"日线批次 [{i+1}-{min(i+batch_size, total)}]/{total}")

            for code in batch:
                df = self.fetch_daily(code, start, end)
                if not df.empty:
                    results[code] = df

            # 批次间休息 + 随机抖动
            if i + batch_size < total:
                pause = batch_pause + random.uniform(0, 1.0)
                logger.debug(f"批次间隔 {pause:.1f}s")
                time.sleep(pause)

        return results

    def batch_fetch_realtime(
        self,
        stock_codes: list[str],
        batch_size: int = 30,
    ) -> dict[str, pd.DataFrame]:
        """分批次获取实时行情"""
        results = {}
        for i in range(0, len(stock_codes), batch_size):
            batch = stock_codes[i:i + batch_size]
            df = self.fetch_realtime(batch)
            if not df.empty:
                for code, row in df.iterrows():
                    results[code] = row.to_dict()
            if i + batch_size < len(stock_codes):
                time.sleep(0.5)
        return results

    def health_report(self) -> dict:
        """返回所有源的健康状态"""
        report = {}
        for s in self.sources:
            report[s.name] = {
                "priority": s.priority,
                "circuit": self.circuit_breaker.status(s.name),
                "health": s.health_check(),
            }
        return report


# ============================================================
# 全局单例
# ============================================================

_pool: SourcePool | None = None

def get_source_pool(initialize: bool = False, timeout: float = 10.0) -> SourcePool:
    """
    Get the global SourcePool singleton.

    By default (initialize=False): returns pool WITHOUT probing network.
    Call with initialize=True at workflow startup to explicitly probe.

    IMPORTANT: import-time calls to this function must use initialize=False
    to prevent hidden network blocking.
    """
    global _pool
    if _pool is None:
        _pool = SourcePool()
    if initialize and not _pool._initialized:
        _pool.initialize(timeout=timeout)
    return _pool
