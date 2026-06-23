"""
iFinD MCP 数据源 — 同花顺金融数据直连

优势:
  - 批量查询：一次请求覆盖 5-10 只股票，无需逐只等待
  - 丰富数据：财务/风险/ESG/股东/事件 — 远超 akshare
  - 自然语言筛选：search_stocks 智能选股
  - 无频率限制：直连同花顺服务，不需要 4-6 秒间隔

新增能力（之前做不到的）:
  - get_stock_financials: 批量财务查询（ROE/ROA/净利润增速/毛利率/净利率等）
  - get_risk_indicators: 夏普比率/Beta/波动率等风险指标
  - get_esg_data: ESG评级
  - get_stock_shareholders: 股东结构
  - get_stock_events: 重大事件
  - search_stocks: 自然语言智能选股
"""

import json
import time
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
import numpy as np
import requests
import urllib3

from src.data_sources import DataSource
from loguru import logger

urllib3.disable_warnings()

# ── 密钥 ──────────────────────────────────────────────
IFIND_DIR = Path("C:/Users/98366/Desktop/ifind-finance-data/ifind-finance-data")
_mcp_config = json.loads((IFIND_DIR / "mcp_config.json").read_text(encoding="utf-8"))
AUTH_TOKEN = _mcp_config["auth_token"]

BASE = "https://api-mcp.51ifind.com:8643/ds-mcp-servers"
SERVERS = {
    "stock": f"{BASE}/hexin-ifind-ds-stock-mcp",
    "news":  f"{BASE}/hexin-ifind-ds-news-mcp",
}

# ── MCP 会话管理 ──────────────────────────────────────
_sessions = {}
_req_ids = {}


def _next_id(t):
    _req_ids[t] = _req_ids.get(t, 0) + 1
    return _req_ids[t]


def _headers(t=None):
    h = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "Authorization": AUTH_TOKEN,
    }
    if t in _sessions:
        h["Mcp-Session-Id"] = _sessions[t]
    return h


def _post(t, payload, timeout=60):
    resp = requests.post(
        SERVERS[t], json=payload, headers=_headers(t),
        verify=False, timeout=timeout,
    )
    data = None
    if resp.text.strip():
        try:
            data = resp.json()
        except Exception:
            data = resp.text
    return resp, data


def _init(t):
    if t in _sessions:
        return
    payload = {
        "jsonrpc": "2.0", "id": _next_id(t),
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "ifind-source", "version": "1.0.0"},
        },
    }
    resp, data = _post(t, payload, timeout=30)
    resp.raise_for_status()
    sid = resp.headers.get("Mcp-Session-Id")
    if not sid:
        raise RuntimeError(f"initialize failed: {data}")
    _sessions[t] = sid
    notify = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    requests.post(SERVERS[t], json=notify, headers=_headers(t), verify=False, timeout=10)


def ifind_call(server_type, tool_name, params):
    """底层 MCP 调用"""
    if server_type not in SERVERS:
        raise ValueError(f"unknown server_type: {server_type}")
    _init(server_type)
    payload = {
        "jsonrpc": "2.0", "id": _next_id(server_type),
        "method": "tools/call",
        "params": {"name": tool_name, "arguments": params},
    }
    resp, data = _post(server_type, payload)
    if isinstance(data, dict) and "error" in data:
        return {"ok": False, "status_code": resp.status_code, "error": data["error"]}
    resp.raise_for_status()
    return {"ok": True, "status_code": resp.status_code, "data": data}


def _extract_text(result):
    """从 MCP 响应中提取文本内容"""
    if not result.get("ok"):
        return None
    content = result["data"].get("result", {}).get("content", [])
    if content:
        return content[0].get("text", "")
    return None


def _parse_json_text(text):
    """解析 MCP 返回的 JSON-in-text"""
    if text is None:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def _extract_data_table(text: str) -> str | None:
    """
    从 MCP JSON 响应中提取数据表格。
    iFinD API 可能将数据放在 data.answer 或 data.result 字段中。
    """
    parsed = _parse_json_text(text)
    if parsed is None:
        return None
    if parsed.get("code") != 1:
        return None
    data = parsed.get("data", {})
    return data.get("answer") or data.get("result") or data.get("text") or None


# ── 批量查询工具 ──────────────────────────────────────


def batch_query(stock_codes: list[str], indicators: list[str],
                batch_size: int = 8) -> list[dict]:
    """
    批量查询股票数据。将股票分组，每组一次 API 调用。

    Example:
        batch_query(["600519","000858"], ["最新股价","涨跌幅"])
    """
    results = []
    for i in range(0, len(stock_codes), batch_size):
        batch = stock_codes[i:i + batch_size]
        names = ",".join(batch)
        inds = ",".join(indicators)
        query = f"{names}的{inds}"

        r = ifind_call("stock", "get_stock_info", {"query": query})
        text = _extract_text(r)
        if text:
            results.append({"ok": True, "query": query, "text": text})
        else:
            results.append({"ok": False, "query": query, "error": r.get("error")})
    return results


# ═══════════════════════════════════════════════════════
# DataSource 接口实现
# ═══════════════════════════════════════════════════════

class iFinDSource(DataSource):
    """
    同花顺 iFinD MCP 数据源 — 最高优先级

    覆盖:
      - OHLCV 日线 (委托给 EastMoney, iFinD 做技术指标增强)
      - 财务数据 (批量查询, 快 20 倍)
      - 风险指标 (全新)
      - ESG 评级 (全新)
      - 股东结构 (全新)
      - 智能选股 (全新)
    """

    name = "ifind"
    priority = 0  # 最高优先级

    def __init__(self):
        self._available = None

    def _check_token(self) -> bool:
        if self._available is None:
            self._available = bool(AUTH_TOKEN and len(AUTH_TOKEN) > 50)
            if not self._available:
                logger.warning("iFinD: token 未配置")
        return self._available

    # ── 日线 OHLCV ─────────────────────────────────

    def fetch_daily(self, stock_code: str, start: str, end: str) -> pd.DataFrame:
        """通过 get_stock_info 拉取日线数据"""
        if not self._check_token():
            raise NotImplementedError("iFinD not available")

        query = f"{stock_code}从{start}到{end}的开盘价,收盘价,最高价,最低价,成交量,成交额,换手率"
        r = ifind_call("stock", "get_stock_info", {"query": query})
        text = _extract_text(r)
        if not text:
            return pd.DataFrame()

        table = _extract_data_table(text)
        if table:
            df = _parse_markdown_table(table)
            if df is not None and not df.empty:
                return df
        return pd.DataFrame()

    def _fetch_daily_batch(self, stock_codes: list[str],
                           start: str, end: str) -> dict[str, pd.DataFrame]:
        """批量拉日线，比逐个快 8-10 倍"""
        results = {}
        for i in range(0, len(stock_codes), 8):
            batch = stock_codes[i:i + 8]
            names = ",".join(batch)
            query = f"{names}从{start}到{end}的开盘价,收盘价,最高价,最低价,成交量,成交额,换手率"
            r = ifind_call("stock", "get_stock_info", {"query": query})
            text = _extract_text(r)
            if text:
                table = _extract_data_table(text)
                if table:
                    for code in batch:
                        df = _parse_markdown_table_single(table, code)
                        if df is not None and not df.empty:
                            results[code] = df
        return results

    # ── 实时行情 ─────────────────────────────────

    def fetch_realtime(self, stock_codes: list[str]) -> pd.DataFrame:
        """批量获取实时报价"""
        if not self._check_token():
            raise NotImplementedError("iFinD not available")
        if not stock_codes:
            return pd.DataFrame()

        rows = []
        for i in range(0, len(stock_codes), 10):
            batch = stock_codes[i:i + 10]
            names = ",".join(batch)
            query = f"{names}的最新价,开盘价,最高价,最低价,涨跌幅,成交量,成交额,换手率,总市值,市盈率"
            r = ifind_call("stock", "get_stock_info", {"query": query})
            text = _extract_text(r)
            if text:
                table = _extract_data_table(text)
                if table:
                    parsed_rows = _parse_realtime_markdown(table)
                    rows.extend(parsed_rows)

        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        if "stock_code" in df.columns:
            df = df.set_index("stock_code")
        return df

    # ── 财务数据（★ 全新能力）───────────────────

    def fetch_financials(self, stock_codes: list[str],
                         report_period: str = "") -> dict[str, pd.DataFrame]:
        """批量拉取财务数据（优先 get_stock_financials，盘中回退 get_stock_summary）"""
        if not self._check_token():
            return {}

        results = {}
        for i in range(0, len(stock_codes), 5):
            batch = stock_codes[i:i + 5]
            names = ",".join(batch)
            query = f"{names}的ROE,ROA,净利润增速,毛利率,净利率,营业收入,净利润"
            if report_period:
                query = f"{names}的{report_period}的ROE,ROA,净利润增速,毛利率,净利率,营业收入,净利润"

            r = ifind_call("stock", "get_stock_financials", {"query": query})
            text = _extract_text(r)
            if text:
                table = _extract_data_table(text)
                if table:
                    for code in batch:
                        df = _parse_markdown_to_df(table, code)
                        if df is not None and not df.empty:
                            results[code] = df

        # 盘中 get_stock_financials 返回空 JSON（仅有证券简称），回退到 get_stock_summary
        meaningful = 0
        for df in results.values():
            if any(c for c in df.columns if c not in ("证券代码", "证券简称")):
                meaningful += 1
        if meaningful == 0:
            logger.info("get_stock_financials 返回空（可能是盘中），回退到 get_stock_summary")
            results = self.fetch_financials_via_summary(stock_codes)

        return results

    # ── 风险指标（★ 全新能力）───────────────────

    def fetch_risk_indicators(self, stock_codes: list[str],
                              date_str: str = "") -> dict[str, dict]:
        """
        批量拉取风险指标：夏普比率、Beta、波动率等
        """
        if not self._check_token():
            return {}

        indicators = "夏普比率,Beta,年化波动率,最大回撤,下行风险,信息比率"
        if date_str:
            query_tpl = f"{{}}在{date_str}的{indicators}"
        else:
            query_tpl = f"{{}}的{indicators}"

        results = {}
        for i in range(0, len(stock_codes), 5):
            batch = stock_codes[i:i + 5]
            names = ",".join(batch)
            query = query_tpl.format(names)
            r = ifind_call("stock", "get_risk_indicators", {"query": query})
            text = _extract_text(r)
            if text:
                table = _extract_data_table(text)
                if table:
                    for code in batch:
                        vals = _parse_keyvalue_table(table, code)
                        if vals:
                            results[code] = vals
        return results

    # ── ESG 评级（★ 全新能力）───────────────────

    def fetch_esg(self, stock_codes: list[str]) -> dict[str, dict]:
        """批量拉取 ESG 评级"""
        if not self._check_token():
            return {}

        results = {}
        for i in range(0, len(stock_codes), 6):
            batch = stock_codes[i:i + 6]
            names = ",".join(batch)
            query = f"{names}的ESG评级,ESG得分,环境得分,社会得分,治理得分"
            r = ifind_call("stock", "get_esg_data", {"query": query})
            text = _extract_text(r)
            if text:
                table = _extract_data_table(text)
                if table:
                    for code in batch:
                        vals = _parse_keyvalue_table(table, code)
                        if vals:
                            results[code] = vals
        return results

    # ── 股东结构（★ 全新能力）───────────────────

    def fetch_shareholders(self, stock_codes: list[str]) -> dict[str, dict]:
        """批量拉取股东结构"""
        if not self._check_token():
            return {}

        results = {}
        for i in range(0, len(stock_codes), 6):
            batch = stock_codes[i:i + 6]
            names = ",".join(batch)
            query = f"{names}的前十大股东持股比例,机构持股比例,流通股占比"
            r = ifind_call("stock", "get_stock_shareholders", {"query": query})
            text = _extract_text(r)
            if text:
                table = _extract_data_table(text)
                if table:
                    for code in batch:
                        vals = _parse_keyvalue_table(table, code)
                        if vals:
                            results[code] = vals
        return results

    # ── 智能选股（★ 全新能力）───────────────────

    def search_stocks(self, query: str) -> list[dict]:
        """自然语言智能选股"""
        if not self._check_token():
            return []

        # 用工具函数直接调用
        r = ifind_call("stock", "search_stocks", {"query": query})
        text = _extract_text(r)
        if not text:
            return []

        table = _extract_data_table(text)
        if table:
            return _parse_stock_list(table)
        return []

    # ── 股票摘要 ─────────────────────────────────

    def fetch_summary(self, stock_codes: list[str]) -> dict[str, dict]:
        """批量获取股票综合摘要（多表合并）"""
        if not self._check_token():
            return {}

        results = {}
        for i in range(0, len(stock_codes), 6):
            batch = stock_codes[i:i + 6]
            names = ",".join(batch)
            query = f"{names}的资产负债表"
            r = ifind_call("stock", "get_stock_summary", {"query": query})
            text = _extract_text(r)
            if not text:
                continue
            raw = _extract_data_table(text)
            if not raw:
                continue
            # 解析全部表格（利润表/现金流/盈利能力/成长）
            tables = _parse_all_markdown_tables(raw)
            if not tables:
                continue
            for code in batch:
                merged = {}
                target = str(code).zfill(6)
                for df in tables:
                    row = _find_stock_row(df, target)
                    if row is not None:
                        for col, val in row.items():
                            mapped = _SUMMARY_FINANCIAL_MAP.get(col, col)
                            merged[mapped] = val
                if merged:
                    # 保留报告期信息
                    if "report_period" in merged:
                        merged["report_date"] = str(merged.pop("report_period"))
                    elif "report_date" in merged:
                        merged["report_date"] = str(merged.pop("report_date"))
                    results[code] = merged
        return results

    def fetch_financials_via_summary(self, stock_codes: list[str]) -> dict[str, pd.DataFrame]:
        """通过 get_stock_summary 获取财务数据，返回 DataFrame（与 fetch_financials 格式兼容）"""
        summaries = self.fetch_summary(stock_codes)
        results = {}
        for code, vals in summaries.items():
            df = pd.DataFrame([vals])
            if "report_date" in df.columns:
                df["report_date"] = pd.to_datetime(df["report_date"], errors="coerce")
                df = df.set_index("report_date")
            results[code] = df
        return results

    # ── 分钟线 / 健康检查 ───────────────────────

    def fetch_minute(self, stock_code: str, date_str: str = "") -> pd.DataFrame:
        raise NotImplementedError("iFinD minute: use EastMoneyDirect fallback")

    def health_check(self) -> bool:
        if not self._check_token():
            return False
        try:
            r = ifind_call("stock", "get_stock_info",
                           {"query": "贵州茅台最新股价"})
            return r.get("ok", False)
        except Exception:
            return False


# ═══════════════════════════════════════════════════════
# 响应解析工具
# ═══════════════════════════════════════════════════════

def _safe_numeric(val):
    """安全转数值, 日期字符串保持原样"""
    if isinstance(val, str):
        if len(val) == 8 and val.isdigit():
            return val  # YYYYMMDD 日期
        try:
            return float(val)
        except (ValueError, TypeError):
            return val
    return val


def _parse_markdown_table(text: str) -> pd.DataFrame | None:
    """解析 markdown 表格为 DataFrame，返回第一张表"""
    lines = text.strip().split("\n")
    table_lines = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines.append(stripped)
            in_table = True
        elif in_table and stripped == "":
            break
        elif in_table and not stripped.startswith("|"):
            break

    if len(table_lines) < 2:
        return None

    headers = [h.strip() for h in table_lines[0].split("|")[1:-1]]
    rows = []
    for line in table_lines[2:]:
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) == len(headers):
            rows.append(cells)

    if not rows:
        return None

    df = pd.DataFrame(rows, columns=headers)
    for col in df.columns:
        df[col] = df[col].apply(_safe_numeric)
    return df


def _parse_all_markdown_tables(text: str) -> list[pd.DataFrame]:
    """解析文本中的全部 markdown 表格"""
    lines = text.strip().split("\n")
    tables = []
    table_lines = []
    in_table = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            table_lines.append(stripped)
            in_table = True
        elif in_table:
            if not table_lines:
                in_table = False
                continue
            headers = [h.strip() for h in table_lines[0].split("|")[1:-1]]
            rows = []
            for tl in table_lines[2:]:
                cells = [c.strip() for c in tl.split("|")[1:-1]]
                if len(cells) == len(headers):
                    rows.append(cells)
            if rows:
                df = pd.DataFrame(rows, columns=headers)
                for col in df.columns:
                    df[col] = df[col].apply(_safe_numeric)
                tables.append(df)
            table_lines = []
            in_table = False

    if in_table and len(table_lines) >= 2:
        headers = [h.strip() for h in table_lines[0].split("|")[1:-1]]
        rows = []
        for tl in table_lines[2:]:
            cells = [c.strip() for c in tl.split("|")[1:-1]]
            if len(cells) == len(headers):
                rows.append(cells)
        if rows:
            df = pd.DataFrame(rows, columns=headers)
            for col in df.columns:
                df[col] = df[col].apply(_safe_numeric)
            tables.append(df)

    return tables


# 财务指标列名映射：get_stock_summary 中文 → 内部字段
_SUMMARY_FINANCIAL_MAP = {
    "营业总收入(TTM)": "revenue",
    "营业总成本(TTM)": "total_cost",
    "营业利润(TTM)": "operating_profit",
    "营业利润": "operating_profit",
    "净利润(TTM)": "net_profit",
    "归属母公司股东的净利润(TTM)": "net_profit_parent",
    "净资产收益率ROE(TTM)": "roe",
    "总资产收益率ROA(TTM)": "roa",
    "毛利率/营业总收入(TTM)": "gross_margin",
    "归属母公司股东的净利润/营业总收入(TTM)": "net_margin",
    "经营活动现金流量(TTM)": "op_cash_flow",
    "投资活动现金流量(TTM)": "inv_cash_flow",
    "筹资活动现金流量(TTM)": "fin_cash_flow",
    "现金净流量(TTM)": "net_cash_flow",
    "报告期": "report_period",
    "日期": "report_date",
}


def _find_stock_row(df: pd.DataFrame, target_code: str) -> dict | None:
    """在 DataFrame 中查找目标股票的行"""
    code_col = None
    for col in df.columns:
        if "代码" in col:
            code_col = col
            break
    if code_col:
        mask = df[code_col].astype(str).str.replace(".SZ", "").str.replace(".SH", "").str.zfill(6) == target_code
        if mask.any():
            row = df[mask].iloc[0]
            return {col: row[col] for col in df.columns if col != code_col}
    elif len(df) > 0:
        row = df.iloc[0]
        return {col: row[col] for col in df.columns}
    return None


def _parse_markdown_table_single(text: str, code: str) -> pd.DataFrame | None:
    """从混合表格中提取对应股票的日线数据"""
    df = _parse_markdown_table(text)
    if df is None or df.empty:
        return None

    # 查找股票代码列
    code_col = None
    for col in df.columns:
        if "代码" in col or "code" in col.lower() or "股票" in col:
            code_col = col
            break

    if code_col:
        mask = df[code_col].astype(str).str.contains(code.replace(".SZ", "").replace(".SH", ""))
        df = df[mask]

    # 查找日期列
    date_col = None
    for col in df.columns:
        if "日期" in col or "date" in col.lower() or "时间" in col:
            date_col = col
            break

    # 重命名列为标准名
    col_map = {
        "开盘价": "open", "收盘价": "close", "最高价": "high", "最低价": "low",
        "成交量": "volume", "成交额": "amount", "换手率": "turnover",
        "涨跌幅": "pct_chg",
        "开盘": "open", "收盘": "close", "最高": "high", "最低": "low",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    if date_col and date_col in df.columns:
        df["date"] = pd.to_datetime(df[date_col], errors="coerce")
        df = df.set_index("date").sort_index()

    keep = [c for c in ["open", "high", "low", "close", "volume", "amount", "turnover"] if c in df.columns]
    if keep:
        return df[keep]
    return None


def _parse_realtime_markdown(text: str) -> list[dict]:
    """解析实时行情 markdown 表格"""
    df = _parse_markdown_table(text)
    if df is None or df.empty:
        return []

    cn_map = {
        "最新价": "price", "收盘": "price",
        "开盘价": "open", "开盘": "open",
        "最高价": "high", "最高": "high",
        "最低价": "low", "最低": "low",
        "涨跌幅": "pct_chg",
        "成交量": "volume",
        "成交额": "amount",
        "换手率": "turnover",
        "总市值": "total_mv", "市值": "total_mv",
        "市盈率": "pe_ttm", "市盈": "pe_ttm",
    }

    rows = []
    for _, row in df.iterrows():
        d = {}
        for col in df.columns:
            val = row[col]
            if "代码" in col:
                d["stock_code"] = str(val).replace(".SH", "").replace(".SZ", "").zfill(6)
            elif "名称" in col or "简称" in col:
                d["stock_name"] = str(val)
            else:
                matched = False
                for cn, en in cn_map.items():
                    if cn in col:
                        d[en] = _safe_numeric(val)
                        matched = True
                        break
                if not matched:
                    d[col] = _safe_numeric(val)
        if d:
            rows.append(d)
    return rows


def _parse_keyvalue_table(text: str, target_code: str) -> dict | None:
    """从 markdown 表中提取某只股票的所有指标值"""
    df = _parse_markdown_table(text)
    if df is None or df.empty:
        return None

    # 尝试找代码列匹配
    code_col = None
    for col in df.columns:
        if "代码" in col or "code" in col.lower():
            code_col = col
            break

    if code_col:
        target = str(target_code).zfill(6)
        mask = df[code_col].astype(str).str.replace(".SZ", "").str.replace(".SH", "").str.zfill(6) == target
        if not mask.any():
            return None
        row = df[mask].iloc[0]
    else:
        row = df.iloc[0]

    result = {}
    for col in df.columns:
        if col == code_col:
            continue
        val = row[col]
        # 日期列保持字符串, 避免被转成数字后 datetime 解析错误
        if isinstance(val, str) and len(val) == 8 and val.isdigit():
            pass  # 保持字符串 (YYYYMMDD 格式的日期)
        else:
            try:
                val = pd.to_numeric(val)
            except (ValueError, TypeError):
                val = str(val)
        result[col] = val
    return result if result else None


def _parse_markdown_to_df(text: str, target_code: str) -> pd.DataFrame | None:
    """从 markdown 表中提取某只股票的数据为 DataFrame（单行）"""
    vals = _parse_keyvalue_table(text, target_code)
    if vals is None:
        return None
    df = pd.DataFrame([vals])
    for col in df.columns:
        if "报告" in col or "日期" in col:
            try:
                date_str = str(df[col].iloc[0])
                # YYYYMMDD → YYYY-MM-DD
                if len(date_str) == 8 and date_str.isdigit():
                    date_str = f"{date_str[:4]}-{date_str[4:6]}-{date_str[6:8]}"
                df["report_date"] = pd.to_datetime(date_str)
                df = df.drop(columns=[col])
                df = df.set_index("report_date")
            except Exception:
                pass
            break
    return df


def _parse_stock_list(text: str) -> list[dict]:
    """解析选股结果列表"""
    df = _parse_markdown_table(text)
    if df is None or df.empty:
        return []

    results = []
    for _, row in df.iterrows():
        d = {}
        for col in df.columns:
            val = row[col]
            if "代码" in col:
                d["stock_code"] = str(val).zfill(6)
            elif "名称" in col or "简称" in col:
                d["stock_name"] = str(val)
            else:
                d[col] = str(val)
        if d.get("stock_code"):
            results.append(d)
    return results


# ── 新闻接口 ────────────────────────────────────────

def search_news(query: str, time_start: str = "", time_end: str = "",
                size: int = 10, server: str = "news") -> list[dict]:
    """搜索新闻/公告/热点"""
    tool_map = {
        "news": "search_news",
        "notice": "search_notice",
        "trending": "search_trending_news",
    }
    tool = tool_map.get(server, "search_news")
    params = {"query": query, "size": size}
    if time_start:
        params["time_start"] = time_start
    if time_end:
        params["time_end"] = time_end

    r = ifind_call("news", tool, params)
    text = _extract_text(r)
    if not text:
        return []

    table = _extract_data_table(text)
    if table:
        df = _parse_markdown_table(table)
        if df is not None and not df.empty:
            return df.to_dict("records")
    return []
