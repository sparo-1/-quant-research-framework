"""
数据获取模块 v3 — 多源池 + Parquet缓存 + 熔断容错

所有对外接口保持兼容，内部通过 SourcePool 实现多源自动切换。
CSV → Parquet 缓存自动迁移，零配置。
"""

import time
import hashlib
import json
import os
from pathlib import Path

import socket
socket.setdefaulttimeout(15)

import pandas as pd
from loguru import logger

from src.config import (
    DAILY_DIR, FINANCIAL_DIR, POOL_DIR, DATA_DIR,
    INDEX_CODE, START_DATE, END_DATE,
)
from src.data_sources import get_source_pool, EastMoneyDirectSource
from src.cache_manager import CacheManager

# ============================================================
# 初始化：缓存管理器 + 源池
# ============================================================

_cache = CacheManager(DATA_DIR)
_pool = get_source_pool()

# 旧 CSV 文件自动迁移（首次运行时执行一次）
_EXISTING_CSV_DIRS = [DAILY_DIR, FINANCIAL_DIR, DATA_DIR / "valuation"]
for _csv_dir in _EXISTING_CSV_DIRS:
    if _csv_dir.exists() and list(_csv_dir.glob("*.csv")):
        logger.info(f"检测到旧CSV缓存 {_csv_dir}，迁移中...")
        from src.cache_manager import migrate_csv_to_parquet
        _n = migrate_csv_to_parquet(_csv_dir, _cache)
        if _n > 0:
            logger.info(f"  迁移完成: {_n} 个文件")


# ============================================================
# 辅助函数：兼容旧调用
# ============================================================

def _load_cache(symbol: str, subdir: Path) -> pd.DataFrame | None:
    """
    兼容旧代码的缓存读取。
    新数据用 Parquet，旧 CSV 自动迁移。
    """
    # 先试 Parquet
    if subdir == DAILY_DIR:
        df = _cache.read_daily(symbol)
    elif subdir == FINANCIAL_DIR:
        df = _cache.read_financial(symbol)
    elif subdir == DATA_DIR / "valuation":
        df = _cache.read_valuation(symbol)
    elif subdir == POOL_DIR:
        df = _cache.read_aux(symbol)
    else:
        df = _cache.read_aux(f"{subdir.name}_{symbol}")

    if df is not None:
        return df

    # 再试旧 CSV（自动迁移）
    p = subdir / f"{symbol}.csv"
    if p.exists():
        try:
            df = pd.read_csv(p, index_col=0)
            try:
                df.index = pd.to_datetime(df.index)
            except (ValueError, TypeError):
                pass
            if not df.empty:
                # 自动写入 Parquet
                if subdir == DAILY_DIR:
                    _cache.write_daily(symbol, df)
                elif subdir == FINANCIAL_DIR:
                    _cache.write_financial(symbol, df)
                else:
                    _cache.write_aux(symbol, df)
                return df
        except Exception:
            pass
    return None


def _save_cache(df: pd.DataFrame, symbol: str, subdir: Path):
    """兼容旧代码的缓存写入"""
    if subdir == DAILY_DIR:
        _cache.write_daily(symbol, df)
    elif subdir == FINANCIAL_DIR:
        _cache.write_financial(symbol, df)
    elif subdir == POOL_DIR:
        _cache.write_aux(symbol, df)
    else:
        _cache.write_aux(f"{subdir.name}_{symbol}", df)


# ============================================================
# 成分股
# ============================================================

def get_index_constituents(index_code: str = INDEX_CODE) -> pd.DataFrame:
    """获取中证指数成分股列表"""
    # 先读缓存
    cache = _load_cache(index_code, POOL_DIR)
    if cache is not None:
        if "stock_code" in cache.columns:
            cache["stock_code"] = cache["stock_code"].astype(str).str.zfill(6)
        logger.info(f"成分股缓存命中: {len(cache)} 只")
        return cache

    logger.info(f"拉取成分股: {index_code}")
    try:
        # 优先用 AKShare
        import akshare as ak
        df = ak.index_stock_cons_csindex(symbol=index_code)

        code_col = next((c for c in df.columns if "成分券代码" in c), None)
        name_col = next((c for c in df.columns if "成分券名称" in c), None)
        if code_col is None:
            code_col = df.columns[4] if len(df.columns) > 4 else df.columns[0]
            name_col = df.columns[5] if len(df.columns) > 5 else df.columns[1]

        result = pd.DataFrame({
            "stock_code": df[code_col].astype(str).str.zfill(6),
            "stock_name": df[name_col].astype(str),
        })
    except Exception:
        # Fallback: 东方财富中证800成分股
        logger.warning("akshare 成分股失败，使用东财数据")
        result = _get_constituents_em(index_code)

    if result.empty:
        # 最后防线：本地缓存（即使过期）
        cache = _load_cache(index_code, POOL_DIR)
        if cache is not None:
            return cache
        raise RuntimeError(f"无法获取成分股 {index_code}")

    _save_cache(result, index_code, POOL_DIR)
    return result


def _get_constituents_em(index_code: str) -> pd.DataFrame:
    """东方财富成分股（逃生舱）"""
    code_map = {"000906": "BK0800"}  # 中证800 → 东财板块代码
    board = code_map.get(index_code, "BK0800")
    try:
        sess = EastMoneyDirectSource._session()
        resp = sess.get(
            "https://push2.eastmoney.com/api/qt/clist/get",
            params={
                "pn": "1", "pz": "1000", "po": "1", "np": "1",
                "fltt": "2", "invt": "2",
                "fid": "f3",
                "fs": f"b:{board}+f:!200",
                "fields": "f12,f14",
            },
            timeout=(5, 15),
        )
        data = resp.json().get("data", {})
        stocks = data.get("diff", [])
        if stocks:
            return pd.DataFrame({
                "stock_code": [s["f12"] for s in stocks],
                "stock_name": [s["f14"] for s in stocks],
            })
    except Exception:
        pass
    return pd.DataFrame()


# ============================================================
# 日线行情
# ============================================================

def _normalize_daily(df: pd.DataFrame) -> pd.DataFrame:
    """统一日线格式"""
    if df.empty:
        return df

    # 中文列名映射 (带优先级的: 详细列名优先匹配)
    CN_COL_MAP = [
        ("日期", "date"),
        ("开盘价（单位：元）", "open"), ("开盘价", "open"),
        ("最高价（单位：元）", "high"), ("最高价", "high"),
        ("最低价（单位：元）", "low"), ("最低价", "low"),
        ("收盘价（单位：元）", "close"), ("收盘价", "close"),
        ("成交量(含大宗交易)（单位：股）", "volume"),
        ("成交额(含大宗交易)（单位：元）", "amount"),
        ("成交量（单位：股）", "volume"), ("成交量", "volume"),
        ("成交额（单位：元）", "amount"), ("成交额", "amount"),
        ("换手率（单位：%）", "turnover"), ("换手率", "turnover"),
    ]
    # Only rename if target doesn't already exist
    for cn, en in CN_COL_MAP:
        if cn in df.columns and en not in df.columns:
            df = df.rename(columns={cn: en})

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], format="%Y%m%d", errors="coerce")
        df = df.set_index("date")

    keep = ["open", "high", "low", "close", "volume", "amount", "turnover"]
    keep = [c for c in keep if c in df.columns]
    for c in keep:
        # Replace empty strings with NaN before converting
        df[c] = df[c].replace("", float("nan"))
        df[c] = pd.to_numeric(df[c], errors="coerce")
    if keep:
        df = df.dropna(subset=keep, how="all")
    return df[keep].sort_index() if keep else df.sort_index()


def download_daily(
    stock_code: str,
    start: str = START_DATE,
    end: str | None = END_DATE,
    force: bool = False,
) -> pd.DataFrame:
    """下载单只股票日线（多源自动切换）"""
    # 检查缓存
    if not force:
        cached = _load_cache(stock_code, DAILY_DIR)
        if cached is not None and not cached.empty:
            if all(c in cached.columns for c in ["open", "close"]):
                # 增量更新：只补最近缺失的日期
                last_date = cached.index.max()
                if end is None:
                    from datetime import date, timedelta
                    end_str = date.today().strftime("%Y-%m-%d")
                else:
                    end_str = end
                end_dt = pd.Timestamp(end_str)
                if last_date < end_dt:
                    logger.debug(f"{stock_code} 缓存到 {last_date.date()}, 补拉最新")
                    new_df = _pool.fetch_daily(
                        stock_code,
                        (last_date - pd.Timedelta(days=3)).strftime("%Y-%m-%d"),
                        end_str,
                    )
                    if not new_df.empty:
                        new_df = _normalize_daily(new_df)
                        if not new_df.empty:
                            _cache.write_daily(stock_code, new_df)
                        new_cached = _load_cache(stock_code, DAILY_DIR)
                        if new_cached is not None:
                            cached = new_cached
                return cached

    # 从源池拉取
    end_str = end if end else "2026-12-31"  # 用远未来日期确保拉全
    df = _pool.fetch_daily(stock_code, start, end_str)
    if df.empty:
        logger.warning(f"日线下载失败（所有源）: {stock_code}")
        # 最后防线：返回缓存
        cached = _load_cache(stock_code, DAILY_DIR)
        return cached if cached is not None else pd.DataFrame()

    df = _normalize_daily(df)
    _cache.write_daily(stock_code, df)
    return df


def download_daily_batch(stock_codes: list[str], **kwargs) -> dict[str, pd.DataFrame]:
    """批量下载日线"""
    results = {}
    total = len(stock_codes)
    for i, code in enumerate(stock_codes):
        df = download_daily(code, **kwargs)
        if not df.empty:
            results[code] = df
        if (i + 1) % 50 == 0:
            logger.info(f"日线进度: {i + 1}/{total}")
            # 每50只报告源池状态
            report = _pool.health_report()
            failed = [n for n, s in report.items() if s["circuit"].startswith("OPEN")]
            if failed:
                logger.warning(f"  熔断中: {failed}")
    return results


def update_daily_watchlist(
    stock_codes: list[str],
    days_back: int = 5,
) -> dict[str, pd.DataFrame]:
    """增量更新关注池：只拉最近几天，比全量更新快10倍"""
    from datetime import date, timedelta
    start = (date.today() - timedelta(days=days_back)).strftime("%Y-%m-%d")

    results = {}
    for i, code in enumerate(stock_codes):
        # 先用缓存的最新日期判定是否需要更新
        last_date = _cache.daily_last_date(code)
        if last_date is not None:
            if last_date >= pd.Timestamp(date.today() - timedelta(days=1)):
                # 缓存已是最新，跳过
                cached = _load_cache(code, DAILY_DIR)
                if cached is not None:
                    results[code] = cached
                    continue

        df = download_daily(code, start=start, force=True)
        if not df.empty:
            results[code] = df
        if (i + 1) % 20 == 0:
            logger.info(f"增量更新: {i + 1}/{len(stock_codes)}")

    return results


# ============================================================
# 分钟线 & 实时行情
# ============================================================

def download_minute(
    stock_code: str,
    date_str: str = "",
) -> pd.DataFrame:
    """下载单只股票1分钟K线"""
    return _pool.fetch_minute(stock_code, date_str)


def download_realtime(
    stock_codes: list[str],
) -> dict[str, dict]:
    """批量获取实时行情"""
    return _pool.batch_fetch_realtime(stock_codes)


# ============================================================
# 财务数据
# ============================================================

def download_financial(stock_code: str, force: bool = False) -> pd.DataFrame:
    """下载单只财务数据"""
    if not force:
        cached = _load_cache(stock_code, FINANCIAL_DIR)
        if cached is not None and not cached.empty:
            return cached

    logger.debug(f"下载财务: {stock_code}")
    errors = []

    # 源1: AKShare 同花顺
    try:
        import akshare as ak
        time.sleep(0.3)
        df = ak.stock_financial_abstract_ths(symbol=stock_code)
        if not df.empty:
            df = _normalize_financial(df, stock_code)
            if not df.empty:
                _cache.write_financial(stock_code, df)
                return df
    except Exception as e:
        errors.append(f"akshare-ths: {e}")

    # 源2: AKShare 东方财富
    try:
        import akshare as ak
        time.sleep(0.3)
        df = ak.stock_financial_analysis_indicator(symbol=stock_code)
        if not df.empty:
            df = _normalize_financial(df, stock_code)
            if not df.empty:
                _cache.write_financial(stock_code, df)
                return df
    except Exception as e:
        errors.append(f"akshare-em: {e}")

    # 源3: 东方财富直接HTTP（逃生舱）
    try:
        df = _download_financial_em_direct(stock_code)
        if not df.empty:
            _cache.write_financial(stock_code, df)
            return df
    except Exception as e:
        errors.append(f"em-direct: {e}")

    logger.error(f"财务下载失败 {stock_code}: {errors}")
    cached = _load_cache(stock_code, FINANCIAL_DIR)
    return cached if cached is not None else pd.DataFrame()


def _normalize_financial(df: pd.DataFrame, stock_code: str) -> pd.DataFrame:
    """统一财务数据格式"""
    col_map = {
        "报告日": "report_date", "报告期": "report_date",
        "净资产收益率": "roe", "净资产收益率(%)": "roe",
        "销售毛利率": "gross_margin", "销售毛利率(%)": "gross_margin",
        "净利润同比增长率": "profit_yoy", "净利润同比增长率(%)": "profit_yoy",
    }
    for old, new in col_map.items():
        if old in df.columns:
            df = df.rename(columns={old: new})

    keep = ["report_date"] + [c for c in ["roe", "gross_margin", "profit_yoy"] if c in df.columns]
    df = df[keep].copy()
    if "report_date" in df.columns:
        df["report_date"] = pd.to_datetime(df["report_date"])
        df = df.set_index("report_date").sort_index()
    return df


def _download_financial_em_direct(stock_code: str) -> pd.DataFrame:
    """东方财富直接HTTP获取财务数据（逃生舱）"""
    sess = EastMoneyDirectSource._session()
    market = "1" if stock_code.startswith(("6", "9")) else "0"
    resp = sess.get(
        "https://datacenter.eastmoney.com/securities/api/data/v1/get",
        params={
            "reportName": "RPT_LICO_FN_CPD",
            "columns": "SECURITY_CODE,NOTICE_DATE,REPORT_DATE,ROE_AVG,GROSS_PROFIT_RATIO,NETPROFIT_YOY",
            "filter": f'(SECURITY_CODE="{stock_code}")',
            "pageNumber": 1,
            "pageSize": 20,
            "sortTypes": -1,
            "sortColumns": "REPORT_DATE",
            "source": "HSF10",
            "client": "PC",
        },
        timeout=(5, 15),
    )
    data = resp.json()
    if not data.get("success"):
        return pd.DataFrame()
    records = data.get("result", {}).get("data", [])
    if not records:
        return pd.DataFrame()

    df = pd.DataFrame(records)
    col_map = {
        "REPORT_DATE": "report_date",
        "ROE_AVG": "roe",
        "GROSS_PROFIT_RATIO": "gross_margin",
        "NETPROFIT_YOY": "profit_yoy",
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    if "report_date" in df.columns:
        df["report_date"] = pd.to_datetime(df["report_date"])
        df = df.set_index("report_date").sort_index()
    for c in ["roe", "gross_margin", "profit_yoy"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def download_financial_batch(stock_codes: list[str]) -> dict[str, pd.DataFrame]:
    """批量下载财务"""
    results = {}
    total = len(stock_codes)
    for i, code in enumerate(stock_codes):
        df = download_financial(code)
        if not df.empty:
            results[code] = df
        if (i + 1) % 30 == 0:
            logger.info(f"财务进度: {i + 1}/{total}")
    return results


# ============================================================
# 指数日线
# ============================================================

def download_index_daily(
    index_code: str,
    start: str = START_DATE,
    end: str | None = END_DATE,
) -> pd.DataFrame:
    """下载指数日线"""
    cache = _load_cache(f"idx_{index_code}", DAILY_DIR)
    if cache is not None and not cache.empty:
        return cache

    logger.info(f"下载指数: {index_code}")
    end_str = end if end else "2026-12-31"

    # 源1: AKShare
    try:
        import akshare as ak
        time.sleep(0.3)
        df = ak.stock_zh_index_daily(symbol=f"sh{index_code}")
        if df.empty:
            df = ak.index_zh_a_hist(
                symbol=index_code, period="daily",
                start_date=start.replace("-", ""),
                end_date=end_str.replace("-", ""),
            )
        if not df.empty:
            df = _normalize_index(df)
            _save_cache(df, f"idx_{index_code}", DAILY_DIR)
            return df
    except Exception as e:
        logger.warning(f"akshare指数失败: {e}")

    # 源2: 东方财富直接HTTP
    try:
        df = _download_index_em_direct(index_code, start, end_str)
        if not df.empty:
            _save_cache(df, f"idx_{index_code}", DAILY_DIR)
            return df
    except Exception as e:
        logger.error(f"东财指数失败: {e}")

    return pd.DataFrame()


def _download_index_em_direct(index_code: str, start: str, end: str) -> pd.DataFrame:
    """东方财富直接HTTP获取指数K线"""
    sess = EastMoneyDirectSource._session()
    market = "1" if index_code.startswith("0") else "0"
    resp = sess.get(
        "https://push2his.eastmoney.com/api/qt/stock/kline/get",
        params={
            "secid": f"{market}.{index_code}",
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61",
            "klt": "101",
            "fqt": "0",
            "beg": start.replace("-", ""),
            "end": end.replace("-", ""),
            "lmt": "10000",
        },
        timeout=(5, 15),
    )
    data = resp.json()
    if data.get("data") is None or data["data"].get("klines") is None:
        return pd.DataFrame()
    klines = data["data"]["klines"]
    if not klines:
        return pd.DataFrame()
    rows = [line.split(",") for line in klines]
    df = pd.DataFrame(rows, columns=[
        "date", "open", "close", "high", "low", "_v", "_a", "_", "_", "_", "_"
    ])
    df = df[["date", "close"]]
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index("date").sort_index()


def _normalize_index(df: pd.DataFrame) -> pd.DataFrame:
    if df.index.name is None and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    close_col = next((c for c in df.columns if "close" in c.lower() or "收盘" in c), df.columns[-1])
    result = df[[close_col]].copy()
    result.columns = ["close"]
    result["close"] = pd.to_numeric(result["close"], errors="coerce")
    return result.sort_index()


# ============================================================
# 估值数据
# ============================================================

VALUATION_DIR = DATA_DIR / "valuation"

def download_valuation(stock_code: str, force: bool = False) -> pd.DataFrame:
    """下载单只估值数据（PE/PB/总市值）"""
    if not force:
        cached = _load_cache(stock_code, VALUATION_DIR)
        if cached is not None and not cached.empty:
            if "pe_ttm" in cached.columns and "pb" in cached.columns:
                return cached
            if "pe" in cached.columns:
                cached = cached.rename(columns={"pe": "pe_ttm"})

    result = pd.DataFrame()
    errors = []

    # 源1: AKShare 百度
    try:
        import akshare as ak
        for indicator, col_name in [
            ("市盈率(TTM)", "pe_ttm"),
            ("市净率", "pb"),
            ("总市值", "total_mv"),
        ]:
            time.sleep(0.15)
            df = ak.stock_zh_valuation_baidu(symbol=stock_code, indicator=indicator)
            if df is not None and not df.empty:
                df = df.rename(columns={"value": col_name})
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
                if result.empty:
                    result = df
                else:
                    result = result.join(df, how="outer")
    except Exception as e:
        errors.append(f"akshare: {e}")

    # 源2: 东方财富直接HTTP (用实时接口补PE/PB)
    if result.empty or "pe_ttm" not in result.columns:
        try:
            em = EastMoneyDirectSource()
            realtime = em._fetch_realtime_sequential([stock_code])
            if not realtime.empty:
                row = realtime.iloc[0]
                ts = pd.Timestamp.now()
                pe_row = pd.DataFrame({"pe_ttm": [row.get("pe_ttm")]}, index=[ts])
                pb_row = pd.DataFrame({"pb": [np.nan]}, index=[ts])
                result = pd.concat([result, pe_row, pb_row], axis=1) if not result.empty else pe_row
        except Exception as e:
            errors.append(f"em-direct: {e}")

    if not result.empty:
        result = result.sort_index()
        _save_cache(result, stock_code, VALUATION_DIR)
    else:
        logger.warning(f"估值下载失败 {stock_code}: {errors}")
        cached = _load_cache(stock_code, VALUATION_DIR)
        return cached if cached is not None else pd.DataFrame()
    return result


def download_valuation_batch(stock_codes: list[str]) -> dict[str, pd.DataFrame]:
    results = {}
    for i, code in enumerate(stock_codes):
        df = download_valuation(code)
        if not df.empty:
            results[code] = df
        if (i + 1) % 30 == 0:
            logger.info(f"估值进度: {i + 1}/{len(stock_codes)}")
    return results


# ============================================================
# 行业分类
# ============================================================

INDUSTRY_DIR = DATA_DIR / "industry"

def _get_industry_mapping_legacy(force: bool = False) -> dict[str, str]:
    """获取股票→申万行业映射"""
    cache_file = INDUSTRY_DIR / "industry_map.csv"
    if cache_file.exists() and not force:
        df = pd.read_csv(cache_file, dtype=str)
        df["stock_code"] = df["stock_code"].str.zfill(6)
        mapping = dict(zip(df["stock_code"], df["industry"]))
        if mapping:
            logger.info(f"行业分类缓存: {len(mapping)} 只, {len(set(mapping.values()))} 个行业")
            return mapping

    logger.info("下载申万行业分类...")
    try:
        import akshare as ak
        sw_info = ak.sw_index_first_info()
        sw_info["code"] = sw_info["行业代码"].str.replace(".SI", "", regex=False)

        mapping = {}
        for _, row in sw_info.iterrows():
            try:
                time.sleep(0.2)
                cons = ak.index_component_sw(symbol=row["code"])
                if cons is not None and not cons.empty:
                    for _, crow in cons.iterrows():
                        code = str(crow["证券代码"]).zfill(6)
                        mapping[code] = row["行业名称"]
            except Exception:
                continue

        if mapping:
            df = pd.DataFrame({"stock_code": list(mapping.keys()), "industry": list(mapping.values())})
            df.to_csv(cache_file, index=False, encoding="utf-8-sig")
            logger.info(f"行业分类: {len(mapping)} 只, {len(set(mapping.values()))} 个行业")
            return mapping
    except Exception as e:
        logger.warning(f"申万行业分类失败: {e}")

    # Fallback: 东方财富行业分类
    if cache_file.exists():
        df = pd.read_csv(cache_file, dtype=str)
        df["stock_code"] = df["stock_code"].str.zfill(6)
        return dict(zip(df["stock_code"], df["industry"]))
    logger.error("行业分类完全失败")
    return {}


# Production guard for industry mapping.
# Factory-style models depend on this map, so low-quality maps must be loud
# and optionally fail-fast in audit/production runs.
INDUSTRY_QUARANTINE_DIR = INDUSTRY_DIR / "quarantine"
STATIC_INDUSTRY_MAP = DATA_DIR / "static" / "industry_map_sw_l1_frozen.parquet"
MIN_PRODUCTION_INDUSTRIES = 25


def _normalize_industry_map_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "stock_code" not in out.columns or "industry" not in out.columns:
        raise ValueError("industry_map requires stock_code and industry columns")
    out["stock_code"] = out["stock_code"].astype(str).str.extract(r"(\d{6})", expand=False)
    out["industry"] = out["industry"].astype(str).str.strip()
    out = out.dropna(subset=["stock_code", "industry"])
    out = out[(out["stock_code"].str.len() == 6) & (out["industry"] != "")]
    return out.drop_duplicates("stock_code", keep="last")


def industry_map_quality(df: pd.DataFrame) -> dict:
    clean = _normalize_industry_map_df(df)
    payload = "\n".join(
        f"{r.stock_code},{r.industry}" for r in clean.sort_values("stock_code").itertuples()
    )
    return {
        "total_tickers": int(clean["stock_code"].nunique()),
        "industry_count": int(clean["industry"].nunique()),
        "per_industry_count": clean["industry"].value_counts().sort_index().to_dict(),
        "stock_code_examples": clean["stock_code"].head(10).tolist(),
        "map_hash": hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16],
    }


def _quarantine_industry_map(df: pd.DataFrame, reason: str) -> None:
    INDUSTRY_QUARANTINE_DIR.mkdir(parents=True, exist_ok=True)
    ts = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    clean = _normalize_industry_map_df(df)
    csv_path = INDUSTRY_QUARANTINE_DIR / f"industry_map_{ts}.csv"
    json_path = INDUSTRY_QUARANTINE_DIR / f"industry_map_{ts}.json"
    clean.to_csv(csv_path, index=False, encoding="utf-8-sig")
    meta = industry_map_quality(clean)
    meta["reason"] = reason
    json_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.warning(f"Industry map quarantined: {csv_path} ({reason})")


def get_industry_mapping(force: bool = False, strict: bool | None = None) -> dict[str, str]:
    if strict is None:
        strict = os.environ.get("STRICT_INDUSTRY_MAP", "").lower() in {"1", "true", "yes"}

    if strict and STATIC_INDUSTRY_MAP.exists() and not force:
        frozen = _normalize_industry_map_df(pd.read_parquet(STATIC_INDUSTRY_MAP))
        q = industry_map_quality(frozen)
        if q["industry_count"] < MIN_PRODUCTION_INDUSTRIES:
            raise RuntimeError(
                f"frozen industry map failed quality gate: "
                f"{q['total_tickers']} stocks / {q['industry_count']} industries"
            )
        logger.info(
            f"Frozen industry map: {q['total_tickers']} stocks, "
            f"{q['industry_count']} industries, hash={q['map_hash']}"
        )
        return dict(zip(frozen["stock_code"], frozen["industry"]))

    cache_file = INDUSTRY_DIR / "industry_map.csv"
    before = None
    if cache_file.exists():
        before = _normalize_industry_map_df(pd.read_csv(cache_file, dtype=str))

    mapping = _get_industry_mapping_legacy(force=force)
    if not mapping:
        if strict:
            raise RuntimeError("industry map unavailable")
        return mapping

    current = pd.DataFrame({"stock_code": list(mapping.keys()), "industry": list(mapping.values())})
    quality = industry_map_quality(current)
    if quality["industry_count"] < MIN_PRODUCTION_INDUSTRIES:
        msg = (
            f"Low-quality industry map: {quality['total_tickers']} stocks / "
            f"{quality['industry_count']} industries, hash={quality['map_hash']}"
        )
        logger.error(msg)
        if force:
            _quarantine_industry_map(current, msg)
            if before is not None:
                before.to_csv(cache_file, index=False, encoding="utf-8-sig")
                logger.error("Restored previous industry_map.csv after failed force refresh")
                mapping = dict(zip(before["stock_code"], before["industry"]))
        if strict:
            raise RuntimeError(msg)

    logger.info(
        f"Industry map final: {quality['total_tickers']} stocks, "
        f"{quality['industry_count']} industries, hash={quality['map_hash']}"
    )
    return mapping
