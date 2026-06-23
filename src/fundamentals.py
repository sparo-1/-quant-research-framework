"""
基本面数据模块 — 财务数据加载/清洗/PIT处理/因子计算
"""
import re
import numpy as np
import pandas as pd
from loguru import logger

from src.config import FINANCIAL_DIR, DATA_DIR
from src.data_fetcher import _load_cache

VALUATION_DIR = DATA_DIR / "valuation"


def clean_financial_value(val) -> float | None:
    """清洗单个值: 'False'→NaN, '50.23%'→50.23, 数值不变"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return None
    if isinstance(val, (int, float, np.floating, np.integer)):
        return float(val)
    s = str(val).strip()
    if s.lower() in ("false", "none", "", "nan"):
        return None
    # 去掉百分号
    has_pct = s.endswith("%")
    if has_pct:
        s = s[:-1].strip()
    try:
        v = float(s)
        return v
    except (ValueError, TypeError):
        return None


def load_financial_data(stock_codes: list[str]) -> dict[str, pd.DataFrame]:
    """加载财务数据，清洗 roe/gross_margin/profit_yoy 列"""
    result = {}
    n_missing = 0
    for code in stock_codes:
        df = _load_cache(code, FINANCIAL_DIR)
        if df is None or df.empty:
            n_missing += 1
            continue
        for col in ["roe", "gross_margin", "profit_yoy"]:
            if col in df.columns:
                df[col] = df[col].apply(clean_financial_value)
        result[code] = df
    logger.info(f"财务数据: {len(result)} 只 (缺 {n_missing})")
    return result


def load_valuation_data(stock_codes: list[str]) -> dict[str, pd.DataFrame]:
    """加载估值数据 (pe_ttm, pb, total_mv)，日频"""
    result = {}
    n_missing = 0
    for code in stock_codes:
        df = _load_cache(code, VALUATION_DIR)
        if df is None or df.empty:
            n_missing += 1
            continue
        for col in ["pe_ttm", "pb", "total_mv"]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        result[code] = df
    logger.info(f"估值数据: {len(result)} 只 (缺 {n_missing})")
    return result


def _disclosure_date(report_date: pd.Timestamp) -> pd.Timestamp:
    """报告期 → 法定披露截止日 (PIT 无未来信息)"""
    y, m = report_date.year, report_date.month
    if m == 3:
        return pd.Timestamp(year=y, month=4, day=30)
    if m == 6:
        return pd.Timestamp(year=y, month=8, day=31)
    if m == 9:
        return pd.Timestamp(year=y, month=10, day=31)
    if m == 12:
        return pd.Timestamp(year=y + 1, month=4, day=30)
    return report_date


def build_pit_financials(
    financial_data: dict[str, pd.DataFrame],
    dates: list[pd.Timestamp],
    stock_codes: list[str],
) -> dict[str, pd.DataFrame]:
    """
    季度财务 → 日频 PIT DataFrame (date × stock_code)
    每个日期只能用已披露的最新报告期数据，向前填充，无 look-ahead
    """
    date_idx = pd.DatetimeIndex(sorted(dates))
    metrics = ["roe", "gross_margin", "profit_yoy"]
    panels = {m: pd.DataFrame(index=date_idx, columns=sorted(stock_codes), dtype=float) for m in metrics}

    for code in stock_codes:
        if code not in financial_data:
            continue
        fin = financial_data[code]
        if fin.empty:
            continue

        # 计算披露日: report_date → disclosure_date
        disc_dates = fin.index.map(_disclosure_date)

        for metric in metrics:
            if metric not in fin.columns:
                continue
            # Series indexed by disclosure_date
            s = pd.Series(fin[metric].values, index=disc_dates, dtype=float)
            s = s.dropna()
            if s.empty:
                continue
            # 同一天可能有多份报告披露 → groupby last
            s = s.groupby(s.index).last()
            s = s.sort_index()
            # reindex 到每个日历日 + ffill
            daily = s.reindex(date_idx, method="ffill")
            panels[metric].loc[:, code] = daily

    total_stocks = sum(1 for c in stock_codes if c in financial_data)
    logger.info(f"PIT 日频面板: {len(metrics)} 指标 × {len(date_idx)} 天 × ~{total_stocks} 只")
    return panels


def compute_fundamental_factors(
    valuation_data: dict[str, pd.DataFrame],
    pit_financials: dict[str, pd.DataFrame],
    dates: list[pd.Timestamp],
    stock_codes: list[str],
) -> dict[str, pd.DataFrame]:
    """
    计算 5 个基本面原始因子 (date × stock_code):
      ep_raw, bp_raw, roe_raw, gross_margin_raw, profit_yoy_raw
    """
    date_idx = pd.DatetimeIndex(sorted(dates))
    codes_sorted = sorted(stock_codes)
    eps = 1e-12

    ep_panel = pd.DataFrame(index=date_idx, columns=codes_sorted, dtype=float)
    bp_panel = pd.DataFrame(index=date_idx, columns=codes_sorted, dtype=float)

    for code in codes_sorted:
        if code not in valuation_data:
            continue
        vdf = valuation_data[code]
        if vdf.empty or "pe_ttm" not in vdf.columns or "pb" not in vdf.columns:
            continue
        common = vdf.index.intersection(date_idx)
        if len(common) == 0:
            continue

        pe = pd.to_numeric(vdf.loc[common, "pe_ttm"], errors="coerce")
        pb = pd.to_numeric(vdf.loc[common, "pb"], errors="coerce")

        # EP: earnings yield, PE 为负时 EP 为负（自然惩罚亏损企业）
        ep = (1.0 / pe).replace([np.inf, -np.inf], np.nan)
        ep_panel.loc[common, code] = ep

        # BP: book-to-price
        bp = (1.0 / pb).replace([np.inf, -np.inf], np.nan)
        bp_panel.loc[common, code] = bp

    logger.info(f"基本面因子: EP/BP 覆盖 {ep_panel.notna().sum(axis=1).iloc[-1] if len(ep_panel) > 0 else 0} 只 (末天)")

    return {
        "ep_raw": ep_panel,
        "bp_raw": bp_panel,
        "roe_raw": pit_financials.get("roe", pd.DataFrame(index=date_idx, columns=codes_sorted)),
        "gross_margin_raw": pit_financials.get("gross_margin", pd.DataFrame(index=date_idx, columns=codes_sorted)),
        "profit_yoy_raw": pit_financials.get("profit_yoy", pd.DataFrame(index=date_idx, columns=codes_sorted)),
    }
