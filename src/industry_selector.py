"""
行业赛道筛选模块 — 行业动量选赛道 + 个股因子精选
"""

import pandas as pd
import numpy as np
from loguru import logger

from src.data_fetcher import get_industry_mapping


def precompute_industry_momentum(
    daily_data: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
    window: int = 20,
) -> pd.DataFrame:
    """
    预计算所有日期的行业动量，返回 DataFrame(index=date, columns=industry)

    大幅加速：只遍历一次 800 只股票，按行业分组聚合
    """
    n_dates = len(dates)
    all_industries = sorted(set(industry_map.values()))
    result = pd.DataFrame(index=pd.DatetimeIndex(dates), columns=all_industries, dtype=float)

    # 按行业分组股票
    ind_stocks = {}  # industry → [codes]
    for code in daily_data:
        ind = industry_map.get(code)
        if ind:
            ind_stocks.setdefault(ind, []).append(code)

    # 对每个行业，计算每日等权收益
    for ind, codes in ind_stocks.items():
        # 收集所有股票的日收益序列
        rets_list = []
        for code in codes:
            if code not in daily_data:
                continue
            df = daily_data[code]
            if "close" not in df.columns:
                continue
            s = df["close"].reindex(dates).pct_change(fill_method=None)
            rets_list.append(s)

        if not rets_list:
            continue

        # 等权平均日收益
        ind_daily_ret = pd.concat(rets_list, axis=1).mean(axis=1)

        # 滚动 window 日累计收益
        ind_mom = ind_daily_ret.rolling(window, min_periods=window // 2).apply(
            lambda x: np.prod(1 + x) - 1
        )
        result[ind] = ind_mom

    return result


def get_top_industries_cached(
    ind_momentum: pd.DataFrame,
    date: pd.Timestamp,
    top_k: int = 5,
    ind_fundamentals: dict[str, pd.DataFrame] | None = None,
) -> set[str]:
    """从预计算的动量表中取当日TopK行业，可选基本面过滤"""
    if ind_momentum.empty or date not in ind_momentum.index:
        return set()
    row = ind_momentum.loc[date].dropna().sort_values(ascending=False)
    if row.empty:
        return set()

    # 基本面过滤：排除 ROE<0 或 利润增速<0 的行业
    if ind_fundamentals:
        if "roe" in ind_fundamentals and date in ind_fundamentals["roe"].index:
            roe_row = ind_fundamentals["roe"].loc[date]
            bad_roe = set(roe_row[roe_row < 0].index)
        else:
            bad_roe = set()

        if "profit_yoy" in ind_fundamentals and date in ind_fundamentals["profit_yoy"].index:
            profit_row = ind_fundamentals["profit_yoy"].loc[date]
            bad_profit = set(profit_row[profit_row < 0].index)
        else:
            bad_profit = set()

        blacklist = bad_roe | bad_profit
        if blacklist:
            row = row.drop([i for i in blacklist if i in row.index], errors="ignore")
            if row.empty:
                return set()

    return set(row.head(top_k).index)


def precompute_industry_fundamentals(
    pit_financials: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    stock_codes: list[str],
) -> dict[str, pd.DataFrame]:
    """
    按行业聚合财务指标（等权中位数），返回 dict of DataFrame(date × industry)
    """
    ind_stocks = {}
    for code in stock_codes:
        ind = industry_map.get(code)
        if ind:
            ind_stocks.setdefault(ind, []).append(code)

    result = {}
    for metric in ["roe", "profit_yoy"]:
        if metric not in pit_financials:
            continue
        panel = pit_financials[metric]  # date × stock_code
        ind_panel = pd.DataFrame(index=panel.index, dtype=float)

        for ind, codes in ind_stocks.items():
            cols = [c for c in codes if c in panel.columns]
            if not cols:
                continue
            # 等权中位数
            sub = panel[cols]
            ind_panel[ind] = sub.median(axis=1, skipna=True)

        result[metric] = ind_panel

    logger.info(f"行业基本面聚合完成: {list(result.keys())} × {len(ind_stocks)} 个行业")
    return result


def filter_stocks_by_industry(
    stock_codes: list[str],
    industry_map: dict[str, str],
    allowed_industries: set[str],
) -> set[str]:
    if not allowed_industries:
        return set(stock_codes)
    return {code for code in stock_codes if industry_map.get(code) in allowed_industries}


def get_industry_for_code(code: str, industry_map: dict[str, str]) -> str:
    return industry_map.get(code, "未知")


def compute_three_layer_momentum(
    daily_data: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
    top_k: int = 10,
) -> dict:
    """
    三层行业轮动: 90d 战略主线 / 20d 最强分支 / 5d 情绪扩散

    Returns:
        {
            "date": "YYYY-MM-DD",
            "strategic_90d": [(industry, score), ...],   # 长周期主线方向
            "tactical_20d": [(industry, score), ...],    # 中周期最强分支
            "sentiment_5d": [(industry, score), ...],    # 短周期情绪扩散
            "rising_stars": [industry, ...],             # 中短期上升但长期未热
            "fading": [industry, ...],                   # 中长期下降
        }
    """
    if not dates:
        return {}

    latest = dates[-1]
    windows = {"strategic_90d": 90, "tactical_20d": 20, "sentiment_5d": 5}
    layers = {}

    for name, window in windows.items():
        mom = precompute_industry_momentum(daily_data, industry_map, dates, window=window)
        if mom.empty or latest not in mom.index:
            layers[name] = []
            continue
        row = mom.loc[latest].dropna().sort_values(ascending=False)
        layers[name] = [(ind, round(score, 4)) for ind, score in row.head(top_k).items()]

    # 交叉分析
    long_set = {ind for ind, _ in layers.get("strategic_90d", [])[:5]}
    mid_set = {ind for ind, _ in layers.get("tactical_20d", [])[:5]}
    short_set = {ind for ind, _ in layers.get("sentiment_5d", [])[:5]}

    rising_stars = list((mid_set | short_set) - long_set)  # 中短期热但长期不热
    fading = list(long_set - mid_set - short_set)           # 长期在但中短期掉队

    return {
        "date": latest.strftime("%Y-%m-%d"),
        "strategic_90d": layers["strategic_90d"],
        "tactical_20d": layers["tactical_20d"],
        "sentiment_5d": layers["sentiment_5d"],
        "rising_stars": rising_stars,
        "fading": fading,
        "interpretation": _interpret_layers(layers, rising_stars, fading),
    }


def _interpret_layers(layers: dict, rising: list, fading: list) -> str:
    """解析三层轮动的含义"""
    parts = []
    s90 = [ind for ind, _ in layers.get("strategic_90d", [])[:3]]
    t20 = [ind for ind, _ in layers.get("tactical_20d", [])[:3]]
    s5 = [ind for ind, _ in layers.get("sentiment_5d", [])[:3]]

    # 三层是否对齐
    overlap = set(s90[:3]) & set(t20[:3]) & set(s5[:3])
    if len(overlap) >= 2:
        parts.append("三层共振: 长中短期方向一致，主线牢固")
    elif len(overlap) == 1:
        parts.append("部分共振: 主线仍在但分支轮动活跃")
    else:
        parts.append("方向分散: 长期主线与短期情绪脱节，可能正在切换")

    if rising:
        parts.append(f"新崛起: {', '.join(rising[:3])}")
    if fading:
        parts.append(f"在消退: {', '.join(fading[:3])}")

    return " | ".join(parts)
