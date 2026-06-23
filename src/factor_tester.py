"""
因子检验模块 — IC分析、分层回测、相关性矩阵
"""

import numpy as np
import pandas as pd
from loguru import logger

from src.factor_calculator import cross_section_zscore


def compute_ic_series(
    factor_scores: pd.DataFrame,
    forward_returns: pd.DataFrame,
    factor_cols: list[str] | None = None,
) -> pd.DataFrame:
    """
    计算各因子的 Rank IC 时间序列
    IC = corr(factor_value[t], forward_return[t→t+1])

    参数:
        factor_scores: MultiIndex(date, stock_code)，含各因子的 z-score 列
        forward_returns: DataFrame(date × stock_code)，未来 1 期收益率
        factor_cols: 要检验的因子列名，默认所有 _z 结尾的列

    返回:
        DataFrame(date × factor)，值为 Rank IC
    """
    if factor_cols is None:
        factor_cols = [c for c in factor_scores.columns if c.endswith("_z")]

    dates = sorted(factor_scores.index.get_level_values("date").unique())
    records = []

    for today in dates:
        if today not in factor_scores.index:
            continue

        # 前向收益：forward_returns.loc[today] 已含 today→下期 的收益
        if today not in forward_returns.index:
            continue

        cross = factor_scores.loc[today]
        fwd_ret = forward_returns.loc[today]

        ic_row = {"date": today}
        for col in factor_cols:
            if col not in cross.columns:
                ic_row[col] = np.nan
                continue
            factor_vals = cross[col]
            common = factor_vals.index.intersection(fwd_ret.index)
            if len(common) < 10:
                ic_row[col] = np.nan
                continue
            # Spearman Rank IC
            ic = factor_vals[common].rank().corr(fwd_ret[common].rank())
            ic_row[col] = ic
        records.append(ic_row)

    if not records:
        return pd.DataFrame()

    result = pd.DataFrame(records).set_index("date")
    return result


def ic_summary(ic_df: pd.DataFrame) -> pd.DataFrame:
    """总结 IC 表现：均值、IC_IR、胜率、|IC|>0.02 比例"""
    if ic_df.empty:
        return pd.DataFrame()

    summary = {}
    for col in ic_df.columns:
        ic = ic_df[col].dropna()
        if ic.empty:
            continue
        ic_mean = ic.mean()
        ic_ir = ic_mean / ic.std() if ic.std() > 0 else 0
        ic_win = (ic > 0).sum() / len(ic)
        ic_significant = (ic.abs() > 0.02).sum() / len(ic)

        factor_name = col.replace("_z", "")
        summary[factor_name] = {
            "IC均值": f"{ic_mean:.4f}",
            "IC_IR": f"{ic_ir:.3f}",
            "IC胜率": f"{ic_win:.2%}",
            "|IC|>2%比例": f"{ic_significant:.2%}",
        }
    return pd.DataFrame(summary).T


def quantile_returns(
    factor_scores: pd.DataFrame,
    forward_returns: pd.DataFrame,
    factor_col: str,
    n_groups: int = 5,
) -> pd.DataFrame:
    """
    分层回测：按因子值分 N 组，计算每组平均收益
    用于验证因子单调性
    """
    dates = sorted(factor_scores.index.get_level_values("date").unique())
    group_returns = {f"Q{i+1}": [] for i in range(n_groups)}
    group_returns["date"] = []

    for today in dates:
        fwd_dates = [d for d in forward_returns.index if d > today]
        if not fwd_dates:
            continue
        next_date = fwd_dates[0]

        cross = factor_scores.loc[today]
        if factor_col not in cross.columns:
            continue
        fwd_ret = forward_returns.loc[next_date]

        vals = cross[factor_col].dropna()
        common = vals.index.intersection(fwd_ret.index)
        if len(common) < n_groups * 3:
            continue

        labels = [f"Q{i+1}" for i in range(n_groups)]
        try:
            groups = pd.qcut(vals[common].rank(method="first"), n_groups, labels=labels)
        except ValueError:
            continue

        group_returns["date"].append(today)
        for label in labels:
            stocks = groups[groups == label].index
            avg_ret = fwd_ret[stocks].mean()
            group_returns[label].append(avg_ret)

    if not group_returns["date"]:
        return pd.DataFrame()

    result = pd.DataFrame(group_returns).set_index("date")
    result["Q5-Q1"] = result["Q5"] - result["Q1"]  # 多空收益差
    return result


def factor_correlation(factor_scores: pd.DataFrame) -> pd.DataFrame:
    """计算因子之间的截面平均相关性"""
    z_cols = [c for c in factor_scores.columns if c.endswith("_z")]
    if len(z_cols) < 2:
        return pd.DataFrame()

    corr_dfs = []
    for date in factor_scores.index.get_level_values("date").unique()[:50]:  # 取前50天足够
        cross = factor_scores.loc[date]
        avail = [c for c in z_cols if c in cross.columns]
        if len(avail) < 2:
            continue
        corr_dfs.append(cross[avail].corr())

    if not corr_dfs:
        return pd.DataFrame()

    avg_corr = sum(corr_dfs) / len(corr_dfs)
    # 简化列名
    avg_corr.index = [c.replace("_z", "") for c in avg_corr.index]
    avg_corr.columns = [c.replace("_z", "") for c in avg_corr.columns]
    return avg_corr
