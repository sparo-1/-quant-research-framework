#!/usr/bin/env python3
"""
每日选股信号 v2 — 统一因子引擎（支持策略 A/B/C/D）
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from loguru import logger

from src.config import (
    DAILY_DIR, POOL_DIR, INDEX_CODE, TOP_N, FACTOR_WEIGHTS,
    MIN_DAILY_AMOUNT, EXCLUDE_LIMIT,
)
from src.data_fetcher import _load_cache
from src.factor_calculator import compute_all_factors_timeseries
from src.backtest import _get_limit_stocks
from src.reporter import generate_signal_report


def main():
    logger.info("=" * 50)
    logger.info(f"生成每日选股信号 (因子数: {len(FACTOR_WEIGHTS)})")

    # 加载
    constituents = _load_cache(INDEX_CODE, POOL_DIR)
    if constituents is not None and "stock_code" in constituents.columns:
        constituents["stock_code"] = constituents["stock_code"].astype(str).str.zfill(6)
    if constituents is None:
        logger.error("无成分股数据")
        return
    codes = constituents["stock_code"].tolist()
    stock_info = dict(zip(constituents["stock_code"], constituents["stock_name"]))

    daily_data = {}
    for code in codes:
        df = _load_cache(code, DAILY_DIR)
        if df is not None and not df.empty:
            daily_data[code] = df
    logger.info(f"有效日线: {len(daily_data)} 只")

    # 获取日期范围：最近30天足够计算所有因子
    all_dates = sorted(set().union(*[set(d.index) for d in daily_data.values()]))
    use_dates = all_dates[-90:]  # 用90天确保MA60等长窗口因子有足够数据
    latest = use_dates[-1]
    logger.info(f"最新交易日: {latest.date()}，计算范围: {use_dates[0].date()} → {latest.date()}")

    # 用统一因子引擎计算
    factor_scores = compute_all_factors_timeseries(
        daily_data=daily_data,
        stock_info=stock_info,
        dates=use_dates,
        factor_weights=FACTOR_WEIGHTS,
    )

    if factor_scores.empty:
        logger.error("因子计算无结果")
        return

    # 取最新一天截面
    if latest not in factor_scores.index:
        # 取最近可用日期
        available = sorted(factor_scores.index.get_level_values("date").unique())
        latest = available[-1]
        logger.info(f"使用最近可用日期: {latest.date()}")

    cross = factor_scores.loc[latest].copy()

    # 过滤涨跌停
    if EXCLUDE_LIMIT:
        limit_set = _get_limit_stocks(daily_data, latest)
        cross = cross[~cross.index.isin(limit_set)]

    # 过滤成交额
    if "avg_amount_20d" in cross.columns:
        cross = cross[cross["avg_amount_20d"] >= MIN_DAILY_AMOUNT]

    cross = cross.sort_values("score", ascending=False)

    logger.info(f"有效股票: {len(cross)}")
    logger.info(f"Top {TOP_N}:")

    top_n = min(TOP_N, len(cross))
    result = cross.head(top_n)
    for code, row in result.iterrows():
        logger.info(f"  {code} {row.get('stock_name', '')}: {row['score']:.3f}")

    report_path = generate_signal_report(cross)
    logger.info(f"报告: {report_path}")
    return report_path


if __name__ == "__main__":
    main()
