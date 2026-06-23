#!/usr/bin/env python3
"""
一键下载历史数据：中证800成分股 + 日线行情 + 财务数据
首次运行需要较长时间（约800只股票），后续本地缓存秒级加载

用法：python scripts/download_data.py
"""

import sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from loguru import logger
from src.data_fetcher import (
    get_index_constituents,
    download_daily_batch,
    download_financial_batch,
    download_index_daily,
)
from src.config import INDEX_CODE, BENCHMARK_CODE

logger.add("download.log", rotation="10 MB")


def main():
    logger.info("=" * 50)
    logger.info("开始下载历史数据")

    # 1. 获取成分股名单
    logger.info("[1/4] 获取成分股名单...")
    constituents = get_index_constituents(INDEX_CODE)
    stock_codes = constituents["stock_code"].tolist()
    logger.info(f"共 {len(stock_codes)} 只成分股")

    # 2. 下载日线行情
    logger.info("[2/4] 下载日线行情（耗时较长）...")
    daily_data = download_daily_batch(stock_codes)
    logger.info(f"日线下载完成，有效股票 {len(daily_data)} 只")

    # 3. 下载财务数据
    logger.info("[3/4] 下载财务数据...")
    fin_data = download_financial_batch(stock_codes)
    logger.info(f"财务下载完成，有效股票 {len(fin_data)} 只")

    # 4. 下载基准指数
    logger.info("[4/4] 下载基准指数...")
    download_index_daily(BENCHMARK_CODE)
    # 也下载中证800指数本身
    try:
        download_index_daily(INDEX_CODE)
    except Exception:
        pass  # 中证800指数代码可能不同，忽略

    logger.info("全部数据下载完成！")
    logger.info(f"日线数据: {len(daily_data)} 只股票")
    logger.info(f"财务数据: {len(fin_data)} 只股票")


if __name__ == "__main__":
    main()
