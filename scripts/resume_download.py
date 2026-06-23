#!/usr/bin/env python3
"""断点续传 + 超时跳过：把剩余股票全部下完"""
import sys, os, time
sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent.parent))

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
import pandas as pd
from loguru import logger

from src.data_fetcher import download_daily, download_financial, _load_cache, _save_cache
from src.config import DAILY_DIR, FINANCIAL_DIR, POOL_DIR, INDEX_CODE

logger.add("resume_download.log", rotation="5 MB")

TIMEOUT = 25  # 单只股票超时秒数


def download_one_with_timeout(code: str) -> bool:
    """下载单只股票，超时则跳过。返回 True=成功"""
    ex = ThreadPoolExecutor(max_workers=1)
    try:
        future = ex.submit(download_daily, code, **{"force": True})
        try:
            daily = future.result(timeout=TIMEOUT)
            if daily is not None and not daily.empty:
                _save_cache(daily, code, DAILY_DIR)
                return True
        except (FuturesTimeout, Exception):
            logger.warning(f"日线超时/失败: {code}")
            return False
    finally:
        ex.shutdown(wait=False)  # 不等待卡住的线程
    return False


def main():
    # 加载成份股列表
    constituents = _load_cache(INDEX_CODE, POOL_DIR)
    if constituents is None:
        logger.error("无成份股数据")
        return
    if "stock_code" in constituents.columns:
        constituents["stock_code"] = constituents["stock_code"].astype(str).str.zfill(6)
    all_codes = constituents["stock_code"].tolist()

    # 统计已有
    existing_daily = set(f.replace(".csv", "") for f in os.listdir(DAILY_DIR) if f.endswith(".csv"))
    missing = [c for c in all_codes if c not in existing_daily]

    logger.info(f"总计: {len(all_codes)} 已有: {len(existing_daily)} 待下载: {len(missing)}")

    if not missing:
        logger.info("日线全部下载完成!")
        return

    # 分批下载
    failed = []
    for i, code in enumerate(missing):
        if (i + 1) % 20 == 0:
            logger.info(f"进度: {i+1}/{len(missing)} (失败: {len(failed)})")

        ok = download_one_with_timeout(code)
        if not ok:
            failed.append(code)

        # 动态间隔：每10只休息2秒
        if (i + 1) % 10 == 0:
            time.sleep(2.0)
        else:
            time.sleep(0.4)

    # 重试失败股票(再试1轮)
    if failed:
        logger.info(f"首轮失败 {len(failed)} 只，重试...")
        still_failed = []
        for code in failed:
            time.sleep(2.0)
            ok = download_one_with_timeout(code)
            if not ok:
                still_failed.append(code)
        logger.info(f"最终失败: {len(still_failed)} 只: {still_failed}")

    # 下载财务数据
    existing_daily = set(f.replace(".csv", "") for f in os.listdir(DAILY_DIR) if f.endswith(".csv"))
    existing_fin = set(f.replace(".csv", "") for f in os.listdir(FINANCIAL_DIR) if f.endswith(".csv"))
    need_fin = existing_daily - existing_fin

    logger.info(f"财务数据待补: {len(need_fin)} 只")
    for i, code in enumerate(sorted(need_fin)):
        try:
            download_financial(code, force=True)
        except Exception:
            pass
        if (i+1) % 50 == 0:
            fin_now = len([f for f in os.listdir(FINANCIAL_DIR) if f.endswith(".csv")])
            logger.info(f"财务进度: {i+1}/{len(need_fin)}, 已有: {fin_now}")
        time.sleep(0.3)

    daily_final = len([f for f in os.listdir(DAILY_DIR) if f.endswith(".csv")])
    fin_final = len([f for f in os.listdir(FINANCIAL_DIR) if f.endswith(".csv")])
    logger.info(f"完成! 日线: {daily_final}, 财务: {fin_final}")


if __name__ == "__main__":
    main()
