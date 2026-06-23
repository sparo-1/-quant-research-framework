#!/usr/bin/env python3
"""
数据下载 — akshare源 (新浪接口), 保守间隔防封
312只约25-30分钟
"""
import sys, time, random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.data_sources import AKShareSource
from src.data_fetcher import get_index_constituents, get_industry_mapping
from src.cache_manager import CacheManager
from src.config import DATA_DIR

logger.add(sys.stderr, level="INFO")

src = AKShareSource()
cache = CacheManager(DATA_DIR)
constituents = get_index_constituents('000906')
all_codes = constituents['stock_code'].astype(str).str.zfill(6).tolist()
industry_map = get_industry_mapping()

# 全部中证500成分股 (31个行业)
target_codes = all_codes
logger.info(f"Target: {len(target_codes)} stocks (all 中证500)")

ok, fail, skipped = 0, 0, 0
for i, code in enumerate(target_codes):
    # 跳过已有数据的
    existing = cache.read_daily(code)
    if existing is not None and len(existing) > 50:
        skipped += 1
        if (i + 1) % 50 == 0:
            logger.info(f"Progress: {i+1}/{len(target_codes)} (ok={ok}, skip={skipped}, fail={fail})")
        continue

    try:
        df = src.fetch_daily(code, '2024-09-01', '2026-05-15')
        if not df.empty and len(df) > 50:
            cache.write_daily(code, df)
            ok += 1
        else:
            fail += 1
            if not df.empty:
                logger.debug(f"{code}: too few rows ({len(df)})")
    except Exception as e:
        fail += 1
        logger.debug(f"{code}: {type(e).__name__}: {e}")

    if (i + 1) % 20 == 0:
        logger.info(f"Progress: {i+1}/{len(target_codes)} (ok={ok}, skip={skipped}, fail={fail})")

    # 保守间隔: 4-6秒随机，防止被封
    time.sleep(random.uniform(4.0, 6.0))

logger.info(f"DONE: ok={ok}, skip={skipped}, fail={fail}")

# 验证
for test_code in ['000009', '688008', '600519']:
    test = cache.read_daily(test_code)
    if test is not None and not test.empty:
        c = test['close'].tail(3).round(2).tolist()
        logger.info(f"Verify {test_code}: last 3 close = {c}")
    else:
        logger.warning(f"Verify {test_code}: NO DATA")
