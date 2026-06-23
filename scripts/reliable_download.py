#!/usr/bin/env python3
"""
可靠下载 — 只用东财直连, 2秒间隔, 专下焦点行业
160只约6分钟
"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.data_fetcher import get_index_constituents, get_industry_mapping
from src.data_sources import EastMoneyDirectSource
from src.cache_manager import CacheManager
from src.config import DATA_DIR

logger.add(sys.stderr, level="INFO")

src = EastMoneyDirectSource()
cache = CacheManager(DATA_DIR)
constituents = get_index_constituents('000906')
all_codes = constituents['stock_code'].astype(str).str.zfill(6).tolist()
industry_map = get_industry_mapping()

# 焦点行业
target_inds = ['电子','计算机','通信','机械设备','电力设备','汽车','社会服务','石油石化','商贸零售']
target_codes = [c for c in all_codes if industry_map.get(c) in target_inds]
logger.info(f"Target: {len(target_codes)} stocks in {target_inds}")

ok, fail, skipped = 0, 0, 0
for i, code in enumerate(target_codes):
    # 跳过已有真数据的
    existing = cache.read_daily(code)
    if existing is not None and len(existing) > 50:
        skipped += 1
        if (i+1) % 50 == 0:
            logger.info(f"Progress: {i+1}/{len(target_codes)} (ok={ok}, skip={skipped}, fail={fail})")
        continue

    try:
        df = src.fetch_daily(code, '2024-09-01', '2026-05-15')
        if not df.empty and len(df) > 50:
            cache.write_daily(code, df)
            ok += 1
        else:
            fail += 1
    except Exception as e:
        fail += 1

    if (i+1) % 20 == 0:
        logger.info(f"Progress: {i+1}/{len(target_codes)} (ok={ok}, skip={skipped}, fail={fail})")
    time.sleep(2)  # crucial: avoid rate limit

logger.info(f"DONE: ok={ok}, skip={skipped}, fail={fail}")

# Verify
test = cache.read_daily('688008')
if test is not None:
    c = test['close'].tail(3).round(2).tolist()
    logger.info(f"Verify 688008: {c}")
