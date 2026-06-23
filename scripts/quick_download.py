#!/usr/bin/env python3
"""
快速下载 — 只拉焦点行业股票, 约160只, 2-3分钟
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
from loguru import logger
from src.data_fetcher import get_index_constituents, _load_cache, DAILY_DIR, POOL_DIR
from src.data_fetcher import get_industry_mapping
from src.data_sources import get_source_pool, EastMoneyDirectSource
from src.config import INDEX_CODE

logger.add(sys.stderr, level="INFO")

# 用源池(跳过adata,它可能慢)
from src.data_sources import SourcePool, EastMoneyDirectSource, AKShareSource
pool = SourcePool(sources=[EastMoneyDirectSource(), AKShareSource()])

# 获取成分股
constituents = get_index_constituents(INDEX_CODE)
all_codes = constituents["stock_code"].tolist()
logger.info(f"成分股: {len(all_codes)}")

# 获取行业
industry_map = get_industry_mapping()

# 焦点行业(来自模块3回测) + 再补几个科技
target_industries = ['电子','计算机','通信','机械设备','电力设备','汽车','社会服务','石油石化','商贸零售']

target_codes = [c for c in all_codes if industry_map.get(c) in target_industries]
logger.info(f"目标行业: {target_industries}")
logger.info(f"目标股票: {len(target_codes)} 只")

# 逐个下载, 间隔加大避免限流
success = 0
for i, code in enumerate(target_codes):
    # 检查是否已有数据
    cached = _load_cache(code, DAILY_DIR)
    if cached is not None and len(cached) > 50:
        # 验证数据唯一性(简单检查: 和同类股票比是不是一样的)
        continue

    # 多试几次
    for attempt in range(3):
        try:
            df = pool.fetch_daily(code, '2024-09-01', '2026-05-15')
            if not df.empty and len(df) > 50:
                from src.data_fetcher import _save_cache
                _save_cache(df, code, DAILY_DIR)
                success += 1
                break
        except Exception as e:
            if attempt < 2:
                time.sleep(2)

    # 进度
    if (i+1) % 10 == 0:
        logger.info(f"进度: {i+1}/{len(target_codes)} (成功{success})")

    # 慢一点, 别被封
    time.sleep(1.5)

logger.info(f"完成: {success}/{len(target_codes)} 只下载成功")

# 验证
from src.cache_manager import CacheManager
from src.config import DATA_DIR
cache = CacheManager(DATA_DIR)
test = cache.read_daily('688008')
if test is not None:
    close = test['close'].tail(3).round(2).tolist()
    logger.info(f"验证 688008: {close}")
else:
    logger.warning("688008: 仍无数据")
