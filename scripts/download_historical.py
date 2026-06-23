#!/usr/bin/env python3
"""
跨周期历史数据下载 — 2019-2026 完整牛熊周期

使用 AKShareSource（内部走新浪，自带限流处理）。
避开 SinaDirectSource 日线 API 的 HTTP 456 限流。

覆盖四个阶段：
  2019-2021: 抱团核心资产
  2022:      新能源崩塌
  2023:      极致轮动
  2024-2026: AI主线

预计时间：800只 × 3秒 = 约40分钟（仅下载缺失历史数据的股票）
"""

import sys
import time
import random
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.data_sources import AKShareSource
from src.data_fetcher import get_index_constituents
from src.cache_manager import CacheManager
from src.config import DATA_DIR

logger.add(sys.stderr, level="INFO")

START_DATE = "2019-01-01"
END_DATE = "2026-05-28"


def main():
    src = AKShareSource()
    cache = CacheManager(DATA_DIR)

    # 获取中证800成分股
    logger.info("Loading CSI 800 constituents...")
    try:
        c800 = get_index_constituents('000906')
        all_codes = c800['stock_code'].astype(str).str.zfill(6).tolist()
    except Exception:
        # Fallback: use a representative sample
        logger.warning("Cannot get CSI 800, using major indices sample")
        all_codes = []
        # Load from existing data if available
        daily_root = DATA_DIR / "daily"
        if daily_root.exists():
            for f in list(daily_root.rglob("*.parquet"))[:500]:
                code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
                if code.isdigit() and len(code) == 6:
                    all_codes.append(code)
        all_codes = list(set(all_codes))

    # 优先下载已有缓存的股票（说明这些是我们关注的）
    existing_codes = set()
    daily_root = DATA_DIR / "daily"
    if daily_root.exists():
        for f in daily_root.rglob("*.parquet"):
            code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
            if code.isdigit() and len(code) == 6:
                existing_codes.add(code)

    # 已有缓存的优先
    priority_codes = [c for c in all_codes if c in existing_codes]
    other_codes = [c for c in all_codes if c not in existing_codes]
    target_codes = priority_codes + other_codes

    logger.info(f"Target: {len(target_codes)} stocks "
                f"(priority={len(priority_codes)}, other={len(other_codes)})")

    ok, fail, skipped = 0, 0, 0
    for i, code in enumerate(target_codes):
        # 检查是否已有完整历史数据
        existing = cache.read_daily(code)
        if existing is not None and len(existing) > 200:
            # 检查是否包含2019年数据
            if existing.index.min() <= pd.Timestamp("2020-01-01"):
                skipped += 1
                if (i + 1) % 100 == 0:
                    logger.info(f"Progress: {i+1}/{len(target_codes)} "
                                f"(ok={ok}, skip={skipped}, fail={fail})")
                continue

        try:
            df = src.fetch_daily(code, START_DATE, END_DATE)
            if not df.empty and len(df) > 100:
                # 合并已有数据
                if existing is not None and not existing.empty:
                    df = pd.concat([existing, df]).sort_index()
                    df = df[~df.index.duplicated(keep="last")]
                cache.write_daily(code, df)
                ok += 1
            else:
                fail += 1
                if not df.empty:
                    logger.debug(f"{code}: too few rows ({len(df)})")
        except Exception as e:
            fail += 1
            logger.debug(f"{code}: {type(e).__name__}: {e}")

        if (i + 1) % 50 == 0:
            logger.info(f"Progress: {i+1}/{len(target_codes)} "
                        f"(ok={ok}, skip={skipped}, fail={fail})")

        # 保守间隔，避免新浪限流
        time.sleep(random.uniform(1.5, 2.5))

    logger.info(f"\nDONE: ok={ok}, skip={skipped}, fail={fail}")

    # 验证
    for test_code in ["600519", "000001", "300750"][:3]:
        test = cache.read_daily(test_code)
        if test is not None and not test.empty:
            d_min = test.index.min().date()
            d_max = test.index.max().date()
            logger.info(f"Verify {test_code}: {d_min} ~ {d_max}, {len(test)} rows")
        else:
            logger.warning(f"Verify {test_code}: NO DATA")


if __name__ == "__main__":
    import pandas as pd
    main()
