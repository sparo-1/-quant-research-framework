#!/usr/bin/env python3
"""
数据层验证脚本 — 测试多源池、缓存、熔断是否正常工作

用法: python scripts/verify_data.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time
from loguru import logger

logger.remove()
logger.add(sys.stderr, level="INFO")


def main():
    print("=" * 60)
    print("  数据层 v3 验证")
    print("=" * 60)

    # ---- 1. 依赖检查 ----
    print("\n[1/5] 依赖检查...")
    missing = []
    for lib in ["akshare", "adata", "pyarrow", "requests", "pandas"]:
        try:
            __import__(lib)
            print(f"  {lib}: OK")
        except ImportError:
            print(f"  {lib}: MISSING")
            missing.append(lib)
    if missing:
        print(f"\n  请安装: pip install {' '.join(missing)}")
        return

    # ---- 2. 源池连通性 ----
    print("\n[2/5] 源池连通性测试...")
    from src.data_sources import get_source_pool
    pool = get_source_pool()

    test_codes = ["600519", "000001", "300750", "002304", "688981"]
    ok_count = 0
    for code in test_codes:
        t0 = time.time()
        df = pool.fetch_daily(code, "2026-05-01", "2026-05-15")
        elapsed = time.time() - t0
        if not df.empty:
            print(f"  {code}: {len(df)}行 [{df.index[0].date()} ~ {df.index[-1].date()}] {elapsed:.1f}s")
            ok_count += 1
        else:
            print(f"  {code}: FAILED ({elapsed:.1f}s)")

    print(f"\n  结果: {ok_count}/{len(test_codes)} 成功")

    # ---- 3. 源池健康报告 ----
    print("\n[3/5] 源池健康状态...")
    for name, status in pool.health_report().items():
        print(f"  {name}: circuit={status['circuit']}, health={status['health']}")

    # ---- 4. 缓存读写 ----
    print("\n[4/5] 缓存测试...")
    from src.cache_manager import CacheManager
    from src.config import DATA_DIR
    cache = CacheManager(DATA_DIR / "test_cache")

    import pandas as pd
    import numpy as np
    test_df = pd.DataFrame({
        "close": [100.0, 101.0, 102.0],
        "volume": [1e6, 2e6, 1.5e6],
    }, index=pd.to_datetime(["2026-05-10", "2026-05-11", "2026-05-12"]))
    test_df.index.name = "date"

    cache.write_daily("TEST01", test_df)
    read_back = cache.read_daily("TEST01")
    if read_back is not None and len(read_back) == 3:
        print("  Parquet读写: OK")
    else:
        print("  Parquet读写: FAILED")

    # ---- 5. data_fetcher 兼容性 ----
    print("\n[5/5] data_fetcher 兼容性测试...")
    from src.data_fetcher import download_daily, _load_cache, DAILY_DIR

    # 测试缓存读写（不实际下载，避免触发限流）
    cached = _load_cache("600519", DAILY_DIR)
    if cached is not None:
        print(f"  缓存读取 600519: {len(cached)}行 OK")
    else:
        # 尝试下载一次
        df = download_daily("600519", start="2026-05-10", end="2026-05-15")
        if not df.empty:
            print(f"  下载 600519: {len(df)}行 OK")
        else:
            print("  下载 600519: FAILED（可能是网络问题，稍后重试）")

    print("\n" + "=" * 60)
    print("  验证完成。如果大部分 OK，数据层即可投入使用。")
    print("  有 FAILED 的项目可以稍后重新运行本脚本。")
    print("=" * 60)


if __name__ == "__main__":
    main()
