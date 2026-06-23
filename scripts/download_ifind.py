#!/usr/bin/env python3
"""
数据下载 — iFinD + EastMoney 双源, 预计 1-2 分钟 (vs akshare 25-30分钟)

数据覆盖:
  OHLCV:      EastMoney 直连 (快, 全量历史)
  财务数据:    iFinD 批量查询 (ROE/ROA/净利润增速/毛利率/净利率/营收/净利润)
  风险指标:    iFinD (夏普比率/Beta/波动率/最大回撤)  ← 全新
  ESG评级:    iFinD                                        ← 全新
  股东结构:    iFinD (前十大股东/机构持股)                  ← 全新
  实时行情:    iFinD 批量查询

用法:
  python scripts/download_ifind.py                  # 全量下载 (中证800)
  python scripts/download_ifind.py --watchlist      # 仅关注池
  python scripts/download_ifind.py --stocks 600519,000858  # 指定股票
"""

import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.data_sources import EastMoneyDirectSource
from src.ifind_source import iFinDSource, ifind_call, search_news
from src.data_fetcher import get_index_constituents
from src.cache_manager import CacheManager
from src.config import DATA_DIR, DAILY_DIR, FINANCIAL_DIR

logger.add(sys.stderr, level="INFO")

ROOT = Path(__file__).parent.parent


def get_target_codes(args) -> list[str]:
    """确定目标股票池"""
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stocks", type=str, default="",
                        help="逗号分隔的股票代码")
    parser.add_argument("--watchlist", action="store_true",
                        help="仅关注池")
    parser.add_argument("--index", type=str, default="000906",
                        help="指数代码, 默认中证800")
    args, _ = parser.parse_known_args(args)

    codes = []

    if args.stocks:
        codes = [c.strip().zfill(6) for c in args.stocks.split(",")]
    elif args.watchlist:
        for wl_name in ["watchlist_ai_chain.txt", "watchlist.txt"]:
            wl = ROOT / wl_name
            if wl.exists():
                for line in wl.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        codes.append(line[:6])
    else:
        constituents = get_index_constituents(args.index)
        codes = constituents["stock_code"].astype(str).str.zfill(6).tolist()

    return list(dict.fromkeys(codes))  # 去重保序


# ═══════════════════════════════════════════════════════
# Step 1: OHLCV 日线 (EastMoney 直连, 快)
# ═══════════════════════════════════════════════════════

def step_download_ohlcv(codes: list[str], cache: CacheManager):
    """日线下载 — EastMoney 直连 HTTP, 无需间隔"""
    logger.info("=" * 60)
    logger.info(f"[1/5] OHLCV 日线: {len(codes)} 只 (EastMoney 直连)")
    logger.info("=" * 60)

    em = EastMoneyDirectSource()
    ok, skip, fail = 0, 0, 0
    t0 = time.time()

    for i, code in enumerate(codes):
        existing = cache.read_daily(code)
        if existing is not None and len(existing) > 30:
            skip += 1
            continue

        try:
            df = em.fetch_daily(code, "2024-09-01", "2026-12-31")
            if not df.empty and len(df) > 30:
                cache.write_daily(code, df)
                ok += 1
            else:
                fail += 1
        except Exception as e:
            fail += 1
            logger.debug(f"{code}: {e}")

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            logger.info(f"  [{i+1}/{len(codes)}] ok={ok} skip={skip} fail={fail} ({elapsed:.0f}s)")

    elapsed = time.time() - t0
    logger.info(f"OHLCV 完成: ok={ok} skip={skip} fail={fail} ({elapsed:.1f}s)")


# ═══════════════════════════════════════════════════════
# Step 2: 财务数据 (iFinD 批量查询)
# ═══════════════════════════════════════════════════════

def step_download_financials(codes: list[str], cache: CacheManager):
    """财务数据 — iFinD 批量查询, 每批 6 只"""
    logger.info("=" * 60)
    logger.info(f"[2/5] 财务数据: {len(codes)} 只 (iFinD 批量)")
    logger.info("=" * 60)

    ifind = iFinDSource()
    if not ifind._check_token():
        logger.warning("iFinD token 未配置, 跳过财务数据")
        return

    ok, fail = 0, 0
    t0 = time.time()
    batch_size = 8  # 扩大批次, 减少 API 调用次数

    for i in range(0, len(codes), batch_size):
        batch = codes[i:i + batch_size]
        results = ifind.fetch_financials(batch)
        for code, df in results.items():
            if not df.empty:
                cache.write_financial(code, df)
                ok += 1
            else:
                fail += 1
        fail += len(batch) - len(results)
        # 最小间隔
        if i + batch_size < len(codes):
            time.sleep(0.2)

        if (i + batch_size) % 40 == 0:
            elapsed = time.time() - t0
            logger.info(f"  [{min(i+batch_size, len(codes))}/{len(codes)}] ok={ok} fail={fail} ({elapsed:.0f}s)")

    elapsed = time.time() - t0
    logger.info(f"财务完成: ok={ok} fail={fail} ({elapsed:.1f}s)")


# ═══════════════════════════════════════════════════════
# Step 3: 风险指标 (iFinD, ★全新)
# ═══════════════════════════════════════════════════════

def step_download_risk(codes: list[str], cache: CacheManager):
    """风险指标 — iFinD"""
    logger.info("=" * 60)
    logger.info(f"[3/5] 风险指标: {len(codes)} 只 (iFinD)")
    logger.info("=" * 60)

    ifind = iFinDSource()
    if not ifind._check_token():
        logger.warning("iFinD token 未配置, 跳过风险指标")
        return

    all_results = {}
    batch_size = 5
    t0 = time.time()

    for i in range(0, len(codes), batch_size):
        batch = codes[i:i + batch_size]
        results = ifind.fetch_risk_indicators(batch)
        all_results.update(results)
        if i + batch_size < len(codes):
            time.sleep(0.3)

        if (i + batch_size) % 50 == 0:
            logger.info(f"  [{min(i+batch_size, len(codes))}/{len(codes)}] ({time.time()-t0:.0f}s)")

    # 缓存
    if all_results:
        import pandas as pd
        rows = []
        for code, vals in all_results.items():
            vals["stock_code"] = code
            rows.append(vals)
        df = pd.DataFrame(rows)
        risk_file = DATA_DIR / "risk_indicators.parquet"
        risk_file.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(risk_file)
        logger.info(f"风险指标完成: {len(all_results)} 只 → {risk_file} ({time.time()-t0:.1f}s)")
    else:
        logger.warning("风险指标: 无数据返回")


# ═══════════════════════════════════════════════════════
# Step 4: ESG 评级 (iFinD, ★全新)
# ═══════════════════════════════════════════════════════

def step_download_esg(codes: list[str], cache: CacheManager):
    """ESG 评级 — iFinD"""
    logger.info("=" * 60)
    logger.info(f"[4/5] ESG 评级: {len(codes)} 只 (iFinD)")
    logger.info("=" * 60)

    ifind = iFinDSource()
    if not ifind._check_token():
        logger.warning("iFinD token 未配置, 跳过 ESG")
        return

    all_results = {}
    batch_size = 6
    t0 = time.time()

    for i in range(0, len(codes), batch_size):
        batch = codes[i:i + batch_size]
        results = ifind.fetch_esg(batch)
        all_results.update(results)
        if i + batch_size < len(codes):
            time.sleep(0.3)

    if all_results:
        import pandas as pd
        rows = []
        for code, vals in all_results.items():
            vals["stock_code"] = code
            rows.append(vals)
        df = pd.DataFrame(rows)
        esg_file = DATA_DIR / "esg_ratings.parquet"
        df.to_parquet(esg_file)
        logger.info(f"ESG 完成: {len(all_results)} 只 → {esg_file} ({time.time()-t0:.1f}s)")
    else:
        logger.warning("ESG: 无数据返回")


# ═══════════════════════════════════════════════════════
# Step 5: 实时行情 + 综合摘要
# ═══════════════════════════════════════════════════════

def step_download_realtime(codes: list[str], cache: CacheManager):
    """实时行情 + 综合摘要"""
    logger.info("=" * 60)
    logger.info(f"[5/5] 实时行情: {len(codes)} 只 (iFinD)")
    logger.info("=" * 60)

    ifind = iFinDSource()
    if not ifind._check_token():
        logger.warning("iFinD token 未配置, 跳过实时行情")
        return

    t0 = time.time()
    # 分多批拉实时行情（每批 10 只）
    all_dfs = []
    for i in range(0, len(codes), 10):
        batch = codes[i:i + 10]
        df = ifind.fetch_realtime(batch)
        if not df.empty:
            all_dfs.append(df)
        if i + 10 < len(codes):
            time.sleep(0.3)

    if all_dfs:
        import pandas as pd
        combined = pd.concat(all_dfs)
        realtime_file = DATA_DIR / "realtime" / "latest.parquet"
        realtime_file.parent.mkdir(parents=True, exist_ok=True)
        combined.to_parquet(realtime_file)
        logger.info(f"实时行情完成: {len(combined)} 只 → {realtime_file} ({time.time()-t0:.1f}s)")
    else:
        logger.warning("实时行情: 无数据返回")


def _is_market_hours() -> bool:
    """盘中连续竞价时段（iFinD 高频指标不可用）"""
    now = datetime.now()
    if now.weekday() >= 5:  # 周末
        return False
    t = now.hour * 100 + now.minute
    # 9:15-11:30 上午盘, 13:00-15:15 下午盘+收盘后计算
    return (915 <= t < 1130) or (1300 <= t < 1515)


def _can_use_ifind_indicators() -> bool:
    """iFinD 财务/风险/ESG 指标是否可用（需收盘后 15:15+）"""
    if _is_market_hours():
        logger.info("盘中时段，iFinD 高频指标不可用（需 15:15 后），将跳过财务/风险/ESG")
        return False
    return True


# ═══════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="iFinD 快速数据下载")
    parser.add_argument("--stocks", type=str, default="",
                        help="逗号分隔的股票代码")
    parser.add_argument("--watchlist", action="store_true",
                        help="仅关注池")
    parser.add_argument("--index", type=str, default="000906",
                        help="指数代码")
    parser.add_argument("--skip-ohlcv", action="store_true",
                        help="跳过 OHLCV 日线")
    parser.add_argument("--skip-financials", action="store_true",
                        help="跳过财务数据")
    parser.add_argument("--skip-risk", action="store_true",
                        help="跳过风险指标")
    parser.add_argument("--skip-esg", action="store_true",
                        help="跳过 ESG")
    parser.add_argument("--skip-realtime", action="store_true",
                        help="跳过实时行情")
    parser.add_argument("--verify", type=str, default="",
                        help="验证指定股票数据, 逗号分隔")
    args = parser.parse_args()

    cache = CacheManager(DATA_DIR)
    codes = get_target_codes(sys.argv[1:])
    logger.info(f"目标: {len(codes)} 只股票")
    logger.info(f"数据目录: {DATA_DIR}")

    if args.verify:
        verify_codes = [c.strip().zfill(6) for c in args.verify.split(",")]
        for code in verify_codes:
            daily = cache.read_daily(code)
            fin = cache.read_financial(code)
            logger.info(f"\n{'='*40}\n{code}")
            if daily is not None and not daily.empty:
                last5 = daily.tail(5)
                logger.info(f"  日线: {len(daily)} 行, 最新: {daily.index.max().date()}")
                for dt, row in last5.iterrows():
                    logger.info(f"    {dt.date()} close={row.get('close','?')}")
            else:
                logger.info(f"  日线: 无数据")
            if fin is not None and not fin.empty:
                logger.info(f"  财务: {len(fin)} 条")
            else:
                logger.info(f"  财务: 无数据")
        return

    t_total = time.time()
    use_ifind = _can_use_ifind_indicators()

    if not args.skip_ohlcv:
        step_download_ohlcv(codes, cache)

    if not args.skip_financials:
        if use_ifind:
            step_download_financials(codes, cache)
        else:
            logger.info("跳过财务数据（盘中），请于 15:15 后加 --skip-ohlcv 重新运行")

    if not args.skip_risk:
        if use_ifind:
            step_download_risk(codes, cache)
        else:
            logger.info("跳过风险指标（盘中），请于 15:15 后重新运行")

    if not args.skip_esg:
        if use_ifind:
            step_download_esg(codes, cache)
        else:
            logger.info("跳过 ESG（盘中），请于 15:15 后重新运行")

    if not args.skip_realtime:
        if use_ifind:
            step_download_realtime(codes, cache)
        else:
            logger.info("跳过实时行情（盘中），请于 15:15 后重新运行")

    total_elapsed = time.time() - t_total
    logger.info("=" * 60)
    stats = cache.stats()
    logger.info(f"全部完成! 总耗时: {total_elapsed:.1f}s ({total_elapsed/60:.1f}min)")
    logger.info(f"缓存统计: {stats}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
