#!/usr/bin/env python3
"""
每日增量更新 v3 — 只更新关注池(持仓+候选)，全量周日晚跑

用法:
  python scripts/update_daily.py              # 增量: 关注池(默认)
  python scripts/update_daily.py --full        # 全量: 800只(周末用)
  python scripts/update_daily.py --watchlist   # 显式指定关注池
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from loguru import logger
from src.data_fetcher import (
    get_index_constituents, download_daily_batch,
    download_financial_batch, update_daily_watchlist,
    _load_cache, _save_cache, POOL_DIR,
)
from src.config import INDEX_CODE, BENCHMARK_CODE, DAILY_DIR

# 大盘指数，每日更新
MAJOR_INDICES = {
    "000905": "中证500",
    "000001": "上证指数",
    "399001": "深证成指",
    "399006": "创业板指",
}

logger.add("update.log", rotation="10 MB")


# ---- 关注池: 当前持仓 + 候选股票 ----
# 每次都从这里开始，持仓变化后更新此列表
WATCHLIST_CODES = []


def get_watchlist():
    """获取当前关注池股票代码"""
    if WATCHLIST_CODES:
        return WATCHLIST_CODES

    # 从最新信号报告里取 Top30 作为默认候选
    signal_dir = Path(__file__).parent.parent / "output" / "signals"
    if signal_dir.exists():
        reports = sorted(signal_dir.glob("signal_*.html"), reverse=True)
        if reports:
            # 从HTML提取代码太麻烦，退回用config里的pool
            pass

    # 默认：用配置文件里的TOP_N相关逻辑，这里先手动维护几个关注板块
    # 实际使用中可以从持仓文件读取
    try:
        hold_file = Path(__file__).parent.parent / "watchlist.txt"
        if hold_file.exists():
            codes = [line.strip() for line in hold_file.read_text().splitlines()
                     if line.strip() and not line.startswith("#")]
            return codes
    except Exception:
        pass

    return []


def update_major_indices():
    """拉取三大盘指数日线，增量更新缓存"""
    import time as _time
    import akshare as ak
    import pandas as pd
    logger.info("拉取大盘指数...")
    results = {}
    for code, name in MAJOR_INDICES.items():
        try:
            _time.sleep(0.3)
            symbol = f"sh{code}" if code.startswith("0") else f"sz{code}"
            df = ak.stock_zh_index_daily(symbol=symbol)
            if df.empty:
                logger.warning(f"指数{name}({code})数据为空")
                continue
            # normalize
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            df = df.sort_index()
            _save_cache(df, f"idx_{code}", DAILY_DIR)
            last = df.iloc[-1]
            results[code] = {
                "name": name,
                "close": float(last["close"]),
                "pct_chg": round((last["close"] / df.iloc[-2]["close"] - 1) * 100, 2),
                "volume": int(last["volume"]),
            }
        except Exception as e:
            logger.warning(f"指数{name}({code})拉取失败: {e}")
    return results


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true", help="全量更新800只")
    parser.add_argument("--watchlist", action="store_true", default=True, help="只更新关注池")
    parser.add_argument("--report", action="store_true", help="输出源池健康报告")
    args = parser.parse_args()

    logger.info("=" * 50)
    logger.info("v3 每日数据增量更新")

    # 源池健康报告
    if args.report:
        from src.data_sources import get_source_pool
        pool = get_source_pool()
        report = pool.health_report()
        logger.info("源池状态:")
        for name, status in report.items():
            logger.info(f"  {name}: circuit={status['circuit']}, health={status['health']}")

    # 获取股票列表
    try:
        constituents = get_index_constituents(INDEX_CODE)
        all_codes = constituents["stock_code"].tolist()
    except Exception as e:
        logger.warning(f"成分股获取失败: {e}，使用缓存")
        cache = _load_cache(INDEX_CODE, POOL_DIR)
        if cache is not None:
            all_codes = cache["stock_code"].astype(str).str.zfill(6).tolist()
        else:
            logger.error("无可用成分股数据")
            return

    if args.full:
        # 全量更新（周末跑）
        logger.info(f"[全量] 更新 {len(all_codes)} 只日线...")
        daily_data = download_daily_batch(all_codes)
        logger.info(f"日线: {len(daily_data)} 只")
    else:
        # 增量：只更新关注池
        watchlist = get_watchlist()
        if not watchlist:
            logger.info("关注池为空，更新全部日线的最新年份...")
            # 只拉最近5天数据
            from src.data_fetcher import update_daily_watchlist as _upd
            daily_data = _upd(all_codes, days_back=5)
        else:
            logger.info(f"[增量] 更新关注池 {len(watchlist)} 只...")
            daily_data = update_daily_watchlist(watchlist, days_back=7)

        logger.info(f"日线更新完成: {len(daily_data)} 只")

    # 财务数据（距上次超过7天才更新）
    logger.info("检查财务数据更新...")
    try:
        new_fin = download_financial_batch(all_codes)
        logger.info(f"财务: {len(new_fin)} 只")
    except Exception as e:
        logger.warning(f"财务更新失败: {e}")

    logger.info("每日更新完成")

    # 拉取三大盘指数
    index_results = update_major_indices()
    if index_results:
        logger.info("-" * 50)
        logger.info(f"  {'今日大盘':-^40s}")
        for code, r in index_results.items():
            direction = "↑" if r["pct_chg"] > 0 else ("↓" if r["pct_chg"] < 0 else "→")
            logger.info(f"  {r['name']:6s} {r['close']:>10.2f}  {direction}{abs(r['pct_chg']):.2f}%  "
                       f"成交{int(r['volume']/1e8):.0f}亿")
        logger.info("-" * 50)

    # 市场择时分析
    try:
        from src.market_timing import compute_market_timing, _load_csi500, save_timing_result
        from src.config import MARKET_TIMING as MT_CFG
        if MT_CFG.get("enabled", True):
            csi500 = _load_csi500()
            if csi500 is not None and not csi500.empty:
                breadth_data = daily_data if len(daily_data) >= 200 else {}
                if len(daily_data) < 200:
                    from src.cache_manager import CacheManager
                    from src.config import DATA_DIR as _DATA_DIR
                    cm = CacheManager(_DATA_DIR)
                    loaded = 0
                    daily_root = _DATA_DIR / "daily"
                    for subdir in daily_root.iterdir():
                        if not subdir.is_dir():
                            continue
                        for f in subdir.glob("*_2026.parquet"):
                            code = f.stem.split("_")[0]
                            if len(code) == 6 and code not in breadth_data:
                                try:
                                    df = cm.read_daily(code)
                                    if df is not None and not df.empty:
                                        breadth_data[code] = df
                                        loaded += 1
                                        if loaded >= 500:
                                            break
                                except Exception:
                                    pass
                        if loaded >= 500:
                            break
                logger.info(f"择时宽度样本: {len(breadth_data)} 只")

                result = compute_market_timing(
                    daily_data=breadth_data,
                    index_df=csi500,
                )
                logger.info("-" * 50)
                logger.info(f"  {'市场择时':-^40s}")
                logger.info(f"  综合评分: {result.composite_score:.0f}/100")
                logger.info(f"  趋势: {result.trend_strength:.0f}/40 | "
                           f"量价: {result.volume_analysis:.0f}/25 | "
                           f"宽度: {result.market_breadth:.0f}/20 | "
                           f"风险: {result.volatility_risk:.0f}/15")
                logger.info(f"  仓位建议: {result.position_label} ({result.position_pct:.0%})")
                if result.risk_warnings:
                    for w in result.risk_warnings:
                        logger.warning(f"  !! {w}")
                logger.info("-" * 50)
                save_timing_result(result)
            else:
                logger.warning("CSI500数据不可用，跳过择时分析")
    except Exception as e:
        logger.warning(f"择时分析失败: {e}")

    # 输出源池状态
    from src.data_sources import get_source_pool
    pool = get_source_pool()
    report = pool.health_report()
    failed = [n for n, s in report.items() if s["circuit"].startswith("OPEN")]
    if failed:
        logger.warning(f"部分数据源处于熔断状态: {failed}")
    else:
        logger.info("全部数据源正常")


if __name__ == "__main__":
    main()
