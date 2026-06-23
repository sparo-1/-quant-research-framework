"""
真实资金流向模块 — 基于AKShare个股主力净流入数据

替代旧的量比代理指标，使用交易所披露的超大单+大单净流入。
数据源: stock_individual_fund_flow (新浪/东财)
"""

import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.config import DATA_DIR

# 缓存目录
FUND_FLOW_DIR = DATA_DIR / "fund_flow"


def fetch_stock_fund_flow(code: str) -> pd.DataFrame | None:
    """
    获取单只股票的主力资金流向，包含近120个交易日。
    返回 DataFrame with columns: date, main_net, main_pct, super_large_net, large_net
    """
    import akshare as ak

    market = "sh" if code.startswith(("6", "9")) else "sz"
    try:
        df = ak.stock_individual_fund_flow(stock=code, market=market)
    except Exception:
        return None

    if df is None or df.empty:
        return None

    # 列名映射 (中文 -> 英文)
    col_map = {
        "日期": "date",
        "主力净流入-净额": "main_net",
        "主力净流入-净占比": "main_pct",
        "超大单净流入-净额": "super_large_net",
        "超大单净流入-净占比": "super_large_pct",
        "大单净流入-净额": "large_net",
        "大单净流入-净占比": "large_pct",
    }
    for old, new in col_map.items():
        if old in df.columns:
            df = df.rename(columns={old: new})

    keep_cols = ["date"] + [v for k, v in col_map.items() if v in df.columns and v != "date"]
    df = df[keep_cols].copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in keep_cols:
        if c != "date":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.set_index("date").sort_index()
    return df


def load_cached_flow(code: str) -> pd.DataFrame | None:
    """读取缓存的资金流数据"""
    path = FUND_FLOW_DIR / f"{code}.parquet"
    if not path.exists():
        return None
    try:
        df = pd.read_parquet(path)
        if df.index.name == "date":
            df.index = pd.to_datetime(df.index)
        return df
    except Exception:
        return None


def save_flow_cache(code: str, df: pd.DataFrame):
    """写入资金流缓存"""
    FUND_FLOW_DIR.mkdir(parents=True, exist_ok=True)
    path = FUND_FLOW_DIR / f"{code}.parquet"
    # 增量合并
    existing = load_cached_flow(code)
    if existing is not None and not existing.empty:
        df = pd.concat([existing, df])
        df = df[~df.index.duplicated(keep="last")]
        df = df.sort_index()
    df.to_parquet(path)


def download_and_cache_flows(
    codes: list[str],
    interval: tuple[float, float] = (3.0, 5.0),
) -> dict[str, pd.DataFrame]:
    """
    批量下载个股资金流并缓存。
    返回 {code: DataFrame}
    """
    import random
    results = {}
    total = len(codes)
    ok, fail, skip = 0, 0, 0

    for i, code in enumerate(codes):
        # 检查缓存
        cached = load_cached_flow(code)
        if cached is not None and not cached.empty and len(cached) > 30:
            results[code] = cached
            skip += 1
        else:
            try:
                df = fetch_stock_fund_flow(code)
                if df is not None and not df.empty:
                    save_flow_cache(code, df)
                    results[code] = df
                    ok += 1
                else:
                    fail += 1
            except Exception:
                fail += 1
            time.sleep(random.uniform(*interval))

        if (i + 1) % 50 == 0:
            logger.info(
                f"Fund flow: {i+1}/{total} (ok={ok}, skip={skip}, fail={fail})"
            )

    logger.info(f"Fund flow DONE: ok={ok}, skip={skip}, fail={fail}")
    return results


def compute_industry_capital_flow(
    fund_flows: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
    window: int = 5,
) -> pd.DataFrame:
    """
    从个股资金流聚合为行业资金流得分。

    算法:
      对每只股票，计算最近 window 日的主力净流入占比均值。
      行业得分 = 行业内个股主力净流入占比中位数的百分位。
    """
    if not dates or len(dates) < window:
        return pd.DataFrame()

    latest = dates[-1]
    recent_dates = dates[-window:]

    # 按行业分组
    ind_stocks: dict[str, list[str]] = {}
    for code, ind in industry_map.items():
        if code in fund_flows:
            ind_stocks.setdefault(ind, []).append(code)

    rows = []
    for ind, codes in ind_stocks.items():
        main_pcts = []
        main_nets = []

        for code in codes:
            df = fund_flows[code]
            if "main_pct" not in df.columns:
                continue

            # 最近 window 日的主力净占比均值
            mask = df.index.isin(recent_dates)
            recent = df.loc[mask, "main_pct"] if mask.any() else pd.Series(dtype=float)
            if len(recent) >= window // 2:
                avg_pct = float(recent.mean())
                main_pcts.append(avg_pct)

            # 最近 window 日的主力净流入总额（用于辅助判断）
            if "main_net" in df.columns:
                total_net = float(df.loc[mask, "main_net"].sum()) if mask.any() else 0
                main_nets.append(total_net)

        if not main_pcts:
            continue

        med_pct = np.median(main_pcts)
        total_flow = np.sum(main_nets) if main_nets else 0

        # 映射到 0-100: median main_pct ~ [-15%, +15%] → [0, 100]
        # +5% → 83, 0% → 50, -5% → 17
        flow_score = np.clip(50 + med_pct * 6.67, 0, 100)

        rows.append({
            "industry": ind,
            "capital_flow_score": round(float(flow_score), 1),
            "main_pct_median": round(float(med_pct), 2),
            "total_main_net": round(float(total_flow / 1e8), 1),  # 亿元
            "n_stocks": len(main_pcts),
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).set_index("industry")


def backfill_fund_flows_for_dates(
    fund_flows: dict[str, pd.DataFrame],
    target_dates: list[pd.Timestamp],
) -> dict[str, pd.DataFrame]:
    """
    确保 fund_flows 覆盖到目标日期。
    如果缓存的最新日期早于 target_dates[-1], 重新拉取。
    """
    target_latest = target_dates[-1] if target_dates else pd.Timestamp.now()
    need_refresh = []

    for code, df in fund_flows.items():
        if df.index.max() < target_latest - pd.Timedelta(days=1):
            need_refresh.append(code)

    if need_refresh:
        logger.info(f"Refreshing fund flow for {len(need_refresh)} stocks")
        for code in need_refresh:
            try:
                df = fetch_stock_fund_flow(code)
                if df is not None and not df.empty:
                    save_flow_cache(code, df)
                    fund_flows[code] = df
                time.sleep(1.5)
            except Exception:
                pass

    return fund_flows
