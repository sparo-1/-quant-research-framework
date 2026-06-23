#!/usr/bin/env python3
"""因子 IC 快速分析 — 找出有预测力的因子"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from loguru import logger

from src.config import DAILY_DIR, POOL_DIR, INDEX_CODE, FACTOR_WEIGHTS_C, FACTOR_WEIGHTS_D
from src.data_fetcher import _load_cache
from src.factor_calculator import compute_all_factors_timeseries
from src.factor_tester import compute_ic_series

logger.remove()
logger.add(sys.stderr, level="INFO")

# 加载数据
constituents = _load_cache(INDEX_CODE, POOL_DIR)
if constituents is not None and "stock_code" in constituents.columns:
    constituents["stock_code"] = constituents["stock_code"].astype(str).str.zfill(6)
stock_codes = constituents["stock_code"].tolist()
stock_info = dict(zip(constituents["stock_code"], constituents["stock_name"]))

daily_data = {}
for code in stock_codes:
    df = _load_cache(code, DAILY_DIR)
    if df is not None and not df.empty:
        daily_data[code] = df

all_dates = sorted(set().union(*[set(df.index) for df in daily_data.values()]))
start_ts = pd.Timestamp("2024-09-24")
valid_dates = [d for d in all_dates if d >= start_ts]

# 用策略D的完整因子集计算（80个因子）
logger.info("计算因子（策略D: 80个因子）...")
factor_scores = compute_all_factors_timeseries(
    daily_data=daily_data, stock_info=stock_info,
    dates=valid_dates, factor_weights=FACTOR_WEIGHTS_D,
)

# 构建前向收益
fwd_returns = pd.DataFrame(index=pd.DatetimeIndex(valid_dates),
                           columns=sorted(daily_data.keys()))
for i, today in enumerate(valid_dates):
    if i + 1 >= len(valid_dates):
        break
    next_date = valid_dates[i + 1]
    for code in daily_data:
        if code in daily_data and today in daily_data[code].index and next_date in daily_data[code].index:
            p_t = daily_data[code].loc[today, "close"]
            p_n = daily_data[code].loc[next_date, "close"]
            if p_t > 0:
                fwd_returns.loc[today, code] = p_n / p_t - 1

# 计算IC
z_cols = [c for c in factor_scores.columns if c.endswith("_z")]
logger.info(f"计算IC（{len(z_cols)} 个因子）...")
ic_df = compute_ic_series(factor_scores, fwd_returns, factor_cols=z_cols)

if not ic_df.empty:
    # 汇总
    ic_summary = []
    for col in ic_df.columns:
        ic = ic_df[col].dropna()
        if ic.empty:
            continue
        ic_summary.append({
            "factor": col.replace("_z", ""),
            "IC_mean": ic.mean(),
            "IC_IR": ic.mean() / ic.std() if ic.std() > 0 else 0,
            "IC_win_rate": (ic > 0).sum() / len(ic),
            "abs_IC_mean": ic.abs().mean(),
        })

    summary_df = pd.DataFrame(ic_summary).sort_values("abs_IC_mean", ascending=False)

    # 打印
    print("\n" + "=" * 70)
    print("  因子IC分析 — 按 |IC| 降序")
    print("=" * 70)
    print(f"{'因子':<20} {'IC均值':>10} {'IC_IR':>8} {'IC胜率':>8} {'|IC|均值':>10}")
    print("-" * 60)

    # Top 20
    for _, row in summary_df.head(30).iterrows():
        star = " ★" if abs(row["IC_mean"]) > 0.005 else ""
        print(f"{row['factor']:<20} {row['IC_mean']:>10.4f} {row['IC_IR']:>8.3f} {row['IC_win_rate']:>7.1%} {row['abs_IC_mean']:>10.4f}{star}")

    print("-" * 60)

    # 按类型分组
    print("\n--- 按因子类型汇总 ---")
    groups = {
        "K线形态": ["kmid", "klen", "kmid2", "kup", "kup2", "klow", "klow2", "ksft", "ksft2"],
        "动量": ["mom_3d", "roc_5", "roc_10", "roc_20", "roc_30", "roc_60"],
        "趋势强度": ["cntd_5", "cntd_10", "cntd_20", "cntd_30", "cntd_60",
                   "sump_5", "sump_10", "sump_20", "sump_30", "sump_60"],
        "位置": ["rsv_5", "rsv_10", "rsv_20", "rsv_30", "rsv_60",
                "rank_5", "rank_10", "rank_20", "rank_30", "rank_60",
                "imax_5", "imax_10", "imax_20", "imax_30", "imax_60",
                "imin_5", "imin_10", "imin_20", "imin_30", "imin_60"],
        "波动": ["std_5", "std_10", "std_20", "std_30", "std_60",
                "ma_5", "ma_10", "ma_20", "ma_30", "ma_60"],
        "极值": ["max_5", "max_10", "max_20", "max_30", "max_60",
                "min_5", "min_10", "min_20", "min_30", "min_60"],
        "量价": ["vol_ratio", "turnover_rate", "vma_5", "vma_10", "vma_20", "vma_30", "vma_60",
                "corr_5", "corr_10", "corr_20", "corr_30", "corr_60",
                "vstd_5", "vstd_10", "vstd_20", "vstd_30", "vstd_60"],
        "原有": ["amplitude", "consecutive_up", "overnight_prem", "vol_ratio_3d"],
    }

    for group_name, names in groups.items():
        group_ics = []
        for name in names:
            match = summary_df[summary_df["factor"] == name]
            if not match.empty:
                group_ics.append(match.iloc[0]["IC_mean"])
        if group_ics:
            avg_ic = np.mean(group_ics)
            best = max(group_ics, key=abs)
            worst = min(group_ics, key=abs)
            print(f"  {group_name:<10}: 平均IC={avg_ic:+.4f}  最强={best:+.4f}  最弱={worst:+.4f}  (共{len(group_ics)}个)")

    # 推荐因子（|IC| > 0.005）
    good = summary_df[summary_df["abs_IC_mean"] > 0.005]
    print(f"\n推荐使用因子（|IC|>0.005）: {len(good)} 个")
    if len(good) > 0:
        print("  ", ", ".join(good["factor"].tolist()))
else:
    print("IC计算失败")
