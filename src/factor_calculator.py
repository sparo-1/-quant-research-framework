"""
因子计算模块 v2 — 向量化 + Alpha158 精选因子
"""

import numpy as np
import pandas as pd
from loguru import logger

from src.config import (
    WINSORIZE_SIGMA, FACTOR_WEIGHTS, TOP_N,
    TURNOVER_OPTIMAL_LOW, TURNOVER_OPTIMAL_HIGH,
)


def mad_winsorize(series: pd.Series, sigma: float = WINSORIZE_SIGMA) -> pd.Series:
    med = series.median()
    mad = (series - med).abs().median()
    if mad == 0:
        return series
    upper = med + sigma * 1.4826 * mad
    lower = med - sigma * 1.4826 * mad
    return series.clip(lower=lower, upper=upper)


def cross_section_zscore(series: pd.Series) -> pd.Series:
    std = series.std()
    if std == 0:
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / std


def rolling_argmaxmin(data: np.ndarray, window: int, mode: str = "max") -> np.ndarray:
    """向量化滚动 argmax/argmin: 返回每点距窗内极值的天数 (0 ~ window-1)"""
    from numpy.lib.stride_tricks import sliding_window_view
    n, m = data.shape
    result = np.full((n, m), np.nan, dtype=float)
    if n < window:
        return result
    for j in range(m):
        col = data[:, j]
        valid = ~np.isnan(col)
        if valid.sum() < window:
            continue
        idx = np.where(valid)[0]
        vals = col[valid]
        sw = sliding_window_view(vals, window)
        if mode == "max":
            pos = np.argmax(sw, axis=1)
        else:
            pos = np.argmin(sw, axis=1)
        result[idx[window - 1:], j] = pos.astype(float)
    return result


def compute_all_factors_timeseries(
    daily_data: dict[str, pd.DataFrame],
    stock_info: dict[str, str],
    dates: list[pd.Timestamp],
    factor_weights: dict[str, float] | None = None,
    fundamental_factors: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """全量向量化因子计算，返回 MultiIndex(date, stock_code) DataFrame"""
    weights = factor_weights if factor_weights else FACTOR_WEIGHTS
    dates = sorted(dates)

    # ============================================================
    # 构建面板 DataFrame（date × stock_code）
    # ============================================================
    codes = sorted(daily_data.keys())
    date_idx = pd.DatetimeIndex(dates)

    close_panel = pd.DataFrame(index=date_idx, columns=codes, dtype=float)
    high_panel = pd.DataFrame(index=date_idx, columns=codes, dtype=float)
    low_panel = pd.DataFrame(index=date_idx, columns=codes, dtype=float)
    open_panel = pd.DataFrame(index=date_idx, columns=codes, dtype=float)
    volume_panel = pd.DataFrame(index=date_idx, columns=codes, dtype=float)
    amount_panel = pd.DataFrame(index=date_idx, columns=codes, dtype=float)
    turnover_panel = pd.DataFrame(index=date_idx, columns=codes, dtype=float)

    for code in codes:
        df = daily_data[code]
        common = df.index.intersection(date_idx)
        if len(common) < 10:
            continue
        close_panel.loc[common, code] = df.loc[common, "close"]
        high_panel.loc[common, code] = df.loc[common, "high"]
        low_panel.loc[common, code] = df.loc[common, "low"]
        open_panel.loc[common, code] = df.loc[common, "open"]
        volume_panel.loc[common, code] = df.loc[common, "volume"]
        if "amount" in df.columns:
            amount_panel.loc[common, code] = df.loc[common, "amount"]
        if "turnover" in df.columns:
            turnover_panel.loc[common, code] = df.loc[common, "turnover"]

    close_panel = close_panel.astype(float)
    high_panel = high_panel.astype(float)
    low_panel = low_panel.astype(float)
    open_panel = open_panel.astype(float)
    volume_panel = volume_panel.astype(float)
    amount_panel = amount_panel.astype(float)
    turnover_panel = turnover_panel.astype(float)

    min_stocks = max(30, len(codes) // 10)
    valid_mask = close_panel.notna().sum(axis=1) >= min_stocks
    valid_dates = close_panel.index[valid_mask]
    logger.info(f"面板构建完成: {len(codes)} 只 × {len(valid_dates)} 天")

    # ============================================================
    # 因子计算 — 原有因子 + Alpha158精选
    # ============================================================
    eps = 1e-12
    factor_cache = {}  # {name: DataFrame(date×code)}

    # ---- 原有 ----
    mom_3d = close_panel.pct_change(3)
    factor_cache["mom_3d_raw"] = mom_3d

    avg_vol_5 = volume_panel.rolling(5, min_periods=3).mean()
    vol_ratio = (volume_panel / avg_vol_5.replace(0, np.nan)).clip(0, 20)
    factor_cache["vol_ratio_raw"] = vol_ratio

    avg_vol_3 = volume_panel.rolling(3, min_periods=2).mean()
    vol_ratio_3d = (avg_vol_3 / avg_vol_5.replace(0, np.nan)).clip(0, 20)
    factor_cache["vol_ratio_3d_raw"] = vol_ratio_3d

    amplitude = ((high_panel - low_panel) / close_panel.replace(0, np.nan)).clip(0, 0.2)
    factor_cache["amplitude_raw"] = amplitude

    turnover_raw = turnover_panel.copy()
    factor_cache["turnover_raw"] = turnover_raw

    # 换手率最优区间得分
    low_opt, high_opt = TURNOVER_OPTIMAL_LOW * 100, TURNOVER_OPTIMAL_HIGH * 100
    center = (low_opt + high_opt) / 2
    half_range = (high_opt - low_opt) / 2
    if turnover_raw.median().median() < 1:
        turn_pct = turnover_raw * 100
    else:
        turn_pct = turnover_raw
    turnover_score = (1.0 - np.abs(turn_pct - center) / (half_range * 2)).clip(0, 1)
    factor_cache["turnover_score"] = turnover_score

    # 连涨天数
    daily_up = (close_panel.diff() > 0).astype(int)
    consecutive_up = pd.DataFrame(0, index=daily_up.index, columns=daily_up.columns, dtype=float)
    for code in codes:
        streak = 0
        vals = []
        for val in daily_up[code].values:
            if not np.isnan(val):
                streak = streak + 1 if val == 1 else 0
            vals.append(streak)
        consecutive_up[code] = vals
    factor_cache["consecutive_up_raw"] = consecutive_up

    # 隔夜溢价
    prev_close = close_panel.shift(1)
    overnight_prem = (open_panel - prev_close) / prev_close.replace(0, np.nan)
    factor_cache["overnight_prem_raw"] = overnight_prem

    # 20日均成交额
    avg_amount_20d = amount_panel.rolling(20, min_periods=5).mean()
    factor_cache["avg_amount_20d"] = avg_amount_20d

    # ============================================================
    # Alpha158 精选因子
    # ============================================================

    # ---- KBar: 9 个 K 线形态因子 ----
    open_vals = open_panel.values.astype(float)
    close_vals = close_panel.values.astype(float)
    high_vals = high_panel.values.astype(float)
    low_vals = low_panel.values.astype(float)
    open_safe = np.where(open_vals == 0, np.nan, open_vals)
    hl_gap_arr = high_vals - low_vals + eps
    greater_oc = np.maximum(open_vals, close_vals)
    less_oc = np.minimum(open_vals, close_vals)

    kmid = pd.DataFrame((close_vals - open_vals) / open_safe, index=close_panel.index, columns=close_panel.columns)
    klen = pd.DataFrame((high_vals - low_vals) / open_safe, index=close_panel.index, columns=close_panel.columns)
    kmid2 = pd.DataFrame((close_vals - open_vals) / hl_gap_arr, index=close_panel.index, columns=close_panel.columns)
    kup = pd.DataFrame((high_vals - greater_oc) / open_safe, index=close_panel.index, columns=close_panel.columns)
    kup2 = pd.DataFrame((high_vals - greater_oc) / hl_gap_arr, index=close_panel.index, columns=close_panel.columns)
    klow = pd.DataFrame((less_oc - low_vals) / open_safe, index=close_panel.index, columns=close_panel.columns)
    klow2 = pd.DataFrame((less_oc - low_vals) / hl_gap_arr, index=close_panel.index, columns=close_panel.columns)
    ksft = pd.DataFrame((2 * close_vals - high_vals - low_vals) / open_safe, index=close_panel.index, columns=close_panel.columns)
    ksft2 = pd.DataFrame((2 * close_vals - high_vals - low_vals) / hl_gap_arr, index=close_panel.index, columns=close_panel.columns)

    for name, df in [
        ("kmid", kmid), ("klen", klen), ("kmid2", kmid2),
        ("kup", kup), ("kup2", kup2), ("klow", klow), ("klow2", klow2),
        ("ksft", ksft), ("ksft2", ksft2),
    ]:
        q01 = df.quantile(0.01)
        q99 = df.quantile(0.99)
        factor_cache[f"{name}_raw"] = df.clip(q01, q99, axis=1)

    # ---- RSV: 3 个窗口 ----
    for w in [10, 20, 60]:
        low_min = low_panel.rolling(w, min_periods=max(3, w // 2)).min()
        high_max = high_panel.rolling(w, min_periods=max(3, w // 2)).max()
        rsv = (close_panel - low_min) / (high_max - low_min + eps)
        factor_cache[f"rsv_{w}_raw"] = rsv.clip(0, 1)

    # ---- CNTD: 涨跌力量差 ----
    for w in [10, 20]:
        up_pct = (close_panel.diff() > 0).astype(float).rolling(w, min_periods=5).mean()
        dn_pct = (close_panel.diff() < 0).astype(float).rolling(w, min_periods=5).mean()
        factor_cache[f"cntd_{w}_raw"] = up_pct - dn_pct

    # ---- SUMP: RSI-like 上涨强度 ----
    for w in [10, 20]:
        change = close_panel.diff()
        gain = change.clip(lower=0)
        loss = (-change).clip(lower=0)
        sum_gain = gain.rolling(w, min_periods=5).sum()
        sum_loss = loss.rolling(w, min_periods=5).sum()
        sump = sum_gain / (sum_gain + sum_loss + eps)
        factor_cache[f"sump_{w}_raw"] = sump
        factor_cache[f"sumn_{w}_raw"] = sum_loss / (sum_gain + sum_loss + eps)

    # ---- MA: 移动平均位置 ----
    for w in [10, 60]:
        ma = close_panel.rolling(w, min_periods=max(3, w // 2)).mean()
        factor_cache[f"ma_{w}_raw"] = ma / close_panel.replace(0, np.nan)

    # ---- STD: 波动率 ----
    for w in [20]:
        std = close_panel.rolling(w, min_periods=5).std()
        factor_cache[f"std_{w}_raw"] = std / close_panel.replace(0, np.nan)

    # ---- MAX/MIN: 距 N 日极值的距离 ----
    for w in [20, 60]:
        hmax = high_panel.rolling(w, min_periods=max(3, w // 2)).max()
        lmin = low_panel.rolling(w, min_periods=max(3, w // 2)).min()
        factor_cache[f"max_{w}_raw"] = hmax / close_panel.replace(0, np.nan)
        factor_cache[f"min_{w}_raw"] = lmin / close_panel.replace(0, np.nan)

    # ---- ROC: 多窗口动量 ----
    for w in [5, 20]:
        factor_cache[f"roc_{w}_raw"] = close_panel / close_panel.shift(w).replace(0, np.nan)

    # ---- VMA: 量能趋势 ----
    for w in [5, 10]:
        vma = volume_panel.rolling(w, min_periods=3).mean()
        factor_cache[f"vma_{w}_raw"] = vma / volume_panel.replace(0, np.nan)

    # ---- VSTD: 量能波动 ----
    for w in [10]:
        vstd = volume_panel.rolling(w, min_periods=5).std()
        factor_cache[f"vstd_{w}_raw"] = vstd / volume_panel.replace(0, np.nan)

    # ---- IMAX / IMIN: Aroon 指标（距前高/前低天数） ----
    logger.info("计算 IMAX/IMIN (Aroon)...")
    close_arr = close_panel.values.astype(float)
    for w in [20]:
        imax_arr = rolling_argmaxmin(high_panel.values.astype(float), w, "max")
        imin_arr = rolling_argmaxmin(low_panel.values.astype(float), w, "min")
        factor_cache[f"imax_{w}_raw"] = pd.DataFrame(
            imax_arr / w, index=close_panel.index, columns=close_panel.columns
        )
        factor_cache[f"imin_{w}_raw"] = pd.DataFrame(
            imin_arr / w, index=close_panel.index, columns=close_panel.columns
        )

    # ---- CORR: 价量相关性（简化版） ----
    for w in [10, 20]:
        close_ret = close_panel.pct_change()
        vol_chg = volume_panel.pct_change()
        # 滚动协方差 / (滚动标准差之积)
        cov = close_ret.rolling(w, min_periods=5).cov(vol_chg)
        std_c = close_ret.rolling(w, min_periods=5).std()
        std_v = vol_chg.rolling(w, min_periods=5).std()
        corr = cov / (std_c * std_v + eps)
        factor_cache[f"corr_{w}_raw"] = corr.clip(-1, 1)

    # ---- RESI: 回归残差（简化：close 对 MA 的偏离） ----
    for w in [20]:
        ma = close_panel.rolling(w, min_periods=5).mean()
        factor_cache[f"resi_{w}_raw"] = (close_panel - ma) / close_panel.replace(0, np.nan)

    # ---- QTLU/QTLD: 分位数位置 ----
    for w in [20]:
        # 用 RANK 代替精确分位数: (close - min) / (max - min)
        lo = low_panel.rolling(w, min_periods=5).min()
        hi = high_panel.rolling(w, min_periods=5).max()
        factor_cache[f"rank_{w}_raw"] = (close_panel - lo) / (hi - lo + eps)

    # ============================================================
    # 注入基本面因子 (EP/BP/ROE/毛利率/利润增速)
    # ============================================================
    if fundamental_factors:
        for name, panel in fundamental_factors.items():
            if name in factor_cache:
                logger.warning(f"基本面因子 {name} 与量价因子重名，覆盖之")
            factor_cache[name] = panel
        logger.info(f"注入基本面因子: {list(fundamental_factors.keys())}")

    # ============================================================
    # 逐日截面标准化 + 打分
    # ============================================================
    logger.info("逐日截面处理...")
    result_rows = []
    factor_names = list(weights.keys())

    # 列出所有计算出的原始因子列
    all_raw_cols = list(factor_cache.keys())

    for i, d in enumerate(valid_dates):
        cross = pd.DataFrame(index=codes)

        # 填充所有原始因子
        for raw_name in all_raw_cols:
            cache_df = factor_cache[raw_name]
            if d in cache_df.index:
                cross[raw_name] = cache_df.loc[d]
            else:
                cross[raw_name] = np.nan

        # 去无数据的股票
        cross = cross.dropna(subset=["close_raw"] if "close_raw" in cross.columns else cross.columns[:1], how="all")
        # 用任何有数据的行为准
        cross["_has_data"] = cross.notna().any(axis=1)
        cross = cross[cross["_has_data"]].drop(columns=["_has_data"])
        if len(cross) < 10:
            continue

        # 标准化：对每个 _raw 列做 MAD winsorize + zscore
        raw_cols_present = [c for c in cross.columns if c.endswith("_raw")]
        for rcol in raw_cols_present:
            zcol = rcol.replace("_raw", "_z")
            # 至少需要 10 个有效值
            valid = cross[rcol].dropna()
            if len(valid) < 10:
                cross[zcol] = 0.0
                continue
            cleaned = mad_winsorize(cross[rcol].fillna(valid.median()))
            cross[zcol] = cross_section_zscore(cleaned.fillna(0))

        # 换手率得分不参与z-score，直接用
        if "turnover_score" in cross.columns:
            cross["turnover_z"] = cross["turnover_score"].fillna(0.5)

        # 综合得分（支持负权重）
        cross["score"] = 0.0
        for fn, w in weights.items():
            zcol = f"{fn}_z"
            if zcol in cross.columns:
                cross["score"] += cross[zcol].fillna(0) * w

        total_w = sum(abs(w) for w in weights.values())
        cross["score"] = cross["score"] / total_w if total_w > 0 else 0

        cross["rank"] = cross["score"].rank(ascending=False, na_option="bottom").fillna(len(cross)).astype(int)
        cross["date"] = d
        cross["stock_code"] = cross.index
        cross["stock_name"] = cross.index.map(stock_info)

        result_rows.append(cross.reset_index(drop=True))

        if (i + 1) % 100 == 0:
            logger.info(f"截面进度: {i+1}/{len(valid_dates)}")

    if not result_rows:
        return pd.DataFrame()

    full = pd.concat(result_rows, ignore_index=True)
    full = full.set_index(["date", "stock_code"])
    logger.info(f"因子计算完成: {full.shape}")
    return full
