"""
行业风口评估引擎 — 市场状态自适应

三状态切换:
  趋势市 (Trend):  基准>200MA → 双动量过滤(A)
  震荡市 (Range):  基准围绕200MA → 资金流+反转(B)
  下跌市 (Down):   基准<200MA → 底部反转(C)

输出: 每周行业排名 → 直接喂给 Module 4 选股层
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import date, timedelta
from typing import Optional
import json

import numpy as np
import pandas as pd
from loguru import logger

from src.config import OUTPUT_DIR, DAILY_DIR


# ============================================================
# 数据模型
# ============================================================

@dataclass
class IndustryScore:
    """单个行业的完整评分"""
    industry: str
    total_score: float           # 综合得分 (0-100)
    rank: int                    # 排名
    momentum_score: float        # 趋势动量分
    capital_flow_score: float    # 资金流向分
    fundamental_score: float     # 基本面分
    news_policy_score: float     # 政策信号分
    momentum_detail: dict        # {1w: ret, 4w: ret, 12w: ret}
    capital_detail: dict         # {net_inflow_ratio, vol_expansion}
    fundamental_detail: dict     # {roe_median, profit_growth, revenue_growth}
    news_hits: list[str]         # 相关新闻关键词


@dataclass
class IndustryRanking:
    """每周行业排名报告"""
    date: str
    scores: list[IndustryScore]
    regime_note: str             # 市场环境备注（来自module 2）
    top_industries: list[str]    # 本周推荐行业 (Top 5)


# ============================================================
# 维度 1: 趋势动量 (40%)
# ============================================================

def compute_industry_momentum(
    daily_data: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
) -> tuple[dict[str, dict[str, float]], dict[str, float]]:
    """
    计算每个行业在多周期的收益率 + 全市场基准收益。

    返回: (industry_returns, benchmark_returns)
      industry_returns: {industry: {"1w": 0.03, "4w": 0.08, "12w": 0.15}}
      benchmark_returns: {"1w": 0.01, "4w": 0.05, "12w": 0.10}
    """
    if not dates:
        return {}, {}

    latest = dates[-1]
    windows = {"1w": 5, "2w": 10, "4w": 20, "12w": 60}

    # 按行业分组股票
    ind_stocks: dict[str, list[str]] = {}
    for code, ind in industry_map.items():
        if code in daily_data:
            ind_stocks.setdefault(ind, []).append(code)

    # 收集所有个股收益
    all_stock_rets = []
    result = {}
    for ind, codes in ind_stocks.items():
        rets = []
        for code in codes:
            df = daily_data[code]
            if "close" not in df.columns or latest not in df.index:
                continue
            idx = df.index.get_loc(latest)
            close_series = df["close"]
            row = {}
            valid = True
            for name, w in windows.items():
                if idx >= w:
                    past_close = close_series.iloc[idx - w]
                    if past_close > 0:
                        row[name] = float(close_series.iloc[idx] / past_close - 1)
                    else:
                        valid = False
                else:
                    valid = False
            if valid:
                rets.append(row)
                all_stock_rets.append(row)

        if not rets:
            continue

        df_rets = pd.DataFrame(rets)
        result[ind] = {
            name: float(df_rets[name].median())
            for name in windows.keys()
        }

    # 全市场基准（中证500成分股中位数）
    benchmark = {}
    if all_stock_rets:
        df_all = pd.DataFrame(all_stock_rets)
        benchmark = {
            name: float(df_all[name].median())
            for name in windows.keys()
        }

    return result, benchmark


def score_momentum(
    momentum: dict[str, dict[str, float]],
    benchmark: dict[str, float] | None = None,
) -> pd.DataFrame:
    """
    将多周期收益率转为 0-100 的动量得分。

    维度:
      - 短周期(1w/2w): 捕捉加速
      - 中周期(4w): 核心动量
      - 长周期(12w): 趋势确认
      - 加速度(accel): 近2w vs 前序均周收益 (Ma et al. 2024)
      - 相对强度(rel): vs 中证500基准 (Dual-Momentum, RRG)
    """
    if not momentum:
        return pd.DataFrame()

    rows = []
    for ind, rets in momentum.items():
        w1 = rets.get("1w", 0) or 0
        w2 = rets.get("2w", 0) or 0
        w4 = rets.get("4w", 0) or 0
        w12 = rets.get("12w", 0) or 0

        # 加速度: 近2周 vs 前序6周均周收益
        # 前序6周 = 总8周中除去近2周 ≈ (w8 - w2) where w8 is implied
        # 简化: prior_weekly = (w4 - w2) / 2  (前2周在4周窗口中去掉近2周)
        prior_2w = w4 - w2
        prior_weekly = prior_2w / 2.0 if abs(prior_2w) > 1e-8 else 0
        recent_weekly = w2 / 2.0
        accel = recent_weekly - prior_weekly  # 周收益变化

        rows.append({
            "industry": ind,
            "ret_1w": w1,
            "ret_2w": w2,
            "ret_4w": w4,
            "ret_12w": w12,
            "accel": accel,
        })

    df = pd.DataFrame(rows)

    # 绝对收益 → 横截面百分位得分 (0-100)
    for col in ["ret_1w", "ret_2w", "ret_4w", "ret_12w", "accel"]:
        rank_pct = df[col].rank(pct=True)
        df[f"{col}_score"] = rank_pct * 100

    # 相对强度: 行业收益 vs 基准收益
    if benchmark:
        for col in ["ret_1w", "ret_2w", "ret_4w", "ret_12w"]:
            bench_ret = benchmark.get(col, 0)
            df[f"rel_{col}"] = df[col] - bench_ret  # 超额收益
        # 横截面排名
        for col in ["rel_1w", "rel_2w", "rel_4w", "rel_12w"]:
            if col in df.columns:
                rank_pct = df[col].rank(pct=True)
                df[f"{col}_score"] = rank_pct * 100

    # 加权: 1w=20%, 2w=10%, 4w=25%, 12w=20%, accel=10%, rel=15%
    df["momentum_score"] = (
        df["ret_1w_score"] * 0.20 +
        df["ret_2w_score"] * 0.10 +
        df["ret_4w_score"] * 0.25 +
        df["ret_12w_score"] * 0.20
    )
    if "accel_score" in df.columns:
        df["momentum_score"] += df["accel_score"] * 0.10
    if "rel_4w_score" in df.columns:
        df["momentum_score"] += df["rel_4w_score"] * 0.15

    return df.set_index("industry")


# ============================================================
# 维度 2: 资金流向 (25%)
# ============================================================

def compute_capital_flow(
    daily_data: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
) -> pd.DataFrame:
    """
    计算行业资金流向得分。

    用量价关系作为代理指标（无法直接获取板块资金流时）：
      - 近5日成交量 / 近20日平均成交量 → 放量上涨 = 资金流入
      - 上涨日成交量 > 下跌日成交量 → 机构行为特征
    """
    if not dates or len(dates) < 20:
        return pd.DataFrame()

    latest = dates[-1]
    recent_5 = dates[-5:]

    ind_stocks: dict[str, list[str]] = {}
    for code, ind in industry_map.items():
        if code in daily_data:
            ind_stocks.setdefault(ind, []).append(code)

    rows = []
    for ind, codes in ind_stocks.items():
        inflow_scores = []
        vol_scores = []

        for code in codes:
            df = daily_data[code]
            if "close" not in df.columns or "volume" not in df.columns:
                continue
            if latest not in df.index:
                continue

            idx = df.index.get_loc(latest)

            # 1. 量比: 近5日均量 / 近20日均量
            if idx >= 20:
                vol_5d = df["volume"].iloc[idx-4:idx+1].mean()
                vol_20d = df["volume"].iloc[idx-19:idx+1].mean()
                if vol_20d > 0:
                    vol_ratio = vol_5d / vol_20d
                    # 最优区间 1.0-2.0，过高是出货
                    if 1.0 <= vol_ratio <= 2.5:
                        vol_scores.append(min(100, (vol_ratio - 1.0) * 100))
                    elif vol_ratio < 1.0:
                        vol_scores.append(vol_ratio * 80)  # 缩量，中性偏弱

            # 2. 上涨放量>下跌放量: 近10日检验
            if idx >= 10:
                up_vols, dn_vols = [], []
                for j in range(idx-9, idx+1):
                    if j > 0:
                        chg = float(df["close"].iloc[j] / df["close"].iloc[j-1] - 1)
                        vol = float(df["volume"].iloc[j])
                        if chg > 0:
                            up_vols.append(vol)
                        else:
                            dn_vols.append(vol)
                if up_vols and dn_vols:
                    up_avg = np.mean(up_vols)
                    dn_avg = np.mean(dn_vols)
                    ratio = up_avg / max(dn_avg, 1)
                    inflow_scores.append(min(100, ratio * 50))

        # 行业中位数
        vol_score = np.median(vol_scores) if vol_scores else 50.0
        inflow_score = np.median(inflow_scores) if inflow_scores else 50.0

        rows.append({
            "industry": ind,
            "capital_flow_score": vol_score * 0.5 + inflow_score * 0.5,
            "vol_ratio": vol_score,
            "inflow_ratio": inflow_score,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # 归一化到 0-100
    df["capital_flow_score"] = df["capital_flow_score"].rank(pct=True) * 100
    return df.set_index("industry")


# ============================================================
# 维度 3: 基本面 (20%)
# ============================================================

def score_fundamentals(
    pit_financials: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    latest_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    行业基本面得分:
      - ROE 中位数
      - 利润增速趋势（最近两季度对比）
    """
    ind_stocks: dict[str, list[str]] = {}
    for code, ind in industry_map.items():
        ind_stocks.setdefault(ind, []).append(code)

    rows = []
    for ind, codes in ind_stocks.items():
        roe_vals = []
        profit_vals = []

        for metric_name, panel in pit_financials.items():
            if panel is None or panel.empty:
                continue
            for code in codes:
                if code not in panel.columns:
                    continue
                col = panel[code].dropna()
                if col.empty:
                    continue
                # 取最近一期
                common = col.index[col.index <= latest_date]
                if common.empty:
                    continue
                val = col.loc[common[-1]]
                if not np.isnan(val):
                    if "roe" in metric_name.lower():
                        roe_vals.append(val)
                    elif "profit" in metric_name.lower():
                        profit_vals.append(val)

        roe_median = np.median(roe_vals) if roe_vals else np.nan
        profit_median = np.median(profit_vals) if profit_vals else np.nan

        rows.append({
            "industry": ind,
            "roe_median": roe_median,
            "profit_growth": profit_median,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # 排名得分
    for col in ["roe_median", "profit_growth"]:
        df[f"{col}_score"] = df[col].rank(pct=True, na_option="bottom") * 100

    df["fundamental_score"] = (
        df["roe_median_score"] * 0.50 +
        df["profit_growth_score"] * 0.50
    )
    return df.set_index("industry")


# ============================================================
# 维度 4: 政策/新闻信号 (15%)
# ============================================================

def load_news_impacts(news_dir: Path, lookback_days: int = 7) -> dict[str, float]:
    """
    从 module 2 的每日简报中提取近一周的行业政策得分。

    返回: {industry: aggregated_news_score}
    """
    news_dir = Path(news_dir)
    if not news_dir.exists():
        return {}

    scores: dict[str, list[float]] = {}
    today = date.today()

    for f in sorted(news_dir.glob("brief_*.json")):
        # 提取文件日期
        try:
            file_date_str = f.stem.replace("brief_", "")
            file_date = date.fromisoformat(file_date_str)
        except ValueError:
            continue

        if (today - file_date).days > lookback_days:
            continue

        try:
            data = json.loads(f.read_text(encoding="utf-8"))
            for si in data.get("sector_impacts", []):
                ind = si["industry"]
                score = si["score"]  # -3 ~ +3
                conf = si.get("confidence", 0.5)
                weighted = score * conf  # 置信度加权
                scores.setdefault(ind, []).append(weighted)
        except Exception:
            continue

    # 聚合: 求和后 sigmoid 到合理区间
    result = {}
    for ind, vals in scores.items():
        raw = sum(vals)
        # 映射到 0-100: sigmoid-like transformation
        result[ind] = 50 + raw * 15  # 每条+3新闻最多加45分

    return result


def score_news_policy(
    news_impacts: dict[str, float],
    all_industries: list[str],
) -> pd.DataFrame:
    """将新闻得分转为 DataFrame"""
    rows = []
    for ind in all_industries:
        score = news_impacts.get(ind, 50.0)  # 默认50（中性）
        score = max(0, min(100, score))      # 钳制
        rows.append({
            "industry": ind,
            "news_policy_score": score,
        })
    return pd.DataFrame(rows).set_index("industry")


# ============================================================
# 综合打分
# ============================================================

# ============================================================
# 市场状态检测
# ============================================================

def _load_index_data() -> pd.DataFrame | None:
    """加载CSI500指数日线，用于市场状态检测"""
    from pathlib import Path
    from src.config import DATA_DIR
    idx_path = DATA_DIR / "daily" / "000905_daily.parquet"
    if idx_path.exists():
        return pd.read_parquet(idx_path).sort_index()
    return None


def detect_market_regime(
    daily_data: dict[str, pd.DataFrame],
    dates: list[pd.Timestamp],
    ma_window: int = 50,
    range_pct: float = 0.03,
) -> str:
    """
    检测当前市场状态: "trend" / "range" / "down"

    使用真实CSI500指数数据（回退到中位数基准）:
      - 指数 > 50MA × (1+range_pct) 且波动率不极端 → trend
      - 指数 < 50MA × (1-range_pct) → down
      - 其余 → range
      - 高波动率 (>25% ann) 强制归为 range（即 trend 也降级）
    """
    if len(dates) < ma_window:
        return "trend"

    latest = dates[-1]

    # 优先使用CSI500指数
    index_df = _load_index_data()
    if index_df is not None and not index_df.empty:
        # 对齐到回测日期
        idx_aligned = index_df[index_df.index.isin(dates)]
        if len(idx_aligned) >= ma_window // 2:
            close_idx = idx_aligned["close"]
            ma = close_idx.rolling(ma_window).mean()
            current = close_idx.iloc[-1]
            ma_val = ma.iloc[-1]
            if pd.notna(ma_val) and ma_val > 0:
                ratio = float(current / ma_val)

                # 计算近期波动率（年化）
                rets = close_idx.pct_change().dropna().tail(20)
                if len(rets) >= 5:
                    vol_ann = float(rets.std() * np.sqrt(252))
                else:
                    vol_ann = 0.20

                if ratio > 1 + range_pct and vol_ann < 0.28:
                    return "trend"
                elif ratio < 1 - range_pct:
                    return "down"
                else:
                    return "range"

    # 回退: 用成分股中位数作为基准
    day_closes_all = []
    for d in dates[-ma_window:]:
        day_closes = []
        for df in daily_data.values():
            if d in df.index and "close" in df.columns:
                day_closes.append(float(df.loc[d, "close"]))
        if day_closes:
            day_closes_all.append((d, np.median(day_closes)))

    if len(day_closes_all) < ma_window // 2:
        return "trend"

    bench_series = pd.Series(
        [v for _, v in day_closes_all],
        index=[d for d, _ in day_closes_all],
    ).sort_index()

    ma = bench_series.rolling(ma_window).mean()
    current = bench_series.iloc[-1]
    ma_val = ma.iloc[-1]

    if pd.isna(ma_val) or ma_val <= 0:
        return "trend"

    ratio = float(current / ma_val)

    if ratio > 1 + range_pct * 2:  # 中位数波动更小，放宽到6%
        return "trend"
    elif ratio < 1 - range_pct * 2:
        return "down"
    else:
        return "range"


# ============================================================
# 策略 A: 双动量过滤 (趋势市)
# ============================================================

def score_dual_momentum(
    daily_data: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
) -> pd.DataFrame:
    """
    双动量过滤: 绝对动量 + 相对动量 双重筛选。

    绝对动量: 行业价格 > 20日均线 (趋势方向确认)
    相对动量: 行业近4周回报 > 全市场中位数回报 (相对强弱)

    通过双筛选的行业按相对强度排序, 未通过的排后面。
    """
    if len(dates) < 20:
        return pd.DataFrame()

    latest = dates[-1]
    mom, benchmark = compute_industry_momentum(daily_data, industry_map, dates)

    rows = []
    for ind, rets in mom.items():
        w4 = rets.get("4w", 0) or 0
        bench_4w = benchmark.get("4w", 0) or 0

        # 绝对动量: 行业股票中 >20MA 的比例
        codes = [c for c, i in industry_map.items() if i == ind and c in daily_data]
        above_ma_count = 0
        for code in codes:
            df = daily_data[code]
            if "close" not in df.columns or len(df) < 22:
                continue
            if latest not in df.index:
                continue
            close_series = df["close"]
            idx = close_series.index.get_loc(latest)
            if idx >= 20:
                ma20 = close_series.iloc[idx-20:idx+1].mean()
                if close_series.iloc[idx] > ma20:
                    above_ma_count += 1

        abs_score = above_ma_count / len(codes) * 100 if codes else 50

        # 相对动量: 超额收益
        rel_str = w4 - bench_4w

        # 通过条件
        abs_pass = abs_score >= 40  # 至少40%成分股在20MA上方
        rel_pass = rel_str > 0       # 有超额收益

        rows.append({
            "industry": ind,
            "ret_4w": w4,
            "bench_4w": bench_4w,
            "rel_str": rel_str,
            "abs_score": abs_score,
            "abs_pass": abs_pass,
            "rel_pass": rel_pass,
        })

    df = pd.DataFrame(rows)

    if df.empty:
        return pd.DataFrame()

    # 双通过者按相对强度排，单通过或不通过者按0分
    pass_both = df["abs_pass"] & df["rel_pass"]
    pass_abs_only = df["abs_pass"] & ~df["rel_pass"]

    # 计算得分: 双通过者50-100, 只过绝对动量者25-49, 其余0-24
    df["momentum_score"] = 0.0
    df.loc[pass_both, "momentum_score"] = 50 + df.loc[pass_both, "rel_str"].rank(pct=True) * 50
    df.loc[pass_abs_only, "momentum_score"] = df.loc[pass_abs_only, "rel_str"].rank(pct=True) * 25

    df["capital_flow_score"] = 50.0
    df["fundamental_score"] = 50.0
    df["news_policy_score"] = 50.0

    # total_score = momentum (using dual-momentum logic as primary rank)
    df["total_score"] = df["momentum_score"]

    return df.set_index("industry")


# ============================================================
# 策略 B: 震荡市 (资金流+反转)
# ============================================================

def score_range_bound(
    daily_data: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
) -> pd.DataFrame:
    """
    震荡市策略: 偏好低动量+高资金流 = 蓄力信号。

    资金流权重提升到50%，动量降低到30%，基本面20%。
    不设资金流硬门槛（震荡市中资金流本身就是最好的信号）。
    """
    mom, benchmark = compute_industry_momentum(daily_data, industry_map, dates)
    df_mom = score_momentum(mom, benchmark)

    # 资金流 (尝试用真实数据, 回退到代理)
    try:
        from src.capital_flow import load_cached_flow, compute_industry_capital_flow
        fund_flows = {}
        for code in industry_map:
            cached = load_cached_flow(code)
            if cached is not None and not cached.empty:
                fund_flows[code] = cached
        if fund_flows:
            df_flow_raw = compute_industry_capital_flow(fund_flows, industry_map, dates)
            if not df_flow_raw.empty and "capital_flow_score" in df_flow_raw.columns:
                df_flow = df_flow_raw[["capital_flow_score"]]
            else:
                df_flow = compute_capital_flow(daily_data, industry_map, dates)
                df_flow = df_flow[["capital_flow_score"]] if not df_flow.empty and "capital_flow_score" in df_flow.columns else pd.DataFrame(index=df_mom.index, data={"capital_flow_score": 50.0})
        else:
            df_flow = compute_capital_flow(daily_data, industry_map, dates)
    except (ImportError, KeyError):
        df_flow = compute_capital_flow(daily_data, industry_map, dates)

    # 合并
    combined = pd.DataFrame(index=df_mom.index)
    combined["momentum_score"] = df_mom["momentum_score"]
    if "capital_flow_score" in df_flow.columns:
        combined["capital_flow_score"] = df_flow["capital_flow_score"].fillna(50)
    else:
        combined["capital_flow_score"] = 50.0
    combined["fundamental_score"] = 50.0
    combined["news_policy_score"] = 50.0

    # 震荡市权重: 资金流50%, 动量30%, 基本面20%
    combined["total_score"] = (
        combined["momentum_score"].fillna(50) * 0.30 +
        combined["capital_flow_score"].fillna(50) * 0.50 +
        combined["fundamental_score"].fillna(50) * 0.20
    )
    combined = combined.sort_values("total_score", ascending=False)
    combined["rank"] = range(1, len(combined) + 1)

    return combined


# ============================================================
# 策略 C: 下跌市 (底部反转)
# ============================================================

def score_down_market(
    daily_data: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
) -> pd.DataFrame:
    """
    下跌市策略: 用反转逻辑选行业。

    偏好特征: 距高点回撤大 + 波动率收缩 + 资金开始流入。
    实际上是行业级别的 "Model B (底部反转)"。
    """
    if len(dates) < 60:
        return pd.DataFrame()

    latest = dates[-1]
    mom, benchmark = compute_industry_momentum(daily_data, industry_map, dates)

    rows = []
    for ind, rets in mom.items():
        w4 = rets.get("4w", 0) or 0
        w12 = rets.get("12w", 0) or 0

        codes = [c for c, i in industry_map.items() if i == ind and c in daily_data]

        # 回撤幅度: 距60日高点
        drawdowns = []
        vol_contractions = []
        for code in codes:
            df = daily_data[code]
            if "close" not in df.columns or latest not in df.index:
                continue
            close = df["close"]
            if len(close) < 60:
                continue
            peak_60d = close.tail(60).max()
            current = close.iloc[-1]
            if peak_60d > 0:
                dd = float(current / peak_60d - 1)
                drawdowns.append(dd)

            # 波动率收缩
            if len(close) >= 40:
                vol_20d = close.tail(20).pct_change().std()
                vol_40d = close.tail(40).pct_change().std()
                if vol_40d > 0:
                    vol_contractions.append(float(vol_20d / vol_40d))

        med_dd = np.median(drawdowns) if drawdowns else 0
        med_vc = np.median(vol_contractions) if vol_contractions else 1.0

        # 得分: 回撤越深越好(反转机会), 波动率收缩越好(蓄力)
        dd_score = max(0, min(100, (1 + med_dd) * 100))  # -20%回撤→80分
        vc_score = max(0, min(100, (1 - med_vc) * 100))  # 收缩50%→50分

        rows.append({
            "industry": ind,
            "ret_4w": w4,
            "ret_12w": w12,
            "drawdown": med_dd,
            "vol_contract": med_vc,
            "dd_score": dd_score,
            "vc_score": vc_score,
        })

    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame()

    # 反转得分: 回撤40%, 波动率收缩30%, 资金流30%
    df["momentum_score"] = df["dd_score"] * 0.4 + df["vc_score"] * 0.3 + 50 * 0.3
    df["capital_flow_score"] = 50.0
    df["fundamental_score"] = 50.0
    df["news_policy_score"] = 50.0

    # 尝试加载真实资金流
    try:
        from src.capital_flow import load_cached_flow, compute_industry_capital_flow
        fund_flows = {}
        for code in industry_map:
            cached = load_cached_flow(code)
            if cached is not None and not cached.empty:
                fund_flows[code] = cached
        if fund_flows:
            df_flow = compute_industry_capital_flow(fund_flows, industry_map, dates)
            for ind in df.index:
                if ind in df_flow.index and "capital_flow_score" in df_flow.columns:
                    df.loc[ind, "capital_flow_score"] = df_flow.loc[ind, "capital_flow_score"]
    except ImportError:
        pass

    df["total_score"] = (
        df["momentum_score"].fillna(50) * 0.40 +
        df["capital_flow_score"].fillna(50) * 0.30 +
        df["fundamental_score"].fillna(50) * 0.30
    )
    df = df.sort_values("total_score", ascending=False)
    df["rank"] = range(1, len(df) + 1)

    return df.set_index("industry")


# ============================================================
# 综合调度
# ============================================================

def compute_industry_ranking(
    daily_data: dict[str, pd.DataFrame],
    industry_map: dict[str, str],
    dates: list[pd.Timestamp],
    pit_financials: dict[str, pd.DataFrame] | None = None,
    news_dir: Path | None = None,
    mode: str = "monthly",
) -> IndustryRanking:
    """
    市场状态自适应行业排名。

    检测基准(中证500中位数) vs 200MA 来确定市场状态,
    然后调用对应的子策略。
    """
    if not dates:
        return IndustryRanking(date=date.today().isoformat(), scores=[], regime_note="", top_industries=[])

    latest = dates[-1]
    all_industries = sorted(set(industry_map.values()))

    # ---- 市场状态检测 ----
    regime = detect_market_regime(daily_data, dates)
    logger.info(f"Market regime: {regime}")

    # ---- 按状态调度子策略 ----
    if regime == "trend":
        # 策略 A: 双动量过滤
        combined = score_dual_momentum(daily_data, industry_map, dates)
        regime_note = f"trend: dual-momentum filter (abs > 20MA + rel > benchmark)"
        if combined.empty:
            return IndustryRanking(date=latest.strftime("%Y-%m-%d"), scores=[], regime_note=regime_note, top_industries=[])

    elif regime == "range":
        # 策略 B: 震荡市 (资金流偏好)
        combined = score_range_bound(daily_data, industry_map, dates)
        regime_note = f"range: capital-flow weighted (flow 50%, mom 30%, fund 20%)"
        if combined.empty:
            return IndustryRanking(date=latest.strftime("%Y-%m-%d"), scores=[], regime_note=regime_note, top_industries=[])

    else:  # "down"
        # 策略 C: 下跌市 (底部反转)
        combined = score_down_market(daily_data, industry_map, dates)
        regime_note = f"down: bottom reversal (drawdown + vol contraction + flow)"
        if combined.empty:
            return IndustryRanking(date=latest.strftime("%Y-%m-%d"), scores=[], regime_note=regime_note, top_industries=[])

    # 确保排名和补充缺失列
    if "total_score" not in combined.columns:
        combined["total_score"] = 0.0
    combined = combined.sort_values("total_score", ascending=False)
    combined["rank"] = range(1, len(combined) + 1)

    for col in ["momentum_score", "capital_flow_score", "fundamental_score", "news_policy_score"]:
        if col not in combined.columns:
            combined[col] = 50.0

    # ---- 构建结果 ----
    mom, _ = compute_industry_momentum(daily_data, industry_map, dates)

    scores = []
    for ind, row in combined.iterrows():
        scores.append(IndustryScore(
            industry=ind,
            total_score=round(row["total_score"], 1),
            rank=int(row["rank"]),
            momentum_score=round(row.get("momentum_score", 50), 1),
            capital_flow_score=round(row.get("capital_flow_score", 50), 1),
            fundamental_score=round(row.get("fundamental_score", 50), 1),
            news_policy_score=round(row.get("news_policy_score", 50), 1),
            momentum_detail={
                "1w": round(mom.get(ind, {}).get("1w", 0) or 0, 4),
                "4w": round(mom.get(ind, {}).get("4w", 0) or 0, 4),
                "12w": round(mom.get(ind, {}).get("12w", 0) or 0, 4),
            },
            capital_detail={},
            fundamental_detail={},
            news_hits=[],
        ))

    top5 = [s.industry for s in scores[:5]]

    ranking = IndustryRanking(
        date=latest.strftime("%Y-%m-%d"),
        scores=scores,
        regime_note=regime_note,
        top_industries=top5,
    )
    return ranking


# ============================================================
# 持久化 & 展示
# ============================================================

def save_ranking(ranking: IndustryRanking, output_dir: Path | None = None):
    """保存排名到 JSON"""
    output_dir = Path(output_dir) if output_dir else OUTPUT_DIR / "industry"
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"ranking_{ranking.date}.json"
    data = {
        "date": ranking.date,
        "regime_note": ranking.regime_note,
        "top_industries": ranking.top_industries,
        "scores": [asdict(s) for s in ranking.scores],
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"Industry ranking saved: {path}")
    return path


def ranking_to_dataframe(ranking: IndustryRanking) -> pd.DataFrame:
    """转为 DataFrame"""
    rows = []
    for s in ranking.scores:
        rows.append({
            "rank": s.rank,
            "industry": s.industry,
            "total": s.total_score,
            "momentum": s.momentum_score,
            "capital": s.capital_flow_score,
            "fundamental": s.fundamental_score,
            "news": s.news_policy_score,
        })
    return pd.DataFrame(rows)


def format_ranking_report(ranking: IndustryRanking) -> str:
    """生成可读的排名报告"""
    lines = []
    lines.append("=" * 65)
    lines.append(f"  Industry Ranking  |  {ranking.date}  |  {ranking.regime_note[:40]}")
    lines.append("=" * 65)
    lines.append(f"  {'#':<3} {'Industry':<16} {'Total':>6} {'Mom':>6} {'Cap':>6} {'Fund':>6} {'News':>6}")
    lines.append("  " + "-" * 56)
    for s in ranking.scores[:15]:
        lines.append(
            f"  {s.rank:<3} {s.industry:<16} "
            f"{s.total_score:>6.1f} {s.momentum_score:>6.1f} {s.capital_flow_score:>6.1f} "
            f"{s.fundamental_score:>6.1f} {s.news_policy_score:>6.1f}"
        )
    lines.append("  " + "-" * 56)
    lines.append(f"  Top 5: {', '.join(ranking.top_industries)}")
    lines.append("=" * 65)
    return "\n".join(lines)
