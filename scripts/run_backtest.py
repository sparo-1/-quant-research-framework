#!/usr/bin/env python3
"""
短期日频选股回测 v2 — 次日开盘执行 + 诊断模式
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from loguru import logger

from src.config import (
    DAILY_DIR, POOL_DIR, INDEX_CODE, BENCHMARK_CODE,
    TOP_N, REBALANCE_FREQ, FACTOR_WEIGHTS, STRATEGY_REGISTRY,
    IC_ROLLING_DAYS, IC_UPDATE_INTERVAL,
    DEFAULT_USE_DROPOUT, DEFAULT_N_DROP, DEFAULT_HOLD_THRESH,
    USE_INDUSTRY_SELECTION, INDUSTRY_TOP_K, INDUSTRY_MOM_WINDOW,
)
from src.data_fetcher import _load_cache
from src.factor_calculator import compute_all_factors_timeseries
from src.backtest import run_backtest, compute_benchmark_nav
from src.factor_tester import compute_ic_series
from src.fundamentals import (
    load_financial_data, load_valuation_data,
    build_pit_financials, compute_fundamental_factors,
)


def compute_rolling_weights(
    factor_scores: pd.DataFrame,
    daily_data: dict[str, pd.DataFrame],
    rebal_dates: list[pd.Timestamp],
    base_weights: dict[str, float],
    window: int = 40,
    update_interval: int = 5,
    ic_threshold: float = 0.01,
) -> dict:
    """
    滚动自适应权重 v2 — 保留IC符号，动态调整多空方向

    逻辑:
      - 每 update_interval 天，用过去 window 天计算每个因子的滚动IC
      - IC > +threshold → 做多权重 (高分=高收益)
      - IC < -threshold → 做空权重 (高分=低收益，给负权)
      - |IC| < threshold → 零权重 (该因子暂时失效)
      - 归一化: 总绝对权重 = 因子数

    参数:
        base_weights: 基础权重（IC不足时fallback）
        window: IC滚动窗口（交易日）
        update_interval: 权重更新间隔
        ic_threshold: IC显著性门槛
    """
    z_cols = [c for c in factor_scores.columns if c.endswith("_z")]

    # 构建前向收益矩阵
    fwd_returns = pd.DataFrame(
        index=pd.DatetimeIndex(rebal_dates),
        columns=sorted(daily_data.keys()),
        dtype=float,
    )
    for i, today in enumerate(rebal_dates):
        if i + 1 >= len(rebal_dates):
            break
        next_date = rebal_dates[i + 1]
        for code in daily_data:
            if (code in daily_data and today in daily_data[code].index
                    and next_date in daily_data[code].index):
                p_t = float(daily_data[code].loc[today, "close"])
                p_n = float(daily_data[code].loc[next_date, "close"])
                if p_t > 0:
                    fwd_returns.loc[today, code] = p_n / p_t - 1

    date_weights = {}
    n_factors = len(base_weights)
    factor_names_from_z = {col.replace("_z", ""): col for col in z_cols}

    for idx, today in enumerate(rebal_dates):
        # 前 window 天用基础权重
        if idx < window:
            date_weights[today] = base_weights.copy()
            continue

        # 非更新日沿用上一期
        if idx % update_interval != 0:
            prev_date = rebal_dates[idx - 1]
            if prev_date in date_weights:
                date_weights[today] = date_weights[prev_date].copy()
                continue

        # 取滚动窗口内的因子+收益数据
        window_dates = rebal_dates[max(0, idx - window):idx]
        window_scores = factor_scores[
            factor_scores.index.get_level_values("date").isin(window_dates)
        ]

        if window_scores.empty or len(window_scores.index.unique(level="date")) < 10:
            date_weights[today] = base_weights.copy()
            continue

        ic_df = compute_ic_series(window_scores, fwd_returns, factor_cols=z_cols)

        if ic_df.empty:
            date_weights[today] = base_weights.copy()
            continue

        ic_means = ic_df.mean()
        weights = {}

        for fn, zcol in factor_names_from_z.items():
            ic_val = ic_means.get(zcol, 0.0)
            if pd.isna(ic_val):
                ic_val = 0.0

            # 保留符号: 正IC→正权重, 负IC→负权重
            if abs(ic_val) >= ic_threshold:
                # 权重 = IC值 × 缩放因子 (使得|IC|=0.05时权重≈10)
                weights[fn] = ic_val * 200  # 0.05 × 200 = 10
            else:
                weights[fn] = 0.0  # 不显著，该因子暂时停用

        if weights:
            # 限制单因子最大权重 ±15
            weights = {k: max(-15.0, min(15.0, v)) for k, v in weights.items()}

            # 保留基础权重中因子的符号偏好（如果IC没检测到信号）
            for fn in base_weights:
                if fn not in weights:
                    weights[fn] = 0.0

            # 归一化：让总绝对权重 = 因子数
            total_abs = sum(abs(w) for w in weights.values())
            if total_abs > 0:
                weights = {k: v / total_abs * n_factors for k, v in weights.items()}

            # 检查是否有有效权重
            if sum(abs(w) for w in weights.values()) > 0:
                date_weights[today] = weights
            else:
                date_weights[today] = base_weights.copy()
        else:
            date_weights[today] = base_weights.copy()

    # 统计
    n_updates = len([d for d in date_weights if date_weights[d] != base_weights])
    logger.info(
        f"滚动自适应权重: {len(date_weights)}天, "
        f"实际更新{n_updates}次, "
        f"窗口{window}天, 阈值{ic_threshold}"
    )
    return date_weights


def load_data():
    """加载基础数据"""
    constituents = _load_cache(INDEX_CODE, POOL_DIR)
    if constituents is not None and "stock_code" in constituents.columns:
        constituents["stock_code"] = constituents["stock_code"].astype(str).str.zfill(6)
    if constituents is None:
        logger.error("未找到成分股数据")
        return None, None, None, None, None, None

    stock_codes = constituents["stock_code"].tolist()
    stock_info = dict(zip(constituents["stock_code"], constituents["stock_name"]))
    logger.info(f"成分股: {len(stock_codes)} 只")

    daily_data = {}
    for code in stock_codes:
        df = _load_cache(code, DAILY_DIR)
        if df is not None and not df.empty:
            daily_data[code] = df
    logger.info(f"有效日线: {len(daily_data)} 只")

    # 确定日期范围
    all_dates = sorted(set().union(*[set(df.index) for df in daily_data.values()]))
    start_ts = pd.Timestamp("2024-09-24")
    valid_dates = [d for d in all_dates if d >= start_ts]
    logger.info(f"回测日期: {valid_dates[0].date()} → {valid_dates[-1].date()}，共 {len(valid_dates)} 天")

    # 基准指数
    bench = _load_cache(f"idx_{BENCHMARK_CODE}", DAILY_DIR)
    index_daily = bench

    # 行业分类
    from src.data_fetcher import get_industry_mapping
    industry_map = get_industry_mapping(force=False)

    return stock_codes, stock_info, daily_data, valid_dates, bench, index_daily, industry_map


def run_single_backtest(
    factor_scores, daily_data, valid_dates,
    label="",
    use_atr_stop=False, use_market_timing=False,
    index_daily=None, top_n=TOP_N, stop_loss=0.06,
    max_position_ratio=1.0,
    use_dropout=DEFAULT_USE_DROPOUT,
    n_drop=DEFAULT_N_DROP,
    industry_map=None,
    use_industry_filter=False,
    industry_top_k=INDUSTRY_TOP_K,
    industry_momentum_precomputed=None,
    ind_fundamentals=None,
):
    """运行单次回测，返回结果"""
    result = run_backtest(
        factor_scores=factor_scores,
        daily_data=daily_data,
        dates=valid_dates,
        top_n=top_n,
        stop_loss=stop_loss,
        use_atr_stop=use_atr_stop,
        use_market_timing=use_market_timing,
        index_daily=index_daily,
        max_position_ratio=max_position_ratio,
        use_dropout=use_dropout,
        n_drop=n_drop,
        use_industry_filter=use_industry_filter,
        industry_map=industry_map,
        industry_top_k=industry_top_k,
        industry_momentum_precomputed=industry_momentum_precomputed,
        ind_fundamentals=ind_fundamentals,
    )
    return result


def print_comparison(results: dict[str, dict]):
    """打印多组回测对比"""
    print("\n" + "=" * 70)
    print("  回测对比")
    print("=" * 70)
    header = f"{'配置':<28} {'累计收益':>10} {'年化':>8} {'夏普':>6} {'最大回撤':>10} {'日胜率':>8}"
    print(header)
    print("-" * 70)
    for name, r in results.items():
        m = r["metrics"]
        print(f"{name:<28} {m['累计收益率']:>10} {m['年化收益率']:>8} {m['夏普比率']:>6} {m['最大回撤']:>10} {m['日胜率']:>8}")
    print("=" * 70)


def main():
    # 解析命令行参数
    import argparse
    parser = argparse.ArgumentParser(description="日频选股回测")
    parser.add_argument("--diagnostic", action="store_true", help="运行诊断回测对比")
    parser.add_argument("--atr", action="store_true", help="启用 ATR 动态止损")
    parser.add_argument("--timing", action="store_true", help="启用大盘择时")
    parser.add_argument("--strategy", type=str, default=None,
                        choices=list(STRATEGY_REGISTRY.keys()),
                        help="策略方案 (默认使用 config 中的设置)")
    parser.add_argument("--no-rolling", action="store_true", help="禁用滚动IC权重")
    parser.add_argument("--weekly", action="store_true", help="周频调仓（诊断用）")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("短期日频选股回测 v2（次日开盘执行）")
    logger.info("=" * 60)

    # 加载数据
    stock_codes, stock_info, daily_data, valid_dates, bench, index_daily, industry_map = load_data()
    if daily_data is None:
        return

    # 确定使用的因子权重
    if args.strategy and args.strategy in STRATEGY_REGISTRY:
        weights = STRATEGY_REGISTRY[args.strategy]
    else:
        weights = FACTOR_WEIGHTS

    use_rolling = not args.no_rolling
    strategy = args.strategy if args.strategy else "reversal_large"

    # ================================================================
    # 行业动量预计算 (所有启用行业筛选的策略)
    # ================================================================
    fundamental_factors = None
    industry_momentum_precomputed = None
    ind_fundamentals = None

    if industry_map and USE_INDUSTRY_SELECTION:
        from src.industry_selector import (
            precompute_industry_fundamentals,
            precompute_industry_momentum,
        )
        logger.info("预计算行业动量...")
        industry_momentum_precomputed = precompute_industry_momentum(
            daily_data, industry_map, valid_dates, window=INDUSTRY_MOM_WINDOW,
        )

    # ================================================================
    # 基本面数据加载 (三层次模型)
    # ================================================================
    FUNDAMENTAL_FACTOR_NAMES = {"ep", "bp", "roe", "gross_margin", "profit_yoy"}
    need_fundamentals = any(fn in weights for fn in FUNDAMENTAL_FACTOR_NAMES)

    if need_fundamentals:
        logger.info("=" * 50)
        logger.info("三层次模型: 加载基本面数据...")
        logger.info("=" * 50)

        financial_data = load_financial_data(stock_codes)
        valuation_data = load_valuation_data(stock_codes)

        pit_fin = build_pit_financials(financial_data, valid_dates, stock_codes)
        fundamental_factors = compute_fundamental_factors(
            valuation_data, pit_fin, valid_dates, stock_codes,
        )

        # 行业基本面聚合 (Layer 1)
        if industry_map and USE_INDUSTRY_SELECTION:
            logger.info("预计算行业基本面过滤...")
            ind_fundamentals = precompute_industry_fundamentals(
                pit_fin, industry_map, stock_codes,
            )

    # 计算因子
    logger.info("计算因子...")
    factor_scores = compute_all_factors_timeseries(
        daily_data=daily_data,
        stock_info=stock_info,
        dates=valid_dates,
        factor_weights=weights,
        fundamental_factors=fundamental_factors,
    )
    logger.info(f"因子数据: {factor_scores.shape}")

    if factor_scores.empty:
        logger.error("因子计算无结果")
        return

    # 周频调仓：过滤日期
    if args.weekly:
        weekly_dates = [d for i, d in enumerate(valid_dates) if i % 5 == 0]
        logger.info(f"周频调仓: {len(valid_dates)} → {len(weekly_dates)} 天")

    # 滚动IC权重
    if use_rolling:
        logger.info("计算滚动IC权重...")
        rolling_weights = compute_rolling_weights(
            factor_scores, daily_data, valid_dates, base_weights=weights,
        )

        # 用滚动权重重新计算得分
        logger.info("用滚动IC权重重新计算因子...")
        date_weighted_scores = []
        for d in valid_dates:
            w = rolling_weights.get(d, weights)
            cross = factor_scores.loc[d].copy() if d in factor_scores.index else None
            if cross is None or cross.empty:
                continue
            cross["score"] = 0.0
            for idx in cross.index:
                ws, wu = 0.0, 0.0
                for fn, fw in w.items():
                    zcol = f"{fn}_z"
                    if zcol in cross.columns:
                        v = cross.loc[idx, zcol]
                        if pd.notna(v):
                            ws += v * fw
                            wu += abs(fw)
                cross.loc[idx, "score"] = ws / wu if wu > 0 else 0.0
            cross["rank"] = cross["score"].rank(ascending=False, na_option="bottom").fillna(len(cross)).astype(int)
            cross["date"] = d
            date_weighted_scores.append(cross.reset_index())

        if date_weighted_scores:
            factor_scores = pd.concat(date_weighted_scores, ignore_index=True)
            factor_scores = factor_scores.set_index(["date", "stock_code"])

    # 诊断模式 vs 单回测模式
    if args.diagnostic:
        logger.info("=" * 50)
        logger.info("诊断回测对比")
        logger.info("=" * 50)

        # 基准：原始固定权重
        base_fs = compute_all_factors_timeseries(
            daily_data=daily_data, stock_info=stock_info,
            dates=valid_dates, factor_weights=weights,
        )

        results = {}

        # 1. 基础回测（次日开盘）
        r1 = run_single_backtest(base_fs, daily_data, valid_dates,
                                 label="基准(次日开盘)", index_daily=index_daily)
        results["基准(次日开盘)"] = r1

        # 2. 大盘择时
        r2 = run_single_backtest(base_fs, daily_data, valid_dates,
                                 label="+大盘择时", use_market_timing=True,
                                 index_daily=index_daily)
        results["+大盘择时"] = r2

        # 3. ATR止损
        r3 = run_single_backtest(base_fs, daily_data, valid_dates,
                                 label="+ATR止损", use_atr_stop=True,
                                 index_daily=index_daily)
        results["+ATR止损"] = r3

        # 4. 组合：择时+ATR
        r4 = run_single_backtest(base_fs, daily_data, valid_dates,
                                 label="择时+ATR", use_atr_stop=True,
                                 use_market_timing=True, index_daily=index_daily)
        results["择时+ATR"] = r4

        # 5. 无止损版本
        r5 = run_single_backtest(base_fs, daily_data, valid_dates,
                                 label="无止损", stop_loss=0.99,
                                 index_daily=index_daily)
        results["无止损"] = r5

        # 6. 周频调仓
        if args.weekly:
            weekly_fs = compute_all_factors_timeseries(
                daily_data=daily_data, stock_info=stock_info,
                dates=weekly_dates, factor_weights=weights,
            )
            r6 = run_single_backtest(weekly_fs, daily_data, weekly_dates,
                                     label="周频调仓", index_daily=index_daily)
            results["周频调仓"] = r6

        print_comparison(results)

        # 基准对比
        if bench is not None:
            try:
                bench_nav = compute_benchmark_nav(bench, valid_dates)
                bench_return = bench_nav.iloc[-1] - 1.0 if len(bench_nav) > 1 else 0
                print(f"\n  基准(中证500)累计收益: {bench_return:.2%}")
            except Exception as e:
                logger.warning(f"基准计算失败: {e}")

    else:
        # 标准回测
        result = run_single_backtest(
            factor_scores, daily_data, valid_dates,
            label=strategy,
            use_atr_stop=args.atr,
            use_market_timing=args.timing,
            index_daily=index_daily,
            industry_map=industry_map,
            use_industry_filter=USE_INDUSTRY_SELECTION,
            industry_top_k=INDUSTRY_TOP_K,
            industry_momentum_precomputed=industry_momentum_precomputed,
            ind_fundamentals=ind_fundamentals,
        )

        print("\n" + "=" * 50)
        print("  回测绩效报告")
        print("=" * 50)
        for key, val in result["metrics"].items():
            print(f"  {key}: {val}")

        # 基准
        if bench is not None:
            try:
                bench_nav = compute_benchmark_nav(bench, valid_dates)
                bench_return = bench_nav.iloc[-1] - 1.0 if len(bench_nav) > 1 else 0
                print(f"\n  基准(中证500)累计收益: {bench_return:.2%}")
            except Exception:
                bench_nav = None
        else:
            bench_nav = None

        # 报告
        from src.reporter import generate_signal_report
        last_date = valid_dates[-1]
        last_cross = factor_scores.loc[last_date] if last_date in factor_scores.index else None
        if last_cross is not None:
            report_path = generate_signal_report(
                factor_result=last_cross,
                metrics=result["metrics"],
                nav_series=result["nav_series"],
                benchmark_nav=bench_nav if bench_nav is not None else None,
                output_path=str(Path(__file__).parent.parent / "output" / "signals" / "backtest_report.html"),
            )
            print(f"\n  详细报告: {report_path}")

    print("=" * 50)


if __name__ == "__main__":
    main()
