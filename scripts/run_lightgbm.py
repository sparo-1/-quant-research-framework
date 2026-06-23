#!/usr/bin/env python3
"""
LightGBM 打分模型 — 用 Alpha158 因子做非线性预测
Qlib 原版风格：滚动训练 LightGBM → 预测次日收益 → 回测
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from loguru import logger

from src.config import (
    DAILY_DIR, POOL_DIR, INDEX_CODE, BENCHMARK_CODE,
    STRATEGY_REGISTRY, TOP_N,
)
from src.data_fetcher import _load_cache
from src.factor_calculator import compute_all_factors_timeseries
from src.backtest import run_backtest, compute_benchmark_nav


def prepare_training_data(
    factor_scores: pd.DataFrame,
    daily_data: dict[str, pd.DataFrame],
    dates: list[pd.Timestamp],
    train_start: int,
    train_end: int,
    predict_date: pd.Timestamp,
):
    """
    准备训练和预测数据

    返回:
        X_train: (n_samples, n_features) — 训练集因子值
        y_train: (n_samples,) — 训练集次日收益
        X_pred: (n_samples_pred, n_features) — 预测集因子值
        pred_codes: 预测集股票代码
    """
    z_cols = [c for c in factor_scores.columns if c.endswith("_z")]
    if not z_cols:
        return None, None, None, None

    train_dates = dates[train_start:train_end]

    # 训练集
    train_scores = factor_scores[
        factor_scores.index.get_level_values("date").isin(train_dates)
    ]
    X_list, y_list = [], []
    for t_date in train_dates:
        if t_date not in train_scores.index:
            continue
        # 找下一交易日
        t_idx = dates.index(t_date)
        if t_idx + 1 >= len(dates):
            continue
        next_date = dates[t_idx + 1]

        cross = train_scores.loc[t_date]
        X_cross = cross[z_cols].copy()
        # 计算次日收益
        returns = []
        for code in X_cross.index:
            if code in daily_data and t_date in daily_data[code].index and next_date in daily_data[code].index:
                p_t = float(daily_data[code].loc[t_date, "close"])
                p_n = float(daily_data[code].loc[next_date, "close"])
                if p_t > 0:
                    returns.append(p_n / p_t - 1)
                else:
                    returns.append(np.nan)
            else:
                returns.append(np.nan)
        X_cross["_target"] = returns
        X_cross = X_cross.dropna(subset=["_target"] + z_cols, how="any")
        if len(X_cross) < 10:
            continue
        y_list.append(X_cross["_target"])
        X_list.append(X_cross[z_cols])

    if not X_list:
        return None, None, None, None

    X_train = pd.concat(X_list)
    y_train = pd.concat(y_list)

    # 预测集
    if predict_date not in factor_scores.index:
        return X_train, y_train, None, None

    cross_pred = factor_scores.loc[predict_date]
    X_pred = cross_pred[z_cols].dropna(how="all")
    pred_codes = X_pred.index.tolist()

    return X_train, y_train, X_pred, pred_codes


def train_and_predict_lightgbm(X_train, y_train, X_pred, pred_codes):
    """训练 LightGBM 并预测"""
    import lightgbm as lgb
    from sklearn.model_selection import train_test_split

    # 去掉极端值
    y_clip = y_train.clip(-0.1, 0.1)

    # 训练/验证拆分
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_clip, test_size=0.2, random_state=42
    )

    # LightGBM 回归
    model = lgb.LGBMRegressor(
        n_estimators=100,
        max_depth=6,
        num_leaves=31,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_samples=20,
        reg_alpha=0.1,
        reg_lambda=0.1,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )

    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(20), lgb.log_evaluation(0)],
    )

    # 预测
    # 填充缺失值
    X_pred_filled = X_pred.fillna(X_pred.median())
    preds = model.predict(X_pred_filled)

    result = pd.DataFrame({
        "stock_code": pred_codes,
        "score": preds,
    })
    return result


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", type=str, default="alpha158_full")
    parser.add_argument("--retrain-freq", type=int, default=60,
                        help="每N个交易日重新训练一次")
    parser.add_argument("--train-window", type=int, default=252,
                        help="训练窗口（交易日）")
    parser.add_argument("--top-n", type=int, default=30,
                        help="候选池大小")
    parser.add_argument("--n-drop", type=int, default=3,
                        help="每日卖出数量")
    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info(f"LightGBM 打分模型 (训练窗口{args.train_window}天, 每{args.retrain_freq}天更新)")
    logger.info("=" * 60)

    # 加载数据
    logger.info("[1/4] 加载数据...")
    constituents = _load_cache(INDEX_CODE, POOL_DIR)
    constituents["stock_code"] = constituents["stock_code"].astype(str).str.zfill(6)
    codes = constituents["stock_code"].tolist()
    stock_info = dict(zip(constituents["stock_code"], constituents["stock_name"]))

    daily_data = {}
    for code in codes:
        df = _load_cache(code, DAILY_DIR)
        if df is not None and not df.empty:
            daily_data[code] = df

    all_dates = sorted(set().union(*[set(df.index) for df in daily_data.values()]))
    valid_dates = [d for d in all_dates if d >= pd.Timestamp("2024-09-24")]
    logger.info(f"日期: {valid_dates[0].date()} → {valid_dates[-1].date()}, {len(valid_dates)}天")

    # 计算因子（用alpha158_full -- 80因子等权）
    logger.info("[2/4] 计算 Alpha158 因子...")
    weights = STRATEGY_REGISTRY.get(args.strategy, STRATEGY_REGISTRY["alpha158_full"])
    factor_scores = compute_all_factors_timeseries(
        daily_data=daily_data, stock_info=stock_info,
        dates=valid_dates, factor_weights=weights,
    )
    logger.info(f"因子: {factor_scores.shape}")

    # 逐日滚动预测
    logger.info("[3/4] LightGBM 滚动训练 + 预测...")
    n_dates = len(valid_dates)
    all_predictions = []

    last_train_idx = -1
    last_model_data = None

    for i in range(args.train_window, n_dates):
        today = valid_dates[i]

        # 决定是否需要重新训练
        retrain = (i - last_train_idx >= args.retrain_freq) or (last_train_idx < 0)

        if retrain:
            train_start = i - args.train_window
            train_end = i
            logger.info(
                f"  训练: day {train_start}→{train_end} ({valid_dates[train_start].date()} → {valid_dates[train_end-1].date()})"
            )

            X_train, y_train, X_pred, pred_codes = prepare_training_data(
                factor_scores, daily_data, valid_dates,
                train_start, train_end, today,
            )

            if X_train is None or len(X_train) < 100:
                logger.warning(f"  训练数据不足 ({len(X_train) if X_train is not None else 0} 样本)，跳过")
                continue

            last_train_idx = i
        else:
            # 复用上次模型，只更新预测集
            _, _, X_pred, pred_codes = prepare_training_data(
                factor_scores, daily_data, valid_dates,
                i - 10, i, today,  # fake train range, just to get X_pred
            )
            if X_pred is None:
                continue

        if X_pred is None or len(X_pred) == 0:
            continue

        if retrain:
            pred_df = train_and_predict_lightgbm(X_train, y_train, X_pred, pred_codes)
            last_model_data = (X_train, y_train)
        else:
            # 用缓存的模型重新预测
            X_tr, y_tr = last_model_data
            pred_df = train_and_predict_lightgbm(X_tr, y_tr, X_pred, pred_codes)

        if pred_df is not None and not pred_df.empty:
            pred_df["date"] = today
            all_predictions.append(pred_df)

        if (i + 1) % 100 == 0:
            logger.info(f"  预测进度: {i+1}/{n_dates}")

    if not all_predictions:
        logger.error("无预测结果")
        return

    # 构建预测分数DataFrame
    pred_scores = pd.concat(all_predictions, ignore_index=True)
    pred_scores = pred_scores.set_index(["date", "stock_code"])
    logger.info(f"预测完成: {pred_scores.shape}")

    # 添加 avg_amount_20d 用于回测过滤
    if "avg_amount_20d" in factor_scores.columns:
        for idx in pred_scores.index:
            date, code = idx
            if (date, code) in factor_scores.index:
                pred_scores.loc[idx, "avg_amount_20d"] = factor_scores.loc[(date, code), "avg_amount_20d"]

    # 回测
    logger.info("[4/4] 回测...")
    bench = _load_cache(f"idx_{BENCHMARK_CODE}", DAILY_DIR)

    # LightGBM + Dropout
    result_lgb = run_backtest(
        factor_scores=pred_scores,
        daily_data=daily_data,
        dates=valid_dates,
        top_n=args.top_n,
        use_dropout=True,
        n_drop=args.n_drop,
    )

    print("\n" + "=" * 70)
    print("  LightGBM 非线性打分 vs 线性加权 (reversal_large)")
    print("=" * 70)

    m = result_lgb["metrics"]
    print(f"  LightGBM+Dropout:")
    print(f"    收益{m['累计收益率']:>8}  回撤{m['最大回撤']:>8}  胜率{m['日胜率']:>8}  夏普{m['夏普比率']:>6}")

    # 对比：线性权重版本
    from src.factor_calculator import compute_all_factors_timeseries as compute_factors_linear
    linear_weights = STRATEGY_REGISTRY["reversal_large"]
    linear_scores = compute_factors_linear(
        daily_data=daily_data, stock_info=stock_info,
        dates=valid_dates, factor_weights=linear_weights,
    )
    result_linear = run_backtest(
        factor_scores=linear_scores,
        daily_data=daily_data,
        dates=valid_dates,
        top_n=args.top_n,
        use_dropout=True,
        n_drop=args.n_drop,
    )
    m2 = result_linear["metrics"]
    print(f"  线性+Dropout:")
    print(f"    收益{m2['累计收益率']:>8}  回撤{m2['最大回撤']:>8}  胜率{m2['日胜率']:>8}  夏普{m2['夏普比率']:>6}")

    bm_nav = compute_benchmark_nav(bench, valid_dates)
    print(f"\n  中证500基准: {bm_nav.iloc[-1]-1.0:>+.2%}")
    print("=" * 70)


if __name__ == "__main__":
    main()
