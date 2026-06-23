"""
回测引擎 v2 — 次日开盘执行 + ATR动态止损 + 大盘择时仓位
"""

import numpy as np
import pandas as pd
from loguru import logger

from src.config import (
    TOP_N, INITIAL_CAPITAL, COMMISSION_BUY, COMMISSION_SELL, STAMP_TAX,
    STOP_LOSS, MIN_DAILY_AMOUNT, EXCLUDE_LIMIT, BENCHMARK_CODE,
)


def run_backtest(
    factor_scores: pd.DataFrame,
    daily_data: dict[str, pd.DataFrame],
    dates: list[pd.Timestamp] | None = None,
    top_n: int = TOP_N,
    initial_capital: float = INITIAL_CAPITAL,
    commission_buy: float = COMMISSION_BUY,
    commission_sell: float = COMMISSION_SELL,
    stamp_tax: float = STAMP_TAX,
    stop_loss: float = STOP_LOSS,
    use_atr_stop: bool = False,
    atr_multiplier: float = 2.0,
    use_market_timing: bool = False,
    index_daily: pd.DataFrame | None = None,
    ma_period: int = 20,
    max_position_ratio: float = 1.0,
    use_dropout: bool = False,
    n_drop: int = 5,
    hold_thresh: int = 1,
    use_industry_filter: bool = False,
    industry_map: dict[str, str] | None = None,
    industry_top_k: int = 5,
    industry_mom_window: int = 20,
    industry_momentum_precomputed: pd.DataFrame | None = None,
    ind_fundamentals: dict[str, pd.DataFrame] | None = None,
) -> dict:
    """
    日频调仓回测 v2

    信号在 t 日收盘后生成，在 t+1 日开盘执行。
    止损在每日收盘检查。

    参数:
        factor_scores: MultiIndex(date, stock_code)，含 "score", "avg_amount_20d" 列
        daily_data: {code: DataFrame}，含 open/high/low/close 列
        dates: 回测日期序列
        use_atr_stop: 是否使用 ATR 动态止损（否则用固定百分比）
        atr_multiplier: ATR 倍数
        use_market_timing: 是否启用大盘择时
        index_daily: 指数日线数据（用于大盘择时）
        ma_period: 择时均线周期
        max_position_ratio: 大盘择时下的最大仓位比例
    """
    if dates is None:
        dates = sorted(factor_scores.index.get_level_values("date").unique())

    logger.info(f"回测日期: {dates[0].date()} → {dates[-1].date()}，共 {len(dates)} 个交易日")
    dropout_info = f"Dropout(池{top_n}/日换{n_drop})" if use_dropout else "全换"
    ind_info = f"赛道{industry_top_k}个" if use_industry_filter else "全市场"
    logger.info(
        f"选股: {ind_info} | 调仓: {dropout_info}  "
        f"止损: {'ATR' if use_atr_stop else f'{stop_loss:.0%}'}  "
        f"择时: {'开' if use_market_timing else '关'}"
    )

    cash = initial_capital
    positions = {}       # {code: {"shares": n, "cost": 买入价, "buy_date": date, "atr": float}}
    pending_sells = set()
    pending_buys = {}    # {code: target_cash}
    nav_history = []
    trade_records = []

    for i, today in enumerate(dates):
        next_day = dates[i + 1] if i + 1 < len(dates) else None

        # ================================================================
        # Step 1: 执行上一期的调仓信号（今日开盘价）
        # ================================================================
        # 先卖出
        for code in list(pending_sells):
            if code in positions and code in daily_data:
                df = daily_data[code]
                if today in df.index:
                    sell_price = float(df.loc[today, "open"])
                    if sell_price > 0:
                        pos = positions[code]
                        shares = pos["shares"]
                        cash += shares * sell_price * (1 - commission_sell - stamp_tax)
                        trade_records.append({
                            "date": today, "stock_code": code, "action": "调仓卖出",
                            "shares": shares, "price": sell_price,
                        })
                        del positions[code]
        pending_sells.clear()

        # 再买入
        if pending_buys:
            for code, target_cash in list(pending_buys.items()):
                if code in daily_data:
                    df = daily_data[code]
                    if today in df.index:
                        buy_price = float(df.loc[today, "open"])
                        if buy_price <= 0:
                            continue
                        shares = int(target_cash / buy_price / 100) * 100
                        if shares > 0:
                            cost_total = shares * buy_price * (1 + commission_buy)
                            if cost_total <= cash:
                                cash -= cost_total
                                positions[code] = {
                                    "shares": shares,
                                    "cost": buy_price,
                                    "buy_date": today,
                                }
                                trade_records.append({
                                    "date": today, "stock_code": code, "action": "买入",
                                    "shares": shares, "price": buy_price,
                                })
            pending_buys.clear()

        # ================================================================
        # Step 2: 止损检查（收盘价）
        # ================================================================
        for code, pos in list(positions.items()):
            if code not in daily_data or today not in daily_data[code].index:
                continue

            row = daily_data[code].loc[today]
            today_close = float(row["close"])
            cost = pos["cost"]

            triggered = False
            if use_atr_stop and "atr" in pos:
                stop_price = cost - pos["atr"] * atr_multiplier
                if today_close <= stop_price:
                    triggered = True
            else:
                loss_pct = (today_close - cost) / cost
                if loss_pct <= -stop_loss:
                    triggered = True

            if triggered:
                sell_amount = pos["shares"] * today_close * (1 - commission_sell - stamp_tax)
                cash += sell_amount
                loss_pct = (today_close - cost) / cost
                trade_records.append({
                    "date": today, "stock_code": code, "action": "止损卖出",
                    "shares": pos["shares"], "price": today_close,
                    "loss": f"{loss_pct:.2%}",
                })
                logger.debug(f"止损: {code} {loss_pct:.2%}")
                del positions[code]

        # ================================================================
        # Step 3: 生成今日信号（将在下一交易日开盘执行）
        # ================================================================
        if today in factor_scores.index.get_level_values("date"):
            cross = factor_scores.loc[today].sort_values("score", ascending=False)

            # ---- 行业赛道筛选 ----
            if use_industry_filter and industry_map:
                from src.industry_selector import get_top_industries_cached
                if industry_momentum_precomputed is not None:
                    top_inds = get_top_industries_cached(
                        industry_momentum_precomputed, today,
                        top_k=industry_top_k,
                        ind_fundamentals=ind_fundamentals,
                    )
                else:
                    top_inds = set()
                if top_inds:
                    inds = cross.index.map(lambda c: industry_map.get(c, ""))
                    cross = cross[inds.isin(top_inds)]
                    if i % 50 == 0:
                        logger.debug(f"行业筛选: {top_inds}, 剩余{len(cross)}只")

            # 涨跌停过滤
            if EXCLUDE_LIMIT:
                limit_set = _get_limit_stocks(daily_data, today)
                cross = cross[~cross.index.isin(limit_set)]

            # 成交额过滤
            if "avg_amount_20d" in cross.columns:
                cross = cross[cross["avg_amount_20d"] >= MIN_DAILY_AMOUNT]

            if not cross.empty:
                selected = cross.head(top_n)
                target_codes = set(selected.index)
                current_codes = set(positions.keys())

                if use_dropout:
                    # ---- Dropout 卖出逻辑 ----
                    # 不在目标池 + 持有够久 → 按盈亏排序，只卖跌最多的 n_drop 只
                    sell_candidates = []
                    for code in current_codes - target_codes:
                        pos = positions[code]
                        buy_date = pos["buy_date"]
                        if isinstance(buy_date, pd.Timestamp):
                            held = (today - buy_date).days
                        else:
                            held = 999
                        if held < hold_thresh:
                            continue
                        if code in daily_data and today in daily_data[code].index:
                            pnl = float(daily_data[code].loc[today, "close"]) / pos["cost"] - 1
                            sell_candidates.append((code, pnl))
                    # 跌最多的在前
                    sell_candidates.sort(key=lambda x: x[1])
                    pending_sells = {code for code, _ in sell_candidates[:n_drop]}

                    # 不在池子里但被强制卖出规则保护的（持有不够天数的），保留
                    # 池子里的股票继续持有（不卖）
                else:
                    # ---- 原始全换逻辑 ----
                    pending_sells = current_codes - target_codes

                # 待买入
                new_codes = target_codes - current_codes
                # Dropout模式下限制单日买入数量
                if use_dropout:
                    new_codes = set(list(new_codes)[:n_drop])

                if new_codes:
                    # 估算可用资金
                    avail = cash
                    for code in pending_sells:
                        if code in positions:
                            # 用今日收盘价估算明天开盘卖出所得
                            if code in daily_data and today in daily_data[code].index:
                                est_price = float(daily_data[code].loc[today, "close"])
                                avail += positions[code]["shares"] * est_price * (1 - commission_sell - stamp_tax)

                    # 大盘择时：调整仓位
                    position_ratio = max_position_ratio
                    if use_market_timing and index_daily is not None and not index_daily.empty:
                        position_ratio = _get_market_regime(index_daily, today, ma_period)

                    invest_cash = avail * position_ratio
                    if invest_cash > 1000 and new_codes:
                        per_stock_cash = invest_cash / len(new_codes)
                        for code in new_codes:
                            pending_buys[code] = per_stock_cash

        # ================================================================
        # Step 4: 记录当日净值（收盘价估值）
        # ================================================================
        portfolio_value = cash
        for code, pos in positions.items():
            if code in daily_data and today in daily_data[code].index:
                portfolio_value += pos["shares"] * float(daily_data[code].loc[today, "close"])
            else:
                portfolio_value += pos["shares"] * pos["cost"]

        nav_history.append({"date": today, "nav": portfolio_value})

    # ---- 构建净值序列 ----
    nav_df = pd.DataFrame(nav_history).set_index("date")
    nav_df["return"] = nav_df["nav"].pct_change()
    nav_df["nav"] = nav_df["nav"] / nav_df["nav"].iloc[0]

    metrics = compute_metrics(nav_df)
    trades_df = pd.DataFrame(trade_records) if trade_records else pd.DataFrame()

    return {
        "nav_series": nav_df["nav"],
        "return_series": nav_df["return"],
        "metrics": metrics,
        "trades": trades_df,
    }


def _get_market_regime(
    index_daily: pd.DataFrame, today: pd.Timestamp, ma_period: int = 20
) -> float:
    """
    根据指数与 MA 的关系确定仓位比例
    > 1.0 表示在 MA 上方（可满仓），< 1.0 表示在 MA 下方（降低仓位）
    返回 0.0 ~ 1.0
    """
    # 取 today 及之前的数据
    mask = index_daily.index <= today
    hist = index_daily.loc[mask]
    if len(hist) < ma_period + 5:
        return 1.0

    close = hist["close"]
    ma = close.rolling(ma_period).mean()
    today_close = close.iloc[-1]
    today_ma = ma.iloc[-1]

    if pd.isna(today_ma) or today_ma <= 0:
        return 1.0

    ratio = today_close / today_ma

    # 仓位曲线：>1.02 满仓，0.98-1.02 八成，<0.98 半仓
    if ratio >= 1.02:
        return 1.0
    elif ratio >= 0.98:
        return 0.8
    else:
        return 0.5


def compute_atr(
    daily_data: dict[str, pd.DataFrame],
    code: str,
    date: pd.Timestamp,
    period: int = 14,
) -> float | None:
    """计算单只股票在指定日期的 ATR(14)"""
    if code not in daily_data:
        return None
    df = daily_data[code]
    if date not in df.index:
        return None

    idx = df.index.get_loc(date)
    if idx < period:
        return None

    window = df.iloc[max(0, idx - period + 1):idx + 1]
    if len(window) < period // 2:
        return None

    high = window["high"].astype(float)
    low = window["low"].astype(float)
    prev_close = df["close"].shift(1).loc[window.index].astype(float)

    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    return float(tr.mean())


def _get_limit_stocks(daily_data: dict[str, pd.DataFrame], date: pd.Timestamp) -> set:
    """返回当日涨跌停的股票代码集合"""
    limit_stocks = set()
    for code, df in daily_data.items():
        if date not in df.index:
            continue
        row = df.loc[date]
        try:
            close = float(row["close"])
            high = float(row["high"])
            low = float(row["low"])
        except (TypeError, ValueError):
            continue

        if high == low and high == close and close > 0:
            limit_stocks.add(code)
        if "pct_chg" in df.columns:
            pct = float(row["pct_chg"])
            if abs(pct) >= 9.5:
                limit_stocks.add(code)
    return limit_stocks


def compute_metrics(nav_df: pd.DataFrame) -> dict:
    returns = nav_df["return"].dropna()
    if returns.empty:
        return {}

    total_days = len(returns)
    years = total_days / 252

    total_return = nav_df["nav"].iloc[-1] - 1.0
    annual_return = (1 + total_return) ** (1 / years) - 1 if years > 0 else 0
    annual_vol = returns.std() * np.sqrt(252)
    sharpe = (annual_return - 0.03) / annual_vol if annual_vol > 0 else 0

    cummax = nav_df["nav"].cummax()
    drawdown = nav_df["nav"] / cummax - 1
    max_dd = drawdown.min()

    calmar = annual_return / abs(max_dd) if max_dd != 0 else 0
    win_rate_daily = (returns > 0).sum() / len(returns)
    monthly_returns = nav_df["nav"].resample("ME").last().pct_change().dropna()
    win_rate_monthly = (monthly_returns > 0).sum() / len(monthly_returns) if len(monthly_returns) > 0 else 0

    # 额外指标
    avg_turnover_pct = _estimate_turnover(nav_df)

    result = {
        "累计收益率": f"{total_return:.2%}",
        "年化收益率": f"{annual_return:.2%}",
        "年化波动率": f"{annual_vol:.2%}",
        "夏普比率": f"{sharpe:.2f}",
        "最大回撤": f"{max_dd:.2%}",
        "Calmar比率": f"{calmar:.2f}",
        "日胜率": f"{win_rate_daily:.2%}",
        "月胜率": f"{win_rate_monthly:.2%}",
        "回测年数": f"{years:.1f}",
    }
    if avg_turnover_pct is not None:
        result["日均换手率"] = f"{avg_turnover_pct:.1%}"
    return result


def _estimate_turnover(nav_df: pd.DataFrame) -> float | None:
    """估算平均单边日换手率"""
    # 用净值变化与收益的关系近似估算
    returns = nav_df["return"].dropna()
    if returns.empty:
        return None
    # 粗略估计：日换手率 = std(return - lag_return) 的某种关系
    # 此函数仅供展示，准确换手需从 trades 计算
    return None


def compute_benchmark_nav(index_daily: pd.DataFrame, dates: list[pd.Timestamp]) -> pd.Series:
    if index_daily.empty:
        return pd.Series(dtype=float)
    idx = index_daily.sort_index()
    valid = idx[idx.index.isin(dates)]
    if valid.empty:
        return pd.Series(dtype=float)
    nav = valid["close"] / valid["close"].iloc[0]
    return nav
