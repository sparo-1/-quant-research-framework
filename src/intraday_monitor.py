"""
盘中实时监测引擎 — 分钟级指标 + 三级预警

架构:
  run_monitor.py (持续运行)
    ├── 每60秒拉取最新分钟线
    ├── 逐股计算指标 (RSI, 布林带, 均线偏离, 量比异动)
    ├── 触发条件判定 (黄/橙/红)
    └── 告警输出到 JSON → Claude 读取分析

零 AI token 消耗设计:
  - Python 本地计算所有指标
  - 只有告警触发时才通知 Claude
  - 大部分时间静默运行
"""

from dataclasses import dataclass, field, asdict
from pathlib import Path
from datetime import datetime, date, timedelta
from typing import Optional
import json
import time

import numpy as np
import pandas as pd
from loguru import logger


# ============================================================
# 告警数据模型
# ============================================================

@dataclass
class IntradayAlert:
    """单条盘中告警"""
    timestamp: str              # HH:MM:SS
    stock_code: str
    stock_name: str
    alert_type: str             # overbought / oversold / breakdown / breakout / vol_anomaly
    level: str                  # yellow / orange / red
    price: float
    change_pct: float           # 当日涨跌幅
    indicators: dict            # 触发的指标快照
    message: str                # 一句话描述
    suggestion: str             # 建议操作


@dataclass
class MonitorSnapshot:
    """单只股票的瞬时状态快照"""
    stock_code: str
    stock_name: str
    timestamp: str
    price: float
    prev_close: float
    change_pct: float
    # 均线
    ma5: float = 0
    ma10: float = 0
    ma20: float = 0
    ma60: float = 0
    # 技术指标
    rsi_14: float = 50
    bb_upper: float = 0
    bb_middle: float = 0
    bb_lower: float = 0
    bb_position: float = 0     # 价格在布林带中的位置 0-1
    # 量价
    vol_ratio: float = 1.0     # 当前量 / 近20日均量(同时间)
    vol_5min: float = 0        # 最近5分钟累计量
    # 分时
    vwap: float = 0            # 日内均价
    vwap_deviation: float = 0  # 偏离VWAP百分比
    # 日内高低
    intraday_high: float = 0
    intraday_low: float = 0
    intraday_high_pct: float = 0
    intraday_low_pct: float = 0


# ============================================================
# 指标计算
# ============================================================

def compute_snapshot(
    code: str,
    name: str,
    minute_df: pd.DataFrame,
    daily_df: pd.DataFrame | None = None,
) -> MonitorSnapshot | None:
    """
    从分钟数据计算当前状态快照。

    minute_df: index=time, columns=[open,high,low,close,volume,amount]
    daily_df: 用于计算日级别均线(可选)
    """
    if minute_df.empty or "close" not in minute_df.columns:
        return None

    close = minute_df["close"].astype(float)
    high = minute_df["high"].astype(float) if "high" in minute_df.columns else close
    low = minute_df["low"].astype(float) if "low" in minute_df.columns else close
    vol = minute_df["volume"].astype(float) if "volume" in minute_df.columns else pd.Series(0, index=close.index)

    latest = close.iloc[-1]
    latest_time = str(minute_df.index[-1])
    n = len(close)

    # 基础
    if daily_df is not None and "close" in daily_df.columns:
        daily_close = daily_df["close"].astype(float)
        if len(daily_close) >= 2:
            prev_close = float(daily_close.iloc[-2])
        else:
            prev_close = float(close.iloc[0])
    else:
        prev_close = float(close.iloc[0]) if n >= 1 else latest

    change_pct = float((latest / prev_close - 1) * 100) if prev_close > 0 else 0

    # 均线 (用分钟数据近似)
    ma5 = float(close.tail(5 * 5).mean()) if n >= 25 else latest  # ~5日均线(每周5h×5)
    ma10 = float(close.tail(10 * 5).mean()) if n >= 50 else latest
    ma20 = float(close.tail(20 * 5).mean()) if n >= 100 else latest
    ma60 = float(close.tail(60 * 5).mean()) if n >= 300 else latest

    # RSI(14) — 用分钟级别
    if n >= 15:
        delta = close.diff()
        gain = delta.clip(lower=0).tail(14).mean()
        loss = (-delta).clip(lower=0).tail(14).mean()
        if loss > 0:
            rs = gain / loss
            rsi = float(100 - 100 / (1 + rs))
        else:
            rsi = 100.0 if gain > 0 else 50.0
    else:
        rsi = 50.0

    # 布林带 (20周期, 2倍标准差)
    if n >= 20:
        bb_mid = float(close.tail(20).mean())
        bb_std = float(close.tail(20).std())
        bb_upper = bb_mid + 2 * bb_std
        bb_lower = bb_mid - 2 * bb_std
        bb_pos = (latest - bb_lower) / (bb_upper - bb_lower) if (bb_upper - bb_lower) > 0 else 0.5
    else:
        bb_mid, bb_upper, bb_lower, bb_pos = latest, latest, latest, 0.5

    # 量比 (今早至今 vs 近20日同时段均值)
    if n >= 20 and daily_df is not None and "volume" in daily_df.columns:
        today_vol = vol.sum()
        daily_vols = daily_df["volume"].astype(float).tail(20)
        avg_daily_vol = daily_vols.mean()
        vol_ratio = float(today_vol / avg_daily_vol * (240 / n)) if avg_daily_vol > 0 else 1.0
    else:
        vol_ratio = 1.0

    # 5分钟量
    vol_5min = float(vol.tail(5).sum()) if n >= 5 else 0

    # VWAP (日内)
    if "amount" in minute_df.columns:
        amount = minute_df["amount"].astype(float)
        typical_price = (high + low + close) / 3
        cum_vp = (typical_price * vol).sum()
        cum_vol = vol.sum()
        vwap = float(cum_vp / cum_vol) if cum_vol > 0 else latest
    else:
        vwap = latest
    vwap_dev = float((latest / vwap - 1) * 100) if vwap > 0 else 0

    # 日内高低
    i_high = float(high.max())
    i_low = float(low.min())
    i_high_pct = float((i_high / prev_close - 1) * 100) if prev_close > 0 else 0
    i_low_pct = float((i_low / prev_close - 1) * 100) if prev_close > 0 else 0

    return MonitorSnapshot(
        stock_code=code,
        stock_name=name,
        timestamp=latest_time,
        price=round(latest, 2),
        prev_close=round(prev_close, 2),
        change_pct=round(change_pct, 2),
        ma5=round(ma5, 2),
        ma10=round(ma10, 2),
        ma20=round(ma20, 2),
        ma60=round(ma60, 2),
        rsi_14=round(rsi, 1),
        bb_upper=round(bb_upper, 2),
        bb_middle=round(bb_mid, 2),
        bb_lower=round(bb_lower, 2),
        bb_position=round(bb_pos, 3),
        vol_ratio=round(vol_ratio, 2),
        vol_5min=round(vol_5min, 0),
        vwap=round(vwap, 2),
        vwap_deviation=round(vwap_dev, 2),
        intraday_high=round(i_high, 2),
        intraday_low=round(i_low, 2),
        intraday_high_pct=round(i_high_pct, 2),
        intraday_low_pct=round(i_low_pct, 2),
    )


# ============================================================
# 告警判定
# ============================================================

def check_alerts(snap: MonitorSnapshot) -> list[IntradayAlert]:
    """
    对单只股票的快照执行告警判定。

    返回触发的告警列表(可能多条)。
    """
    alerts = []
    ts = snap.timestamp

    # ---- 超买 ----
    overbought_signals = []
    if snap.rsi_14 > 80:
        overbought_signals.append(f"RSI={snap.rsi_14}")
    if snap.bb_position > 0.95:
        overbought_signals.append(f"BB_pos={snap.bb_position:.2f}")
    if snap.vwap_deviation > 3.0 and snap.change_pct > 5.0:
        overbought_signals.append(f"VWAP偏离={snap.vwap_deviation:.1f}%")

    if len(overbought_signals) >= 2:
        level = "orange" if len(overbought_signals) >= 3 or snap.rsi_14 > 90 else "yellow"
        alerts.append(IntradayAlert(
            timestamp=ts, stock_code=snap.stock_code, stock_name=snap.stock_name,
            alert_type="overbought", level=level,
            price=snap.price, change_pct=snap.change_pct,
            indicators={
                "rsi_14": snap.rsi_14, "bb_position": snap.bb_position,
                "vwap_deviation": snap.vwap_deviation,
            },
            message=f"超买: {', '.join(overbought_signals)}",
            suggestion="减仓1/3做反T" if level == "orange" else "注意回落风险，可小仓位做T",
        ))

    # ---- 超跌 ----
    oversold_signals = []
    if snap.rsi_14 < 20:
        oversold_signals.append(f"RSI={snap.rsi_14}")
    if snap.bb_position < 0.05:
        oversold_signals.append(f"BB_pos={snap.bb_position:.2f}")
    if snap.vwap_deviation < -3.0 and snap.change_pct < -5.0:
        oversold_signals.append(f"VWAP偏离={snap.vwap_deviation:.1f}%")

    if len(oversold_signals) >= 2:
        level = "orange" if len(oversold_signals) >= 3 or snap.rsi_14 < 10 else "yellow"
        alerts.append(IntradayAlert(
            timestamp=ts, stock_code=snap.stock_code, stock_name=snap.stock_name,
            alert_type="oversold", level=level,
            price=snap.price, change_pct=snap.change_pct,
            indicators={
                "rsi_14": snap.rsi_14, "bb_position": snap.bb_position,
                "vwap_deviation": snap.vwap_deviation,
            },
            message=f"超跌: {', '.join(oversold_signals)}",
            suggestion="加仓做正T" if level == "orange" else "关注反弹机会，可小仓试探",
        ))

    # ---- 破位 (向下跌破关键均线) ----
    breakdown_signals = []
    # 已跌破均线 且 此前在上方(刚刚跌破)
    if snap.price < snap.ma5:
        breakdown_signals.append(f"跌破MA5({snap.ma5})")
    if snap.price < snap.ma10:
        breakdown_signals.append(f"跌破MA10({snap.ma10})")

    if len(breakdown_signals) >= 2:
        alerts.append(IntradayAlert(
            timestamp=ts, stock_code=snap.stock_code, stock_name=snap.stock_name,
            alert_type="breakdown", level="orange",
            price=snap.price, change_pct=snap.change_pct,
            indicators={"ma5": snap.ma5, "ma10": snap.ma10, "ma20": snap.ma20},
            message=f"破位: {', '.join(breakdown_signals)}",
            suggestion="减仓1/2，等企稳再看",
        ))
    elif len(breakdown_signals) == 1 and snap.change_pct < -3.0:
        alerts.append(IntradayAlert(
            timestamp=ts, stock_code=snap.stock_code, stock_name=snap.stock_name,
            alert_type="breakdown", level="yellow",
            price=snap.price, change_pct=snap.change_pct,
            indicators={"ma5": snap.ma5, "ma10": snap.ma10, "ma20": snap.ma20},
            message=f"跌破均线+跌幅扩大: {breakdown_signals[0]}, 跌幅={snap.change_pct}%",
            suggestion="标记关注",
        ))

    # ---- 量异动 ----
    if snap.vol_ratio > 3.0:
        direction = "上涨放量" if snap.change_pct > 2 else ("下跌放量" if snap.change_pct < -2 else "平盘放量")
        alerts.append(IntradayAlert(
            timestamp=ts, stock_code=snap.stock_code, stock_name=snap.stock_name,
            alert_type="vol_anomaly",
            level="red" if snap.change_pct < -3 else ("orange" if snap.change_pct > 5 else "yellow"),
            price=snap.price, change_pct=snap.change_pct,
            indicators={"vol_ratio": snap.vol_ratio, "vol_5min": snap.vol_5min},
            message=f"量异动: {direction} 量比={snap.vol_ratio:.1f}x",
            suggestion="警惕出货" if snap.change_pct < 0 else "关注是否突破有效",
        ))

    # ---- 突破 (向上突破均线压力) ----
    if snap.price > snap.ma5 and snap.price > snap.ma10 and snap.vol_ratio > 1.5:
        # 刚刚站上
        above_ma20 = snap.price > snap.ma20 if snap.ma20 > 0 else False
        if above_ma20:
            alerts.append(IntradayAlert(
                timestamp=ts, stock_code=snap.stock_code, stock_name=snap.stock_name,
                alert_type="breakout", level="yellow",
                price=snap.price, change_pct=snap.change_pct,
                indicators={"ma5": snap.ma5, "ma10": snap.ma10, "ma20": snap.ma20, "vol_ratio": snap.vol_ratio},
                message=f"突破均线压力: 站上MA5/10/20, 量比={snap.vol_ratio:.1f}",
                suggestion="可小仓追入，设止损在MA10",
            ))

    return alerts


# ============================================================
# 批量监测
# ============================================================

def monitor_stocks(
    watchlist: dict[str, str],       # {code: name}
    minute_data: dict[str, pd.DataFrame],
    daily_data: dict[str, pd.DataFrame],
) -> list[IntradayAlert]:
    """批量监测，返回所有触发的告警"""
    all_alerts = []
    for code, name in watchlist.items():
        if code not in minute_data:
            continue
        daily = daily_data.get(code)

        snap = compute_snapshot(code, name, minute_data[code], daily)
        if snap is None:
            continue

        alerts = check_alerts(snap)
        all_alerts.extend(alerts)

    # 按级别排序: red > orange > yellow
    priority = {"red": 0, "orange": 1, "yellow": 2}
    all_alerts.sort(key=lambda a: priority.get(a.level, 3))
    return all_alerts


# ============================================================
# 持久化
# ============================================================

def save_alerts(alerts: list[IntradayAlert], output_dir: Path) -> Path | None:
    """保存告警到 JSON 文件，返回文件路径"""
    if not alerts:
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = output_dir / f"alert_{ts}.json"

    data = [asdict(a) for a in alerts]
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def format_alerts(alerts: list[IntradayAlert]) -> str:
    """格式化告警为可读文本"""
    if not alerts:
        return ""

    lines = []
    lines.append(f"\n{'='*60}")
    lines.append(f"  INTRADAY ALERTS  |  {datetime.now().strftime('%H:%M:%S')}  |  {len(alerts)} alerts")
    lines.append(f"{'='*60}")

    level_emoji = {"red": "!!", "orange": "! ", "yellow": "~ "}
    for a in alerts:
        prefix = level_emoji.get(a.level, "  ")
        lines.append(
            f"  {prefix} [{a.level.upper():6s}] {a.stock_code} {a.stock_name:8s} "
            f"| {a.price:8.2f} ({a.change_pct:+.2f}%) | {a.alert_type}"
        )
        lines.append(f"       {a.message}")
        lines.append(f"       -> {a.suggestion}")

    lines.append(f"{'='*60}")
    return "\n".join(lines)
