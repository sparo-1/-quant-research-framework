#!/usr/bin/env python3
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
"""
每日盘后预警 — AI产业链超买超卖检测 + 纸交盈亏更新

用法:
  python scripts/daily_alert.py                    # 检查全部AI链
  python scripts/daily_alert.py --watchlist         # 只检查关注池(17只)
  python scripts/daily_alert.py --pnl               # 只更新纸交盈亏
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from datetime import datetime, date

import numpy as np
import pandas as pd
from loguru import logger

from src.data_fetcher import _load_cache
from src.config import DAILY_DIR, OUTPUT_DIR
from src.notifier import push_daily_summary

# ── 加载AI链股票列表 ──────────────────────────

def load_ai_chain_codes(watchlist_only: bool = False) -> dict:
    """加载股票代码→名称映射"""
    if watchlist_only:
        wl = Path(__file__).parent.parent / "watchlist.txt"
        if wl.exists():
            codes = {}
            for line in wl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                code = line[:6]
                name = line[7:].strip() if len(line) > 7 else ""
                codes[code] = name
            return codes

    # 全量AI链
    wl = Path(__file__).parent.parent / "watchlist_ai_chain.txt"
    if wl.exists():
        codes = {}
        for line in wl.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            code = line[:6]
            name = line[7:].strip() if len(line) > 7 else ""
            codes[code] = name
        return codes
    return {}


# ── 日线指标计算 ──────────────────────────────

def compute_daily_indicators(df: pd.DataFrame) -> dict:
    """在日线DataFrame上计算技术指标"""
    if df.empty or "close" not in df.columns:
        return {}

    close = df["close"].astype(float)
    high = df["high"].astype(float) if "high" in df.columns else close
    low = df["low"].astype(float) if "low" in df.columns else close
    vol = df["volume"].astype(float) if "volume" in df.columns else pd.Series(0, index=close.index)

    n = len(close)
    latest = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if n >= 2 else latest
    chg_pct = round((latest / prev - 1) * 100, 2)

    # RSI(14)
    rsi = 50.0
    if n >= 15:
        delta = close.diff()
        gain = delta.clip(lower=0).tail(14).mean()
        loss = (-delta).clip(lower=0).tail(14).mean()
        if loss > 0:
            rs = gain / loss
            rsi = round(100 - 100 / (1 + rs), 1)
        elif gain > 0:
            rsi = 100.0

    # 布林带(20,2)
    bb_upper = bb_mid = bb_lower = latest
    bb_pos = 0.5
    if n >= 20:
        bb_mid = round(float(close.tail(20).mean()), 2)
        bb_std = float(close.tail(20).std())
        bb_upper = round(bb_mid + 2 * bb_std, 2)
        bb_lower = round(bb_mid - 2 * bb_std, 2)
        if bb_upper > bb_lower:
            bb_pos = round((latest - bb_lower) / (bb_upper - bb_lower), 3)

    # 均线
    ma5 = round(float(close.tail(5).mean()), 2) if n >= 5 else latest
    ma10 = round(float(close.tail(10).mean()), 2) if n >= 10 else latest
    ma20 = round(float(close.tail(20).mean()), 2) if n >= 20 else latest
    ma60 = round(float(close.tail(60).mean()), 2) if n >= 60 else latest

    # 量比
    vol_ratio = 1.0
    if n >= 21:
        avg_vol_20 = float(vol.tail(21).head(20).mean())
        today_vol = float(vol.iloc[-1])
        vol_ratio = round(today_vol / avg_vol_20, 2) if avg_vol_20 > 0 else 1.0

    # ATR(14)
    atr = 0.0
    if n >= 15:
        tr = pd.concat([high - low, (high - close.shift()).abs(), (low - close.shift()).abs()], axis=1).max(axis=1)
        atr = round(float(tr.tail(14).mean()), 2)

    # 近期高低点
    high_20d = round(float(high.tail(20).max()), 2) if n >= 20 else latest
    low_20d = round(float(low.tail(20).min()), 2) if n >= 20 else latest

    # 距20日高点/低点
    pct_from_high = round((latest / high_20d - 1) * 100, 2) if high_20d > 0 else 0
    pct_from_low = round((latest / low_20d - 1) * 100, 2) if low_20d > 0 else 0

    return {
        "date": str(df.index[-1].date()),
        "close": latest, "prev_close": prev, "change_pct": chg_pct,
        "rsi_14": rsi, "bb_upper": bb_upper, "bb_mid": bb_mid, "bb_lower": bb_lower,
        "bb_position": bb_pos, "ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60,
        "vol_ratio": vol_ratio, "atr_14": atr,
        "high_20d": high_20d, "low_20d": low_20d,
        "pct_from_high_20": pct_from_high, "pct_from_low_20": pct_from_low,
    }


# ── 预警判定 ──────────────────────────────────

def check_daily_alerts(code: str, name: str, ind: dict) -> list[dict]:
    """日线级别超买超卖判定"""
    alerts = []

    # ═══ 超买 ═══
    ob_flags = []
    if ind["rsi_14"] > 75:
        ob_flags.append(f"RSI={ind['rsi_14']}(>75)")
    if ind["bb_position"] > 0.95:
        ob_flags.append(f"布林上轨(位置={ind['bb_position']})")
    if ind["pct_from_high_20"] > -2:
        ob_flags.append(f"距20日高点仅{ind['pct_from_high_20']}%")
    if ind["vol_ratio"] < 0.5 and ind["change_pct"] > 2:
        ob_flags.append(f"缩量上涨(量比={ind['vol_ratio']})")

    if len(ob_flags) >= 2:
        level = "orange" if len(ob_flags) >= 3 or ind["rsi_14"] > 85 else "yellow"
        alerts.append({
            "type": "overbought", "level": level,
            "message": f"超买: {'; '.join(ob_flags)}",
            "suggestion": "减仓锁定利润" if level == "orange" else "注意回落，不追高",
        })

    # ═══ 超卖 ═══
    os_flags = []
    if ind["rsi_14"] < 25:
        os_flags.append(f"RSI={ind['rsi_14']}(<25)")
    if ind["bb_position"] < 0.05:
        os_flags.append(f"布林下轨(位置={ind['bb_position']})")
    if ind["pct_from_low_20"] < 2:
        os_flags.append(f"距20日低点仅{ind['pct_from_low_20']}%")
    if ind["vol_ratio"] > 2.0 and ind["change_pct"] < -3:
        os_flags.append(f"放量下跌(量比={ind['vol_ratio']})")

    if len(os_flags) >= 2:
        level = "orange" if len(os_flags) >= 3 or ind["rsi_14"] < 15 else "yellow"
        alerts.append({
            "type": "oversold", "level": level,
            "message": f"超卖: {'; '.join(os_flags)}",
            "suggestion": "可分批抄底" if level == "orange" else "关注反弹机会",
        })

    # ═══ 均线破位 ═══
    if ind["close"] < ind["ma10"] and ind["close"] < ind["ma20"]:
        alerts.append({
            "type": "breakdown", "level": "yellow",
            "message": f"跌破MA10({ind['ma10']})和MA20({ind['ma20']})",
            "suggestion": "减仓1/3，等企稳",
        })

    # ═══ 放量突破 ═══
    if ind["close"] > ind["ma5"] > ind["ma10"] and ind["vol_ratio"] > 1.5 and ind["change_pct"] > 2:
        alerts.append({
            "type": "breakout", "level": "yellow",
            "message": f"放量站上MA5/MA10, 量比={ind['vol_ratio']}",
            "suggestion": "可加仓，止损设MA10",
        })

    return alerts


# ── 纸交盈亏更新 ─────────────────────────────

PAPER_PATH = Path(__file__).parent.parent / "data" / "paper_ai_chain.json"


def update_paper_pnl(codes_dict: dict):
    """更新纸交持仓盈亏"""
    if not PAPER_PATH.exists():
        logger.warning("纸交文件不存在，跳过")
        return

    paper = json.loads(PAPER_PATH.read_text(encoding="utf-8"))
    total_value = 0
    total_cost = 0
    updated = []

    for pos in paper["positions"]:
        code = pos["code"]
        if code not in codes_dict:
            updated.append(pos)
            continue

        df = _load_cache(code, DAILY_DIR)
        if df is None or df.empty:
            updated.append(pos)
            continue

        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        current_price = float(df.iloc[-1]["close"])
        entry_price = pos["entry_price"]
        ret_pct = round((current_price / entry_price - 1) * 100, 2)

        # 初始均分仓位
        if pos["shares"] == 0:
            per_stock = paper["initial_capital"] / len(paper["positions"])
            pos["shares"] = int(per_stock / entry_price / 100) * 100  # 整手
            if pos["shares"] == 0:
                pos["shares"] = 100

        cost = pos["shares"] * entry_price
        value = pos["shares"] * current_price
        total_cost += cost
        total_value += value

        pos["current_price"] = round(current_price, 2)
        pos["return_pct"] = ret_pct
        pos["market_value"] = round(value, 2)
        pos["pnl"] = round(value - cost, 2)
        updated.append(pos)

    paper["positions"] = updated
    paper["total_cost"] = round(total_cost, 2)
    paper["total_value"] = round(total_value, 2)
    paper["total_pnl"] = round(total_value - total_cost, 2)
    paper["total_return_pct"] = round((total_value / total_cost - 1) * 100, 2) if total_cost > 0 else 0
    paper["last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    PAPER_PATH.write_text(json.dumps(paper, ensure_ascii=False, indent=2), encoding="utf-8")
    return paper


# ── Main ──────────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="每日盘后预警")
    parser.add_argument("--watchlist", action="store_true", help="只检查关注池")
    parser.add_argument("--pnl", action="store_true", help="只更新纸交盈亏")
    args = parser.parse_args()

    codes_dict = load_ai_chain_codes(watchlist_only=args.watchlist)
    if not codes_dict:
        logger.error("无股票列表")
        return

    today = date.today()

    # ── 纸交盈亏 ──
    paper = update_paper_pnl(codes_dict)
    if paper:
        print(f"\n  === 纸交账户 {paper.get('last_updated', '')} ===")
        print(f"  初始资金: ¥{paper['initial_capital']:,.0f}")
        print(f"  当前市值: ¥{paper['total_value']:,.0f}")
        print(f"  总盈亏:   ¥{paper['total_pnl']:+,.0f}  ({paper['total_return_pct']:+.2f}%)")

        # Top5 winners & losers
        positions = sorted(paper["positions"], key=lambda x: x.get("return_pct", 0), reverse=True)
        print(f"\n  Top 5 盈利:")
        for p in positions[:5]:
            print(f"    {p['code']} {p['name']:6s}  {p['entry_price']:>8.2f}→{p.get('current_price',0):>8.2f}  {p.get('return_pct',0):+8.2f}%")
        print(f"\n  Bottom 5 亏损:")
        for p in positions[-5:]:
            print(f"    {p['code']} {p['name']:6s}  {p['entry_price']:>8.2f}→{p.get('current_price',0):>8.2f}  {p.get('return_pct',0):+8.2f}%")

    if args.pnl:
        return

    # ── 日线预警 ──
    print(f"\n  === 每日技术预警 {today} ===")

    all_alerts = []
    summaries = []

    for code, name in codes_dict.items():
        df = _load_cache(code, DAILY_DIR)
        if df is None or df.empty:
            continue
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        ind = compute_daily_indicators(df)
        if not ind:
            continue

        alerts = check_daily_alerts(code, name, ind)
        if alerts:
            all_alerts.append({"code": code, "name": name, "indicators": ind, "alerts": alerts})

        summaries.append({
            "code": code, "name": name,
            "close": ind["close"], "change_pct": ind["change_pct"],
            "rsi": ind["rsi_14"], "vol_ratio": ind["vol_ratio"],
        })

    # 打印告警
    if all_alerts:
        print(f"\n  {'='*60}")
        print(f"  触发预警: {len(all_alerts)} 只股票")
        print(f"  {'='*60}")
        for item in sorted(all_alerts, key=lambda x: max(a["level"] for a in x["alerts"]), reverse=True):
            code, name = item["code"], item["name"]
            ind = item["indicators"]
            for a in item["alerts"]:
                emoji = {"red": "!!", "orange": "! ", "yellow": "~ "}.get(a["level"], "  ")
                print(f"\n  {emoji} [{a['level'].upper()}] {code} {name} ({ind['change_pct']:+.2f}%)")
                print(f"      {a['message']}")
                print(f"      -> {a['suggestion']}")
    else:
        print("\n  无预警触发，所有股票正常。")

    # 保存预警报告
    alert_dir = OUTPUT_DIR / "alerts"
    alert_dir.mkdir(parents=True, exist_ok=True)

    # 保存完整报告
    report = {
        "date": str(today),
        "stock_count": len(summaries),
        "alerts": [],
        "summary_stats": {},
    }

    if summaries:
        changes = [s["change_pct"] for s in summaries]
        rsis = [s["rsi"] for s in summaries]
        report["summary_stats"] = {
            "avg_change": round(np.mean(changes), 2),
            "up_count": sum(1 for c in changes if c > 0),
            "down_count": sum(1 for c in changes if c < 0),
            "avg_rsi": round(np.mean(rsis), 1),
            "overbought_count": sum(1 for r in rsis if r > 70),
            "oversold_count": sum(1 for r in rsis if r < 30),
        }

    for item in all_alerts:
        report["alerts"].append({
            "code": item["code"], "name": item["name"],
            "change_pct": item["indicators"]["change_pct"],
            "rsi": item["indicators"]["rsi_14"],
            "bb_position": item["indicators"]["bb_position"],
            "alerts": item["alerts"],
        })

    report_path = alert_dir / f"daily_{today.strftime('%Y%m%d')}.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    # 打印统计摘要
    if summaries:
        s = report["summary_stats"]
        print(f"\n  === 板块概览 ===")
        print(f"  平均涨跌: {s['avg_change']:+.2f}%")
        print(f"  上涨: {s['up_count']}只  下跌: {s['down_count']}只")
        print(f"  平均RSI: {s['avg_rsi']}")
        print(f"  超买(RSI>70): {s['overbought_count']}只  超卖(RSI<30): {s['oversold_count']}只")
        print(f"\n  报告: {report_path}")

    # 如果纸交有更新, 也打印
    if paper:
        print(f"\n  纸交: {PAPER_PATH}")

    # ── PushPlus 推送 ──
    if all_alerts:
        alert_lines = []
        for item in sorted(all_alerts, key=lambda x: max(a["level"] for a in x["alerts"]), reverse=True):
            code, name = item["code"], item["name"]
            ind = item["indicators"]
            for a in item["alerts"]:
                emoji = {"red": "🔴", "orange": "🟠", "yellow": "🟡"}.get(a["level"], "📌")
                alert_lines.append(
                    f"- {emoji} **{code} {name}** ({ind['change_pct']:+.2f}%)\n"
                    f"  {a['message']}  → {a['suggestion']}"
                )
        body = "\n".join(alert_lines)
    else:
        body = "今日无预警触发，所有股票正常。"

    if summaries:
        s = report["summary_stats"]
        extra = (
            f"\n\n---\n**板块概览**\n"
            f"- 平均涨跌: {s['avg_change']:+.2f}%\n"
            f"- 上涨: {s['up_count']}只  下跌: {s['down_count']}只\n"
            f"- 超买: {s['overbought_count']}只  超卖: {s['oversold_count']}只"
        )
        body += extra

    if paper:
        body += (
            f"\n\n---\n**纸交账户**\n"
            f"- 市值: ¥{paper['total_value']:,.0f}\n"
            f"- 盈亏: ¥{paper['total_pnl']:+,.0f} ({paper['total_return_pct']:+.2f}%)"
        )

    # 追加 Claude 指令
    cmds = []
    if all_alerts:
        for item in all_alerts:
            code, name = item["code"], item["name"]
            for a in item["alerts"]:
                atype = a.get("type", "")
                if atype == "overbought":
                    cmds.append(f"- `分析{code} {name} 超买，减仓时机和仓位建议`")
                elif atype == "oversold":
                    cmds.append(f"- `分析{code} {name} 超卖，抄底机会评估和仓位`")
                elif atype == "breakdown":
                    cmds.append(f"- `分析{code} {name} 跌破支撑位，止损策略`")
                elif atype == "breakout":
                    cmds.append(f"- `分析{code} {name} 放量突破，加仓计划和止损位`")
    cmds.append(f"- `运行今日选股分析`")
    cmds.append(f"- `生成明日操作计划`")
    body += "\n\n---\n**📋 发送给Claude（复制任意一条）**\n" + "\n".join(cmds)

    push_daily_summary(f"盘后预警 {today}", body)


if __name__ == "__main__":
    main()
