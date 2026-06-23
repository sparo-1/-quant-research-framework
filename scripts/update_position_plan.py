#!/usr/bin/env python3
"""
每日仓位计划更新 — 基于 position_plan_8M 结构，填入最新行情+预警

用法:
  python scripts/update_position_plan.py            # 终端打印
  python scripts/update_position_plan.py --save     # 保存到 output/position/
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import re
from datetime import date, datetime

import numpy as np
import pandas as pd
from loguru import logger

from src.config import DAILY_DIR, OUTPUT_DIR
from src.data_fetcher import _load_cache
from scripts.daily_alert import compute_daily_indicators, check_daily_alerts

ROOT = Path(__file__).parent.parent
PLAN_FILE = ROOT / "data" / "position_plan_8M.txt"

# ── 从 plan 文本提取股票列表 ──────────────────

def parse_plan_stocks() -> list[dict]:
    """解析 position_plan_8M.txt，提取每只股票的板块、股数和备注"""
    if not PLAN_FILE.exists():
        logger.error(f"找不到仓位计划: {PLAN_FILE}")
        return []

    text = PLAN_FILE.read_text(encoding="utf-8")
    stocks = []

    # 匹配新格式: 代码 名称   股数股  备注
    # 例如: 300308 中际旭创   200股   光模块龙头，今日唯一抗跌股日内+3%
    pattern = re.compile(
        r'^\s*(\d{6})\s+(\S+)\s+(\d+)股',
        re.MULTILINE
    )

    # 匹配板块标题: # ===== 板块名 (N只) =====
    section_pattern = re.compile(r'^#\s*=+\s+(.+?)\s*\(\d+只\)\s*=+')

    current_sector = "?"
    for line in text.splitlines():
        # 跳过纯注释行
        if line.strip().startswith("#") and "=====" in line:
            m = section_pattern.search(line)
            if m:
                current_sector = m.group(1).strip()
            continue

        # 跳过其他注释行
        if line.strip().startswith("#") and not any(c.isdigit() for c in line[:20]):
            continue

        m = pattern.search(line)
        if m:
            # 提取备注（股数后面的内容）
            rest = line[m.end():].strip()
            note = rest if rest else ""

            stocks.append({
                "code": m.group(1),
                "name": m.group(2),
                "shares": int(m.group(3)),
                "sector": current_sector,
                "note": note,
            })

    return stocks


# ── 行情注入 ────────────────────────────────

def enrich_stocks(stocks: list[dict]) -> list[dict]:
    """给每只股票注入今日行情 + 预警"""
    enriched = []

    for s in stocks:
        code = s["code"]
        name = s["name"]

        df = _load_cache(code, DAILY_DIR)
        if df is None or df.empty:
            s.update({
                "close": None, "change_pct": None, "rsi": None,
                "ma5": None, "ma20": None,
                "vol_ratio": None, "alerts": [], "signal": "NO_DATA",
            })
            enriched.append(s)
            continue

        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        ind = compute_daily_indicators(df)
        alerts = check_daily_alerts(code, name, ind)

        # 综合信号
        signal = "HOLD"
        alert_types = [a["type"] for a in alerts]
        alert_levels = [a["level"] for a in alerts]
        if "orange" in alert_levels:
            signal = "REDUCE"
        elif "breakdown" in alert_types:
            signal = "WATCH"
        elif "breakout" in alert_types:
            signal = "ADD"

        s.update({
            "close": ind["close"],
            "change_pct": ind["change_pct"],
            "rsi": ind["rsi_14"],
            "ma5": ind["ma5"],
            "ma20": ind["ma20"],
            "vol_ratio": ind["vol_ratio"],
            "bb_position": ind["bb_position"],
            "pct_from_high": ind["pct_from_high_20"],
            "alerts": [a["message"] for a in alerts],
            "suggestions": [a["suggestion"] for a in alerts],
            "signal": signal,
        })
        enriched.append(s)

    return enriched


# ── 格式化输出 ──────────────────────────────

def format_report(stocks: list[dict]) -> str:
    """生成可读文本报告"""
    today = date.today()
    lines = []
    lines.append("#" * 70)
    lines.append(f"# 实际持仓仓位日报  |  {today}")
    lines.append("#" * 70)

    # 按板块分组
    sectors = {}
    for s in stocks:
        sec = s.get("sector", "?")
        if sec not in sectors:
            sectors[sec] = []
        sectors[sec].append(s)

    # 信号排序: REDUCE > WATCH > ADD > HOLD > NO_DATA
    priority = {"REDUCE": 0, "WATCH": 1, "ADD": 2, "HOLD": 3, "NO_DATA": 4}

    for sec_name, sec_stocks in sectors.items():
        lines.append(f"\n{'='*70}")
        lines.append(f"  {sec_name}  ({len(sec_stocks)}只)")
        lines.append(f"{'='*70}")

        sec_stocks.sort(key=lambda x: priority.get(x.get("signal", "?"), 5))

        for s in sec_stocks:
            code = s["code"]
            name = s["name"]
            shares = s.get("shares", 0)
            close = s.get("close")
            chg = s.get("change_pct")
            rsi = s.get("rsi")
            signal = s.get("signal", "?")
            note = s.get("note", "")

            # 信号图标
            icons = {"REDUCE": "!!", "WATCH": "~", "ADD": "+", "HOLD": "=", "NO_DATA": "?"}
            icon = icons.get(signal, " ")

            if close is None:
                lines.append(f"  {icon} {code} {name:<6s}  {shares}股  [无数据]")
                continue

            # RSI 着色标识
            rsi_mark = ""
            if rsi and rsi > 80:
                rsi_mark = " HOT"
            elif rsi and rsi > 70:
                rsi_mark = " warm"
            elif rsi and rsi < 30:
                rsi_mark = " cold"

            # 计算市值
            market_value = close * shares if close and shares else 0

            lines.append(
                f"  {icon} {code} {name:<6s}  "
                f"{shares}股  ¥{close:<10.2f}  "
                f"市值¥{market_value:,.0f}  {chg:>+7.2f}%  "
                f"RSI={rsi}{rsi_mark}  [{signal}]"
            )
            if note:
                lines.append(f"         {note}")

            # 预警详情
            for alert_msg in s.get("alerts", []):
                lines.append(f"         -> {alert_msg}")

    # ── 摘要统计 ──
    valid = [s for s in stocks if s.get("close") is not None]
    if valid:
        reduces = [s for s in valid if s.get("signal") == "REDUCE"]
        watches = [s for s in valid if s.get("signal") == "WATCH"]
        adds = [s for s in valid if s.get("signal") == "ADD"]
        no_data = [s for s in stocks if s.get("close") is None]

        changes = [s["change_pct"] for s in valid]
        rsis = [s["rsi"] for s in valid if s["rsi"] is not None]
        total_value = sum(s.get("close", 0) * s.get("shares", 0) for s in valid)

        lines.append(f"\n{'='*70}")
        lines.append(f"  摘要: {len(valid)}只有数据 / {len(stocks)}只总计"
                     f"  |  总市值 ¥{total_value:,.0f}")
        lines.append(f"  均价涨跌: {np.mean(changes):+.2f}%  |  "
                     f"上涨{sum(1 for c in changes if c > 0)}只 / "
                     f"下跌{sum(1 for c in changes if c < 0)}只")
        lines.append(f"  平均RSI: {np.mean(rsis):.1f}")
        lines.append(f"  减仓: {len(reduces)}只  |  关注: {len(watches)}只  |  "
                     f"可加: {len(adds)}只  |  无数据: {len(no_data)}只")
        lines.append(f"{'='*70}")

    return "\n".join(lines)


# ── 主入口 ────────────────────────────────

def main():
    import argparse
    parser = argparse.ArgumentParser(description="每日仓位计划更新")
    parser.add_argument("--save", action="store_true", help="保存到文件")
    args = parser.parse_args()

    logger.info("解析仓位计划...")
    stocks = parse_plan_stocks()
    logger.info(f"  提取 {len(stocks)} 只股票")

    logger.info("注入今日行情...")
    enriched = enrich_stocks(stocks)

    report = format_report(enriched)
    print(report)

    if args.save:
        pos_dir = OUTPUT_DIR / "position"
        pos_dir.mkdir(parents=True, exist_ok=True)
        today = date.today().strftime("%Y%m%d")
        path = pos_dir / f"position_plan_{today}.txt"
        path.write_text(report, encoding="utf-8")
        logger.info(f"已保存: {path}")

        # 同时保存 JSON 给 workflow 汇总用
        json_path = pos_dir / f"position_{today}.json"
        json_path.write_text(
            json.dumps(enriched, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
