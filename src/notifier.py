"""
PushPlus 推送模块 — 告警实时推送到微信

用法:
  from src.notifier import push_alert, push_daily_summary

  push_alert("超买预警", "600519 贵州茅台 RSI=85 超买, 建议减仓")
  push_daily_summary("2026-05-27 盘后预警", "3只超买, 1只超卖, 纸交盈亏+2.3%")

配置: 在项目根目录 push_config.json 存放 token
  {"token": "your_pushplus_token"}
获取 token: https://www.pushplus.plus/ 微信扫码关注公众号即可
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional

import requests
from loguru import logger

CONFIG_PATH = Path(__file__).parent.parent / "push_config.json"

# 告警去重: {(code, alert_type): last_push_timestamp}
_dedup_cache: dict[tuple, float] = {}
DEDUP_INTERVAL = 1800  # 同一股票同一类型30分钟内不重复推送


def _load_token() -> Optional[str]:
    if not CONFIG_PATH.exists():
        return None
    try:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        return cfg.get("token", "").strip() or None
    except Exception:
        return None


def _send(title: str, content: str) -> bool:
    """发送 PushPlus 推送, 返回是否成功"""
    token = _load_token()
    if not token:
        logger.warning("PushPlus token not configured, skipping push. "
                       "Set token in push_config.json")
        return False

    try:
        resp = requests.post(
            "http://www.pushplus.plus/send",
            json={
                "token": token,
                "title": title,
                "content": content,
                "template": "markdown",
            },
            timeout=10,
        )
        data = resp.json()
        if data.get("code") == 200:
            logger.info(f"PushPlus sent: {title}")
            return True
        else:
            logger.warning(f"PushPlus failed: {data}")
            return False
    except Exception as e:
        logger.error(f"PushPlus error: {e}")
        return False


def _dedup_key(code: str, alert_type: str) -> tuple:
    return (code, alert_type)


def push_alert(title: str, body: str, code: str = "", alert_type: str = "") -> bool:
    """
    推送单条盘中告警。code + alert_type 30分钟内去重。
    """
    import time
    if code and alert_type:
        key = _dedup_key(code, alert_type)
        now = time.time()
        if key in _dedup_cache and (now - _dedup_cache[key]) < DEDUP_INTERVAL:
            logger.debug(f"Suppressed dup alert: {key}")
            return False
        _dedup_cache[key] = now

    return _send(title, body)


def push_batch(title: str, alerts: list) -> bool:
    """
    批量推送告警列表。

    alerts: list[dict], 每个包含 code, name, alert_type, level, message, suggestion
    """
    if not alerts:
        return False

    import time
    now = time.time()

    # 去重过滤
    fresh = []
    for a in alerts:
        code = a.get("code", a.get("stock_code", ""))
        atype = a.get("alert_type", a.get("type", ""))
        key = _dedup_key(code, atype)
        if key in _dedup_cache and (now - _dedup_cache[key]) < DEDUP_INTERVAL:
            continue
        _dedup_cache[key] = now
        fresh.append(a)

    if not fresh:
        logger.debug("All alerts suppressed by dedup")
        return False

    # 构建 Markdown 内容
    lines = [
        f"## {title}",
        f"*{datetime.now().strftime('%H:%M:%S')}  |  {len(fresh)} 条告警*",
        "",
    ]

    level_icon = {"red": "🔴", "orange": "🟠", "yellow": "🟡",
                  "overbought": "📈", "oversold": "📉", "breakdown": "⚠️",
                  "breakout": "🚀", "vol_anomaly": "📊"}

    for a in fresh:
        code = a.get("code", a.get("stock_code", ""))
        name = a.get("name", a.get("stock_name", ""))
        lvl = a.get("level", "yellow")
        atype = a.get("alert_type", a.get("type", ""))
        price = a.get("price", 0)
        chg = a.get("change_pct", 0)
        msg = a.get("message", "")
        sug = a.get("suggestion", "")

        icon = level_icon.get(lvl, level_icon.get(atype, "📌"))
        lines.append(f"### {icon} {code} {name}")
        lines.append(f"**{msg}**")
        if price:
            lines.append(f"- 价格: {price:.2f}  |  涨跌: {chg:+.2f}%")
        if sug:
            lines.append(f"- 建议: {sug}")
        lines.append("")

    # 追加 Claude 指令
    claude_cmds = _generate_claude_commands(fresh)
    if claude_cmds:
        lines.append("---")
        lines.append("## 📋 发送给Claude（复制任意一条）")
        lines.extend(claude_cmds)

    return _send(title, "\n".join(lines))


def _generate_claude_commands(alerts: list) -> list[str]:
    """根据告警类型生成可操作的 Claude 指令"""
    cmd_map = {
        "overbought": lambda c, n: f"- `分析{c} {n} 超买，减仓时机和仓位建议`",
        "oversold": lambda c, n: f"- `分析{c} {n} 超卖，抄底机会评估和仓位`",
        "breakdown": lambda c, n: f"- `分析{c} {n} 跌破支撑位，止损策略`",
        "breakout": lambda c, n: f"- `分析{c} {n} 放量突破，加仓计划和止损位`",
        "vol_anomaly": lambda c, n: f"- `分析{c} {n} 成交量异动，风险评估`",
    }
    cmds = []
    seen = set()
    for a in alerts:
        code = a.get("code", a.get("stock_code", ""))
        name = a.get("name", a.get("stock_name", ""))
        atype = a.get("alert_type", a.get("type", ""))
        key = (code, atype)
        if key in seen:
            continue
        seen.add(key)
        if atype in cmd_map:
            cmds.append(cmd_map[atype](code, name))
    return cmds


def push_daily_summary(title: str, summary: str) -> bool:
    """推送盘后摘要"""
    content = f"## {title}\n\n{summary}"
    return _send(title, content)
