#!/usr/bin/env python3
"""查看最新预警 — 读取 output/alerts/ 下最新的JSON文件并打印"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
from datetime import datetime
from src.config import OUTPUT_DIR


def main():
    alert_dir = OUTPUT_DIR / "alerts"
    if not alert_dir.exists():
        print("No alerts directory yet. Run daily_alert.py first.")
        return

    files = sorted(alert_dir.glob("*.json"))
    if not files:
        print("No alert files found.")
        return

    # 找最新的文件
    daily_files = sorted(alert_dir.glob("daily_*.json"), reverse=True)
    realtime_files = sorted(alert_dir.glob("alert_*.json"), reverse=True)

    print(f"Alert files: {len(daily_files)} daily + {len(realtime_files)} realtime\n")

    if daily_files:
        latest = daily_files[0]
        data = json.loads(latest.read_text(encoding="utf-8"))

        print("=" * 64)
        print(f"  每日预警  |  {data['date']}  |  {data['stock_count']} stocks")
        print("=" * 64)

        if data.get("alerts"):
            for item in data["alerts"]:
                for a in item["alerts"]:
                    emoji = {"red": "[!!]", "orange": "[! ]", "yellow": "[~ ]"}.get(a["level"], "[  ]")
                    chg = item.get("change_pct", 0)
                    print(f"  {emoji} [{a['level'].upper():6s}] {item['code']} {item['name']:6s} ({chg:+.1f}%)")
                    print(f"       {a['message']}")
                    print(f"       -> {a['suggestion']}")
                    print()
        else:
            print("  No alerts triggered.")

        if data.get("summary_stats"):
            s = data["summary_stats"]
            print(f"  --- Summary ---")
            print(f"  Avg Change: {s['avg_change']:+.2f}%")
            print(f"  Up: {s['up_count']}  Down: {s['down_count']}")
            print(f"  Avg RSI: {s['avg_rsi']}")
            print(f"  Overbought (RSI>70): {s['overbought_count']}  Oversold (RSI<30): {s['oversold_count']}")

    # 纸交状态
    paper_path = Path(__file__).parent.parent / "data" / "paper_ai_chain.json"
    if paper_path.exists():
        paper = json.loads(paper_path.read_text(encoding="utf-8"))
        print(f"\n  === Paper Account ===")
        print(f"  Capital: {paper['initial_capital']:>12,.0f}")
        print(f"  Value:   {paper['total_value']:>12,.0f}")
        print(f"  PnL:     {paper['total_pnl']:>+12,.0f}  ({paper['total_return_pct']:+.2f}%)")
        print(f"  Updated: {paper.get('last_updated', '?')}")

    print("=" * 64)


if __name__ == "__main__":
    main()
