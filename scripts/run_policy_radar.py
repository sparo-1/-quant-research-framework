#!/usr/bin/env python3
"""
政策雷达 — 每日运行

用法:
  python scripts/run_policy_radar.py                  # 读取 policy_input.txt 并处理
  python scripts/run_policy_radar.py --show            # 只看当前政策评分
  python scripts/run_policy_radar.py --headline "..."  # 直接输入一条标题
  python scripts/run_policy_radar.py --clear           # 清空历史信号

逻辑:
  1. 读取 policy_input.txt（一行一条政策新闻标题）
  2. 自动归类行业 + 打分(-3到+3) + 置信度
  3. 追加到 data/policy_signals.json
  4. 指数衰减累积（半衰期90天，匹配政策→工厂约6个月滞后）
  5. 输出行业政策评分表 → 供 entry scan 使用
"""

import sys, io, os
import argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

from src.policy_radar import (
    process_daily_headlines, get_policy_scores,
    classify_headline, read_input_file,
    format_policy_table, compute_policy_bonus,
    POLICY_INPUT,
)
from datetime import date


def main():
    parser = argparse.ArgumentParser(description="政策雷达 — Policy Radar")
    parser.add_argument("--show", action="store_true", help="只看当前政策评分")
    parser.add_argument("--headline", "-H", type=str, help="直接输入一条标题")
    parser.add_argument("--clear", action="store_true", help="清空历史信号")
    parser.add_argument("--check-industry", "-I", type=str, help="查某行业的政策加分")
    args = parser.parse_args()

    # ── 只查看 ──
    if args.show:
        scores = get_policy_scores()
        print(f"\n  政策雷达 — {date.today()}")
        print("=" * 55)
        print(format_policy_table(scores, top_n=15))
        if not scores:
            print("\n  尚无政策信号。在 policy_input.txt 中添加标题后运行。")
        return

    # ── 查行业 ──
    if args.check_industry:
        scores = get_policy_scores()
        bonus = compute_policy_bonus(args.check_industry, scores)
        info = scores.get(args.check_industry, {})
        print(f"\n  {args.check_industry}: bonus={bonus:.1f}")
        if info:
            print(f"    policy_score={info.get('policy_score',0):+.1f}")
            print(f"    signals={info.get('raw_count',0)}")
            print(f"    trend={info.get('trend','?')}")
            print(f"    last_date={info.get('last_date','?')}")
        return

    # ── 清空 ──
    if args.clear:
        from src.policy_radar import POLICY_STORE, save_signals
        save_signals([])
        print("  政策信号已清空")
        return

    # ── 单条输入 ──
    if args.headline:
        result = process_daily_headlines([args.headline])
        print(f"\n  [{result['date']}] 处理 1 条标题")
        for s in result["today_signals"]:
            direction = "🟢" if s["score"] > 0 else ("🔴" if s["score"] < 0 else "⚪")
            print(f"    {direction} {s['industry']:<10} score={s['score']:+d} conf={s['confidence']:.0%}")
            print(f"       {s['reasoning']}")
        print(f"\n  [累计] {result['total_signals']} 条信号")
        print(format_policy_table(result["cumulative"], top_n=10))
        # 清空输入文件（已处理）
        return

    # ── 默认：从文件读取 ──
    headlines = read_input_file()
    if not headlines:
        print("  policy_input.txt 为空。")
        print("  用法：将政策新闻标题粘贴到 policy_input.txt（一行一条），然后运行此脚本。")
        print("  或: python scripts/run_policy_radar.py --headline \"标题内容\"")
        return

    print(f"\n  [{date.today()}] 处理 {len(headlines)} 条标题...")
    result = process_daily_headlines(headlines)

    for s in result["today_signals"]:
        direction = "🟢" if s["score"] > 0 else ("🔴" if s["score"] < 0 else "⚪")
        print(f"    {direction} {s['industry']:<10} score={s['score']:+d} conf={s['confidence']:.0%} [{s['horizon']}]")
        print(f"       {s['headline'][:80]}")

    print(f"\n  [累计] {result['total_signals']} 条信号")
    print(format_policy_table(result["cumulative"], top_n=10))

    # 处理完后清空输入文件
    POLICY_INPUT.write_text("# 政策新闻输入 — 一行一条标题\n", encoding="utf-8")
    print(f"\n  ✅ policy_input.txt 已清空（信号已保存到 data/policy_signals.json）")


if __name__ == "__main__":
    main()
