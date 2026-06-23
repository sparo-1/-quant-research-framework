#!/usr/bin/env python3
"""
每日新闻分析 — 接收新闻文本，输出结构化行业影响评估

用法1 (手动输入):
  python scripts/daily_news.py --input news.txt

用法2 (读取JSON):
  python scripts/daily_news.py --json '{"title":"...","source":"...","summary":"..."}'

用法3 (交互式):
  python scripts/daily_news.py --interactive

输入格式 (news.txt):
  ---
  title: 习近平同美国总统特朗普举行会谈
  source: 新闻联播
  category: 宏观政策
  summary: 双方同意构建中美建设性战略稳定关系，为未来3年中美关系提供战略指引
  ---
  title: 国家数据局提出以数招商新模式
  source: 央视财经
  category: 产业政策
  summary: 推动数据要素市场化，开展场景招商试点
  ---
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import re
from loguru import logger

from src.news_analyzer import (
    NewsItem, SectorImpact, DailyBrief,
    analyze_news_item, generate_daily_brief,
    save_brief, brief_to_dataframe,
    map_keywords_to_industries,
)
from src.config import OUTPUT_DIR


def parse_news_file(filepath: str) -> list[NewsItem]:
    """解析 markdown-frontmatter 风格的新闻文件"""
    text = Path(filepath).read_text(encoding="utf-8")
    blocks = text.split("---")
    items = []

    for block in blocks:
        block = block.strip()
        if not block:
            continue
        fields = {}
        current_key = None
        for line in block.split("\n"):
            m = re.match(r"^(\w+):\s*(.*)", line)
            if m:
                current_key = m.group(1)
                fields[current_key] = m.group(2)
            elif current_key and line.strip():
                fields[current_key] += " " + line.strip()

        if "title" in fields:
            items.append(NewsItem(
                title=fields.get("title", ""),
                source=fields.get("source", "未知"),
                summary=fields.get("summary", ""),
                category=fields.get("category", "其他"),
            ))
    return items


def parse_json_input(json_str: str) -> list[NewsItem]:
    """解析 JSON 格式的新闻输入"""
    data = json.loads(json_str)
    if isinstance(data, dict):
        data = [data]
    return [NewsItem(
        title=d.get("title", ""),
        source=d.get("source", "未知"),
        summary=d.get("summary", ""),
        category=d.get("category", "其他"),
    ) for d in data]


def main():
    import argparse
    parser = argparse.ArgumentParser(description="每日新闻分析")
    parser.add_argument("--input", "-i", type=str, help="新闻文本文件路径")
    parser.add_argument("--json", "-j", type=str, help="JSON 格式新闻")
    parser.add_argument("--interactive", "-I", action="store_true", help="交互式输入")
    parser.add_argument("--regime", "-r", type=str, default="neutral",
                        choices=["risk_on", "risk_off", "neutral"],
                        help="市场环境判断")
    parser.add_argument("--regime-reason", type=str, default="", help="市场环境判断依据")
    parser.add_argument("--output", "-o", type=str, help="输出目录")
    args = parser.parse_args()

    # 获取新闻
    news_items = []
    if args.input:
        news_items = parse_news_file(args.input)
    elif args.json:
        news_items = parse_json_input(args.json)
    elif args.interactive:
        print("输入新闻（每行一条JSON，Ctrl+D结束）:")
        lines = []
        try:
            while True:
                line = input()
                lines.append(line)
        except EOFError:
            pass
        if lines:
            news_items = parse_json_input("[" + ",".join(lines) + "]")
    else:
        print("请指定 --input, --json 或 --interactive")
        print("示例: python scripts/daily_news.py --input news.txt")
        sys.exit(1)

    if not news_items:
        print("未读取到任何新闻")
        sys.exit(1)

    logger.info(f"分析 {len(news_items)} 条新闻...")

    # 逐条分析
    all_impacts = []
    for item in news_items:
        logger.info(f"  [{item.source}] {item.title[:50]}...")
        impacts = analyze_news_item(item)
        all_impacts.extend(impacts)
        for imp in impacts:
            direction = "+" if imp.score > 0 else ("-" if imp.score < 0 else "~")
            logger.info(f"    {direction} {imp.industry} (score={imp.score}, conf={imp.confidence:.0%})")

    # 生成简报
    brief = generate_daily_brief(
        news_items=news_items,
        market_regime=args.regime,
        regime_reasoning=args.regime_reason,
    )

    # 保存
    output_dir = Path(args.output) if args.output else OUTPUT_DIR / "news"
    path = save_brief(brief, output_dir)

    # 打印摘要
    print("\n" + "=" * 60)
    print(f"  {brief.date} 每日新闻简报")
    print("=" * 60)
    print(f"  市场环境: {brief.market_regime.upper()}")
    print(f"  核心主题:")
    for t in brief.top_themes:
        print(f"    - {t}")
    print(f"  行业影响 Top10:")
    for si in brief.sector_impacts[:10]:
        bar = "=" * abs(si.score) + "-" * (3 - abs(si.score))
        direction = "LONG" if si.score > 0 else ("SHORT" if si.score < 0 else "NEUTRAL")
        print(f"    [{direction}] {si.industry:8s} {bar} conf={si.confidence:.0%} {si.horizon}")
    if brief.risk_alerts:
        print(f"  风险提醒:")
        for r in brief.risk_alerts:
            print(f"    ! {r}")
    print(f"\n  简报: {path}")
    print("=" * 60)

    # 输出 DataFrame（给 module 3）
    df = brief_to_dataframe(brief)
    if not df.empty:
        print("\n  → Module 3 可直接读取:")
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
