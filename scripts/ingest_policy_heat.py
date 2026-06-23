#!/usr/bin/env python3
"""
Policy Heat 入库 — 接收GPT结构化输出 → 写入 policy_heat_history.parquet

用法:
  python scripts/ingest_policy_heat.py --json '[...]'
  python scripts/ingest_policy_heat.py --file gpt_output.json

GPT输出格式（JSON数组）:
[
  {
    "date": "2026-06-15",
    "industry": "医药生物",
    "heat": 3,
    "half_life_days": 730,
    "confidence": 0.9,
    "is_strategic": true,
    "event_type": "支付体系改革",
    "event_summary": "医保局发布商保创新药目录预申报通知",
    "reasoning_chain": "商保支付体系建设→创新药支付能力提升→创新药放量→CXO需求增长→医药生物赢家生产能力提升",
    "duration_estimate": "2~4年",
    "source": "医保局",
    "related_industries": ["医药生物", "医疗服务"]
  }
]

字段说明:
  date:            事件日期 YYYY-MM-DD
  industry:        申万一级行业（主影响行业）
  heat:            -3(强利空) ~ +3(强利好)
  half_life_days:  影响半衰期（天），如90/180/365/730/1095/1825
  confidence:      置信度 0.0~1.0
  is_strategic:    是否国家战略级别（★★★★★）
  event_type:      事件类型: 产业扶持/支付改革/外部制裁/技术突破/货币政策/行业规则/财政刺激
  event_summary:   一句话概述
  reasoning_chain: A→B→C→D 产业链推理链
  duration_estimate: 影响持续估算，如 "2~4年"
  source:          来源: 国务院/发改委/工信部/财政部/医保局/国资委/美国商务部/...
  related_industries: 次影响行业列表
"""

import sys, io, os, json, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

import pandas as pd
from datetime import date


def validate_policy_heat(entries: list[dict]) -> list[str]:
    """验证GPT输出的结构完整性"""
    required = ["date", "industry", "heat", "half_life_days", "confidence", "reasoning_chain"]
    warnings = []
    for i, e in enumerate(entries):
        for field in required:
            if field not in e:
                warnings.append(f"条目{i}: 缺少必填字段 '{field}'")
        if "heat" in e and not (-3 <= e["heat"] <= 3):
            warnings.append(f"条目{i}: heat={e['heat']} 超出范围(-3~+3)")
        if "confidence" in e and not (0 <= e["confidence"] <= 1):
            warnings.append(f"条目{i}: confidence={e['confidence']} 超出范围(0~1)")
        if "is_strategic" not in e:
            e["is_strategic"] = False
        if "event_type" not in e:
            e["event_type"] = "其他"
        if "source" not in e:
            e["source"] = "未知"
        if "related_industries" not in e:
            e["related_industries"] = []
        if "duration_estimate" not in e:
            e["duration_estimate"] = "?"
    return warnings


def ingest(entries: list[dict], append: bool = True):
    """写入 policy_heat_history.parquet"""
    ROOT = Path(__file__).parent.parent
    parquet_path = ROOT / "data" / "policy_heat_history.parquet"

    new_df = pd.DataFrame(entries)

    if append and parquet_path.exists():
        existing = pd.read_parquet(parquet_path)
        # 去重：同日期+同行业+同heat
        if not existing.empty:
            key_cols = ["date", "industry", "heat"]
            merged = pd.concat([existing, new_df], ignore_index=True)
            merged = merged.drop_duplicates(subset=key_cols, keep="last")
            merged.to_parquet(parquet_path, index=False)
        else:
            new_df.to_parquet(parquet_path, index=False)
    else:
        new_df.to_parquet(parquet_path, index=False)

    return parquet_path


def load_history() -> pd.DataFrame:
    ROOT = Path(__file__).parent.parent
    parquet_path = ROOT / "data" / "policy_heat_history.parquet"
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    return pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description="Policy Heat 入库")
    parser.add_argument("--json", "-j", type=str, help="GPT输出的JSON数组字符串")
    parser.add_argument("--file", "-f", type=str, help="GPT输出的JSON文件路径")
    parser.add_argument("--show", "-s", action="store_true", help="查看当前Policy Heat历史")
    parser.add_argument("--clear", action="store_true", help="清空历史")
    args = parser.parse_args()

    if args.show:
        df = load_history()
        if df.empty:
            print("  (无记录)")
            return
        print(f"\n  Policy Heat History — {len(df)} 条记录\n")
        print(f"  {'日期':<12} {'行业':<10} {'热度':>4} {'半衰期':>6} {'置信':>5} {'战略':<5} {'类型':<10} {'来源':<10}")
        print(f"  {'-'*65}")
        for _, r in df.sort_values(["date", "heat"], ascending=[False, False]).iterrows():
            strategic = "★★★" if r.get("is_strategic", False) else ""
            print(f"  {str(r['date'])[:10]:<12} {r['industry']:<10} {r['heat']:>+4d} {r['half_life_days']:>5d}d {r['confidence']:>.2f} {strategic:<5} {r.get('event_type','?'):<10} {r.get('source','?'):<10}")
        return

    if args.clear:
        ROOT = Path(__file__).parent.parent
        parquet_path = ROOT / "data" / "policy_heat_history.parquet"
        if parquet_path.exists():
            parquet_path.unlink()
        print("  Policy Heat 历史已清空")
        return

    # 读取输入
    if args.file:
        entries = json.loads(Path(args.file).read_text(encoding="utf-8"))
    elif args.json:
        entries = json.loads(args.json)
    else:
        print("  请指定 --json 或 --file")
        return

    if not isinstance(entries, list):
        entries = [entries]

    # 验证
    warnings = validate_policy_heat(entries)
    if warnings:
        print("  ⚠️ 验证警告:")
        for w in warnings:
            print(f"    {w}")
        resp = input("\n  继续写入? [y/N] ")
        if resp.lower() != 'y':
            return

    # 写入
    path = ingest(entries)
    print(f"\n  ✅ {len(entries)} 条 Policy Heat 已写入: {path}")
    for e in entries:
        strategic = " [国家战略]" if e.get("is_strategic") else ""
        print(f"    {e['date']} {e['industry']:<10} heat={e['heat']:+d} t½={e['half_life_days']}d conf={e['confidence']:.0%}{strategic}")
        print(f"      {e.get('event_summary', '')[:80]}")


if __name__ == "__main__":
    main()
