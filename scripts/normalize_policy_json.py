#!/usr/bin/env python3
"""标准化 Policy Heat JSON → 统一格式 → 入库 parquet"""
import sys, io, os, json, re
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
from datetime import date

# 申万一级行业标准名
STANDARD_INDUSTRIES = [
    "电子", "计算机", "通信", "传媒", "医药生物", "电力设备", "汽车",
    "机械设备", "国防军工", "有色金属", "基础化工", "银行", "非银金融",
    "房地产", "食品饮料", "家用电器", "纺织服饰", "商贸零售", "社会服务",
    "建筑装饰", "交通运输", "公用事业", "钢铁", "煤炭", "石油石化",
    "农林牧渔", "环保", "美容护理", "综合",
]

def clean_industry(name: str) -> str:
    """清理行业名：移除括号内的说明，映射到标准名"""
    name = name.strip()
    # 移除括号内容
    name = re.sub(r'[（(].+[）)]', '', name).strip()

    mapping = {
        "家电": "家用电器", "消费": "食品饮料", "券商": "非银金融",
        "创新药": "医药生物", "机器人": "机械设备", "智能制造": "机械设备",
        "人形机器人": "机械设备", "具身智能": "机械设备",
        "人工智能": "计算机", "AI应用": "计算机", "AI算力": "计算机",
        "国产AI生态": "计算机", "AI基础设施": "计算机", "AI": "计算机",
        "算力": "计算机", "国产算力": "电子",
        "智能汽车": "汽车", "新能源链": "电力设备", "新能源": "电力设备",
        "半导体": "电子", "半导体设备": "电子", "半导体材料": "电子",
        "设备材料": "电子", "芯片": "电子",
        "6G": "通信", "光模块": "通信", "数据中心": "通信",
        "稀土": "有色金属", "战略资源": "有色金属", "有色": "有色金属",
        "低空": "交通运输", "商业航天": "国防军工", "军工电子": "国防军工",
        "军工": "国防军工", "地产": "房地产", "地产链": "房地产",
        "出口制造": "机械设备", "出口链": "机械设备", "出口": "机械设备",
        "金融": "非银金融", "保险": "非银金融",
        "数据要素": "计算机", "消费服务": "社会服务",
        "先进制造": "机械设备", "设备更新": "机械设备", "设备更新链": "机械设备",
    }
    if name in mapping:
        return mapping[name]
    if name in STANDARD_INDUSTRIES:
        return name
    return name

def normalize_heat(value: float) -> float:
    """统一heat到 -3~+3 尺度"""
    if value > 5:  # 0-10尺度
        return round(value / 10 * 6 - 3, 2)
    elif value <= 3 and value >= -3:
        return value  # 已是 -3~+3
    elif 0 <= value <= 1:  # 0-1 尺度
        return round(value * 6 - 3, 2)
    return value

def normalize_half_life(value, default=365) -> int:
    """统一 half_life 到天数"""
    if isinstance(value, (int, float)):
        if value < 100:  # 月份
            return int(value * 30)
        return int(value)
    if isinstance(value, str):
        # "18-36个月" → 取中值
        m = re.match(r'(\d+)\s*[个\-~—]*\s*(\d+)?\s*[个]?\s*月', value)
        if m:
            if m.group(2):
                return (int(m.group(1)) + int(m.group(2))) // 2 * 30
            return int(m.group(1)) * 30
        # "24-48个月" pattern without 月
        m = re.match(r'(\d+)\s*[-~—]\s*(\d+)', value)
        if m:
            return (int(m.group(1)) + int(m.group(2))) // 2 * 30
    return default

def normalize_confidence(value: float) -> float:
    """统一 confidence 到 0~1"""
    if value > 1:
        return value / 100
    return round(float(value), 2)

def parse_file(filepath: str) -> list[dict]:
    text = Path(filepath).read_text(encoding="utf-8")

    # 按月份分割
    month_pattern = re.compile(r'(?:^|\n)(\d{2})[\.。]\s*(\d{1,2})\s*\n\s*\[', re.MULTILINE)
    # 匹配 YY.M 或 YY.MM 或 YY，MM 的月份标记

    # 更简单的策略：找 JSON数组之间的月份标记
    # 格式: "24.9\n[" 或 "24.10\n[" 或 "24，12\n["
    parts = re.split(r'\n(?=\d{2}[\.．，,]\s*\d{1,2}\s*\n\s*\[)', text)

    all_entries = []

    for part in parts:
        part = part.strip()
        if not part:
            continue

        # 提取月份
        month_match = re.match(r'(\d{2})[\.．，,]\s*(\d{1,2})\s*\n', part)
        if not month_match:
            # 可能月份标记在别的位置
            # 找 "24.9" 或 "25.1" 等
            m2 = re.search(r'(?:^|\n)(\d{2})[\.．，,]?\s*(\d{1,2})\s*$', part[:20], re.MULTILINE)
            if not m2:
                continue
            yy, mm = m2.group(1), m2.group(2)
        else:
            yy, mm = month_match.group(1), month_match.group(2)

        month_str = f"20{yy}-{int(mm):02d}"

        # 提取 JSON
        json_start = part.find('[')
        json_end = part.rfind(']')
        if json_start == -1 or json_end == -1:
            continue

        json_str = part[json_start:json_end+1]
        try:
            entries = json.loads(json_str)
        except json.JSONDecodeError as e:
            print(f"  ⚠️ {month_str}: JSON解析失败 - {e}")
            continue

        for entry in entries:
            ind = clean_industry(entry.get("industry", ""))
            heat = normalize_heat(float(entry.get("heat", 0)))
            hl_raw = entry.get("half_life", entry.get("half_life_months", 365))
            half_life = normalize_half_life(hl_raw)
            conf = normalize_confidence(float(entry.get("confidence", 0.7)))

            # reasoning_chain: 列表 → 字符串
            rc = entry.get("reasoning_chain", [])
            if isinstance(rc, list):
                rc = " → ".join(rc)

            all_entries.append({
                "month": month_str,
                "industry": ind,
                "heat": heat,
                "half_life_days": half_life,
                "confidence": conf,
                "is_strategic": heat >= 1.5,
                "tier": "S" if heat >= 2.0 else ("A" if heat >= 1.0 else ("B" if heat >= 0 else "C")),
                "reasoning_chain": rc[:500],
            })

    return all_entries


def main():
    src = Path("C:/Users/98366/Desktop/json整理.txt")
    if not src.exists():
        src = Path.home() / "Desktop" / "json整理.txt"
    if not src.exists():
        print("找不到 json整理.txt")
        return

    entries = parse_file(str(src))

    if not entries:
        print("未提取到任何条目")
        return

    df = pd.DataFrame(entries)

    # 去重
    df = df.drop_duplicates(subset=["month", "industry"], keep="last")

    # 统计
    print(f"\n  标准化完成: {len(df)} 条记录, {df['month'].nunique()} 个月份")
    print(f"\n  时间范围: {df['month'].min()} ~ {df['month'].max()}")
    print(f"  行业数: {df['industry'].nunique()}")
    print(f"\n  Heat分布:")
    for tier in ['S', 'A', 'B', 'C']:
        subset = df[df['tier'] == tier]
        if len(subset) > 0:
            inds = subset['industry'].value_counts().head(5).to_dict()
            items = ", ".join([f"{k}({v})" for k, v in inds.items()])
            print(f"    {tier}级 ({len(subset)}条): {items}")

    # 保存
    out_path = Path(__file__).parent.parent / "data" / "policy_heat_history.parquet"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)

    # 也保存 CSV 方便查看
    csv_path = Path(__file__).parent.parent / "data" / "policy_heat_history.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    print(f"\n  ✅ {out_path}")
    print(f"  ✅ {csv_path}")

    # ── 时间线摘要 ──
    print(f"\n  Policy Heat Timeline 摘要:")
    print(f"  {'月份':<10}", end="")
    for m in sorted(df['month'].unique()):
        print(f" {m}", end="")
    print()

    for ind in ["医药生物", "电子", "计算机", "汽车", "机械设备"]:
        subset = df[df["industry"] == ind].sort_values("month")
        if len(subset) == 0:
            continue
        print(f"  {ind:<10}", end="")
        for _, r in subset.iterrows():
            bar = "█" * max(1, int((r['heat'] + 3) / 6 * 10))
            print(f" {bar:<3}", end="")
        print()


if __name__ == "__main__":
    main()
