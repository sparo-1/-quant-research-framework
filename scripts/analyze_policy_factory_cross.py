#!/usr/bin/env python3
"""
Policy × Factory 交叉分析
回答: Policy Heat 能否领先 Factory Stage 6~12个月？
"""
import sys, io, os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
from datetime import date

ROOT = Path(__file__).parent.parent

# ══════════════════════════════════════════════════════════
# 1. 加载数据
# ══════════════════════════════════════════════════════════

# Policy Heat
ph_path = ROOT / "data" / "policy_heat_history.parquet"
ph = pd.read_parquet(ph_path)
ph["month"] = pd.to_datetime(ph["month"].astype(str) + "-01")

# Factory Signals
fs_path = ROOT / "output" / "factory_signals.parquet"
fs = pd.read_parquet(fs_path)
fs["month"] = pd.to_datetime(fs["month"].astype(str) + "-01")

# 行业映射（policy用标准名，factory用简称）
IND_MAP = {
    "电子": "电子", "计算机": "计算机", "通信": "通信", "传媒": "传媒",
    "医药生物": "医药生物", "电力设备": "电力设备", "汽车": "汽车",
    "机械设备": "机械设备", "国防军工": "国防军工", "有色金属": "有色金属",
    "基础化工": "基础化工", "银行": "银行", "非银金融": "非银金融",
    "房地产": "房地产", "食品饮料": "食品饮料", "家用电器": "家用电器",
    "建筑装饰": "建筑装饰", "交通运输": "交通运输", "公用事业": "公用事业",
    "钢铁": "钢铁", "煤炭": "煤炭", "石油石化": "石油石化",
    "农林牧渔": "农林牧渔", "纺织服饰": "纺织服饰", "商贸零售": "商贸零售",
    "社会服务": "社会服务", "环保": "环保",
}

# 工厂阶段 → 数值（用于相关性计算）
STAGE_SCORE = {
    "EXPLOSION": 4, "ACTIVE": 3, "IGNITION": 2,
    "WARNING": 1, "DORMANT": 0, "QUIET": 0,
    "DECLINE": -1, "DEATH": -2
}

# ══════════════════════════════════════════════════════════
# 2. 对齐数据
# ══════════════════════════════════════════════════════════

# 将 Policy Heat 按月+行业聚合（同一月可能有多条GPT评估）
ph_agg = ph.groupby(["month", "industry"])["heat"].mean().reset_index()

# 将 Factory 加入数值评分
fs["stage_score"] = fs["signal_stage"].map(STAGE_SCORE).fillna(0)

# 合并
merged = ph_agg.merge(
    fs[["month", "ind", "signal_stage", "stage_score", "entries", "winners"]],
    left_on=["month", "industry"], right_on=["month", "ind"], how="left"
)
merged["stage_score"] = merged["stage_score"].fillna(0)
merged["signal_stage"] = merged["signal_stage"].fillna("?")

print("=" * 70)
print("  Policy × Factory 交叉分析")
print(f"  Policy: {len(ph)} 条 → {ph_agg['industry'].nunique()} 行业 × {ph_agg['month'].nunique()} 月")
print(f"  Factory: {len(fs)} 条 → {fs['ind'].nunique()} 行业 × {fs['month'].nunique()} 月")
print(f"  对齐后: {len(merged)} 条")
print()

# ══════════════════════════════════════════════════════════
# 3. 领先关系分析
# ══════════════════════════════════════════════════════════

print("=" * 70)
print("  Q1: Policy Heat 与未来 Factory Stage 的相关性")
print("=" * 70)

lead_months = [0, 3, 6, 9, 12, 18]
results = []

for lead in lead_months:
    corr_data = []
    for ind in merged["industry"].unique():
        subset = merged[merged["industry"] == ind].sort_values("month").copy()
        if len(subset) < 6:
            continue
        subset["future_stage"] = subset["stage_score"].shift(-lead)
        valid = subset.dropna(subset=["heat", "future_stage"])
        if len(valid) >= 4:
            corr = valid["heat"].corr(valid["future_stage"])
            if not np.isnan(corr):
                corr_data.append({"industry": ind, "correlation": corr, "n": len(valid)})

    if corr_data:
        corr_df = pd.DataFrame(corr_data)
        avg_corr = corr_df["correlation"].mean()
        # 加权平均（按样本数加权）
        w_avg = np.average(corr_df["correlation"], weights=corr_df["n"])
        positive_pct = (corr_df["correlation"] > 0).mean() * 100
        sig_pct = (corr_df["correlation"] > 0.3).mean() * 100

        results.append({
            "lead_months": lead,
            "avg_corr": round(avg_corr, 3),
            "weighted_corr": round(w_avg, 3),
            "positive_pct": round(positive_pct, 1),
            "strong_pct": round(sig_pct, 1),
            "n_industries": len(corr_df)
        })

result_df = pd.DataFrame(results)
print(f"\n  {'领先月':<8} {'平均相关':>8} {'加权相关':>8} {'正相关%':>8} {'强相关%':>8} {'行业数':>6}")
print(f"  {'-'*50}")
for _, r in result_df.iterrows():
    marker = " ★" if r["avg_corr"] == result_df["avg_corr"].max() else ""
    print(f"  {r['lead_months']:>4}月    {r['avg_corr']:>+8.3f}  {r['weighted_corr']:>+8.3f}  {r['positive_pct']:>7.1f}%  {r['strong_pct']:>7.1f}%  {r['n_industries']:>5}{marker}")

# ══════════════════════════════════════════════════════════
# 4. 命中率分析
# ══════════════════════════════════════════════════════════

print()
print("=" * 70)
print("  Q2: P(EXPLOSION/ACTIVE | Policy Heat > 阈值)")
print("=" * 70)

hit_data = []
for lead in [6, 9, 12]:
    merged_lead = merged.copy()
    merged_lead["future_stage"] = merged_lead.groupby("industry")["signal_stage"].shift(-lead)
    merged_lead["future_score"] = merged_lead.groupby("industry")["stage_score"].shift(-lead)

    for thresh in [0.5, 1.0, 1.5, 2.0, 2.5]:
        high_policy = merged_lead[merged_lead["heat"] >= thresh]
        low_policy = merged_lead[merged_lead["heat"] < thresh]

        high_hit = high_policy.dropna(subset=["future_stage"])
        low_hit = low_policy.dropna(subset=["future_stage"])

        if len(high_hit) >= 5 and len(low_hit) >= 5:
            high_rate = (high_hit["future_score"] >= 3).mean()  # ACTIVE or EXPLOSION
            low_rate = (low_hit["future_score"] >= 3).mean()
            lift = high_rate / max(low_rate, 0.001)

            hit_data.append({
                "lead": lead, "threshold": thresh,
                "high_n": len(high_hit), "low_n": len(low_hit),
                "high_rate": round(high_rate * 100, 1),
                "low_rate": round(low_rate * 100, 1),
                "lift": round(lift, 2),
            })

hit_df = pd.DataFrame(hit_data)
for lead in [6, 9, 12]:
    sub = hit_df[hit_df["lead"] == lead]
    if sub.empty:
        continue
    print(f"\n  --- 领先 {lead} 个月 ---")
    print(f"  {'阈值':>6} {'高Policy组':>12} {'低Policy组':>12} {'提升倍数':>8}")
    print(f"  {'-'*42}")
    for _, r in sub.iterrows():
        print(f"  heat≥{r['threshold']:.1f}  {r['high_rate']:>6.1f}%({r['high_n']})  {r['low_rate']:>6.1f}%({r['low_n']})  {r['lift']:>6.1f}x")

# ══════════════════════════════════════════════════════════
# 5. 关键行业的逐月对齐
# ══════════════════════════════════════════════════════════

print()
print("=" * 70)
print("  Q3: 医药生物 — Policy Heat vs Factory Timeline")
print("=" * 70)

FOCUS_INDS = ["医药生物", "电子", "计算机"]

for ind in FOCUS_INDS:
    subset = merged[merged["industry"] == ind].sort_values("month").dropna(subset=["heat"])
    if len(subset) == 0:
        continue
    print(f"\n  {'─'*55}")
    print(f"  {ind}")
    print(f"  {'月份':<12} {'Policy':>6} {'Factory':>12} {'entries':>8} {'winners':>8}")
    print(f"  {'-'*50}")
    for _, r in subset.iterrows():
        m = r["month"].strftime("%Y-%m") if hasattr(r["month"], 'strftime') else str(r["month"])[:7]
        heat_bar = "▓" * max(1, int((r['heat'] + 3) / 6 * 10))
        print(f"  {m:<12} {r['heat']:>+5.1f} {heat_bar:<12} {str(r['signal_stage']):>12} {int(r['entries']) if pd.notna(r['entries']) else '?':>8} {int(r['winners']) if pd.notna(r['winners']) else '?':>8}")

# ══════════════════════════════════════════════════════════
# 6. 总结
# ══════════════════════════════════════════════════════════
print()
print("=" * 70)
print("  Summary")
print("=" * 70)

best_lead = result_df.loc[result_df["avg_corr"].idxmax()]
print(f"\n  最优领先期: Policy Heat 领先 Factory {int(best_lead['lead_months'])} 个月")
print(f"    平均相关: {best_lead['avg_corr']:.3f}")
print(f"    正相关行业占比: {best_lead['positive_pct']:.0f}%")
print(f"    强相关行业占比: {best_lead['strong_pct']:.0f}%")

# 找最佳阈值
if len(hit_df) > 0:
    best_hit = hit_df.loc[hit_df["lift"].idxmax()]
    print(f"\n  最优阈值组合: 领先{int(best_hit['lead'])}月 × heat≥{best_hit['threshold']}")
    print(f"    高Policy组命中率: {best_hit['high_rate']}%")
    print(f"    低Policy组命中率: {best_hit['low_rate']}%")
    print(f"    提升: {best_hit['lift']}x")

print(f"\n  结论:")
if best_lead["avg_corr"] > 0.2:
    print(f"  ✅ Policy Heat 领先 Factory {int(best_lead['lead_months'])} 个月具有正向预测力")
    print(f"     可以作为 Factory 的领先指标纳入观察层")
else:
    print(f"  ⚠️ 当前样本太小（仅22个月），相关性不足以得出统计结论")
    print(f"     需要更长时间序列（建议扩展到2013-2026）验证")

print(f"\n  文件: {ROOT / 'data' / 'policy_heat_history.parquet'}")
print(f"        {ROOT / 'output' / 'factory_signals.parquet'}")
print()
