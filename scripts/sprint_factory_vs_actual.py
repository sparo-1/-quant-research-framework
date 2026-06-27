#!/usr/bin/env python3
"""
Sprint 10天回测：Factory躺平 vs 实际操作
==========================================
6/16(Sprint启动) → 6/25(今天午盘)
"""
import sys, io
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
from pathlib import Path

DAILY_DIR = Path("data/daily")
START_DATE = '2026-06-16'
END_DATE = '2026-06-25'

# Factory躺平组合 — 2026-05 ACTIVE/IGNITION行业中的WINNER股票
FACTORY_PORTFOLIO = {
    '000100': 'TCL科技',      '002371': '北方华创',
    '300604': '长川科技',      '300661': '圣邦股份',
    '600460': '士兰微',        '688041': '海光信息',
    '601138': '工业富联',      '603259': '药明康德',
    '603688': '石英股份',      '000977': '浪潮信息',
}

# Sprint当前持仓
SPRINT_HOLDINGS = {
    '603688': ('石英股份', 4600, 75.94),
    '000100': ('TCL科技', 20000, 5.071),
    '300604': ('长川科技', 400, 275.61),
    '002916': ('深南电路', 200, 431.58),
    '688234': ('天岳先进', 400, 157.23),
    '688183': ('生益电子', 400, 139.05),
    '300623': ('捷捷微电', 1200, 43.03),
    '300759': ('康龙化成', 1000, 26.678),
}


def load_price(code):
    prefix = code[:3]
    f = DAILY_DIR / prefix / f"{code}_2026.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date")
    return df['close'].sort_index()


def get_price_at(series, target_date, direction='before'):
    """获取最接近target_date的价格"""
    avail = series.index
    if direction == 'before':
        mask = avail <= pd.Timestamp(target_date)
    else:
        mask = avail >= pd.Timestamp(target_date)
    idx = avail[mask]
    if len(idx) == 0:
        return None, None
    return idx[-1] if direction == 'before' else idx[0], float(series.loc[idx[-1] if direction == 'before' else idx[0]])


print("=" * 80)
print("  FACTORY 躺平 vs SPRINT 实际操作 — 10天回测 (6/16 → 6/25 午盘)")
print("=" * 80)

# ============ Factory躺平 ============
factory_details = []
for code, name in FACTORY_PORTFOLIO.items():
    s = load_price(code)
    if s is None:
        continue
    start_idx, p_start = get_price_at(s, START_DATE, 'before')
    if start_idx is None:
        after_idx, p_start = get_price_at(s, START_DATE, 'after')
        start_idx = after_idx
    if start_idx is None or p_start is None:
        continue
    end_idx, p_end = get_price_at(s, END_DATE, 'before')
    if end_idx is None or p_end is None:
        continue
    ret = (p_end / p_start - 1) * 100
    factory_details.append({'code': code, 'name': name, 'ret': ret, 'p_start': p_start, 'p_end': p_end, 'start_dt': str(start_idx)[:10]})

print(f"\n  📦 Factory躺平组合 (等权10只, 买入不动)")
print(f"  {'代码':<10} {'名称':<10} {'起始':<12} {'起始价':>8} {'现价':>8} {'收益':>8}")
print(f"  {'─'*65}")
for d in sorted(factory_details, key=lambda x: -x['ret']):
    emoji = '🔥' if d['ret'] > 10 else '🟢' if d['ret'] > 0 else '🔴'
    print(f"  {d['code']:<10} {d['name']:<10} {d['start_dt']:<12} {d['p_start']:>8.2f} {d['p_end']:>8.2f} {emoji} {d['ret']:>+7.2f}%")

avg_factory = sum(d['ret'] for d in factory_details) / len(factory_details)
print(f"  {'─'*65}")
print(f"  {'等权平均':>52} {avg_factory:>+8.2f}%")
print(f"  100万 → {1000000*(1+avg_factory/100):,.0f}元  (+{avg_factory*10000:,.0f}元)")

# ============ Sprint实际 ============
print(f"\n\n  📊 Sprint实际操作 (当前持仓)")
print(f"  {'代码':<10} {'名称':<10} {'股数':>6} {'成本':>8} {'现价':>8} {'市值':>10} {'浮盈':>10} {'%':>8}")
print(f"  {'─'*80}")

total_val, total_cost = 0, 0
sprint_items = []
for code, (name, shares, cost) in SPRINT_HOLDINGS.items():
    s = load_price(code)
    if s is None:
        continue
    _, price = get_price_at(s, END_DATE, 'before')
    if price is None:
        continue
    mkt = shares * price
    pnl = mkt - shares * cost
    pnl_pct = (price / cost - 1) * 100
    total_val += mkt
    total_cost += shares * cost
    sprint_items.append({'code': code, 'name': name, 'shares': shares, 'cost': cost, 'price': price, 'mkt': mkt, 'pnl': pnl, 'pnl_pct': pnl_pct})

for d in sorted(sprint_items, key=lambda x: -x['pnl']):
    emoji = '🔥' if d['pnl_pct'] > 10 else '🟢' if d['pnl_pct'] > 0 else '🔴'
    print(f"  {d['code']:<10} {d['name']:<10} {d['shares']:>6} {d['cost']:>8.2f} {d['price']:>8.2f} {d['mkt']:>10,.0f} {d['pnl']:>+10,.0f} {emoji} {d['pnl_pct']:>+7.2f}%")

unrealized = total_val - total_cost
# 已实现盈亏(根据用户交易记录估算)
realized = 22000 + 18000 + 8706 + 1000 - 10000 - 1250  # ≈ 38456
est_assets = total_val + (1_000_000 - total_cost) + realized
sprint_ret = (est_assets / 1_000_000 - 1) * 100

print(f"\n  持仓市值: {total_val:,.0f}元 | 成本: {total_cost:,.0f}元")
print(f"  持仓浮盈: {unrealized:+,.0f}元 | 已实现: {realized:+,.0f}元")
print(f"  估算总资产: {est_assets:,.0f}元 | 收益率: {sprint_ret:+.2f}%")

# ============ 对比 ============
print(f"\n\n  {'='*80}")
print(f"  📊 最终对比")
print(f"  {'='*80}")
print(f"  Factory躺平(等权10只):  100万 → {1000000*(1+avg_factory/100):,.0f}元  ({avg_factory:+.2f}%)")
print(f"  Sprint实际操作(8只):     100万 → {est_assets:,.0f}元  ({sprint_ret:+.2f}%)")
diff = avg_factory - sprint_ret
print(f"  差异: {diff:+.2f}个百分点  →  {'Factory躺平多赚' if diff > 0 else 'Sprint操作多赚'} {abs(diff)*10000:,.0f}元")

# TCL
print(f"\n  {'─'*80}")
print(f"  💡 TCL科技 — 最大的'如果'")
tcl = load_price('000100')
if tcl is not None:
    _, tcl_start = get_price_at(tcl, '2026-06-16', 'before')
    _, tcl_now = get_price_at(tcl, END_DATE, 'before')
    if tcl_start and tcl_now:
        ret = (tcl_now/tcl_start-1)*100
        print(f"  6/16→现在: {tcl_start:.2f} → {tcl_now:.2f} = {ret:+.2f}%")
        print(f"  计划40000股→浮盈{40000*(tcl_now-tcl_start):+,.0f}  实际20000股→浮盈{20000*(tcl_now-tcl_start):+,.0f}")
        print(f"  少赚: {20000*(tcl_now-tcl_start):,.0f}元")

# 调仓成本分析
print(f"\n  {'─'*80}")
print(f"  📉 调仓摩擦成本")
print(f"  Sprint 10天交易次数: ~20笔")
print(f"  已实现盈亏(净): {realized:+,.0f}元")
factory_winners = [d for d in factory_details if d['ret'] > 0]
factory_losers = [d for d in factory_details if d['ret'] <= 0]
print(f"  Factory躺平: {len(factory_winners)}/{len(factory_details)}只盈利, 最大赢家={max(d['ret'] for d in factory_details):+.1f}%, 最大输家={min(d['ret'] for d in factory_details):+.1f}%")
sprint_win = [d for d in sprint_items if d['pnl'] > 0]
sprint_lose = [d for d in sprint_items if d['pnl'] <= 0]
print(f"  Sprint实际: {len(sprint_win)}/{len(sprint_items)}只盈利, 3只亏损(捷捷/生益/康龙)")

print()
