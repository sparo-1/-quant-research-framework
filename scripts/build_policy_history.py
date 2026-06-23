#!/usr/bin/env python3
"""
政策历史回填 — Policy Heat Timeline (2013-2026)

独立观察层，不接入任何执行层。
输出: data/policy_heat_timeline.json + output/policy_heat_timeline.csv
"""

import sys, io, os, json
from pathlib import Path
from datetime import date
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

from src.policy_radar import classify_headline, accumulate_signals, save_signals, load_signals
from src.policy_radar import POLICY_STORE

# ══════════════════════════════════════════════════════════
# 重大政策事件时间线
# ══════════════════════════════════════════════════════════

HISTORICAL_EVENTS = [
    # ── 2013: 移动互联网 / 计算机 ──
    ("2013-08-14", "国务院发布《关于促进信息消费扩大内需的若干意见》 推动年内发放4G牌照 扩大3G网络覆盖"),
    ("2013-08-17", "国务院发布《宽带中国战略及实施方案》 宽带首次被定位为战略性公共基础设施"),
    ("2013-12-04", "工信部向三大运营商正式发放4G TD-LTE牌照 中国进入4G时代"),

    # ── 2014: 集成电路大基金一期 ──
    ("2014-06-24", "国务院印发《国家集成电路产业发展推进纲要》 成立国家集成电路产业投资基金一期987亿元"),

    # ── 2015: 中国制造2025 + 互联网+ ──
    ("2015-05-08", "国务院印发《中国制造2025》 制造强国第一个十年行动纲领 主攻智能制造"),
    ("2015-07-04", "国务院发布《关于积极推进互联网+行动的指导意见》 明确11个重点领域"),

    # ── 2016: 供给侧改革 ──
    ("2016-01-26", "中央财经领导小组第十二次会议 研究供给侧结构性改革方案 去产能去库存去杠杆"),

    # ── 2017: 医药改革 ──
    ("2017-07-19", "人社部将36种药品纳入国家医保目录乙类范围 首次医保目录准入谈判 平均降价44%"),
    ("2017-10-08", "中办国办印发《关于深化审评审批制度改革鼓励药品医疗器械创新的意见》 36条重磅措施"),

    # ── 2018: 新能源补贴新政 + 科创板 ──
    ("2018-02-13", "四部委发布《关于调整完善新能源汽车推广应用财政补贴政策的通知》 削低补高 续航300公里以上补贴不降反升"),
    ("2018-05-31", "三部委发布光伏531新政 暂不安排普通光伏电站建设规模 分布式限10GW 补贴下调 被称为史上最严光伏政策"),
    ("2018-11-05", "习近平在进博会宣布设立科创板并试点注册制 支持科技创新企业上市"),

    # ── 2019: 5G商用 + 科创板 ──
    ("2019-06-06", "工信部向中国移动联通电信广电四家企业发放5G商用牌照 中国正式进入5G商用时代"),
    ("2019-06-13", "上海证券交易所科创板正式开板 首批三家企业过会 注册制改革启动"),

    # ── 2020: 双碳目标 ──
    ("2020-09-22", "习近平在联合国大会宣布中国2030年前碳达峰2060年前实现碳中和 双碳目标确立"),
    ("2020-12-12", "习近平在气候雄心峰会宣布2030年风电太阳能总装机达12亿千瓦以上 非化石能源占比25%"),

    # ── 2021: 十四五 + 低空经济萌芽 ──
    ("2021-02-24", "中共中央国务院印发《国家综合立体交通网规划纲要》 低空经济概念首次写入国家规划"),
    ("2021-03-12", "十四五规划和2035年远景目标纲要发布 第三代半导体人工智能量子信息列为科技前沿"),

    # ── 2022: 半导体政策组合拳 ──
    ("2022-03-15", "发改委等五部委发布2022年集成电路企业税收优惠政策清单 28纳米以下10年免征企业所得税"),
    ("2022-08-09", "美国总统拜登签署《芯片和科学法案》 限制对华半导体投资和技术出口"),
    ("2022-10-07", "美国商务部对华芯片出口实施新管制 限制14纳米以下先进制程设备出口中国"),

    # ── 2023: AI爆发 + 低空经济 ──
    ("2023-11-28", "美国对华AI芯片出口实施全面新管制 英伟达A100/H100禁止出口中国"),
    ("2023-12-12", "中央经济工作会议提出打造生物制造商业航天低空经济等战略性新兴产业"),

    # ── 2024: 新质生产力 + 低空经济 ──
    ("2024-03-05", "低空经济首次写入政府工作报告 积极打造低空经济等新增长引擎 加快发展新质生产力"),
    ("2024-03-27", "工信部等四部门印发《通用航空装备创新应用实施方案2024-2030》 到2030年形成万亿级市场规模"),
    ("2024-09-24", "央行证监会金融监管总局联合发布一揽子重磅政策 降准降息降存量房贷利率 创设互换便利和股票回购增持再贷款"),

    # ── 2025: 继续深化 ──
    ("2025-03-05", "政府工作报告提出持续推进人工智能+行动 大力发展智能网联新能源汽车"),
    ("2025-07-15", "国家数据局发布数据要素市场化配置改革试点方案 推动数据资产入表"),

    # ── 2026: 医药新信号 ──
    ("2026-03-01", "国家医保局发布商业健康保险药品目录预申报通知 创新药不纳入集中带量采购范围"),
    ("2026-05-15", "国务院办公厅印发《关于促进医药产业高质量发展的若干意见》 支持创新药研发和医疗器械国产替代"),
]


def run_historical_backfill():
    print("\n  政策历史回填 — Policy Heat Timeline (2013-2026)")
    print("=" * 65)

    # 清空旧数据
    save_signals([])

    all_signals = []
    timeline = {}  # 每半年一个快照

    for event_date_str, headline in HISTORICAL_EVENTS:
        event_date = date.fromisoformat(event_date_str)
        hits = classify_headline(headline)

        for h in hits:
            signal = {
                "headline": headline,
                "date": event_date_str,
                "industry": h["industry"],
                "score": h["score"],
                "confidence": h["confidence"],
                "horizon": h["horizon"],
                "keywords": h["keywords"],
                "reasoning": h["reasoning"],
            }
            all_signals.append(signal)

        # 处理到该事件日期时，累积快照
        year_month = event_date_str[:7]  # YYYY-MM
        signals_until_now = [s for s in all_signals if s["date"] <= event_date_str]

        if year_month not in timeline or event_date_str.endswith("-15") or event_date_str.endswith("-01"):
            snapshot = accumulate_signals(signals_until_now, event_date)
            if snapshot:
                timeline[year_month] = {ind: {
                    "policy_score": v["policy_score"],
                    "raw_count": v["raw_count"],
                    "trend": v["trend"],
                } for ind, v in snapshot.items()}

    # 最终快照
    today = date.today()
    final_snapshot = accumulate_signals(all_signals, today)

    # ── 保存 ──
    # 1. 完整信号记录
    ROOT = Path(__file__).parent.parent
    history_path = ROOT / "data" / "policy_heat_history.json"
    history_path.parent.mkdir(parents=True, exist_ok=True)
    history_path.write_text(json.dumps({
        "description": "Policy Heat Timeline — 观察层，不接入执行层",
        "total_events": len(all_signals),
        "events": all_signals,
        "timeline_snapshots": timeline,
        "final_snapshot": {ind: v for ind, v in final_snapshot.items()},
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    # 2. CSV 时间线
    csv_path = ROOT / "output" / "policy_heat_timeline.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for period, industries in sorted(timeline.items()):
        for ind, v in industries.items():
            rows.append({
                "period": period,
                "industry": ind,
                "policy_score": v["policy_score"],
                "raw_count": v["raw_count"],
                "trend": v["trend"],
            })
    if rows:
        import csv
        with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["period", "industry", "policy_score", "raw_count", "trend"])
            w.writeheader()
            w.writerows(rows)

    # ── 打印时间线 ──
    print(f"\n  {len(all_signals)} 条历史政策信号")
    print(f"  覆盖 {len(HISTORICAL_EVENTS)} 个政策事件")
    print(f"\n  时间线快照（按行业汇总）:")
    print(f"  {'='*55}")

    # 按时间排列，显示每个时期的 Top5 行业
    for period, industries in sorted(timeline.items()):
        top5 = sorted(industries.items(), key=lambda x: abs(x[1]["policy_score"]), reverse=True)[:5]
        line = " | ".join([f"{ind[:4]}:{v['policy_score']:+.1f}" for ind, v in top5])
        print(f"  {period}  {line}")

    print(f"\n  [最终快照 2026-06-15]")
    print(f"  {'行业':<10} {'评分':>5} {'信号数':>5} {'趋势':<12}")
    print(f"  {'-'*35}")
    for ind, v in list(final_snapshot.items())[:15]:
        trend_icon = {"accelerating": "🔥加速", "emerging": "🆕新兴", "stable": "→稳定", "cooling": "❄️降温"}
        print(f"  {ind:<10} {v['policy_score']:>+5.1f} {v['raw_count']:>5} {trend_icon.get(v.get('trend',''),'?'):<12}")

    print(f"\n  文件: {history_path}")
    print(f"  CSV:  {csv_path}")
    print(f"\n  ⚠️  Policy Radar 仅做观察层，未接入执行层。")

    return timeline, final_snapshot


if __name__ == "__main__":
    run_historical_backfill()
