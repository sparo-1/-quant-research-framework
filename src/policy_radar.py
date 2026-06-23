"""
政策雷达 — Policy Radar v1

核心逻辑：
  工厂框架发现: 政策 → 6个月 → WARNING → 6个月 → EXPLOSION
  当前工厂探测器等entries暴增后才标记(落后6-12个月)。
  政策雷达在政策出台时就捕捉信号，提前映射到潜在工厂阶段。

用法：
  from src.policy_radar import process_daily_headlines, get_policy_scores
  signals = process_daily_headlines(["工信部印发AI产业发展规划", "医保局发文..."])
  scores = get_policy_scores()  # → {行业: {score, count, trend, ...}}
"""

import json
import re
from pathlib import Path
from datetime import date, timedelta
from dataclasses import dataclass, field, asdict
from typing import Optional
import numpy as np

ROOT = Path(__file__).parent.parent
POLICY_INPUT = ROOT / "policy_input.txt"
POLICY_STORE = ROOT / "data" / "policy_signals.json"

# ══════════════════════════════════════════════════════════
# 行业关键词映射（政策语境增强版）
# ══════════════════════════════════════════════════════════

INDUSTRY_KEYWORDS = {
    "电子": [
        "芯片", "半导体", "集成电路", "光刻", "EDA", "晶圆", "封装", "存储", "HBM",
        "先进制程", "英伟达", "GPU", "AI芯片", "第三代半导体", "碳化硅", "氮化镓",
        "面板", "OLED", "Mini LED", "Micro LED", "PCB", "被动元件", "智能穿戴",
        "消费电子补贴", "以旧换新", "手机", "电脑", "数码",
    ],
    "计算机": [
        "人工智能", "AI", "大模型", "ChatGPT", "DeepSeek", "算力", "智算中心",
        "信创", "国产软件", "数字经济", "数据要素", "数据局", "数据资产",
        "数字中国", "数字化转型", "工业互联网", "区块链", "元宇宙",
        "低代码", "云计算", "边缘计算", "东数西算",
    ],
    "通信": [
        "5G", "6G", "光模块", "光通信", "CPO", "卫星通信", "低轨卫星",
        "千兆", "光纤", "基站", "华为", "中兴", "通信设备",
    ],
    "传媒": [
        "游戏版号", "游戏", "短剧", "微短剧", "影视", "电影", "广告",
        "直播", "版权", "文化出海", "网络视听", "广电",
    ],
    "电力设备": [
        "光伏", "风电", "储能", "新型储能", "逆变器", "锂电池", "固态电池",
        "钠电池", "钠离子", "充电桩", "特高压", "新型电力系统", "源网荷储",
        "氢能", "绿氢", "可再生能源", "分布式", "虚拟电厂",
    ],
    "汽车": [
        "新能源车", "新能源汽车", "智能驾驶", "自动驾驶", "激光雷达",
        "车路协同", "低空经济", "飞行汽车", "eVTOL", "无人机",
        "一体化压铸", "汽车零部件", "以旧换新补贴",
    ],
    "医药生物": [
        "创新药", "CXO", "医疗器械", "中药", "疫苗", "医美",
        "药监局", "医保", "集采", "DRG", "DIP", "商业保险",
        "基因治疗", "细胞治疗", "生物制药", "仿制药一致性",
        "预申报", "商保目录", "创新不集采",
    ],
    "有色金属": [
        "铜", "铝", "黄金", "稀土", "锂矿", "钴", "镍", "白银",
        "战略矿产", "资源安全", "矿产勘探",
    ],
    "基础化工": [
        "化工", "磷化工", "氟化工", "纯碱", "MDI", "钛白粉",
        "新材料", "可降解塑料", "生物基材料",
    ],
    "国防军工": [
        "军工", "航天", "航海", "军贸", "卫星", "导弹", "军费",
        "国防预算", "武器装备", "朱雀", "低空安全",
    ],
    "机械设备": [
        "机器人", "人形机器人", "机床", "工业母机", "减速器",
        "工程机械", "自动化", "智能制造", "具身智能",
    ],
    "公用事业": [
        "电力改革", "电力市场", "碳交易", "碳市场", "绿电", "绿证",
        "核电", "水电", "火电", "环保", "碳达峰", "碳中和",
    ],
    "房地产": [
        "房地产", "房价", "限购", "按揭", "城中村", "城市更新",
        "保障房", "公积金", "首付比例",
    ],
    "建筑装饰": [
        "基建", "专项债", "铁路", "水利", "机场", "城市管网",
        "一带一路", "出海", "基建投资",
    ],
    "银行": [
        "降准", "降息", "LPR", "存贷利差", "净息差", "银行",
        "货币政策", "流动性", "信贷",
    ],
    "非银金融": [
        "券商", "保险", "期货", "互换便利", "融资融券",
        "资本市场改革", "注册制", "退市",
    ],
    "食品饮料": [
        "白酒", "啤酒", "乳制品", "调味品", "预制菜", "零食",
        "消费券", "消费刺激", "内需",
    ],
    "家用电器": [
        "家电", "扫地机", "空调", "洗衣机", "以旧换新补贴",
    ],
    "农林牧渔": [
        "猪肉", "粮食", "种子", "转基因", "养殖", "农业",
        "乡村振兴", "高标准农田",
    ],
    "交通运输": [
        "航空", "机场", "航运", "港口", "快递", "物流",
    ],
    "社会服务": [
        "旅游", "酒店", "餐饮", "教育", "人力资源", "免税",
    ],
}

# 政策信号方向词
DIRECTION_KEYWORDS = {
    "strong_positive": [
        "印发", "发布", "批复", "通过", "落地", "试点", "推广",
        "加大支持", "重点支持", "大力", "加速", "突破",
        "设立", "成立", "专项基金", "中央财政", "补贴",
    ],
    "positive": [
        "支持", "鼓励", "推动", "促进", "提速", "扩大",
        "放宽", "取消限制", "降低门槛", "优惠", "减免",
        "新增", "招标", "中标", "开工",
    ],
    "neutral": [
        "研究", "探讨", "征求意见", "拟", "计划", "有望",
    ],
    "negative": [
        "收紧", "监管", "处罚", "调查", "限制", "加税",
        "制裁", "管制", "摩擦", "警告", "约谈",
    ],
    "strong_negative": [
        "关停", "禁止", "取缔", "暂停", "废除", "打击",
    ],
}


def classify_headline(headline: str) -> list[dict]:
    """单条标题 → 行业信号列表"""
    results = []
    h_lower = headline.lower()

    # 匹配行业
    for industry, keywords in INDUSTRY_KEYWORDS.items():
        matched = [kw for kw in keywords if kw.lower() in h_lower or kw in headline]
        if not matched:
            continue

        # 判断方向
        score = 0
        direction_parts = []
        for kw in DIRECTION_KEYWORDS["strong_positive"]:
            if kw in headline:
                score = max(score, 3)
                direction_parts.append(f"强利好:{kw}")
                break
        if score < 3:
            for kw in DIRECTION_KEYWORDS["positive"]:
                if kw in headline:
                    score = max(score, 2)
                    direction_parts.append(f"利好:{kw}")
                    break
        if score == 0:
            for kw in DIRECTION_KEYWORDS["negative"]:
                if kw in headline:
                    score = min(score, -2)
                    direction_parts.append(f"利空:{kw}")
                    break
        if score == 0:
            for kw in DIRECTION_KEYWORDS["strong_negative"]:
                if kw in headline:
                    score = min(score, -3)
                    direction_parts.append(f"强利空:{kw}")
                    break
        if score == 0:
            for kw in DIRECTION_KEYWORDS["neutral"]:
                if kw in headline:
                    direction_parts.append(f"观望:{kw}")
                    break

        # 默认轻微利好（有政策关注总比没有好）
        if score == 0:
            score = 1

        # 置信度
        confidence = min(0.9, 0.4 + len(matched) * 0.1 + (0.2 if score >= 3 else 0))

        # 影响周期：含"规划/战略/重构/改革"→long, 含"试点/落地/印发/批复"→medium
        long_kw = ["规划", "战略", "重构", "改革", "十四五", "十五五", "十年"]
        horizon = "monthly" if any(k in headline for k in long_kw) else "weekly"

        results.append({
            "industry": industry,
            "score": score,
            "confidence": round(confidence, 2),
            "horizon": horizon,
            "keywords": matched[:5],
            "reasoning": f"[{'利好' if score > 0 else '利空'}] {industry}: {'; '.join(direction_parts)} | 关键词: {'/'.join(matched[:3])}",
        })

    # 如果没有匹配到任何行业 → 标记为"综合"
    if not results:
        # 尝试检测是否与市场相关
        market_kw = ["A股", "股市", "证监会", "交易所", "IPO", "退市", "印花税", "T+0"]
        if any(k in headline for k in market_kw):
            results.append({
                "industry": "综合",
                "score": 2 if any(k in headline for k in ["支持", "鼓励", "改革"]) else 0,
                "confidence": 0.5,
                "horizon": "weekly",
                "keywords": [k for k in market_kw if k in headline],
                "reasoning": f"资本市场政策: {headline[:50]}",
            })

    return results


# ══════════════════════════════════════════════════════════
# 信号累积 + 衰减
# ══════════════════════════════════════════════════════════

def load_signals() -> list[dict]:
    if POLICY_STORE.exists():
        return json.loads(POLICY_STORE.read_text(encoding="utf-8"))
    return []


def save_signals(signals: list[dict]):
    POLICY_STORE.parent.mkdir(parents=True, exist_ok=True)
    POLICY_STORE.write_text(json.dumps(signals, ensure_ascii=False, indent=2), encoding="utf-8")


def accumulate_signals(signals: list[dict], today: date | None = None,
                       half_life_days: int = 90) -> dict[str, dict]:
    """累积信号 → 每个行业的加权政策评分（指数衰减，半衰期90天）"""
    if today is None:
        today = date.today()
    if not signals:
        return {}

    decay_lambda = np.log(2) / half_life_days
    scores = {}

    for s in signals:
        ind = s["industry"]
        if ind not in scores:
            scores[ind] = {"weighted_score": 0.0, "total_weight": 0.0,
                          "raw_count": 0, "positive_count": 0,
                          "signals": [], "last_date": None}

        sig_date = date.fromisoformat(s["date"]) if "date" in s else today
        age_days = (today - sig_date).days
        weight = np.exp(-decay_lambda * max(0, age_days))

        scores[ind]["weighted_score"] += s["score"] * weight * s.get("confidence", 0.5)
        scores[ind]["total_weight"] += weight
        scores[ind]["raw_count"] += 1
        if s["score"] > 0:
            scores[ind]["positive_count"] += 1

        if scores[ind]["last_date"] is None or sig_date > date.fromisoformat(scores[ind]["last_date"]):
            scores[ind]["last_date"] = str(sig_date)

        scores[ind]["signals"].append({
            "date": str(sig_date),
            "score": s["score"],
            "headline": s.get("headline", "")[:80],
            "weight": round(weight, 3),
        })

    # 归一化
    for ind in scores:
        if scores[ind]["total_weight"] > 0:
            scores[ind]["policy_score"] = round(
                scores[ind]["weighted_score"] / scores[ind]["total_weight"], 2
            )
        else:
            scores[ind]["policy_score"] = 0
        # 趋势：最近30天 vs 前60天
        recent_signals = [s for s in scores[ind]["signals"]
                         if (today - date.fromisoformat(s["date"])).days <= 30]
        older_signals = [s for s in scores[ind]["signals"]
                        if 30 < (today - date.fromisoformat(s["date"])).days <= 90]
        recent_avg = np.mean([s["score"] for s in recent_signals]) if recent_signals else 0
        older_avg = np.mean([s["score"] for s in older_signals]) if older_signals else 0
        if older_avg > 0 and recent_avg > older_avg:
            scores[ind]["trend"] = "accelerating"
        elif recent_avg > 0 and older_avg <= 0:
            scores[ind]["trend"] = "emerging"
        elif recent_avg < older_avg:
            scores[ind]["trend"] = "cooling"
        else:
            scores[ind]["trend"] = "stable"
        # 清理signals详情（保留摘要即可）
        scores[ind]["recent_avg"] = round(recent_avg, 2)
        scores[ind]["older_avg"] = round(older_avg, 2)
        del scores[ind]["signals"]  # 太长，不返回

    return dict(sorted(scores.items(), key=lambda x: abs(x[1]["policy_score"]), reverse=True))


def get_policy_scores(today: date | None = None) -> dict[str, dict]:
    """获取当前政策评分（对entry scan的标准接口）"""
    signals = load_signals()
    return accumulate_signals(signals, today)


# ══════════════════════════════════════════════════════════
# 每日处理入口
# ══════════════════════════════════════════════════════════

def process_daily_headlines(headlines: list[str], today: date | None = None) -> dict:
    """处理今日政策新闻标题 → 追加到信号库 → 返回今日+累计结果"""
    if today is None:
        today = date.today()

    all_signals = load_signals()

    today_signals = []
    for headline in headlines:
        headline = headline.strip()
        if not headline or headline.startswith("#"):
            continue
        hits = classify_headline(headline)
        for h in hits:
            h["headline"] = headline
            h["date"] = str(today)
            all_signals.append(h)
            today_signals.append(h)

    # 去重：同标题+同行业的重复信号
    seen = set()
    deduped = []
    for s in all_signals:
        key = (s.get("headline", ""), s.get("industry", ""), s.get("score", 0))
        if key not in seen:
            seen.add(key)
            deduped.append(s)
    all_signals = deduped

    # 只保留最近2年的信号（控制文件大小）
    cutoff = (today - timedelta(days=730)).isoformat()
    all_signals = [s for s in all_signals if s.get("date", "") >= cutoff]

    save_signals(all_signals)

    # 累计评分
    cumulative = accumulate_signals(all_signals, today)

    return {
        "date": str(today),
        "today_count": len(today_signals),
        "today_signals": today_signals,
        "total_signals": len(all_signals),
        "cumulative": cumulative,
    }


def read_input_file(path: Path | None = None) -> list[str]:
    """读取政策输入文件（一行一条标题）"""
    p = path or POLICY_INPUT
    if not p.exists():
        return []
    lines = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def compute_policy_bonus(industry: str, policy_scores: dict[str, dict]) -> float:
    """计算某行业的政策加分（供entry scan调用）"""
    if industry not in policy_scores:
        return 0
    ps = policy_scores[industry]
    base = ps["policy_score"]  # -3 ~ +3
    trend_mult = {"accelerating": 1.5, "emerging": 1.3, "stable": 1.0, "cooling": 0.5}
    mult = trend_mult.get(ps.get("trend", "stable"), 1.0)
    return base * mult * 8  # max bonus ~ 3*1.5*8 = 36


def format_policy_table(scores: dict[str, dict], top_n: int = 10) -> str:
    """格式化政策评分表"""
    if not scores:
        return "  (无政策信号)"
    lines = [f"  {'行业':<10} {'评分':>5} {'信号数':>5} {'趋势':<12} {'最近日期':>12}"]
    lines.append("  " + "-" * 50)
    for ind, s in list(scores.items())[:top_n]:
        trend_icon = {"accelerating": "🔥加速", "emerging": "🆕新兴", "stable": "→稳定", "cooling": "❄️降温"}
        trend_str = trend_icon.get(s.get("trend", ""), "?")
        last = s.get("last_date", "")[:10]
        lines.append(f"  {ind:<10} {s['policy_score']:>+5.1f} {s['raw_count']:>5} {trend_str:<12} {last:>12}")
    return "\n".join(lines)
