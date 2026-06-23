"""
新闻分析引擎 — 结构化分析财经新闻对行业的影响

输入: 新闻文本列表
输出: 行业影响评分 → 直接喂给行业风口评估模型 (module 3)
"""

from dataclasses import dataclass, field, asdict
from datetime import datetime, date
from pathlib import Path
from typing import Optional
import json

import pandas as pd
from loguru import logger


# ============================================================
# 数据模型
# ============================================================

@dataclass
class NewsItem:
    """单条新闻"""
    title: str
    source: str           # 来源: 央视财经/新闻联播/证券时报/财联社
    summary: str          # 核心要点（1-2句）
    category: str         # 类型: 宏观政策/产业政策/国际市场/公司事件/资金面/其他

@dataclass
class SectorImpact:
    """某条新闻对某个行业的影响评估"""
    industry: str          # 申万一级行业名
    score: int             # -3(强利空) ~ +3(强利好)
    confidence: float      # 0.0 ~ 1.0
    reasoning: str         # 一句话逻辑
    horizon: str           # 影响周期: intraday/daily/weekly/monthly
    keywords: list[str]    # 触发关键词

@dataclass
class DailyBrief:
    """每日新闻简报 — module 3 的标准输入"""
    date: str
    market_regime: str           # 市场环境判断: risk_on / risk_off / neutral
    regime_reasoning: str        # 判断依据
    top_themes: list[str]        # 今日核心主题 (3-5个)
    sector_impacts: list[SectorImpact]  # 行业影响汇总
    key_events: list[NewsItem]   # 关键事件列表
    risk_alerts: list[str]       # 需要关注的风险点


# ============================================================
# 行业关键词映射 → 申万一级行业
# ============================================================

INDUSTRY_KEYWORD_MAP = {
    # 科技
    "半导体": ["芯片", "半导体", "光刻", "EDA", "晶圆", "封装", "存储", "HBM", "先进制程", "英伟达"],
    "计算机": ["信创", "国产软件", "数字经济", "数据要素", "算力", "AI", "人工智能", "大模型", "ChatGPT", "数据局"],
    "通信": ["5G", "6G", "光模块", "光通信", "CPO", "卫星通信", "低轨卫星", "千兆"],
    "电子": ["消费电子", "面板", "PCB", "被动元件", "MR", "VR", "Vision Pro", "智能穿戴"],
    "传媒": ["游戏", "影视", "短剧", "广告", "直播", "版权", "元宇宙"],
    # 新能源
    "电力设备": ["光伏", "风电", "储能", "逆变器", "锂电池", "固态电池", "钠电池", "充电桩", "特高压"],
    "汽车": ["新能源车", "智能驾驶", "自动驾驶", "激光雷达", "一体化压铸", "飞行汽车", "低空经济"],
    # 周期
    "有色金属": ["铜", "铝", "黄金", "稀土", "锂矿", "钴", "镍", "白银"],
    "基础化工": ["化工", "磷化工", "氟化工", "纯碱", "MDI", "钛白粉"],
    "石油石化": ["原油", "油价", "OPEC", "页岩气", "天然气"],
    "钢铁": ["钢铁", "铁矿石", "螺纹钢", "热卷"],
    "煤炭": ["煤炭", "煤价", "焦煤", "动力煤"],
    # 消费
    "食品饮料": ["白酒", "啤酒", "乳制品", "调味品", "预制菜", "零食"],
    "医药生物": ["创新药", "CXO", "医疗器械", "中药", "疫苗", "医美", "药监局"],
    "家用电器": ["家电", "扫地机", "空调", "洗衣机", "美的", "格力"],
    "纺织服饰": ["服装", "运动鞋服", "奢侈品", "羽绒服"],
    "商贸零售": ["零售", "免税", "跨境电商", "直播电商"],
    "社会服务": ["旅游", "酒店", "餐饮", "教育", "人力资源"],
    # 金融地产
    "银行": ["银行", "降准", "降息", "LPR", "存贷利差", "净息差"],
    "非银金融": ["券商", "保险", "期货", "互换便利", "融资融券"],
    "房地产": ["房地产", "房价", "限购", "按揭", "城中村", "城市更新"],
    # 基础设施
    "建筑装饰": ["基建", "专项债", "铁路", "水利", "机场", "建筑"],
    "交通运输": ["航空", "机场", "航运", "港口", "快递", "低空安全"],
    "公用事业": ["电力", "水务", "燃气", "环保", "碳交易"],
    "国防军工": ["军工", "航天", "航海", "军贸", "朱雀", "卫星", "导弹"],
    # 其他
    "农林牧渔": ["猪肉", "粮食", "种子", "转基因", "养殖"],
    "机械设备": ["机器人", "机床", "工业母机", "减速器", "工程机械"],
}


def map_keywords_to_industries(text: str) -> dict[str, list[str]]:
    """从文本中提取命中的行业和关键词"""
    hits = {}
    for industry, keywords in INDUSTRY_KEYWORD_MAP.items():
        matched = [kw for kw in keywords if kw in text]
        if matched:
            hits[industry] = matched
    return hits


# ============================================================
# 分析框架
# ============================================================

def analyze_news_item(item: NewsItem) -> list[SectorImpact]:
    """
    分析一条新闻对各行业的影响。

    基于关键词匹配 + 逻辑推理生成 SectorImpact 列表。
    这是一个半自动框架——你可以手动调整和确认每一条。
    """
    text = item.title + " " + item.summary
    hits = map_keywords_to_industries(text)
    impacts = []

    for industry, keywords in hits.items():
        # 判断方向
        score = _judge_direction(item, text, industry)
        confidence = _judge_confidence(item, len(keywords))
        horizon = _judge_horizon(item, text)

        impacts.append(SectorImpact(
            industry=industry,
            score=score,
            confidence=confidence,
            reasoning=_generate_reasoning(industry, keywords, score),
            horizon=horizon,
            keywords=keywords,
        ))

    return impacts


def _judge_direction(item: NewsItem, text: str, industry: str) -> int:
    """判断影响方向: -3 到 +3"""
    score = 0

    # 利多关键词
    positive = [
        "利好", "支持", "鼓励", "提速", "加大", "新增", "扩大", "突破",
        "增长", "提高", "升级", "创新高", "超预期", "招标", "中标",
        "批复", "通过", "发布", "落地", "试点", "放宽", "取消限制",
    ]
    # 利空关键词
    negative = [
        "利空", "抑制", "收紧", "监管", "处罚", "调查", "下降", "下滑",
        "亏损", "关停", "限产", "加税", "制裁", "管制", "摩擦",
        "风险", "泡沫", "过热", "去杠杆", "传导压力",
    ]

    for kw in positive:
        if kw in text:
            score += 1
    for kw in negative:
        if kw in text:
            score -= 1

    return max(-3, min(3, score))


def _judge_confidence(item: NewsItem, keyword_count: int) -> float:
    """评估置信度"""
    base = 0.3
    # 关键词越多越确定
    base += min(0.3, keyword_count * 0.1)
    # 来源越权威越确定
    if item.source in ("新闻联播", "央视财经"):
        base += 0.2
    elif item.source in ("证券时报", "上海证券报"):
        base += 0.15
    else:
        base += 0.05
    # 宏观政策类确定性最高（说了就是说了）
    if item.category in ("宏观政策", "产业政策"):
        base += 0.1
    return min(1.0, base)


def _judge_horizon(item: NewsItem, text: str) -> str:
    """判断影响周期"""
    # 短期（日内/日频）
    short_kw = ["开盘", "收盘", "今日", "盘后", "龙虎榜", "涨停", "跌停"]
    # 中期（周/月频）
    medium_kw = ["政策", "发布", "数据", "PMI", "CPI", "GDP", "招标", "批复"]
    # 长期（月/季频）
    long_kw = ["战略", "规划", "十四五", "重构", "转型", "格局", "周期"]

    if any(kw in text for kw in long_kw):
        return "monthly"
    if any(kw in text for kw in medium_kw):
        return "weekly"
    if any(kw in text for kw in short_kw):
        return "daily"
    return "weekly"  # 默认


def _generate_reasoning(industry: str, keywords: list[str], score: int) -> str:
    """生成一句话推理"""
    direction = "利好" if score > 0 else ("利空" if score < 0 else "中性")
    kw_str = "、".join(keywords[:3])
    return f"[{direction}] {industry}: 触发关键词 [{kw_str}]"


# ============================================================
# 简报生成
# ============================================================

def generate_daily_brief(
    news_items: list[NewsItem],
    market_regime: str = "neutral",
    regime_reasoning: str = "",
) -> DailyBrief:
    """从新闻列表生成每日简报"""

    all_impacts: list[SectorImpact] = []
    for item in news_items:
        impacts = analyze_news_item(item)
        all_impacts.extend(impacts)

    # 合并同一行业的多个影响（取加权平均）
    merged = _merge_impacts(all_impacts)

    # 提取核心主题
    themes = _extract_themes(news_items)

    # 提取风险点
    risks = [item.title for item in news_items if _judge_direction(item, item.title + item.summary, "") < 0]

    brief = DailyBrief(
        date=date.today().isoformat(),
        market_regime=market_regime,
        regime_reasoning=regime_reasoning,
        top_themes=themes,
        sector_impacts=merged,
        key_events=news_items,
        risk_alerts=risks[:5],
    )
    return brief


def _merge_impacts(impacts: list[SectorImpact]) -> list[SectorImpact]:
    """合并同一行业的多个影响评估"""
    groups: dict[str, list[SectorImpact]] = {}
    for imp in impacts:
        groups.setdefault(imp.industry, []).append(imp)

    merged = []
    for industry, imps in groups.items():
        # 按置信度加权平均
        total_conf = sum(i.confidence for i in imps)
        if total_conf > 0:
            weighted_score = sum(i.score * i.confidence for i in imps) / total_conf
        else:
            weighted_score = sum(i.score for i in imps) / len(imps)

        all_keywords = list(set(kw for i in imps for kw in i.keywords))
        best = max(imps, key=lambda i: i.confidence)

        merged.append(SectorImpact(
            industry=industry,
            score=round(weighted_score),
            confidence=min(1.0, sum(i.confidence for i in imps)),
            reasoning=f"{len(imps)}条相关新闻 | {best.reasoning}",
            horizon=best.horizon,
            keywords=all_keywords,
        ))

    return sorted(merged, key=lambda x: abs(x.score) * x.confidence, reverse=True)


def _extract_themes(news_items: list[NewsItem]) -> list[str]:
    """从新闻中提取核心主题"""
    themes = []
    # 宏观政策类排前面
    for item in news_items:
        if item.category in ("宏观政策", "产业政策"):
            themes.append(item.title[:60])
    if len(themes) < 3:
        for item in news_items:
            if item.category not in ("宏观政策", "产业政策"):
                themes.append(item.title[:60])
    return themes[:5]


# ============================================================
# 持久化
# ============================================================

def save_brief(brief: DailyBrief, output_dir: Path):
    """保存简报到 JSON"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"brief_{brief.date}.json"

    # 转为可序列化的 dict
    data = {
        "date": brief.date,
        "market_regime": brief.market_regime,
        "regime_reasoning": brief.regime_reasoning,
        "top_themes": brief.top_themes,
        "sector_impacts": [asdict(si) for si in brief.sector_impacts],
        "key_events": [asdict(ke) for ke in brief.key_events],
        "risk_alerts": brief.risk_alerts,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info(f"简报已保存: {path}")
    return path


def load_brief(date_str: str, input_dir: Path) -> DailyBrief | None:
    """加载历史简报"""
    path = Path(input_dir) / f"brief_{date_str}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        impacts = [SectorImpact(**si) for si in data.get("sector_impacts", [])]
        events = [NewsItem(**ke) for ke in data.get("key_events", [])]
        return DailyBrief(
            date=data["date"],
            market_regime=data.get("market_regime", "neutral"),
            regime_reasoning=data.get("regime_reasoning", ""),
            top_themes=data.get("top_themes", []),
            sector_impacts=impacts,
            key_events=events,
            risk_alerts=data.get("risk_alerts", []),
        )
    except Exception as e:
        logger.error(f"加载简报失败 {date_str}: {e}")
        return None


def brief_to_dataframe(brief: DailyBrief) -> pd.DataFrame:
    """将简报的行业影响转为 DataFrame，可直接喂给 module 3"""
    rows = []
    for si in brief.sector_impacts:
        rows.append({
            "industry": si.industry,
            "news_score": si.score,
            "news_confidence": si.confidence,
            "news_horizon": si.horizon,
            "news_keywords": ",".join(si.keywords),
        })
    return pd.DataFrame(rows)


def load_brief_series(dates: list[str], input_dir: Path) -> pd.DataFrame:
    """加载一段时间的简报序列，生成行业评分的时序面板"""
    all_rows = []
    for d in dates:
        brief = load_brief(d, input_dir)
        if brief is None:
            continue
        df = brief_to_dataframe(brief)
        df["date"] = d
        all_rows.append(df)
    if not all_rows:
        return pd.DataFrame()
    return pd.concat(all_rows, ignore_index=True)
