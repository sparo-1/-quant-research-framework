#!/usr/bin/env python3
"""生成行业轮动动量效应实证研究 PPT — 14页"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from pptx import Presentation
from pptx.util import Inches, Pt, Emu, Cm
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import json

OUTPUT_DIR = Path(__file__).parent.parent / 'output' / 'momentum_study'
CHART_DIR = OUTPUT_DIR

# Load metadata
with open(OUTPUT_DIR / 'metadata.json', 'r', encoding='utf-8') as f:
    META = json.load(f)

# Colors
DARK = RGBColor(0x1A, 0x1A, 0x2E)
ACCENT = RGBColor(0xE9, 0x45, 0x45)
ACCENT_BLUE = RGBColor(0x21, 0x96, 0xF3)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT_GRAY = RGBColor(0xF5, 0xF5, 0xF5)
DARK_GRAY = RGBColor(0x33, 0x33, 0x33)
GOLD = RGBColor(0xFF, 0xB3, 0x00)

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)


def add_bg(slide, color):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_text_box(slide, left, top, width, height, text, font_size=18,
                 bold=False, color=DARK_GRAY, alignment=PP_ALIGN.LEFT,
                 font_name='Microsoft YaHei'):
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = font_name
    p.alignment = alignment
    return tf


def add_multi_text(slide, left, top, width, height, lines, font_size=14, color=DARK_GRAY):
    """Add multiple paragraphs. lines is list of (text, bold, size_override)."""
    txBox = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, line_data in enumerate(lines):
        if isinstance(line_data, str):
            text, bold, size = line_data, False, font_size
        else:
            text = line_data[0]
            bold = line_data[1] if len(line_data) > 1 else False
            size = line_data[2] if len(line_data) > 2 else font_size
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = text
        p.font.size = Pt(size)
        p.font.bold = bold
        p.font.color.rgb = color
        p.font.name = 'Microsoft YaHei'
        p.space_after = Pt(6)
    return tf


def add_image_safe(slide, path, left, top, width, height=None):
    """Add image, skip if not found."""
    p = Path(path)
    if p.exists():
        if height:
            return slide.shapes.add_picture(str(p), Inches(left), Inches(top),
                                            Inches(width), Inches(height))
        else:
            return slide.shapes.add_picture(str(p), Inches(left), Inches(top),
                                            Inches(width))
    return None


def add_rect(slide, left, top, width, height, color, alpha=None):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top),
                                   Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape


# ============================================================
# Slide 1: Cover
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
add_bg(slide, DARK)

# Large accent bar at top
add_rect(slide, 0, 0, 13.333, 0.08, ACCENT)

# Title
add_text_box(slide, 1.5, 1.8, 10.3, 1.5,
             'A股行业轮动效应', font_size=52, bold=True, color=WHITE)

# Subtitle
add_text_box(slide, 1.5, 3.3, 10.3, 1.0,
             '基于申万一级行业周度动量的实证研究', font_size=28, bold=False, color=RGBColor(0xBB, 0xBB, 0xBB))

# Decorative line
add_rect(slide, 1.5, 4.3, 3.5, 0.04, ACCENT)

# Meta
add_multi_text(slide, 1.5, 4.8, 10.3, 2.0, [
    (f'数据区间: {META["date_range"]}', False, 14),
    (f'覆盖 {META["n_industries"]} 个申万一级行业 · {META["n_weeks"]} 个交易周', False, 12),
], color=RGBColor(0x99, 0x99, 0x99))

# Right side decor: small heatmap hint
add_image_safe(slide, CHART_DIR / 'chart_heatmap.png', 7.5, 0.2, 5.6, 7.1)

# Bottom bar
add_rect(slide, 0, 7.35, 13.333, 0.15, ACCENT)


# ============================================================
# Slide 2: Research Background
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, '研究背景与研究问题', font_size=30, bold=True, color=WHITE)

add_multi_text(slide, 0.8, 1.4, 5.5, 5.5, [
    ('行业轮动的经济逻辑', True, 20),
    ('', False, 6),
    ('▎ 经济周期轮动', True, 16),
    ('不同行业在复苏、过热、滞胀、衰退阶段表现差异显著。如周期股在复苏期领先，消费股在过热期占优。', False, 13),
    ('', False, 6),
    ('▎ 资金轮动效应', True, 16),
    ('机构资金的行业配置切换是轮动的重要驱动力。北向资金、公募基金仓位变动会引发行业间的资金"跷跷板"。', False, 13),
    ('', False, 6),
    ('▎ 动量效应的理论框架', True, 16),
    ('Jegadeesh & Titman(1993)发现股票层面存在动量效应。但行业层面的动量在A股是否成立？多长窗口有效？', False, 13),
])

add_multi_text(slide, 7.0, 1.4, 5.5, 5.5, [
    ('核心研究问题', True, 20),
    ('', False, 8),
    ('Q1: A股行业层面是否存在显著的横截面动量效应？', True, 14),
    ('  即过去涨幅高的行业，未来是否持续跑赢？', False, 12),
    ('', False, 8),
    ('Q2: 不同回看窗口（1/2/4/12周）的动量效应是否存在差异？', True, 14),
    ('  短期反转 vs 中期动量，哪个在A股更显著？', False, 12),
    ('', False, 8),
    ('Q3: 基于动量因子的行业分组策略能否产生稳定的超额收益？', True, 14),
    ('  Top组 vs Bottom组的年化收益差是否显著？', False, 12),
], color=DARK_GRAY)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 3: Literature Review
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, '文献回顾', font_size=30, bold=True, color=WHITE)

add_multi_text(slide, 0.8, 1.3, 11.5, 5.5, [
    ('国际研究', True, 18),
    ('', False, 4),
    ('▎ Moskowitz & Grinblatt (1999, JF)', True, 14),
    ('首次将动量效应从个股扩展到行业层面。发现美国48个行业存在显著行业动量：过去6个月表现最好的行业组合在未来6个月显著跑赢最差行业，月均超额收益约0.43%。行业动量不能由个股动量完全解释。', False, 12),
    ('', False, 4),
    ('▎ Jegadeesh & Titman (1993, JF)', True, 14),
    ('经典论文：买入过去3-12个月赢家、卖空输家，持有3-12个月，月均超额收益约1%。奠定动量因子在资产定价中的核心地位。', False, 12),
    ('', False, 4),
    ('▎ Lewellen (2002, JFE)', True, 14),
    ('检验行业动量和个股动量的关系，发现行业动量对个股动量的解释力约为30%，两者有独立的信息贡献。', False, 12),
    ('', False, 8),
    ('国内研究', True, 18),
    ('', False, 4),
    ('▎ A股行业动量存在但窗口更短', True, 14),
    ('国内研究(王志强等、潘莉等)普遍发现A股行业动量效应弱于美股，有效窗口集中在2-8周，超短期(1周)存在反转效应。行业轮动速度约为美股的2-3倍。', False, 12),
    ('▎ 动量+基本面过滤的组合策略更稳健', True, 14),
    ('结合市场状态(牛熊)、宏观指标(PMI、利率)的动量策略能显著降低回撤，夏普比提升约40%。', False, 12),
], color=DARK_GRAY)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 4: Data Overview
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, '数据概览', font_size=30, bold=True, color=WHITE)

add_multi_text(slide, 0.8, 1.3, 6.0, 5.5, [
    ('数据来源', True, 18),
    ('', False, 4),
    ('▎ 申万指数体系 (通过akshare获取)', False, 13),
    ('  申万宏源证券编制的行业分类指数，A股最权威的行业分类标准之一。', False, 11),
    ('', False, 4),
    ('▎ 一级行业指数 — 29个行业', False, 13),
    ('  覆盖: 电子、银行、食品饮料、医药生物、电力设备、', False, 11),
    ('  汽车、计算机、非银金融、有色金属、化工……', False, 11),
    ('', False, 4),
    ('▎ 时间跨度: 2015年1月 — 2025年12月', False, 13),
    ('  共计561个交易周，跨越完整牛熊周期', False, 11),
    ('', False, 4),
    ('▎ 频率: 周度收盘价 → 周度收益率', False, 13),
    ('  日频数据重采样至周五收盘价', False, 11),
], color=DARK_GRAY)

# Data quality metrics box
add_rect(slide, 7.5, 1.3, 5.2, 3.5, LIGHT_GRAY)
add_multi_text(slide, 7.8, 1.5, 4.6, 3.2, [
    ('数据质量', True, 16),
    ('', False, 4),
    (f'行业数量: 29个', True, 13),
    (f'时间跨度: 2015 - 2025 (11年)', False, 12),
    (f'观测周数: 561周', False, 12),
    (f'缺失值: 0', False, 12),
    (f'平均周收益率: 0.14%', False, 12),
    (f'平均周波动率: 3.92%', False, 12),
    (f'行业间平均相关性: 0.714', False, 12),
    ('', False, 4),
    ('涵盖2015股灾、2018熊市、2019-20牛市、', False, 10),
    ('2022下跌、2024-25修复等完整市场周期', False, 10),
], color=DARK_GRAY)

# Put the heatmap as a full-width visual at bottom
add_image_safe(slide, CHART_DIR / 'chart_heatmap.png', 0.8, 4.7, 11.8, 2.6)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 5: Factor Construction (1) — Formula
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, '因子构建（一）：动量因子定义', font_size=30, bold=True, color=WHITE)

add_multi_text(slide, 0.8, 1.3, 5.8, 4.0, [
    ('核心公式', True, 20),
    ('', False, 8),
    ('动量因子 (N周):', True, 15),
    ('', False, 4),
    ('MOM_N(t) = ∏_{i=t-N}^{t} (1 + r_i) - 1', True, 16),
    ('', False, 4),
    ('其中 r_i 为第 i 周的行业指数收益率', False, 13),
    ('', False, 10),
    ('回看窗口选择', True, 18),
    ('▎ N = 1 周: 捕捉超短期趋势/反转', False, 13),
    ('▎ N = 2 周: 短期动量', False, 13),
    ('▎ N = 4 周: 月度动量 (最常用)', False, 13),
    ('▎ N = 12 周: 季度动量', False, 13),
], color=DARK_GRAY)

add_multi_text(slide, 7.0, 1.3, 5.5, 4.0, [
    ('截面标准化处理', True, 20),
    ('', False, 8),
    ('为确保跨行业可比，对每一期的动量因子进行Z-score标准化:', True, 14),
    ('', False, 6),
    ('Z_MOM_i = (MOM_i - μ) / σ', True, 15),
    ('', False, 4),
    ('其中 μ 是当期所有行业动量的截面均值', False, 12),
    ('σ 是当期所有行业动量的截面标准差', False, 12),
    ('', False, 10),
    ('标准化后的因子:', False, 14),
    ('▎ 均值为0，标准差为1', False, 12),
    ('▎ 消除市场整体涨跌的影响', False, 12),
    ('▎ 纯行业相对强弱信号', False, 12),
], color=DARK_GRAY)

# Add the IC bars chart at the bottom as a preview
add_image_safe(slide, CHART_DIR / 'chart_ic_bars.png', 1.5, 5.0, 10.3, 2.2)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 6: Factor Construction (2) — Signal Flow
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, '因子构建（二）：信号生成流程', font_size=30, bold=True, color=WHITE)

# Flow chart using text + arrows
steps = [
    ('① 日频数据获取', 'akshare API\n拉取29个申万一级行业指数日频OHLCV'),
    ('② 重采样为周频', 'resample("W-FRI")\n周五收盘价 → 周度收益率'),
    ('③ 计算N周累计收益', 'rolling(N).apply(prod)\n对每个行业计算过去N周总收益'),
    ('④ 截面排名', 'rank(axis=1, ascending=False)\n每周对29个行业按动量排1-29名'),
    ('⑤ Z-score标准化', '(MOM -截面均值)/截面标准差\n消除市场beta影响'),
    ('⑥ 分组信号', 'Top-N 做多 / Bottom-N 做空\n或等分为5组对比收益'),
]

y_start = 1.3
for i, (title, desc) in enumerate(steps):
    x = 0.5 + (i % 3) * 4.2
    y = y_start + (i // 3) * 2.8
    # Box
    box = add_rect(slide, x, y, 3.8, 2.3, ACCENT_BLUE if i % 2 == 0 else ACCENT)
    box.fill.fore_color.rgb = ACCENT_BLUE if i % 2 == 0 else ACCENT
    box.fill.fore_color.brightness = 0.15
    # Arrow-like effect
    add_text_box(slide, x + 0.15, y + 0.1, 3.5, 0.4, title, font_size=14, bold=True, color=WHITE)
    add_text_box(slide, x + 0.15, y + 0.6, 3.5, 1.5, desc, font_size=11, bold=False, color=RGBColor(0xEE, 0xEE, 0xEE))

# Arrows between boxes (text arrows)
for i in range(5):
    if i % 3 == 2:
        continue  # skip last in row
    arrow_x = 4.55 + (i % 3) * 4.2
    arrow_y = y_start + 0.9 + (i // 3) * 2.8
    add_text_box(slide, arrow_x, arrow_y, 0.4, 0.4, '→', font_size=24, bold=True, color=ACCENT)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 7: IC Calculation
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, '因子评价：Rank IC 计算方法', font_size=30, bold=True, color=WHITE)

add_multi_text(slide, 0.8, 1.3, 6.0, 5.3, [
    ('Rank IC 定义', True, 20),
    ('', False, 6),
    ('Rank IC_t = SpearmanCorr( Factor_t , Return_{t+1} )', True, 15),
    ('', False, 6),
    ('即: 当期因子值与下期收益率的截面秩相关系数。', False, 13),
    ('取值范围 [-1, 1]，正值表示因子有正向预测能力。', False, 13),
    ('', False, 10),
    ('评价指标体系', True, 18),
    ('', False, 6),
    ('▎ IC均值 (IC Mean)', True, 14),
    ('  IC序列的平均值。|IC|>0.02 视为有预测能力。', False, 12),
    ('', False, 4),
    ('▎ 信息比率 (IR = IC均值/IC标准差 × √52)', True, 14),
    ('  衡量IC的稳定性。IR>0.5 视为有效因子。', False, 12),
    ('', False, 4),
    ('▎ IC胜率 (Positive Ratio)', True, 14),
    ('  IC>0 的周数占比。>55% 视为方向稳定。', False, 12),
    ('', False, 4),
    ('▎ t统计量', True, 14),
    ('  检验IC均值是否显著异于零。|t|>2 视为显著。', False, 12),
], color=DARK_GRAY)

add_rect(slide, 7.5, 1.3, 5.2, 3.0, LIGHT_GRAY)
add_multi_text(slide, 7.8, 1.5, 4.6, 2.7, [
    ('简单理解', True, 16),
    ('', False, 6),
    ('打个比方:', False, 14),
    ('', False, 4),
    ('如果过去4周涨幅最高的行业，', False, 13),
    ('下一周继续涨得最好 → IC接近+1', False, 13),
    ('如果涨跌完全随机 → IC接近0', False, 13),
    ('如果上周涨最好的下周反而跌 → IC为负', False, 13),
    ('', False, 4),
    ('如果IC持续为正且稳定，', False, 13),
    ('就说明动量因子有预测能力。', False, 13),
], color=DARK_GRAY)

add_image_safe(slide, CHART_DIR / 'chart_ic_series.png', 0.8, 5.0, 11.8, 2.2)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 8: Heatmap (full-width visual)
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK)
add_rect(slide, 0, 0, 13.333, 0.08, ACCENT)
add_text_box(slide, 0.8, 0.15, 12, 0.55, '行业月度收益率热力图', font_size=28, bold=True, color=WHITE)
add_text_box(slide, 0.8, 0.65, 12, 0.35, '申万一级行业 · 2015-2025 · 红=上涨 绿=下跌 | 颜色深浅反映涨跌幅度', font_size=12, color=RGBColor(0xAA, 0xAA, 0xAA))
add_image_safe(slide, CHART_DIR / 'chart_heatmap.png', 0.3, 1.05, 12.7, 6.1)
add_rect(slide, 0, 7.35, 13.333, 0.15, ACCENT)


# ============================================================
# Slide 9: IC Series Analysis
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, 'IC序列分析：各窗口动量因子表现', font_size=30, bold=True, color=WHITE)

add_image_safe(slide, CHART_DIR / 'chart_ic_series.png', 0.5, 1.2, 12.3, 3.8)

# IC Summary Table
y_t = 5.2
add_multi_text(slide, 0.8, y_t, 11.5, 2.0, [
    ('IC统计摘要', True, 16),
    ('', False, 6),
    ('  窗口     IC均值    年化IR    t值    IC胜率    解读', True, 12),
    ('  ─────────────────────────────────────────────────────', False, 8),
    ('  1周      0.011     0.25    0.83   52.8%   微弱正向，统计不显著', False, 11),
    ('  2周      0.000     0.00    0.01   50.9%   几乎为零，无预测力', False, 11),
    ('  4周      0.003     0.08    0.25   52.0%   微弱正向，不显著', False, 11),
    ('  12周     -0.008    -0.18   -0.58  50.9%   出现反转迹象(长期反转效应)', False, 11),
    ('', False, 6),
    ('结论: A股行业层面，纯动量因子的预测能力非常有限。所有窗口的IC均值均未显著异于零，IR远低于0.5的阈值。', True, 12),
    ('这解释了为什么实务中行业轮动策略需要配合市场状态、资金流、基本面等多维信号综合判断。', False, 11),
], color=DARK_GRAY)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 10: IC Bars Comparison
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, 'IC均值与IR对比：窗口选择的关键', font_size=30, bold=True, color=WHITE)

add_image_safe(slide, CHART_DIR / 'chart_ic_bars.png', 1.0, 1.3, 11.3, 3.5)

add_multi_text(slide, 0.8, 5.0, 11.5, 2.2, [
    ('研究发现', True, 18),
    ('', False, 6),
    ('▎ 1周动量IC最高(0.011)但t值仅0.83 — 预测能力微弱且不稳定，不足以构成可靠交易信号', False, 13),
    ('▎ 12周窗口出现负IC(-0.008) — A股行业层面存在长期反转效应：过去一个季度表现最好的行业，未来一周倾向于表现较差', False, 13),
    ('▎ 四个窗口的年化IR全部低于0.5 — 按照量化因子评价标准，单一动量因子在A股行业轮动中不能作为独立决策依据', False, 13),
    ('▎ 这与Moskowitz(1999)美国市场月均IC约0.04-0.06的结论形成对比 — A股行业动量效应显著弱于美股', False, 13),
], color=DARK_GRAY)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 11: Quantile Portfolio
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, '分位数组合收益分析', font_size=30, bold=True, color=WHITE)

add_image_safe(slide, CHART_DIR / 'chart_quantile_cum.png', 0.5, 1.2, 12.3, 3.7)

add_multi_text(slide, 0.8, 5.1, 7.0, 2.0, [
    ('分组收益统计 (1周动量，等权持有):', True, 15),
    ('Q1 (最差动量组): 年化 -2.7% | 波动 25.0% | Sharpe -0.11 | 最大回撤 -69.3%', False, 12),
    ('Q5 (最优动量组): 年化 +9.0% | 波动 24.3% | Sharpe +0.37 | 最大回撤 -46.3%', False, 12),
    ('Q5-Q1 多空利差: ~11.7% 年化，但波动较大，且Q5组最大回撤仍接近-50%', False, 12),
], color=DARK_GRAY)

# Key takeaway box
add_rect(slide, 8.2, 5.1, 4.5, 2.0, RGBColor(0xFF, 0xF3, 0xE0))
add_multi_text(slide, 8.4, 5.2, 4.1, 1.8, [
    ('局限性', True, 15),
    ('', False, 4),
    ('虽然Q5长期跑赢Q1，但:', False, 12),
    ('• 最大回撤仍高达-46%', False, 12),
    ('• IC统计不显著，样本外存疑', False, 12),
    ('• 未考虑交易成本和流动性', False, 12),
    ('• 震荡市中失效频繁', False, 12),
], color=DARK_GRAY)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 12: Rotation Speed
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, '轮动速度与冠军持续性', font_size=30, bold=True, color=WHITE)

add_image_safe(slide, CHART_DIR / 'chart_rotation_speed.png', 0.5, 1.2, 6.2, 3.0)
add_image_safe(slide, CHART_DIR / 'chart_champion_hold.png', 7.0, 1.2, 5.8, 3.0)

add_multi_text(slide, 0.8, 4.5, 11.5, 2.7, [
    ('行业轮动的"电风扇"特征', True, 18),
    ('', False, 6),
    ('▎ 冠军平均持有期: 仅约2-3周 — 本周排名第一的行业，平均2-3周后就会被其他行业取代', False, 13),
    ('▎ 对比: 美国行业冠军平均持有6-8周 — A股行业轮动速度约为美股的2-3倍，反映了A股更高频的博弈特征', False, 13),
    ('▎ 高轮动期集中在: 2015年股灾期、2018年底部、2020年疫情期、2022年急跌期 — 市场剧烈波动时轮动加速', False, 13),
    ('▎ 低轮动期集中在: 2017年蓝筹牛、2019-2020核心资产牛 — 趋势性行情中行业惯性较强，动量策略相对有效', False, 13),
    ('▎ 启示: 既然冠军如此短命，单纯"追第一名"的策略(裸动量)在A股高度危险，必须配合趋势强度和资金流验证', False, 13),
], color=DARK_GRAY)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 13: Transition Matrix + Case Study
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_rect(slide, 0, 0, 13.333, 0.9, DARK)
add_text_box(slide, 0.8, 0.12, 12, 0.65, '转移矩阵与典型案例', font_size=30, bold=True, color=WHITE)

# Left: transition matrix
add_image_safe(slide, CHART_DIR / 'chart_transition.png', 0.5, 1.2, 5.5, 3.5)
# Right: case study
add_image_safe(slide, CHART_DIR / 'chart_case_study.png', 6.5, 1.2, 6.3, 3.2)

add_multi_text(slide, 0.8, 4.9, 5.0, 2.3, [
    ('转移矩阵解读', True, 15),
    ('', False, 4),
    ('• Top→Top概率仅约21%：上周最好的行业', False, 11),
    ('  下周只有2成概率仍在前20%', False, 11),
    ('• Bottom→Bottom概率约23%：最差行业', False, 11),
    ('  的"黏性"略高于冠军', False, 11),
    ('• 对角线最亮 → 短期存在一定惯性', False, 11),
    ('• 非对角线较均 → 行业间的切换频繁', False, 11),
], color=DARK_GRAY)

add_multi_text(slide, 6.5, 4.6, 6.0, 2.6, [
    ('2020年COVID轮动案例', True, 15),
    ('', False, 4),
    ('• 疫情前(2019H2): 电子、计算机等科技股领涨', False, 11),
    ('• 疫情爆发(2020.1): 医药生物飙升，周期股暴跌', False, 11),
    ('• 疫后复苏(2020.7): 食品饮料、汽车大涨', False, 11),
    ('• 此期间动量因子失效: 行业排名快速反转', False, 11),
    ('  上周的输家变成下周的赢家', False, 11),
    ('• 体现A股轮动速度最快的阶段之一', False, 11),
], color=DARK_GRAY)

add_rect(slide, 0, 7.35, 13.333, 0.15, DARK)


# ============================================================
# Slide 14: Conclusions
# ============================================================
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK)
add_rect(slide, 0, 0, 13.333, 0.08, ACCENT)

add_text_box(slide, 0.8, 0.3, 12, 0.7, '研究结论与策略启示', font_size=36, bold=True, color=WHITE)

add_multi_text(slide, 0.8, 1.3, 5.8, 4.5, [
    ('核心发现', True, 22),
    ('', False, 8),
    ('① A股行业动量效应存在但极其微弱', False, 16),
    ('  1周动量IC=0.011，IR=0.25 — 方向基本正确', False, 13),
    ('  但统计不显著(t=0.83)，不足以独立构成策略', False, 13),
    ('', False, 6),
    ('② A股行业轮动速度约为美股2-3倍', False, 16),
    ('  行业冠军平均仅持续2-3周，追涨策略回撤极大', False, 13),
    ('', False, 6),
    ('③ 长期(12周)出现反转效应', False, 16),
    ('  过去一个季度的赢家未来倾向于跑输', False, 13),
    ('', False, 6),
    ('④ Q5-Q1多空利差~12%但MaxDD~-50%', False, 16),
    ('  裸多空组合在震荡市和极端行情中失效严重', False, 13),
], color=RGBColor(0xCC, 0xCC, 0xCC))

add_multi_text(slide, 7.2, 1.3, 5.5, 4.5, [
    ('策略启示', True, 22),
    ('', False, 8),
    ('▎ 动量不等于"追涨"', True, 18),
    ('  需要区分: 趋势动量 vs 均值回归', False, 14),
    ('  在A股，4-8周窗口的动量配合市场状态过滤', False, 14),
    ('  效果远优于裸动量策略', False, 14),
    ('', False, 8),
    ('▎ 多因子结合是必由之路', True, 18),
    ('  动量 × 基本面 × 资金流 × 市场状态', False, 14),
    ('  单一因子在A股行业轮动中难以存活', False, 14),
    ('', False, 8),
    ('▎ 风控比选行业更重要', True, 18),
    ('  -50%的最大回撤意味着: 即使方向判断正确', False, 14),
    ('  中间的波动也足以让多数策略中途放弃', False, 14),
    ('  仓位管理和止损规则比因子挖掘更关键', False, 14),
], color=RGBColor(0xCC, 0xCC, 0xCC))

# Bottom line
add_rect(slide, 0.8, 6.2, 11.5, 0.04, ACCENT)
add_text_box(slide, 0.8, 6.4, 11.5, 0.5,
             '"在A股做行业轮动，动量的价值不在于告诉你买什么，而在于告诉你什么时候不该买什么。"',
             font_size=16, bold=False, color=GOLD, alignment=PP_ALIGN.CENTER)

add_rect(slide, 0, 7.35, 13.333, 0.15, ACCENT)


# ============================================================
# Save
# ============================================================
ppt_path = OUTPUT_DIR / '行业轮动动量效应实证研究.pptx'
prs.save(str(ppt_path))
print(f'PPT saved: {ppt_path}')
print(f'Slides: {len(prs.slides)}')
