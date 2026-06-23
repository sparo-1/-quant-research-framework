"""
HTML 报告生成 — 每日选股信号的可视化报告
输出一个可浏览器直接打开的 HTML 文件
"""

from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.config import SIGNAL_DIR, TOP_N, FACTOR_WEIGHTS


def generate_signal_report(
    factor_result: pd.DataFrame,
    metrics: dict | None = None,
    nav_series: pd.Series | None = None,
    benchmark_nav: pd.Series | None = None,
    output_path: str | None = None,
) -> str:
    """
    生成选股信号 HTML 报告

    参数:
        factor_result: compute_factors_on_date 的返回结果
        metrics: 回测绩效指标
        nav_series: 策略净值序列
        benchmark_nav: 基准净值序列
        output_path: 输出文件路径，默认自动生成

    返回:
        HTML 文件路径
    """
    if output_path is None:
        date_str = datetime.now().strftime("%Y%m%d")
        output_path = str(SIGNAL_DIR / f"signal_{date_str}.html")

    SIGNAL_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 准备数据 ----
    top_n = factor_result.head(TOP_N)
    buy_list = top_n[["stock_name", "score", "rank"]].copy()
    if "industry" in factor_result.columns:
        buy_list["industry"] = top_n["industry"]
    buy_list["score"] = buy_list["score"].round(3)

    # 建议卖出（评分最低的）
    sell_candidates = factor_result.tail(min(TOP_N, len(factor_result)))
    sell_list = sell_candidates[["stock_name", "score", "rank"]].copy()
    if "industry" in factor_result.columns:
        sell_list["industry"] = sell_candidates["industry"]

    # ---- 绘图的 HTML 片段 ----
    fig_html = _make_factor_barchart(buy_list)
    perf_html = _make_performance_chart(nav_series, benchmark_nav) if nav_series is not None else ""

    # ---- 因子权重饼图 ----
    pie_html = _make_weight_pie()

    # ---- 拼接 HTML ----
    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>每日选股信号 — {datetime.now().strftime('%Y-%m-%d')}</title>
<style>
    * {{ margin: 0; padding: 0; box-sizing: border-box; }}
    body {{ font-family: 'Microsoft YaHei', 'PingFang SC', sans-serif; background: #f5f7fa; color: #333; }}
    .container {{ max-width: 1200px; margin: 0 auto; padding: 20px; }}
    h1 {{ text-align: center; padding: 20px 0; color: #1a1a2e; }}
    h2 {{ color: #16213e; margin: 20px 0 10px 0; padding-bottom: 8px; border-bottom: 2px solid #e94560; }}
    .card {{ background: white; border-radius: 8px; padding: 20px; margin: 15px 0; box-shadow: 0 2px 8px rgba(0,0,0,0.1); }}
    table {{ width: 100%; border-collapse: collapse; margin: 10px 0; }}
    th {{ background: #1a1a2e; color: white; padding: 10px 12px; text-align: left; font-weight: 500; }}
    td {{ padding: 8px 12px; border-bottom: 1px solid #eee; }}
    tr:hover td {{ background: #f0f4ff; }}
    .badge {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; }}
    .badge-buy {{ background: #e8f5e9; color: #2e7d32; }}
    .badge-sell {{ background: #ffebee; color: #c62828; }}
    .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 15px; }}
    .metric-box {{ background: #1a1a2e; color: white; padding: 15px; border-radius: 8px; text-align: center; }}
    .metric-value {{ font-size: 24px; font-weight: bold; }}
    .metric-label {{ font-size: 12px; color: #aaa; margin-top: 4px; }}
    .footer {{ text-align: center; padding: 20px; color: #999; font-size: 12px; }}
</style>
</head>
<body>
<div class="container">
<h1>每日选股信号</h1>
<p style="text-align:center;color:#666;">生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

<div class="card">
    <h2>推荐买入 (前 {TOP_N} 名)</h2>
    <table>
    <thead><tr>
        <th>排名</th><th>代码</th><th>名称</th><th>综合得分</th>
        {"<th>行业</th>" if "industry" in buy_list.columns else ""}
    </tr></thead>
    <tbody>
"""
    for i, (code, row) in enumerate(buy_list.iterrows()):
        industry_col = f"<td>{row.get('industry', '')}</td>" if "industry" in buy_list.columns else ""
        html += f"""<tr>
            <td><span class="badge badge-buy">#{i + 1}</span></td>
            <td>{code}</td><td>{row['stock_name']}</td>
            <td><b>{row['score']:.2f}</b></td>{industry_col}
        </tr>"""

    html += f"""
    </tbody></table>
</div>

<div class="card">
    <h2>建议关注（得分最低）</h2>
    <table>
    <thead><tr>
        <th>排名</th><th>代码</th><th>名称</th><th>综合得分</th>
        {"<th>行业</th>" if "industry" in sell_list.columns else ""}
    </tr></thead>
    <tbody>
"""
    total = len(factor_result)
    for i, (code, row) in enumerate(sell_list.iterrows()):
        industry_col = f"<td>{row.get('industry', '')}</td>" if "industry" in sell_list.columns else ""
        html += f"""<tr>
            <td><span class="badge badge-sell">#{total - TOP_N + i + 1}</span></td>
            <td>{code}</td><td>{row['stock_name']}</td>
            <td>{row['score']:.2f}</td>{industry_col}
        </tr>"""

    html += f"""
    </tbody></table>
</div>
"""

    if metrics:
        html += f"""
<div class="card">
    <h2>回测绩效</h2>
    <div class="metrics-grid">
"""
        for key, value in metrics.items():
            html += f'<div class="metric-box"><div class="metric-value">{value}</div><div class="metric-label">{key}</div></div>'
        html += "</div></div>"

    if perf_html:
        html += f'<div class="card"><h2>净值曲线</h2>{perf_html}</div>'

    html += fig_html
    html += pie_html

    html += f"""
<div class="footer">多因子选股模型 · 生成于 {datetime.now().year} · 仅供研究参考，不构成投资建议</div>
</div>
</body>
</html>"""

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    return output_path


def _make_factor_barchart(buy_list: pd.DataFrame) -> str:
    """生成买入列表的得分柱状图 (Plotly HTML)"""
    names = [f"{c} {n}" for c, n in zip(buy_list.index, buy_list["stock_name"])]
    scores = buy_list["score"].values

    fig = go.Figure(data=[
        go.Bar(x=names, y=scores, marker_color="steelblue",
               text=[f"{s:.2f}" for s in scores], textposition="outside")
    ])
    fig.update_layout(
        title="推荐买入股票得分", xaxis_title="",
        yaxis_title="综合得分", height=400,
        template="plotly_white",
        font=dict(family="Microsoft YaHei, sans-serif"),
    )
    return fig.to_html(full_html=False, include_plotlyjs="cdn")


def _make_weight_pie() -> str:
    """因子权重饼图"""
    labels = list(FACTOR_WEIGHTS.keys())
    values = list(FACTOR_WEIGHTS.values())

    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.4)])
    fig.update_layout(
        title="因子权重分布", height=400,
        template="plotly_white",
        font=dict(family="Microsoft YaHei, sans-serif"),
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)


def _make_performance_chart(nav: pd.Series, benchmark: pd.Series | None = None) -> str:
    """净值曲线对比图"""
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=nav.index, y=nav.values, mode="lines",
                             name="策略净值", line=dict(color="#e94560", width=2)))
    if benchmark is not None and not benchmark.empty:
        # 对齐日期
        common = nav.index.intersection(benchmark.index)
        if len(common) > 0:
            bm = benchmark.loc[common]
            bm = bm / bm.iloc[0]  # 归一化
            fig.add_trace(go.Scatter(x=bm.index, y=bm.values, mode="lines",
                                     name="基准净值", line=dict(color="#888", width=1.5, dash="dot")))

    fig.update_layout(
        title="策略净值 vs 基准", yaxis_title="净值",
        height=400, template="plotly_white",
        font=dict(family="Microsoft YaHei, sans-serif"),
        hovermode="x unified",
    )
    return fig.to_html(full_html=False, include_plotlyjs=False)
