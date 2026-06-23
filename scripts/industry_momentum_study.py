#!/usr/bin/env python3
"""
行业轮动动量效应实证研究 — 数据拉取 + 分析 + 图表生成
用于《A股行业轮动效应——基于周度动量的实证研究》PPT
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.patches import FancyBboxPatch
import matplotlib.dates as mdates
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# Config
# ============================================================
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

OUTPUT_DIR = Path(__file__).parent.parent / 'output' / 'momentum_study'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Shenwan first-level 31 industry codes (2021 classification)
SW_INDUSTRIES = {
    '801010': '农林牧渔', '801020': '煤炭', '801030': '化工',
    '801040': '钢铁', '801050': '有色金属', '801060': '建筑材料',
    '801080': '电子', '801110': '家用电器', '801120': '食品饮料',
    '801130': '纺织服饰', '801140': '轻工制造', '801150': '医药生物',
    '801160': '公用事业', '801170': '交通运输', '801180': '房地产',
    '801200': '商贸零售', '801210': '社会服务', '801230': '综合',
    '801710': '建筑材料', '801720': '建筑装饰', '801730': '电力设备',
    '801740': '国防军工', '801750': '计算机', '801760': '传媒',
    '801770': '通信', '801780': '银行', '801790': '非银金融',
    '801880': '汽车', '801890': '机械设备', '801910': '环保',
    '801920': '美容护理',
}


def fetch_all_industries(start_date='20150101'):
    """Fetch daily data for all Shenwan first-level industries, resample to weekly."""
    import akshare as ak
    all_data = {}
    failed = []

    for code, name in SW_INDUSTRIES.items():
        try:
            # Fetch daily data (weekly endpoint has a date-parsing bug on some codes)
            df = ak.index_hist_sw(symbol=code, period='day')
            if df.empty:
                failed.append((code, name))
                continue
            df.columns = ['code', 'date', 'open', 'high', 'low', 'close', 'volume', 'amount']
            df['date'] = pd.to_datetime(df['date'])
            df = df.set_index('date').sort_index()
            # Resample to weekly (Friday close)
            weekly = df.resample('W-FRI').agg({
                'open': 'first', 'high': 'max', 'low': 'min',
                'close': 'last', 'volume': 'sum', 'amount': 'sum',
            }).dropna()
            weekly = weekly[weekly.index >= start_date]
            if len(weekly) < 50:
                failed.append((code, name))
                continue
            all_data[code] = weekly
            print(f'  OK: {name} ({code}) — {len(weekly)} weeks')
        except Exception as e:
            failed.append((code, name))
            print(f'  FAIL: {name} ({code}): {str(e)[:100]}')

    print(f'\nFetched: {len(all_data)} industries, Failed: {len(failed)}')
    if failed:
        print(f'Failed list: {[f[1] for f in failed]}')
    return all_data


def build_weekly_returns(all_data):
    """Build a panel of weekly returns for all industries."""
    returns = {}
    for code, df in all_data.items():
        ret = df['close'].pct_change().dropna()
        returns[code] = ret
    panel = pd.DataFrame(returns)
    panel.columns = [SW_INDUSTRIES.get(c, c) for c in panel.columns]
    return panel


def compute_momentum_factors(weekly_ret, lookbacks=[1, 2, 4, 12]):
    """Compute momentum factors for multiple lookback windows."""
    factors = {}
    for n in lookbacks:
        factors[n] = weekly_ret.rolling(n).apply(lambda x: (1+x).prod()-1, raw=True)
    return factors


def compute_rank_ic(factors, forward_ret):
    """Compute Rank IC (Spearman) between factor and forward return."""
    ic_results = {}
    for n, factor in factors.items():
        aligned_fwd = forward_ret.shift(-1)
        ic_series = []
        for t in factor.index:
            if t not in aligned_fwd.index:
                continue
            f_t = factor.loc[t].dropna()
            r_t = aligned_fwd.loc[t].dropna()
            common = f_t.index.intersection(r_t.index)
            if len(common) < 10:
                continue
            ic, _ = stats.spearmanr(f_t[common], r_t[common])
            ic_series.append((t, ic))
        ic_df = pd.DataFrame(ic_series, columns=['date', 'ic']).set_index('date')
        ic_results[n] = ic_df['ic']
    return ic_results


def compute_quantile_returns(weekly_ret, factor, n_q=5):
    """Split industries into quantiles by factor and compute equal-weight returns."""
    q_returns = {}
    for t in factor.index:
        if t not in weekly_ret.index:
            continue
        f_t = factor.loc[t].dropna()
        r_t = weekly_ret.shift(-1).loc[t].dropna() if t in weekly_ret.shift(-1).index else None
        if r_t is None or len(f_t) < n_q:
            continue
        common = f_t.index.intersection(r_t.index)
        if len(common) < n_q:
            continue
        labels = [f'Q{i+1}' for i in range(n_q)]
        try:
            q = pd.qcut(f_t[common], n_q, labels=labels, duplicates='drop')
        except ValueError:
            continue
        for label in labels:
            members = q[q == label].index
            if len(members) == 0:
                continue
            ret = r_t[members].mean()
            q_returns.setdefault(label, []).append((t, ret))
    result = {}
    for label, vals in q_returns.items():
        result[label] = pd.DataFrame(vals, columns=['date', 'ret']).set_index('date')['ret']
    return pd.DataFrame(result)


# ============================================================
# Chart generators
# ============================================================

def chart_heatmap(weekly_ret: pd.DataFrame):
    """Industry weekly return heatmap — the core visual."""
    # Resample to monthly for readability
    monthly = weekly_ret.resample('ME').apply(lambda x: (1+x).prod()-1)

    fig, ax = plt.subplots(figsize=(20, 12))
    im = ax.imshow(monthly.T.values, aspect='auto', cmap='RdYlGn', vmin=-0.25, vmax=0.25,
                   interpolation='bilinear')

    ax.set_xticks(range(len(monthly.index)))
    ax.set_xticklabels([d.strftime('%Y-%m') for d in monthly.index], rotation=90, fontsize=6)
    ax.set_yticks(range(len(monthly.columns)))
    ax.set_yticklabels(monthly.columns, fontsize=8)
    ax.set_title('A股行业月度收益率热力图 (申万一级31行业)', fontsize=16, fontweight='bold', pad=15)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label('月度收益率', fontsize=11)
    plt.tight_layout()
    path = OUTPUT_DIR / 'chart_heatmap.png'
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [chart] Heatmap → {path}')
    return path


def chart_ic_series(ic_results: dict):
    """Rank IC time series for all lookback windows."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 10))
    lookbacks = sorted(ic_results.keys())

    colors = ['#2196F3', '#FF9800', '#4CAF50', '#E91E63']
    for ax, n, c in zip(axes.flat, lookbacks, colors):
        ic = ic_results[n].dropna()
        # Rolling 12-week mean
        ic_ma = ic.rolling(12).mean()

        ax.plot(ic.index, ic.values, alpha=0.3, color=c, linewidth=0.5)
        ax.plot(ic_ma.index, ic_ma.values, color=c, linewidth=2, label=f'{n}周动量IC(12W MA)')
        ax.axhline(y=0, color='black', linestyle='--', linewidth=0.8)
        ax.axhline(y=ic.mean(), color=c, linestyle=':', linewidth=1.2,
                   label=f'均值={ic.mean():.3f}')
        ax.fill_between(ic_ma.index, 0, ic_ma.values, alpha=0.1, color=c)
        ax.set_title(f'{n}周动量因子 Rank IC', fontsize=13, fontweight='bold')
        ax.legend(fontsize=9)
        ax.set_ylabel('Rank IC')
        ax.grid(True, alpha=0.3)

    fig.suptitle('各窗口动量因子 Rank IC 时序', fontsize=16, fontweight='bold', y=1.01)
    plt.tight_layout()
    path = OUTPUT_DIR / 'chart_ic_series.png'
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [chart] IC Series → {path}')
    return path


def chart_ic_bars(ic_results: dict):
    """IC mean and IR bar chart comparison."""
    fig, ax = plt.subplots(figsize=(12, 6))
    lookbacks, means, irs = [], [], []

    for n in sorted(ic_results.keys()):
        ic = ic_results[n].dropna()
        lookbacks.append(f'{n}周')
        means.append(ic.mean())
        irs.append(ic.mean() / ic.std() * np.sqrt(52) if ic.std() > 0 else 0)

    x = np.arange(len(lookbacks))
    width = 0.35
    bars1 = ax.bar(x - width/2, means, width, label='IC均值', color='#2196F3', edgecolor='white')
    ax2 = ax.twinx()
    bars2 = ax2.bar(x + width/2, irs, width, label='年化IR', color='#FF5722', edgecolor='white')

    # Labels on bars
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x()+bar.get_width()/2, h+0.002, f'{h:.3f}',
                ha='center', va='bottom', fontsize=11, fontweight='bold')
    for bar in bars2:
        h = bar.get_height()
        ax2.text(bar.get_x()+bar.get_width()/2, h+0.02, f'{h:.2f}',
                 ha='center', va='bottom', fontsize=10, fontweight='bold')

    ax.set_xticks(x)
    ax.set_xticklabels(lookbacks, fontsize=12)
    ax.set_ylabel('IC均值', fontsize=12, color='#2196F3')
    ax2.set_ylabel('年化IR', fontsize=12, color='#FF5722')
    ax.set_title('各窗口动量因子 IC均值 & 年化IR 对比', fontsize=16, fontweight='bold')
    ax.axhline(y=0, color='black', linewidth=0.5)

    # Legend
    from matplotlib.patches import Patch
    ax.legend([bars1, bars2], ['IC均值', '年化IR'], fontsize=11, loc='upper left')

    ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()
    path = OUTPUT_DIR / 'chart_ic_bars.png'
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [chart] IC Bars → {path}')
    return path


def chart_quantile_cumulative(q_returns: pd.DataFrame, best_lookback=4):
    """Cumulative returns by quantile groups."""
    fig, ax = plt.subplots(figsize=(16, 8))

    cum_ret = (1 + q_returns).cumprod()
    colors_map = {'Q1': '#D32F2F', 'Q5': '#388E3C'}
    grey_colors = {'Q2': '#BDBDBD', 'Q3': '#9E9E9E', 'Q4': '#757575'}

    for col in cum_ret.columns:
        if col in colors_map:
            ax.plot(cum_ret.index, cum_ret[col], color=colors_map[col], linewidth=2.5, label=col)
        else:
            ax.plot(cum_ret.index, cum_ret[col], color=grey_colors.get(col, '#ccc'),
                    linewidth=1, alpha=0.6, label=col)

    # Long-short spread
    spread = cum_ret['Q5'] - cum_ret['Q1'] + 1
    ax.fill_between(spread.index, 1, spread, alpha=0.08, color='#FF9800')
    ax.plot(spread.index, spread, color='#FF9800', linewidth=1.5, linestyle='--',
            label='Q5-Q1 多空利差', alpha=0.8)

    # Annotations
    ax.text(0.02, 0.95, f'最终Q5累计: {cum_ret["Q5"].iloc[-1]:.2f}\n最终Q1累计: {cum_ret["Q1"].iloc[-1]:.2f}',
            transform=ax.transAxes, fontsize=11, verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    ax.set_title(f'动量分位数组合累计收益 ({best_lookback}周动量)', fontsize=16, fontweight='bold')
    ax.set_ylabel('累计收益 (倍)', fontsize=12)
    ax.legend(fontsize=10, loc='upper left')
    ax.grid(True, alpha=0.2)
    ax.axhline(y=1, color='black', linewidth=0.5)
    plt.tight_layout()
    path = OUTPUT_DIR / 'chart_quantile_cum.png'
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [chart] Quantile Cumulative → {path}')
    return path


def chart_rotation_speed(weekly_ret: pd.DataFrame):
    """Industry rotation speed — rank change rate over time."""
    # Compute cross-sectional rank for each week
    ranks = weekly_ret.rank(axis=1, ascending=False)  # 1 = best
    # Monthly average rank change
    shift = abs(ranks.diff(4))  # 4-week rank change
    speed = shift.mean(axis=1).rolling(12).mean()

    fig, ax = plt.subplots(figsize=(18, 6))
    ax.plot(speed.index, speed.values, color='#7B1FA2', linewidth=1.5)
    ax.fill_between(speed.index, speed.values, alpha=0.15, color='#7B1FA2')

    mean_speed = speed.mean()
    ax.axhline(y=mean_speed, color='red', linestyle='--', linewidth=1,
               label=f'均值 = {mean_speed:.1f}')

    # Highlight high/low rotation periods
    ax.fill_between(speed.index, speed.values, mean_speed,
                    where=speed.values > mean_speed,
                    color='#FF5722', alpha=0.15, label='高轮动期')
    ax.fill_between(speed.index, speed.values, mean_speed,
                    where=speed.values < mean_speed,
                    color='#4CAF50', alpha=0.1, label='低轮动期')

    ax.set_title('行业轮动速度 (4周平均排名变化量, 12周平滑)', fontsize=16, fontweight='bold')
    ax.set_ylabel('平均排名变化', fontsize=12)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    path = OUTPUT_DIR / 'chart_rotation_speed.png'
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [chart] Rotation Speed → {path}')
    return path


def chart_transition(weekly_ret: pd.DataFrame):
    """Industry rank transition matrix (simplified Sankey-like heatmap)."""
    n_buckets = 5
    transitions = np.zeros((n_buckets, n_buckets))
    for t in range(len(weekly_ret) - 4):
        r_now = weekly_ret.iloc[t].dropna().rank(pct=True)
        r_next = weekly_ret.iloc[t+4].dropna().rank(pct=True)
        common = r_now.index.intersection(r_next.index)
        if len(common) < 10:
            continue
        for ind in common:
            b_now = min(int(r_now[ind] * n_buckets), n_buckets - 1)
            b_next = min(int(r_next[ind] * n_buckets), n_buckets - 1)
            transitions[b_now, b_next] += 1

    transitions = transitions / transitions.sum(axis=1, keepdims=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(transitions, cmap='YlOrRd', vmin=0, vmax=transitions.max())

    labels = ['Bottom\n(最差20%)', 'Q2', 'Q3', 'Q4', 'Top\n(最优20%)']
    ax.set_xticks(range(n_buckets))
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticks(range(n_buckets))
    ax.set_yticklabels(labels, fontsize=10)
    ax.set_xlabel('4周后所属分位', fontsize=13, fontweight='bold')
    ax.set_ylabel('当前所属分位', fontsize=13, fontweight='bold')
    ax.set_title('行业排名转移矩阵 (4周窗口)', fontsize=16, fontweight='bold')

    for i in range(n_buckets):
        for j in range(n_buckets):
            ax.text(j, i, f'{transitions[i,j]:.1%}',
                    ha='center', va='center', fontsize=12,
                    fontweight='bold',
                    color='white' if transitions[i,j] > 0.3 else 'black')

    cbar = plt.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label('转移概率', fontsize=11)
    plt.tight_layout()
    path = OUTPUT_DIR / 'chart_transition.png'
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [chart] Transition Matrix → {path}')
    return path


def chart_case_study(weekly_ret: pd.DataFrame):
    """Case study: 2020 COVID rotation cycle."""
    case_data = weekly_ret['2019-07':'2020-12'].copy()

    # Top/Bottom performers tracking
    fig, ax = plt.subplots(figsize=(18, 8))
    cum = (1 + case_data).cumprod()

    # Pick representative industries
    top_inds = cum.iloc[-1].nlargest(5).index
    bot_inds = cum.iloc[-1].nsmallest(5).index

    for ind in top_inds:
        ax.plot(cum.index, cum[ind], linewidth=2, label=ind, alpha=0.9)
    for ind in bot_inds:
        ax.plot(cum.index, cum[ind], linewidth=1.2, linestyle='--', label=ind, alpha=0.6)

    # Mark COVID event
    ax.axvline(x=pd.Timestamp('2020-01-20'), color='red', linestyle=':', linewidth=1.5)
    ax.text(pd.Timestamp('2020-01-20'), ax.get_ylim()[1]*0.98, 'COVID-19爆发',
            fontsize=11, color='red', fontweight='bold', ha='center')
    ax.axvline(x=pd.Timestamp('2020-07-01'), color='green', linestyle=':', linewidth=1.5)
    ax.text(pd.Timestamp('2020-07-01'), ax.get_ylim()[1]*0.93, '疫后复苏',
            fontsize=11, color='green', fontweight='bold', ha='center')

    ax.set_title('典型案例: 2019H2-2020 行业轮动路径 (COVID周期)', fontsize=16, fontweight='bold')
    ax.set_ylabel('累计收益 (倍)', fontsize=12)
    ax.legend(fontsize=8, ncol=2, loc='upper left')
    ax.grid(True, alpha=0.2)
    plt.tight_layout()
    path = OUTPUT_DIR / 'chart_case_study.png'
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [chart] Case Study → {path}')
    return path


def chart_top_bottom_rotation(weekly_ret: pd.DataFrame, best_lookback=4):
    """Wang-style: top N industry performance distribution."""
    factor = weekly_ret.rolling(best_lookback).apply(lambda x: (1+x).prod()-1, raw=True)

    # Track "champion holding period"
    rankings = factor.rank(axis=1, ascending=False)
    champion_changes = (rankings.idxmin(axis=1) != rankings.idxmin(axis=1).shift(1)).astype(int)
    hold_periods = []
    current = 0
    for v in champion_changes:
        if v == 1:
            if current > 0:
                hold_periods.append(current)
            current = 1
        else:
            current += 1
    if current > 0:
        hold_periods.append(current)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.hist(hold_periods, bins=30, color='#FF9800', edgecolor='white', alpha=0.8)
    ax.axvline(x=np.mean(hold_periods), color='red', linestyle='--', linewidth=2,
               label=f'均值 = {np.mean(hold_periods):.1f}周')
    ax.set_title(f'行业"冠军"持有期分布 ({best_lookback}周动量)', fontsize=16, fontweight='bold')
    ax.set_xlabel('连续排名第一的周数', fontsize=12)
    ax.set_ylabel('频次', fontsize=12)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.2, axis='y')
    plt.tight_layout()
    path = OUTPUT_DIR / 'chart_champion_hold.png'
    fig.savefig(path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f'  [chart] Champion Hold → {path}')
    return path


# ============================================================
# Main
# ============================================================
def main():
    print('=' * 60)
    print('  行业动量效应实证研究 — 数据拉取 & 图表生成')
    print('=' * 60)

    # Step 1: Fetch data (use cache if available)
    cache_path = OUTPUT_DIR / 'weekly_returns.parquet'
    if cache_path.exists():
        print('\n[Step 1] Loading cached weekly returns...')
        weekly_ret = pd.read_parquet(cache_path)
        print(f'  Loaded: {weekly_ret.shape[0]} weeks × {weekly_ret.shape[1]} industries')
    else:
        print('\n[Step 1] Fetching Shenwan industry weekly data...')
        all_data = fetch_all_industries()
        if len(all_data) < 20:
            print(f'ERROR: Only got {len(all_data)} industries, need ≥20')
            sys.exit(1)

        print('\n[Step 2] Building weekly returns panel...')
        weekly_ret = build_weekly_returns(all_data)
        print(f'  Panel: {weekly_ret.shape[0]} weeks × {weekly_ret.shape[1]} industries')
        print(f'  Range: {weekly_ret.index[0].date()} ~ {weekly_ret.index[-1].date()}')

        weekly_ret = weekly_ret['2015':'2025']
        print(f'  After filter (2015-2025): {weekly_ret.shape[0]} weeks')

        weekly_ret.to_parquet(cache_path)
        print(f'  Saved: weekly_returns.parquet')

    # Step 3: Compute summary statistics
    print('\n[Step 3] Computing summary statistics...')
    print(f'  Industries: {weekly_ret.shape[1]}')
    print(f'  Avg weekly return: {weekly_ret.mean().mean()*100:.2f}%')
    print(f'  Avg weekly std: {weekly_ret.std().mean()*100:.2f}%')
    print(f'  Avg pairwise correlation: {weekly_ret.corr().values[np.triu_indices_from(weekly_ret.corr().values, 1)].mean():.3f}')

    # Step 4: Momentum analysis
    print('\n[Step 4] Computing momentum factors...')
    lookbacks = [1, 2, 4, 12]
    factors = compute_momentum_factors(weekly_ret, lookbacks)

    print('\n[Step 5] Computing Rank IC...')
    forward_ret = weekly_ret.shift(-1)
    ic_results = compute_rank_ic(factors, forward_ret)

    print('\n--- IC Summary ---')
    best_lookback = None
    best_mean_ic = -99
    for n, ic in sorted(ic_results.items()):
        mean_ic = ic.mean()
        ir = mean_ic / ic.std() * np.sqrt(52) if ic.std() > 0 else 0
        t_stat = mean_ic / ic.std() * np.sqrt(len(ic)) if ic.std() > 0 else 0
        print(f'  {n:2d}周: IC={mean_ic:.4f}, IR={ir:.2f}, t={t_stat:.2f}, pos_ratio={(ic>0).mean():.1%}')
        if mean_ic > best_mean_ic:
            best_mean_ic = mean_ic
            best_lookback = n

    print(f'\n  Best lookback: {best_lookback}周 (IC={best_mean_ic:.4f})')

    # Step 5: Quantile analysis
    print('\n[Step 6] Computing quantile portfolio returns...')
    best_factor = factors[best_lookback]
    q_returns = compute_quantile_returns(weekly_ret, best_factor, n_q=5)

    # Summary stats
    print('\n  --- Quantile Portfolio (annualized) ---')
    for col in sorted(q_returns.columns):
        r = q_returns[col].dropna()
        ann_ret = ((1+r).prod())**(52/len(r))-1
        ann_vol = r.std()*np.sqrt(52)
        sharpe = ann_ret/ann_vol if ann_vol > 0 else 0
        max_dd = ((1+r).cumprod()/(1+r).cumprod().cummax()-1).min()
        print(f'    {col}: 年化收益={ann_ret:.1%}, 波动={ann_vol:.1%}, Sharpe={sharpe:.2f}, MaxDD={max_dd:.1%}')

    # Save to Excel
    summary_df = pd.DataFrame({
        'Factor': [f'{n}周' for n in sorted(ic_results.keys())],
        'IC_Mean': [ic_results[n].mean() for n in sorted(ic_results.keys())],
        'IC_Std': [ic_results[n].std() for n in sorted(ic_results.keys())],
        'IR': [ic_results[n].mean()/ic_results[n].std()*np.sqrt(52) for n in sorted(ic_results.keys())],
        'PosRatio': [(ic_results[n] > 0).mean() for n in sorted(ic_results.keys())],
    })
    summary_df.to_csv(OUTPUT_DIR / 'ic_summary.csv', index=False, encoding='utf-8-sig')
    print(f'\n  IC summary saved.')

    # Step 7: Generate all charts
    print('\n[Step 7] Generating charts...')
    chart_paths = {}
    chart_paths['heatmap'] = chart_heatmap(weekly_ret)
    chart_paths['ic_series'] = chart_ic_series(ic_results)
    chart_paths['ic_bars'] = chart_ic_bars(ic_results)
    chart_paths['quantile'] = chart_quantile_cumulative(q_returns, best_lookback)
    chart_paths['rotation'] = chart_rotation_speed(weekly_ret)
    chart_paths['transition'] = chart_transition(weekly_ret)
    chart_paths['case'] = chart_case_study(weekly_ret)
    chart_paths['champion'] = chart_top_bottom_rotation(weekly_ret, best_lookback)

    # Save metadata
    import json
    meta = {
        'n_industries': weekly_ret.shape[1],
        'n_weeks': weekly_ret.shape[0],
        'date_range': f'{weekly_ret.index[0].date()} ~ {weekly_ret.index[-1].date()}',
        'lookback_windows': list(lookbacks),
        'best_lookback': best_lookback,
        'ic_summary': {str(n): {'mean': float(ic_results[n].mean()), 'ir': float(ic_results[n].mean()/ic_results[n].std()*np.sqrt(52))} for n in lookbacks if n in ic_results},
        'chart_paths': {k: str(v) for k, v in chart_paths.items()},
    }
    with open(OUTPUT_DIR / 'metadata.json', 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print(f'\n{"="*60}')
    print(f'  All done! Output: {OUTPUT_DIR}')
    print(f'  Charts: {len(chart_paths)} generated')
    print(f'  Best factor: {best_lookback}周动量 (IC={best_mean_ic:.4f})')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
