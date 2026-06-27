#!/usr/bin/env python3
"""
Winner Engine 回测: 2024-09-24 → 2026-06-26
对比: Winner等权 / Winner加权 / Convex / Factory等权(基准)

月度调仓，WINNER+ACTIVE候选池，Top10
"""
import sys, io
from pathlib import Path
if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from datetime import date, timedelta
from collections import defaultdict

DAILY_DIR = Path('data/daily')
DATA_DIR = Path('data')
today = pd.Timestamp('2026-06-26')

# ── 2. 计算当月 Winner Engine 评分 ──
from src.data_fetcher import get_industry_mapping
from src.winner_engine import score_winner

# ============================================
# 1. 准备数据
# ============================================

# Factory signals (monthly)
sig_path = Path('output/factory_signals.parquet')
signals_df = pd.read_parquet(sig_path)
months = sorted(signals_df['month'].unique())
# 过滤: 2024-09 到 2026-05 (6月还没结束)
months = [m for m in months if '2024-09' <= m <= '2026-05']
print(f'Factory months: {len(months)} ({months[0]} ~ {months[-1]})')

# Winner lifecycle
lc = pd.read_parquet(DATA_DIR / 'winner_lifecycle.parquet')

# Industry mapping
im = get_industry_mapping()

# ============================================
# 2. 辅助函数
# ============================================

def get_candidates_at(target_date: pd.Timestamp, month_key: str):
    """获取 target_date 时的 WINNER+ACTIVE 候选池"""
    # WINNER: 过去90天内的WINNER, 且距离标记日>=14天
    cutoff = target_date - pd.Timedelta(days=90)
    recent_w = lc[(lc.index <= target_date) & (lc.index >= cutoff)]
    recent_w = recent_w[(pd.Timestamp(target_date) - recent_w.index).days >= 14]
    recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
    winner_set = set(recent_w['code'].unique())

    # Factory ACTIVE/IGNITION/EXPLOSION industries
    month_sig = signals_df[signals_df['month'] == month_key]
    active_inds = month_sig[month_sig['signal_stage'].isin(['ACTIVE','IGNITION','EXPLOSION'])]
    active_ind_names = set(active_inds['ind'].tolist())

    # Candidates
    candidates = [c for c in winner_set if im.get(c, '?') in active_ind_names]
    return candidates, winner_set, month_sig


def load_price_data(code: str, target_date: pd.Timestamp):
    """加载 target_date 之前的行情数据（跨年拼接）"""
    prefix = code[:3]
    target_year = target_date.year
    frames = []
    # 加载目标年份和前一年
    for yr in range(target_year - 1, target_year + 1):
        f = DAILY_DIR / prefix / f'{code}_{yr}.parquet'
        if f.exists():
            df = pd.read_parquet(f)
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.set_index('date')
            frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    # 只用 target_date 之前的数据
    df = df[df.index <= target_date]
    if len(df) < 31:
        return None
    return df


def compute_winner_features(df, target_date):
    """计算 target_date 时的 Winner Engine 输入特征"""
    close = df['close']
    tc = float(close.iloc[-1])
    prev = float(close.iloc[-2])

    r5 = (tc/float(close.iloc[-6])-1)*100 if len(close)>=6 else 0
    r10 = (tc/float(close.iloc[-11])-1)*100 if len(close)>=11 else 0
    r30_val = (tc/float(close.iloc[-31])-1)*100 if len(close)>=31 else 0

    vol = df['volume']
    v5 = float(vol.tail(5).mean()); v20 = float(vol.tail(20).mean())
    vol_ratio = v5/v20 if v20>0 else 1

    diffs = close.diff(); g = diffs.clip(lower=0); l = -diffs.clip(upper=0)
    rsi6 = 100-100/(1+float(g.tail(6).mean())/float(l.tail(6).mean())) if float(l.tail(6).mean())>0 else 100

    if 'high' in df.columns:
        h20 = float(df['high'].iloc[-20:].max())
        hit_20d = tc >= h20*0.99
    else:
        hit_20d = False

    chg = (tc/prev-1)*100
    return r5, r10, r30_val, vol_ratio, rsi6, hit_20d, chg


def get_next_month_return(code: str, from_date: pd.Timestamp, to_date: pd.Timestamp):
    """计算 from_date 到 to_date 的收益率（跨年加载）"""
    prefix = code[:3]
    frames = []
    for yr in range(from_date.year - 1, to_date.year + 1):
        f = DAILY_DIR / prefix / f'{code}_{yr}.parquet'
        if f.exists():
            df = pd.read_parquet(f)
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
                df = df.set_index('date')
            frames.append(df)
    if not frames:
        return None
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]

    # 找最接近 from_date 和 to_date 的价格
    before = df[df.index <= from_date]
    after = df[df.index <= to_date]
    if len(before) == 0 or len(after) == 0:
        return None

    p0 = float(before['close'].iloc[-1])
    p1 = float(after['close'].iloc[-1])
    return (p1 / p0 - 1)

# ============================================
# 3. 月度回测
# ============================================

results = {
    'equal': [],       # Winner Engine 等权 Top10
    'weighted': [],    # Winner Score 加权 Top10
    'convex': [],      # Convex Position Multiplier
    'factory_eq': [],  # Factory 等权 Top10 (基准)
    'factory_linear': [], # 原 Score 加权
}

monthly_detail = []

for i, month_key in enumerate(months):
    # 调仓日: 当月第5个交易日（近似为当月10号）
    year, mo = int(month_key[:4]), int(month_key[5:7])
    rebalance_date = pd.Timestamp(year=year, month=mo, day=15)
    if rebalance_date > today:
        rebalance_date = today

    # 下月调仓日
    if i + 1 < len(months):
        next_year, next_mo = int(months[i+1][:4]), int(months[i+1][5:7])
        next_date = pd.Timestamp(year=next_year, month=next_mo, day=15)
    else:
        next_date = today

    if next_date <= rebalance_date:
        next_date = rebalance_date + pd.Timedelta(days=30)

    # 候选池
    candidates, winner_set, month_sig = get_candidates_at(rebalance_date, month_key)
    if len(candidates) < 5:
        continue

    # 评分
    scored = []
    for code in candidates:
        df = load_price_data(code, rebalance_date)
        if df is None:
            continue

        r5, r10, r30_val, vol_ratio, rsi6, hit_20d, chg = compute_winner_features(df, rebalance_date)

        ind = im.get(code, '?')
        fs_row = month_sig[month_sig['ind'] == ind]
        fs = fs_row.iloc[0]['signal_stage'] if len(fs_row) > 0 else '?'

        diag = score_winner(
            df, code=code, factory_stage=fs,
            r5=r5, r10=r10, r30=r30_val, rsi6=rsi6,
            vol_ratio=vol_ratio, hit_20d=hit_20d, chg=chg,
        )

        # 原版 Score (简化)
        ma20 = float(df['close'].tail(20).mean())
        tc = float(df['close'].iloc[-1])
        STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}
        factory_bonus = STAGE_WEIGHTS.get(fs, 0) * 30
        orig_score = r5*90 + r10*40 + (vol_ratio-1)*15 + chg*50 + factory_bonus
        orig_score += 5 if tc > ma20 else -10

        scored.append({
            'code': code,
            'winner_score': diag.winner_score,
            'position_multiplier': diag.position_multiplier,
            'orig_score': orig_score,
            'stage': diag.winner_stage,
        })

    if len(scored) < 5:
        continue

    # Top 10
    top10_winner = sorted(scored, key=lambda x: -x['winner_score'])[:10]
    top10_orig = sorted(scored, key=lambda x: -x['orig_score'])[:10]

    # 计算下月收益
    month_returns = {}
    for s in scored:
        ret = get_next_month_return(s['code'], rebalance_date, next_date)
        if ret is not None:
            month_returns[s['code']] = ret

    # 四种组合的下月收益
    def port_return(picks, weights):
        total_w = 0
        total_r = 0
        for p, w in zip(picks, weights):
            r = month_returns.get(p['code'])
            if r is not None:
                total_r += w * r
                total_w += w
        return total_r / total_w if total_w > 0 else 0

    # Equal: 1/N
    eq_ret = port_return(top10_winner, [1]*len(top10_winner))
    # Weighted: winner_score
    w_ret = port_return(top10_winner, [p['winner_score'] for p in top10_winner])
    # Convex: position_multiplier
    cv_ret = port_return(top10_winner, [p['position_multiplier'] for p in top10_winner])
    # Factory equal
    feq_ret = port_return(top10_orig, [1]*len(top10_orig))
    # Factory linear
    fl_ret = port_return(top10_orig, [max(1, p['orig_score']/1000) for p in top10_orig])

    results['equal'].append(eq_ret)
    results['weighted'].append(w_ret)
    results['convex'].append(cv_ret)
    results['factory_eq'].append(feq_ret)
    results['factory_linear'].append(fl_ret)

    monthly_detail.append({
        'month': month_key,
        'n_candidates': len(scored),
        'top_winner': top10_winner[0]['code'] if top10_winner else '?',
        'top_ws': top10_winner[0]['winner_score'] if top10_winner else 0,
        'eq_ret': eq_ret,
        'w_ret': w_ret,
        'cv_ret': cv_ret,
        'feq_ret': feq_ret,
        'fl_ret': fl_ret,
    })

# ============================================
# 4. 汇总
# ============================================

print(f'\n{"="*90}')
print(f'  Winner Engine 回测: 2024-09 ~ 2026-05 ({len(results["equal"])}个月)')
print(f'  调仓: 每月15日 | Top10 | WINNER+ACTIVE候选')
print(f'{"="*90}')

# 累积收益
def cum_return(monthly_rets):
    cum = 1.0
    for r in monthly_rets:
        cum *= (1 + r)
    return cum - 1

cum = {k: cum_return(v) for k, v in results.items()}

print(f'\n  📊 累积收益对比:')
print(f'  {"策略":<20} {"累积收益":>10} {"月均":>8} {"月胜率":>8} {"月数":>6}')
print(f'  {"─"*52}')
for name in ['factory_eq', 'factory_linear', 'equal', 'weighted', 'convex']:
    rets = results[name]
    c = cum[name]
    avg = np.mean(rets) if rets else 0
    win_rate = sum(1 for r in rets if r > 0) / len(rets) if rets else 0
    label = {'factory_eq': 'Factory等权(基准)', 'factory_linear': 'Factory线性加权',
             'equal': 'Winner等权', 'weighted': 'Winner加权', 'convex': 'Winner Convex'}[name]
    marker = ' ← 基准' if name == 'factory_eq' else ''
    print(f'  {label:<20} {c:>+9.1%} {avg:>+7.2%} {win_rate:>7.0%} {len(rets):>5}{marker}')

# 逐年
print(f'\n  📅 逐年收益:')
years = sorted(set(m['month'][:4] for m in monthly_detail))
for yr in years:
    yr_details = [m for m in monthly_detail if m['month'].startswith(yr)]
    yr_cum = {}
    for name in ['factory_eq', 'equal', 'weighted', 'convex']:
        rets = [m[f'{"feq" if name=="factory_eq" else "cv" if name=="convex" else "eq" if name=="equal" else "w"}_ret'] for m in yr_details]
        yr_cum[name] = cum_return(rets)
    print(f'  {yr}:  Factory={yr_cum["factory_eq"]:>+7.1%}  '
          f'Wnr等权={yr_cum["equal"]:>+7.1%}  '
          f'Wnr加权={yr_cum["weighted"]:>+7.1%}  '
          f'Convex={yr_cum["convex"]:>+7.1%}')

# 风险指标
print(f'\n  ⚠️ 风险指标:')
for name in ['factory_eq', 'equal', 'weighted', 'convex']:
    rets = results[name]
    if not rets:
        continue
    vol = np.std(rets) * np.sqrt(12)  # 年化
    max_dd = 0
    cum_series = [1.0]
    for r in rets:
        cum_series.append(cum_series[-1] * (1+r))
    cum_arr = np.array(cum_series)
    running_max = np.maximum.accumulate(cum_arr)
    dd = (cum_arr - running_max) / running_max
    max_dd = float(np.min(dd))
    sharpe = (np.mean(rets) * 12) / vol if vol > 0 else 0
    label = {'factory_eq': 'Factory等权', 'equal': 'Winner等权',
             'weighted': 'Winner加权', 'convex': 'Winner Convex'}[name]
    print(f'  {label:<20}  Vol={vol:.1%}  MaxDD={max_dd:.1%}  Sharpe={sharpe:.2f}')

# 每月明细
print(f'\n  📋 月度明细 (最近6月):')
print(f'  {"月":<10} {"候选":>5} {"Top1":<8} {"Wnr":>5} {"Factory":>8} {"Wnr等权":>8} {"Wnr加权":>8} {"Convex":>8}')
for m in monthly_detail[-6:]:
    print(f'  {m["month"]:<10} {m["n_candidates"]:>5} {m["top_winner"]:<8} {m["top_ws"]:>5.2f} '
          f'{m["feq_ret"]:>+7.1%} {m["eq_ret"]:>+7.1%} {m["w_ret"]:>+7.1%} {m["cv_ret"]:>+7.1%}')

print()
