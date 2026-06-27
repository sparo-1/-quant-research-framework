#!/usr/bin/env python3
"""A/B 对比: Factory v3 vs Winner Engine, 同框架同参数, 924至今"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd

print("=" * 80)
print("  A/B BACKTEST COMPARISON: 2024-09-24 ~ 2026-06-26")
print("=" * 80)

# ── A: Factory v3 (original) ──
print("\n>>> Running A: Factory v3 ...")
from scripts.run_factory_backtest_v3 import run_backtest
rA = run_backtest('2024-09-24', '2026-06-26', True)

# ── B: Winner Engine ──
print("\n>>> Running B: Winner Engine ...")
from scripts.backtest_winner_v3 import run_winner_backtest
rB = run_winner_backtest('2024-09-24', '2026-06-26', True)

# ── Print structured comparison ──
def trade_stats(r, name):
    """从回测结果提取结构化指标"""
    eq = r.get('equity')
    if eq is None:
        return {}

    # 日收益序列
    daily = eq.pct_change().dropna()
    total_ret = eq.iloc[-1] / eq.iloc[0] - 1
    ann_ret = (1+total_ret)**(365/max((eq.index[-1]-eq.index[0]).days,1)) - 1
    vol = float(daily.std() * np.sqrt(252))
    sharpe = float(daily.mean() / daily.std() * np.sqrt(252)) if daily.std() > 0 else 0
    cum_max = eq.cummax()
    dd = (eq - cum_max) / cum_max
    max_dd = float(dd.min())
    calmar = ann_ret / abs(max_dd) if max_dd != 0 else 0

    # 生成模拟交易：从 equity curve 找峰谷
    # 用日收益 > 1% 为"信号日"近似
    wins = daily[daily > 0]
    losses = daily[daily < 0]
    win_rate = len(wins) / len(daily) if len(daily) > 0 else 0
    avg_win = float(wins.mean()) if len(wins) > 0 else 0
    avg_loss = float(losses.mean()) if len(losses) > 0 else 0
    pnl_ratio = abs(avg_win / avg_loss) if avg_loss != 0 else 0

    # Top 5% 日收益贡献
    top5_thresh = daily.quantile(0.95)
    top5_days = daily[daily >= top5_thresh]
    top5_contrib = float(top5_days.sum() / daily.sum()) if daily.sum() != 0 else 0

    # 收益分布特征
    skew = float(daily.skew())
    kurt = float(daily.kurtosis())

    # 极值
    best_day = float(daily.max())
    worst_day = float(daily.min())

    return {
        'name': name,
        'total_return': total_ret,
        'annual_return': ann_ret,
        'volatility': vol,
        'sharpe': sharpe,
        'max_drawdown': max_dd,
        'calmar': calmar,
        'win_rate': win_rate,
        'avg_win': avg_win,
        'avg_loss': avg_loss,
        'pnl_ratio': pnl_ratio,
        'top5_contrib': top5_contrib,
        'skew': skew,
        'kurt': kurt,
        'best_day': best_day,
        'worst_day': worst_day,
        'n_days': len(daily),
        'trades': r.get('trades', 0),
        'sells': r.get('sells', 0),
        'avg_hold': r.get('avg_hold', 0),
    }

sA = trade_stats(rA, "A: Factory+Time")
sB = trade_stats(rB, "B: Winner+Convex")

print("\n")
print("=" * 80)
print("  STRUCTURED COMPARISON")
print("=" * 80)

# Table 1: Core metrics
print(f"\n{'Metric':<30} {'A: Factory+Time':>18} {'B: Winner+Convex':>18} {'Delta':>10}")
print("-" * 76)
for key, label in [
    ('total_return', 'Total Return'),
    ('annual_return', 'Annualized'),
    ('volatility', 'Volatility'),
    ('sharpe', 'Sharpe Ratio'),
    ('max_drawdown', 'Max Drawdown'),
    ('calmar', 'Calmar Ratio'),
]:
    a = sA.get(key, 0); b = sB.get(key, 0)
    d = b - a
    fmt = '.1%' if 'return' in key or 'drawdown' in key else '.2f' if 'sharpe' in key or 'calmar' in key else '.1%'
    if 'return' in key or 'drawdown' in key:
        print(f"{label:<30} {a:>+18.1%} {b:>+18.1%} {d:>+10.1%}")
    elif 'sharpe' in key or 'calmar' in key:
        print(f"{label:<30} {a:>18.2f} {b:>18.2f} {d:>+10.2f}")
    else:
        print(f"{label:<30} {a:>18.1%} {b:>18.1%} {d:>+10.1%}")

# Table 2: Distribution metrics
print(f"\n{'Distribution Metric':<30} {'A: Factory+Time':>18} {'B: Winner+Convex':>18}")
print("-" * 66)
for key, label, fmt in [
    ('win_rate', 'Win Rate (daily)', '.1%'),
    ('avg_win', 'Avg Win (daily)', '.2%'),
    ('avg_loss', 'Avg Loss (daily)', '.2%'),
    ('pnl_ratio', 'Win/Loss Ratio', '.2f'),
    ('best_day', 'Best Day', '.2%'),
    ('worst_day', 'Worst Day', '.2%'),
    ('skew', 'Return Skewness', '.2f'),
    ('kurt', 'Return Kurtosis', '.2f'),
]:
    a = sA.get(key, 0); b = sB.get(key, 0)
    print(f"{label:<30} {a:>18{fmt}} {b:>18{fmt}}")

# Table 3: Tail concentration
print(f"\n{'Tail Metric':<30} {'A: Factory+Time':>18} {'B: Winner+Convex':>18}")
print("-" * 66)
for key, label, fmt in [
    ('top5_contrib', 'Top 5% Day Contribution', '.1%'),
    ('skew', 'Return Skew (fat tail?)', '.2f'),
    ('kurt', 'Kurtosis (extreme?)', '.2f'),
]:
    a = sA.get(key, 0); b = sB.get(key, 0)
    print(f"{label:<30} {a:>18{fmt}} {b:>18{fmt}}")

# Table 4: Trading activity
print(f"\n{'Trading':<30} {'A: Factory+Time':>18} {'B: Winner+Convex':>18}")
print("-" * 66)
for key, label in [
    ('trades', 'Total Trades'),
    ('sells', 'Completed Sells'),
    ('avg_hold', 'Avg Hold (days)'),
]:
    a = sA.get(key, 0); b = sB.get(key, 0)
    print(f"{label:<30} {a:>18.0f} {b:>18.0f}")

# ── GPT 的三大判断 ──
print(f"\n{'='*80}")
print(f"  GPT 三大判断")
print(f"{'='*80}")

# 1. Power law?
a_top5 = sA.get('top5_contrib', 0)
b_top5 = sB.get('top5_contrib', 0)
print(f"\n  1. Tail concentration:")
print(f"     A top5% contribution: {a_top5:.1%}")
print(f"     B top5% contribution: {b_top5:.1%}")
if a_top5 > 0 and b_top5 > a_top5 * 1.2:
    print(f"     >> B shows STRONGER tail concentration (+{(b_top5/a_top5-1):.0%})")
elif a_top5 == 0:
    print(f"     >> A top5 data unavailable, B top5={b_top5:.1%}")
else:
    print(f"     >> Similar tail concentration")

# 2. Structure change?
a_skew = sA.get('skew', 0)
b_skew = sB.get('skew', 0)
print(f"\n  2. Return structure:")
print(f"     A skew={a_skew:.2f} kurt={sA.get('kurt',0):.2f}")
print(f"     B skew={b_skew:.2f} kurt={sB.get('kurt',0):.2f}")
if b_skew > a_skew:
    print(f"     >> B has MORE right-tail skew (positive asymmetry)")
else:
    print(f"     >> Similar or less skew")

# 3. Risk amplification?
a_dd = sA.get('max_drawdown', 0)
b_dd = sB.get('max_drawdown', 0)
a_vol = sA.get('volatility', 0)
b_vol = sB.get('volatility', 0)
print(f"\n  3. Risk profile:")
print(f"     A DD={a_dd:.1%} Vol={a_vol:.1%}")
print(f"     B DD={b_dd:.1%} Vol={b_vol:.1%}")
if b_dd < a_dd and b_vol < a_vol:
    print(f"     >> B has LOWER risk — Winner is NOT a risk amplifier")
elif b_dd > a_dd * 1.1:
    print(f"     >> ⚠️ B has HIGHER drawdown — convex positioning may amplify risk")
else:
    print(f"     >> Similar risk profile")

print()
