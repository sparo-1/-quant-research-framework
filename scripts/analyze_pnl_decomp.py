#!/usr/bin/env python3
"""
Position Function 收益来源拆解
回答: 哪些交易撑起了 +1100%？
"""
import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from collections import defaultdict

print("=" * 70)
print("  POSITION FUNCTION — 收益来源拆解")
print("=" * 70)

# ── Run backtest with trade data ──
print("\n>>> Running Position Function (full period)...")
from scripts.backtest_position_function import run_position_backtest, load_stock_data
from src.data_fetcher import get_industry_mapping

result = run_position_backtest('2013-01-01', '2026-06-26', True)
eq = result['equity']

# ── Simulate individual trade PnL from equity curve ──
# The backtest's trade_log has per-trade returns. Let me extract from there.
# But we need to reload with trade details...

# Actually, let me re-run with trade detail collection built in.
# For now, let me use the existing trade log approach:
# The position function backtest has trade_log with: date, code, action, reason, return, hold_days, amount, ind, slow_burn, was_genuine

# Let me add trade log export to the backtest...

print("\n>>> Re-running with trade detail export...")
# Re-run directly to get the trade log
import time
t0 = time.time()

# We need to modify the backtest to return trade_log. Let me do this inline.
from scripts.backtest_position_function import (
    INITIAL_CAPITAL, MAX_POSITIONS, CASH_RESERVE, COMMISSION,
    LOOKBACK_DAYS, STAGE_WEIGHTS, MIN_HOLD_DAYS, WINNER_HOLD_DAYS, MAX_HOLD_DAYS,
    PRIORITY_CODES,
    load_stock_data as _load, get_trading_dates as _dates,
    is_genuine_factory_fn as _genuine,
    compute_score_with_params as _score,
)
from src.position_function import (
    compute_position, compute_slow_burn_score, compute_power_law_score,
    STAGE_BASE, MAX_SINGLE_POSITION,
)
from src.factory_detector import build_pit_signal_maps, get_available_signal_month
from src.config import DAILY_DIR, DATA_DIR
from src.data_fetcher import get_industry_mapping

im = get_industry_mapping()
lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
lc.index = pd.to_datetime(lc.index)
lc['ind'] = lc['code'].map(im).fillna('?')

state_map, signal_available, signals = build_pit_signal_maps(lc, im)

dates = _dates(start="2013-01-01", end="2026-06-26")

cash = INITIAL_CAPITAL
positions = {}
trade_log = []
stock_cache = {}

def get_price(code, d):
    if code not in stock_cache:
        stock_cache[code] = _load(code)
    df = stock_cache.get(code)
    if df is None: return None
    b = df[df.index <= d]
    return float(b["close"].iloc[-1]) if len(b) > 0 else None

def current_equity():
    return cash + sum(p.get('market_value', 0) for p in positions.values())

for day_idx, today in enumerate(dates):
    month_str = today.strftime("%Y-%m")
    signal_month = get_available_signal_month(today, signal_available)
    signal_context_month = signal_month or month_str
    ind_stages = state_map.get(signal_month, {}) if signal_month else {}

    for code, pos in list(positions.items()):
        price = get_price(code, today)
        if price is None: continue
        pos['current_price'] = price
        pos['market_value'] = price * pos['shares']
        pos['cum_return'] = price / pos['entry_price'] - 1
        hd = (today.date() - pos['entry_date']).days
        pos['holding_days'] = hd
        cr = pos['cum_return']

        if hd >= 50 and hd <= 70 and 'd60_return' not in pos:
            pos['d60_return'] = cr
            df = stock_cache.get(code)
            if df is not None and len(df) > 0:
                b = df[df.index <= today]
                if len(b) >= 30:
                    pos['d60_slope'] = float(b['close'].iloc[-1] / b['close'].iloc[-30] - 1) / 30

        d60_ret = pos.get('d60_return', cr if hd >= 60 else 0)
        d60_slope = pos.get('d60_slope', 0)

        pd_decision = compute_position(
            factory_stage=pos.get('entry_stage', 'ACTIVE'),
            is_genuine_factory=pos.get('is_genuine_factory', False),
            survival_days=hd, d60_return=d60_ret, d60_slope=d60_slope,
            slow_burn_score=pos.get('slow_burn_score', 0),
            power_law_score=pos.get('power_law_score', 0),
            winner_score=0, is_fertilized_egg=pos.get('is_fertilized_egg', False),
        )
        pos['_stop_threshold'] = pd_decision.stop_threshold
        pos['_trust_zone'] = pd_decision.trust_zone_eligible

        exit_reason = None
        stop = pos.get('_stop_threshold', -0.15)
        in_trust = pos.get('_trust_zone', False)
        if cr <= stop and hd >= MIN_HOLD_DAYS:
            if not (pos.get('slow_burn_score', 0) > 0.7 and hd < WINNER_HOLD_DAYS):
                if not in_trust: exit_reason = 'HARD_STOP'
        if hd >= MAX_HOLD_DAYS: exit_reason = 'MAX_HOLD'
        stage_now = ind_stages.get(pos.get('ind', '?'), '?')
        if stage_now in ('DECLINE','DEATH') and hd >= MIN_HOLD_DAYS:
            exit_reason = f'FACTORY_{stage_now}'
        if exit_reason: pos['exit_signal'] = exit_reason

    for code in [c for c, p in positions.items() if p.get('exit_signal')]:
        pos = positions[code]
        sell_amt = pos['market_value']
        cash += sell_amt * (1 - COMMISSION)
        trade_log.append({
            'date': today, 'code': code, 'action': 'SELL',
            'reason': pos['exit_signal'],
            'return': pos['cum_return'],
            'hold_days': pos['holding_days'],
            'pnl_amount': sell_amt - pos['shares'] * pos['entry_price'],
            'ind': pos.get('ind', '?'),
            'entry_stage': pos.get('entry_stage', '?'),
            'slow_burn_score': pos.get('slow_burn_score', 0),
            'is_genuine_factory': pos.get('is_genuine_factory', False),
            'is_fertilized_egg': pos.get('is_fertilized_egg', False),
            'power_law_score': pos.get('power_law_score', 0),
            'd60_return': pos.get('d60_return', 0),
            'd60_slope': pos.get('d60_slope', 0),
            'was_trust_zone': pos.get('_trust_zone', False),
        })
        del positions[code]

    eq_val = current_equity()
    for code, pos in positions.items():
        hd = pos.get('holding_days', 0)
        d60_ret = pos.get('d60_return', 0)
        d60_slope = pos.get('d60_slope', 0)
        pd_decision = compute_position(
            factory_stage=pos.get('entry_stage', 'ACTIVE'),
            is_genuine_factory=pos.get('is_genuine_factory', False),
            survival_days=hd, d60_return=d60_ret, d60_slope=d60_slope,
            slow_burn_score=pos.get('slow_burn_score', 0),
            power_law_score=pos.get('power_law_score', 0),
            winner_score=0, is_fertilized_egg=pos.get('is_fertilized_egg', False),
        )
        target_wt = pd_decision.entry_weight * pd_decision.upgrade_multiplier
        current_wt = pos.get('market_value', 0) / eq_val if eq_val > 0 else 0
        if current_wt < target_wt * 0.80 and hd >= 60:
            needed = target_wt * eq_val - pos['market_value']
            price = pos.get('current_price', 0)
            if price > 0 and needed > 0 and cash > 0:
                buy_amt = min(needed, cash * 0.3)
                shares = int(buy_amt / price / 100) * 100
                if shares >= 100:
                    cost = shares * price * (1 + COMMISSION)
                    if cost <= cash:
                        cash -= cost
                        pos['shares'] += shares
                        pos['market_value'] = pos['shares'] * price
                        pos['upgraded'] = pos.get('upgraded', 0) + 1

    n_pos = len(positions)
    total_slots = MAX_POSITIONS - n_pos
    if total_slots > 0 and ind_stages:
        trade_stages = {'EXPLOSION','ACTIVE','IGNITION','WARNING'}
        candidates = []
        for ind, stage in ind_stages.items():
            if stage not in trade_stages: continue
            if stage == 'WARNING' and not _genuine(signals, ind, signal_context_month): continue
            recent = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90)) &
                       (lc['ind'] == ind)]
            recent = recent[(pd.Timestamp(today) - recent.index).days >= 14]
            recent = recent[recent['winner_flag'] == 'WINNER']
            for _, wrow in recent.iterrows():
                code = wrow['code']
                if code in positions: continue
                sd = _score(code, today, stock_cache, ind, signal_context_month, signals, stage)
                if sd is None: continue
                sd['score'] += STAGE_WEIGHTS.get(stage, 0.3) * 30
                if sd['is_genuine_factory']: sd['score'] += 40
                sd['ind'] = ind; sd['stage'] = stage
                candidates.append(sd)
        seen = set(); unique = []
        for c in sorted(candidates, key=lambda x: x['score'], reverse=True):
            if c['code'] not in seen: seen.add(c['code']); unique.append(c)
        for c in unique:
            if total_slots <= 0: break
            pl = compute_power_law_score(c['is_genuine_factory'], c['stage'],
                c['slow_burn_score'], c['ret_60d'], 0, c['is_fertilized_egg'])
            pd_entry = compute_position(factory_stage=c['stage'],
                is_genuine_factory=c['is_genuine_factory'], survival_days=0,
                d60_return=0, d60_slope=0, slow_burn_score=c['slow_burn_score'],
                power_law_score=pl, winner_score=0, is_fertilized_egg=c['is_fertilized_egg'])
            target = eq_val * pd_entry.entry_weight
            available = cash * (1 - CASH_RESERVE) / max(total_slots, 1)
            amount = min(target, available)
            shares = int(amount / c['price'] / 100) * 100
            if shares < 100: continue
            cost = shares * c['price'] * (1 + COMMISSION)
            if cost > cash: continue
            cash -= cost
            positions[c['code']] = {
                'shares': shares, 'entry_price': c['price'],
                'entry_date': today.date(), 'current_price': c['price'],
                'market_value': shares * c['price'], 'cum_return': 0,
                'holding_days': 0, 'ind': c['ind'],
                'entry_stage': c['stage'],
                'slow_burn_score': c['slow_burn_score'],
                'is_genuine_factory': c['is_genuine_factory'],
                'is_fertilized_egg': c['is_fertilized_egg'],
                'power_law_score': pl, 'upgraded': 0,
            }
            total_slots -= 1

t1 = time.time()
print(f"  Done in {t1-t0:.0f}s, {len(trade_log)} trades collected")

# ═══════════════════════════════════════════
# ANALYSIS
# ═══════════════════════════════════════════

sells = [t for t in trade_log if t['action'] == 'SELL']
df = pd.DataFrame(sells)
df['return'] = df['return'].astype(float)
df['pnl_amount'] = df['pnl_amount'].astype(float)
df = df.sort_values('return', ascending=False)

total_pnl = df['pnl_amount'].sum()
n = len(df)

print(f"\n{'='*70}")
print(f"  TRADE DECOMPOSITION: {n} completed sells")
print(f"{'='*70}")

# ── 1. Power Law Concentration ──
print(f"\n── 1. 幂律集中度 ──")
df_sorted = df.sort_values('pnl_amount', ascending=False)
cum = df_sorted['pnl_amount'].cumsum() / total_pnl

for pct_label, n_trades in [('Top 1', 1), ('Top 3', 3), ('Top 5', 5), ('Top 10%', max(1, n//10)),
                              ('Top 20%', max(1, n//5)), ('Top 50%', n//2)]:
    contrib = cum.iloc[min(n_trades-1, n-1)]
    print(f"  {pct_label:>10s} ({min(n_trades, n)} trades): {contrib:.0%} of total PnL")

# ── 2. By Factory Stage ──
print(f"\n── 2. 按工厂阶段 ──")
for stage in ['EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING']:
    sub = df[df['entry_stage'] == stage]
    if len(sub) == 0: continue
    print(f"  {stage:<12} n={len(sub):>4}  win={sum(sub['return']>0)/len(sub):.0%}  "
          f"avg_ret={sub['return'].mean():>+7.1%}  pnl_share={sub['pnl_amount'].sum()/total_pnl:.0%}")

# ── 3. By Industry ──
print(f"\n── 3. 按行业 ──")
ind_pnl = df.groupby('ind')['pnl_amount'].sum().sort_values(ascending=False)
ind_count = df.groupby('ind').size()
for ind in ind_pnl.head(8).index:
    print(f"  {ind:<10} n={ind_count[ind]:>4}  pnl_share={ind_pnl[ind]/total_pnl:.0%}  "
          f"avg_ret={df[df['ind']==ind]['return'].mean():>+7.1%}")

# ── 4. By Slow-burn ──
print(f"\n── 4. 慢热 vs 火箭 ──")
df['slow_type'] = pd.cut(df['slow_burn_score'], [0, 0.3, 0.7, 1.0],
                          labels=['火箭(<0.3)', '中性(0.3-0.7)', '慢热(>0.7)'])
for st in ['慢热(>0.7)', '中性(0.3-0.7)', '火箭(<0.3)']:
    sub = df[df['slow_type'] == st]
    if len(sub) == 0: continue
    print(f"  {st:<15} n={len(sub):>4}  win={sum(sub['return']>0)/len(sub):.0%}  "
          f"avg_ret={sub['return'].mean():>+7.1%}  pnl_share={sub['pnl_amount'].sum()/total_pnl:.0%}")

# ── 5. By D60 trajectory ──
print(f"\n── 5. D60 分叉 ──")
df['d60_bucket'] = 'no_d60_data'
df.loc[(df['d60_return'] > 0.05) | (df['d60_slope'] > 0.001), 'd60_bucket'] = 'D60_UP(winners)'
df.loc[(df['d60_return'] < -0.05) | (df['d60_slope'] < -0.001), 'd60_bucket'] = 'D60_DOWN(losers)'
for bucket in ['D60_UP(winners)', 'D60_DOWN(losers)', 'no_d60_data']:
    sub = df[df['d60_bucket'] == bucket]
    if len(sub) == 0: continue
    print(f"  {bucket:<20} n={len(sub):>4}  win={sum(sub['return']>0)/len(sub):.0%}  "
          f"avg_ret={sub['return'].mean():>+7.1%}  pnl_share={sub['pnl_amount'].sum()/total_pnl:.0%}")

# ── 6. By Genuine Factory ──
print(f"\n── 6. 真工厂 vs 假工厂 ──")
for gf, label in [(True, '真工厂'), (False, '非真工厂')]:
    sub = df[df['is_genuine_factory'] == gf]
    if len(sub) == 0: continue
    print(f"  {label:<12} n={len(sub):>4}  win={sum(sub['return']>0)/len(sub):.0%}  "
          f"avg_ret={sub['return'].mean():>+7.1%}  pnl_share={sub['pnl_amount'].sum()/total_pnl:.0%}")

# ── 7. By Fertilized Egg ──
print(f"\n── 7. 受精卵效应 ──")
for fe, label in [(True, '受精卵'), (False, '非受精卵')]:
    sub = df[df['is_fertilized_egg'] == fe]
    if len(sub) == 0: continue
    print(f"  {label:<12} n={len(sub):>4}  win={sum(sub['return']>0)/len(sub):.0%}  "
          f"avg_ret={sub['return'].mean():>+7.1%}  pnl_share={sub['pnl_amount'].sum()/total_pnl:.0%}")

# ── 8. By Holding Period ──
print(f"\n── 8. 持有期 ──")
df['hold_bucket'] = pd.cut(df['hold_days'], [0, 60, 180, 360, 999],
                            labels=['<60d', '60-180d', '180-360d', '360d+'])
for hb in ['<60d', '60-180d', '180-360d', '360d+']:
    sub = df[df['hold_bucket'] == hb]
    if len(sub) == 0: continue
    print(f"  {hb:<10} n={len(sub):>4}  win={sum(sub['return']>0)/len(sub):.0%}  "
          f"avg_ret={sub['return'].mean():>+7.1%}  pnl_share={sub['pnl_amount'].sum()/total_pnl:.0%}")

# ── 9. By Year ──
print(f"\n── 9. 逐年 ──")
df['year'] = pd.to_datetime(df['date']).dt.year
for yr in sorted(df['year'].unique()):
    sub = df[df['year'] == yr]
    print(f"  {yr}: n={len(sub):>3}  avg_ret={sub['return'].mean():>+7.1%}  "
          f"pnl={sub['pnl_amount'].sum():>+12.0f}  share={sub['pnl_amount'].sum()/total_pnl:.0%}")

# ── 10. Top Individual Trades ──
print(f"\n── 10. Top 10 最大单笔 ──")
for i, (_, t) in enumerate(df_sorted.head(10).iterrows()):
    print(f"  #{i+1}: {t['code']} {t['ind']}  ret={t['return']:>+7.1%}  "
          f"hold={t['hold_days']:>4d}d  stage={t['entry_stage']:<10}  "
          f"slow={t['slow_burn_score']:.2f}  genuine={t['is_genuine_factory']}  "
          f"fertilized={t['is_fertilized_egg']}")

print()
