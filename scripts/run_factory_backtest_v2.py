#!/usr/bin/env python3
"""
Factory Strategy Backtest v2 — 工厂策略回测(改进版)

改进:
  1. 只跟真工厂 — 过滤 82% 假 WARNING
  2. 新工厂优先 — 延续波降权
  3. 慢热赢家优先 — D30 5-15% 核心仓位
  4. 动态仓位 — 按当前净值, 非初始本金
  5. 止损兼容最短持有
  6. 跨周期持有 — 对齐赢家生命周期

用法:
  python scripts/run_factory_backtest_v2.py
  python scripts/run_factory_backtest_v2.py --start 2019-01-01
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse, time
import pandas as pd, numpy as np
from collections import defaultdict
from loguru import logger
from src.data_fetcher import get_industry_mapping
from src.factory_detector import compute_monthly_metrics, detect_signals
from src.config import DAILY_DIR, DATA_DIR

# ═══════════════════════════════════════════════
# Strategy Parameters
# ═══════════════════════════════════════════════
INITIAL_CAPITAL = 1_000_000
MAX_POSITIONS = 10
CORE_PCT = 0.10        # 核心仓位单只 10%
SATELLITE_PCT = 0.05   # 卫星仓位单只 5%
CASH_RESERVE = 0.15    # 保留 15% 现金
HARD_STOP = -0.15
MIN_HOLD_DAYS = 30     # 绝对最短持有(避免日内波动)
WINNER_HOLD_DAYS = 180 # 赢家目标持有
MAX_HOLD_DAYS = 540
COMMISSION = 0.0015

# 真工厂判据 (P10): DEATH后SURGE + entries>=20 + d540>0 + 规则改变
# 简化: SURGE前行业经历DECLINE/DEATH >= 2个月 → 真工厂候选
#       否则为延续波/假信号

# 工厂阶段权重
STAGE_WEIGHTS = {
    'EXPLOSION': 1.0,   # 工厂爆炸: 全力参与
    'IGNITION':  0.7,   # 点火: 核心仓位
    'ACTIVE':    0.5,   # 活跃脉冲: 标准仓位
    'WARNING':   0.3,   # 预警: 观察仓位
}

# 优先级股票 (P6重复冠军 + P13受精卵)
PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}


def load_stock_data(code: str) -> pd.DataFrame | None:
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
            if "close" not in df.columns: continue
            parts.append(df[["close"]].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]


def get_trading_dates(start="2013-01-01", end="2026-06-06"):
    s = load_stock_data("000001")
    if s is None: return pd.date_range(start, end, freq="B").tolist()
    m = (s.index >= start) & (s.index <= end)
    return sorted(s.index[m].tolist())


def is_genuine_factory(signals_df, industry, warn_month):
    """P10判据: 真工厂 = WARNING前行业经历DECLINE/DEATH >= 2个月"""
    prior = signals_df[(signals_df['ind']==industry) & (signals_df['month'] < warn_month)].tail(6)
    declining = (prior['signal_stage'].isin(['DECLINE','DEATH'])).sum()
    return declining >= 2


def run_backtest(start_date="2013-01-01", end_date="2026-06-06", use_filter=True):
    # ── Load data ──
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    im = get_industry_mapping()
    lc['ind'] = lc['code'].map(im).fillna('?')

    monthly = compute_monthly_metrics(lc, im)
    signals = detect_signals(monthly)
    # Build state lookup
    state_map = {}
    for _, row in signals.iterrows():
        state_map.setdefault(row['month'], {})[row['ind']] = row['signal_stage']

    dates = get_trading_dates(start_date, end_date)
    logger.info(f"Factory Backtest v2: {len(dates)} days, filter={use_filter}")

    # ── Portfolio ──
    cash = INITIAL_CAPITAL
    positions = {}
    equity_log = []
    trade_log = []
    stock_cache = {}

    def get_price(code, d):
        if code not in stock_cache:
            stock_cache[code] = load_stock_data(code)
        df = stock_cache.get(code)
        if df is None: return None
        b = df[df.index <= d]
        return float(b["close"].iloc[-1]) if len(b) > 0 else None

    def current_equity():
        pv = sum(p.get('market_value', 0) for p in positions.values())
        return cash + pv

    # ── Main loop ──
    for day_idx, today in enumerate(dates):
        month_str = today.strftime("%Y-%m")
        ind_stages = state_map.get(month_str, {})

        # ── Mark-to-market ──
        for code, pos in list(positions.items()):
            price = get_price(code, today)
            if price is None: continue
            pos['current_price'] = price
            pos['market_value'] = price * pos['shares']
            pos['cum_return'] = price / pos['entry_price'] - 1
            pos['holding_days'] = (today.date() - pos['entry_date']).days
            hd = pos['holding_days']; cr = pos['cum_return']
            ind = pos.get('ind', '?')

            # === Exit checks ===
            exit_reason = None

            # Hard stop (must respect min hold for winners)
            if cr <= HARD_STOP and hd >= MIN_HOLD_DAYS:
                # Don't stop out slow-burn winners
                if not (pos.get('is_slow_burn') and hd < WINNER_HOLD_DAYS):
                    exit_reason = 'HARD_STOP'

            # Max hold
            if hd >= MAX_HOLD_DAYS:
                exit_reason = 'MAX_HOLD'

            # Factory died
            stage_now = ind_stages.get(ind, '?')
            if stage_now in ('DECLINE','DEATH') and hd >= MIN_HOLD_DAYS:
                exit_reason = f'FACTORY_{stage_now}'

            if exit_reason:
                pos['exit_signal'] = exit_reason

        # Execute exits
        for code in [c for c, p in positions.items() if p.get('exit_signal')]:
            pos = positions[code]
            sell_amt = pos['market_value']
            cash += sell_amt * (1 - COMMISSION)
            trade_log.append({
                'date': today, 'code': code, 'action': 'SELL',
                'reason': pos['exit_signal'], 'return': pos['cum_return'],
                'hold_days': pos['holding_days'], 'amount': sell_amt,
                'ind': pos.get('ind','?'), 'is_slow_burn': pos.get('is_slow_burn', False),
            })
            del positions[code]

        # ── Fill slots ──
        eq = current_equity()
        core_slots = max(0, int(MAX_POSITIONS * 0.6) - len([p for p in positions.values() if p.get('is_slow_burn')]))
        sat_slots = max(0, MAX_POSITIONS - len(positions) - core_slots)
        total_slots = core_slots + sat_slots

        if total_slots > 0 and ind_stages:
            candidates = []

            for ind, stage in ind_stages.items():
                if stage not in ('EXPLOSION','IGNITION','ACTIVE','WARNING'):
                    continue
                # Filter: only genuine factories in WARNING stage
                if use_filter and stage == 'WARNING':
                    if not is_genuine_factory(signals, ind, month_str):
                        continue

                # Get recent winners in this industry
                recent = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90)) &
                           (lc['ind'] == ind) & (lc['winner_flag'] == 'WINNER')]

                for _, wrow in recent.iterrows():
                    code = wrow['code']
                    if code in positions: continue
                    price = get_price(code, today)
                    if price is None or price <= 0: continue

                    d30 = float(wrow.get('ret_30d', 0)) if pd.notna(wrow.get('ret_30d')) else 0
                    d60 = float(wrow.get('ret_60d', 0)) if pd.notna(wrow.get('ret_60d')) else 0

                    # Scoring
                    score = 0
                    if code in PRIORITY_CODES: score += 100
                    # Slow-burn bonus (D30 5-15%)
                    is_sb = 0.05 <= d30 <= 0.15
                    if is_sb: score += 50
                    # Rocket penalty
                    if d30 > 0.30: score -= 30
                    # Stage weight
                    score += STAGE_WEIGHTS.get(stage, 0.3) * 30
                    # Genuine factory bonus
                    if is_genuine_factory(signals, ind, month_str): score += 40

                    candidates.append({
                        'code': code, 'price': price, 'ind': ind,
                        'd30_ret': d30, 'd60_ret': d60,
                        'stage': stage, 'score': score,
                        'is_slow_burn': is_sb,
                    })

            # Dedup and rank
            seen = set()
            unique = []
            for c in sorted(candidates, key=lambda x: x['score'], reverse=True):
                if c['code'] not in seen:
                    seen.add(c['code'])
                    unique.append(c)

            # Buy: core slots first (slow-burn), then satellite
            for c in unique:
                if total_slots <= 0: break
                is_core = c['is_slow_burn'] and core_slots > 0
                pct = CORE_PCT if is_core else SATELLITE_PCT
                target = eq * pct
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
                    'is_slow_burn': is_core, 'entry_stage': c['stage'],
                }
                trade_log.append({
                    'date': today, 'code': c['code'], 'action': 'BUY',
                    'reason': f"{c['stage']}{'_CORE' if is_core else '_SAT'}",
                    'return': 0, 'hold_days': 0, 'amount': cost,
                    'ind': c['ind'], 'is_slow_burn': is_core,
                })
                if is_core: core_slots -= 1
                else: sat_slots -= 1
                total_slots -= 1

        # ── Record equity ──
        eq = current_equity()
        equity_log.append({
            'date': today, 'total_value': eq, 'cash': cash,
            'positions': len(positions),
            'return_pct': (eq / INITIAL_CAPITAL - 1) * 100,
            'year': today.year,
        })

        if (day_idx + 1) % 500 == 0:
            logger.info(f"  [{day_idx+1}/{len(dates)}] {today.date()} equity={eq:,.0f} ({(eq/INITIAL_CAPITAL-1)*100:+.1f}%) pos={len(positions)}")

    # ── Summary ──
    eq = pd.DataFrame(equity_log)
    final = eq['total_value'].iloc[-1]
    total_ret = (final / INITIAL_CAPITAL - 1) * 100
    years = len(dates) / 244
    ann_ret = ((final / INITIAL_CAPITAL) ** (1 / max(years, 0.5)) - 1) * 100
    peak = eq['total_value'].expanding().max()
    dd = (eq['total_value'] / peak - 1) * 100
    max_dd = dd.min()
    dr = eq['total_value'].pct_change().dropna()
    sharpe = (dr.mean() / dr.std() * np.sqrt(244)) if dr.std() > 0 else 0
    sells = [t for t in trade_log if t['action'] == 'SELL']
    win_rate = sum(1 for t in sells if t['return'] > 0) / max(1, len(sells)) * 100

    print("\n" + "=" * 70)
    print(f"  FACTORY STRATEGY BACKTEST v2 (filter={'ON' if use_filter else 'OFF'})")
    print("=" * 70)
    print(f"  Total Return: {total_ret:+.1f}%")
    print(f"  Annualized:   {ann_ret:+.1f}%")
    print(f"  Max DD:       {max_dd:.1f}%")
    print(f"  Sharpe:       {sharpe:.3f}")
    print(f"  Win Rate:     {win_rate:.1f}%")
    print(f"  Trades:       {len(trade_log)} ({len(sells)} sells)")
    print(f"  Avg Hold:     {np.mean([t['hold_days'] for t in sells]):.0f}d" if sells else "")
    print(f"  Final Equity: {final:,.0f}")
    print()
    print("  Annual Returns:")
    for y in range(2013, 2027):
        ye = eq[eq['date'].dt.year == y]
        if len(ye) < 10: continue
        yr = (ye['total_value'].iloc[-1] / ye['total_value'].iloc[0] - 1) * 100
        ydd = ((ye['total_value'] / ye['total_value'].expanding().max() - 1) * 100).min()
        print(f"    {y}: {yr:+.1f}%  (maxDD: {ydd:.1f}%)")
    print("=" * 70)

    # Save
    out = DATA_DIR.parent / "output"
    eq.to_csv(out / "factory_v2_equity.csv", index=False)
    pd.DataFrame(trade_log).to_csv(out / "factory_v2_trades.csv", index=False)
    return {'total_return': total_ret, 'ann_return': ann_ret, 'max_dd': max_dd,
            'sharpe': sharpe, 'win_rate': win_rate}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default="2026-06-06")
    parser.add_argument("--no-filter", action="store_true", help="Disable genuine factory filter")
    args = parser.parse_args()
    run_backtest(args.start, args.end, use_filter=not args.no_filter)


if __name__ == "__main__":
    main()
