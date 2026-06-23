#!/usr/bin/env python3
"""
Factory-based Portfolio Backtest
基于工厂信号的选股+持仓+退出策略

选股逻辑:
  1. 只在 WARNING / IGNITION / EXPLOSION 行业选股
  2. 优先慢热型 (D30 5-10%)
  3. 优先重复冠军 (P6) + 受精卵 (P13)
  4. 持有至工厂 DECLINE 或 540天

对比基准: V7 replay (2013-2026 +60.67%)

用法:
  python scripts/run_factory_backtest.py
  python scripts/run_factory_backtest.py --start 2019-01-01
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse
import time
import pandas as pd
import numpy as np
from datetime import date, timedelta
from collections import defaultdict
from loguru import logger

from src.factory_detector import compute_monthly_metrics, detect_signals, DEFAULT_PARAMS
from src.data_fetcher import get_industry_mapping
from src.config import DAILY_DIR, DATA_DIR

# ── Strategy params ──
INITIAL_CAPITAL = 1_000_000
MAX_POSITIONS = 10
SINGLE_POSITION_PCT = 0.12      # 12% per position
HARD_STOP = -0.15               # -15% hard stop
MIN_HOLD_DAYS = 60              # min hold (avoid overtrading)
MAX_HOLD_DAYS = 540             # max hold (aligned with winner lifecycle)
SLOW_BURN_D30_LO = 0.05         # D30 > 5%
SLOW_BURN_D30_HI = 0.15         # D30 < 15% (prefer moderate)
COMMISSION = 0.0015             # 0.15% round-trip

# ── Repeat champions (P6) + Fertilized eggs (P13) ──
PRIORITY_CODES = {
    # P6 Repeat Champions
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    # P13 Fertilized Eggs
    '002821','300122','300661','688385','688608','300679',
    '600171','300623','300458','300373','002841','603893',
    '600601','688037','688036',
}


def load_stock_data(code: str) -> pd.DataFrame | None:
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date")
            if "close" not in df.columns: continue
            parts.append(df[["close","volume"]].copy() if "volume" in df.columns else df[["close"]].copy())
    if not parts: return None
    combined = pd.concat(parts).sort_index()
    return combined[~combined.index.duplicated(keep="last")]


def get_trading_dates(start="2013-01-01", end="2026-06-06"):
    sample = load_stock_data("000001")
    if sample is None:
        return pd.date_range(start, end, freq="B").tolist()
    mask = (sample.index >= start) & (sample.index <= end)
    return sorted(sample.index[mask].tolist())


def build_factory_state_map(signals_df: pd.DataFrame):
    """Build {month: {industry: stage}} map for quick lookup."""
    state_map = defaultdict(dict)
    for _, row in signals_df.iterrows():
        state_map[row['month']][row['ind']] = row['signal_stage']
    return dict(state_map)


def get_active_industries(state_map: dict, month_str: str):
    """Get industries in WARNING/IGNITION/EXPLOSION for a month."""
    active = {}
    for ind, stage in state_map.get(month_str, {}).items():
        if stage in ('WARNING','IGNITION','EXPLOSION','ACTIVE'):
            active[ind] = stage
    return active


def rank_candidates(candidates: list[dict], prefer_slow_burn=True):
    """Rank candidates: priority codes first, then by slow-burn preference."""
    for c in candidates:
        score = 0
        if c['code'] in PRIORITY_CODES: score += 100  # priority list
        d30 = c.get('d30_ret', 0)
        if prefer_slow_burn and SLOW_BURN_D30_LO <= d30 <= SLOW_BURN_D30_HI:
            score += 50  # slow-burn bonus
        elif d30 > 0.30:
            score -= 20  # rocket penalty
        c['rank_score'] = score
    candidates.sort(key=lambda x: x['rank_score'], reverse=True)
    return candidates


def run_backtest(start_date="2013-01-01", end_date="2026-06-06", max_positions=10, single_pct=0.12):
    """Main backtest loop."""
    # Load factory signals
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    im = get_industry_mapping()
    lc['ind'] = lc['code'].map(im).fillna('?')

    monthly = compute_monthly_metrics(lc, im)
    signals = detect_signals(monthly)
    state_map = build_factory_state_map(signals)

    # Trading dates
    dates = get_trading_dates(start_date, end_date)
    logger.info(f"Factory Backtest: {len(dates)} days, {start_date} to {end_date}")

    # Portfolio state
    cash = INITIAL_CAPITAL
    positions = {}  # code -> {shares, entry_price, entry_date, ...}
    equity_curve = []
    trade_log = []
    stock_cache = {}

    def get_price(code, d):
        if code not in stock_cache:
            stock_cache[code] = load_stock_data(code)
        df = stock_cache[code]
        if df is None: return None
        before = df[df.index <= d]
        return float(before["close"].iloc[-1]) if len(before) > 0 else None

    for day_idx, today in enumerate(dates):
        month_str = today.strftime("%Y-%m")
        active_inds = get_active_industries(state_map, month_str)

        # Mark-to-market
        for code, pos in list(positions.items()):
            price = get_price(code, today)
            if price is None: continue
            pos['current_price'] = price
            pos['market_value'] = pos['shares'] * price
            pos['cum_return'] = (price / pos['entry_price'] - 1)
            pos['holding_days'] = (today.date() - pos['entry_date']).days

            # Check exits
            hd = pos['holding_days']
            cr = pos['cum_return']
            ind = im.get(code, '?')

            # Hard stop
            if cr <= HARD_STOP and hd >= MIN_HOLD_DAYS:
                pos['exit_signal'] = 'HARD_STOP'
            # Max hold
            elif hd >= MAX_HOLD_DAYS:
                pos['exit_signal'] = 'MAX_HOLD'
            # Factory died
            elif ind not in active_inds and hd >= MIN_HOLD_DAYS:
                stage_now = state_map.get(month_str, {}).get(ind, '?')
                if stage_now in ('DECLINE','DEATH','DORMANT'):
                    pos['exit_signal'] = f'FACTORY_{stage_now}'

        # Execute exits
        exit_codes = [c for c, p in positions.items() if p.get('exit_signal')]
        for code in exit_codes:
            pos = positions[code]
            sell_amount = pos['market_value']
            cost = sell_amount * COMMISSION
            cash += sell_amount - cost
            trade_log.append({
                'date': today, 'code': code, 'action': 'SELL',
                'reason': pos['exit_signal'],
                'return': pos['cum_return'],
                'hold_days': pos['holding_days'],
                'amount': sell_amount,
            })
            del positions[code]

        # Fill slots
        slots = max_positions - len(positions)
        if slots > 0 and active_inds:
            # ONLY trade EXPLOSION and ACTIVE stages (skip WARNING/IGNITION — too many false signals)
            trade_stages = {'EXPLOSION','ACTIVE'}
            trade_inds = {ind: stage for ind, stage in active_inds.items() if stage in trade_stages}
            if not trade_inds:
                trade_inds = active_inds  # fallback: trade all if no EXPLOSION/ACTIVE
            candidates = []
            for ind, stage in trade_inds.items():
                ind_winners = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=60)) & (lc['ind'] == ind) & (lc['winner_flag'] == 'WINNER')]
                for _, wrow in ind_winners.iterrows():
                    code = wrow['code']
                    if code in positions: continue
                    price = get_price(code, today)
                    if price is None or price <= 0: continue
                    d30 = wrow.get('ret_30d')
                    d30 = float(d30) if pd.notna(d30) else 0
                    candidates.append({
                        'code': code, 'price': price, 'ind': ind,
                        'd30_ret': d30, 'stage': stage,
                    })

            # Rank and buy
            candidates = rank_candidates(candidates, prefer_slow_burn=True)
            for c in candidates[:slots]:
                current_equity = cash + sum(p.get('market_value', 0) for p in positions.values())
                target_amount = current_equity * single_pct
                available = cash / max(slots, 1)
                target_amount = min(target_amount, available)
                shares = int(target_amount / c['price'] / 100) * 100
                if shares < 100: continue
                cost = shares * c['price'] * (1 + COMMISSION)
                if cost > cash: continue
                cash -= cost
                positions[c['code']] = {
                    'shares': shares, 'entry_price': c['price'],
                    'entry_date': today.date(), 'current_price': c['price'],
                    'market_value': shares * c['price'], 'cum_return': 0,
                    'holding_days': 0, 'entry_ind': c['ind'],
                }
                trade_log.append({
                    'date': today, 'code': c['code'], 'action': 'BUY',
                    'reason': f"FACTORY_{c['stage']}",
                    'return': 0, 'hold_days': 0,
                    'amount': cost,
                })

        # Record equity
        pos_value = sum(p.get('market_value', 0) for p in positions.values())
        total_value = cash + pos_value
        equity_curve.append({
            'date': today, 'total_value': total_value, 'cash': cash,
            'positions': len(positions),
            'return_pct': (total_value / INITIAL_CAPITAL - 1) * 100,
            'year': today.year,
        })

        if (day_idx + 1) % 500 == 0:
            ret = (total_value / INITIAL_CAPITAL - 1) * 100
            logger.info(f"  [{day_idx+1}/{len(dates)}] {today.date()} "
                       f"equity={total_value:,.0f} ({ret:+.1f}%) pos={len(positions)}")

    # Summary
    eq = pd.DataFrame(equity_curve)
    if len(eq) == 0:
        logger.error("No equity data!")
        return

    final = eq['total_value'].iloc[-1]
    total_ret = (final / INITIAL_CAPITAL - 1) * 100
    years = len(dates) / 244
    ann_ret = ((final / INITIAL_CAPITAL) ** (1 / max(years, 0.1)) - 1) * 100

    # Max drawdown
    peak = eq['total_value'].expanding().max()
    dd = (eq['total_value'] / peak - 1) * 100
    max_dd = dd.min()

    # Sharpe
    daily_ret = eq['total_value'].pct_change().dropna()
    sharpe = (daily_ret.mean() / daily_ret.std() * np.sqrt(244)) if daily_ret.std() > 0 else 0

    # Win rate
    sells = [t for t in trade_log if t['action'] == 'SELL']
    win_rate = sum(1 for t in sells if t['return'] > 0) / max(1, len(sells)) * 100

    # Annual breakdown
    print("\n" + "=" * 70)
    print("  FACTORY STRATEGY BACKTEST")
    print("=" * 70)
    print(f"  Period:      {dates[0].date()} to {dates[-1].date()}")
    print(f"  Days:        {len(dates)}")
    print(f"  Total Return:{total_ret:+.1f}%")
    print(f"  Annualized:  {ann_ret:+.1f}%")
    print(f"  Max DD:      {max_dd:.1f}%")
    print(f"  Sharpe:      {sharpe:.3f}")
    print(f"  Win Rate:    {win_rate:.1f}%")
    print(f"  Total Trades:{len(trade_log)}")
    print(f"  Avg Hold:    {np.mean([t['hold_days'] for t in sells]):.0f}d" if sells else "  Avg Hold: N/A")
    print()

    print("  Annual Returns:")
    for y in range(2013, 2027):
        ye = eq[eq['date'].dt.year == y]
        if len(ye) == 0: continue
        yr = (ye['total_value'].iloc[-1] / ye['total_value'].iloc[0] - 1) * 100
        ydd = ((ye['total_value'] / ye['total_value'].expanding().max() - 1) * 100).min()
        print(f"    {y}: {yr:+.1f}%  (maxDD: {ydd:.1f}%)")

    print("=" * 70)

    # Save
    eq.to_csv(DATA_DIR.parent / "output" / "factory_strategy_equity.csv", index=False)
    pd.DataFrame(trade_log).to_csv(DATA_DIR.parent / "output" / "factory_strategy_trades.csv", index=False)

    return {
        'total_return': total_ret, 'ann_return': ann_ret, 'max_dd': max_dd,
        'sharpe': sharpe, 'win_rate': win_rate, 'n_trades': len(trade_log),
        'equity': eq, 'trades': trade_log,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default="2026-06-06")
    parser.add_argument("--max-pos", type=int, default=10)
    parser.add_argument("--single-pct", type=float, default=0.12)
    args = parser.parse_args()

    run_backtest(args.start, args.end, max_positions=args.max_pos, single_pct=args.single_pct)


if __name__ == "__main__":
    main()
