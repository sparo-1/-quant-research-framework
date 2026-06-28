#!/usr/bin/env python3
"""
Dual-Engine Backtest — Regime-switching Factory/Position Engine

Market Structure → POWER_LAW / BROAD_BETA / MIXED
POWER_LAW  → Position Engine (concentrated, convex, power-law)
BROAD_BETA → Factory Engine (diversified, slow-burn, time-gradient)
MIXED      → Blended (60/40 by default)
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time, argparse
import pandas as pd, numpy as np
from collections import defaultdict
from loguru import logger
from src.data_fetcher import get_industry_mapping
from src.factory_detector import build_pit_signal_maps, get_available_signal_month
from src.config import DAILY_DIR, DATA_DIR
from src.market_structure import classify_market_structure, compute_market_metrics
from src.position_function import (
    compute_position, compute_slow_burn_score, compute_power_law_score,
)

INITIAL_CAPITAL = 1_000_000
MAX_POSITIONS = 10
CASH_RESERVE = 0.10
COMMISSION = 0.0015  # same as Factory v3
LOOKBACK_DAYS = 120
STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'ACTIVE': 0.7, 'IGNITION': 0.5, 'WARNING': 0.3}
MIN_HOLD_DAYS = 30
WINNER_HOLD_DAYS = 180
MAX_HOLD_DAYS = 540
REGIME_CHECK_INTERVAL = 20  # trading days between regime re-checks

PRIORITY_CODES = {'601012','002460','300014','600760','603799','300017','300601',
                  '300274','300308','300059','002261','002466','300033','000977',
                  '300347','300604','600460','002463','002371','601127',
                  '002821','300122','300661','600171','688041','688120','688981','688234','688008','688111','603986','300285'}

def load_stock_data(code):
    prefix = code[:3]
    frames = []
    for yr in range(2013, 2027):
        f = DAILY_DIR / prefix / f'{code}_{yr}.parquet'
        if f.exists():
            df = pd.read_parquet(f)
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date']); df = df.set_index('date')
            frames.append(df)
    if not frames: return None
    return pd.concat(frames).sort_index().pipe(lambda x: x[~x.index.duplicated()])

def get_trading_dates(start="2013-01-01", end="2026-06-26"):
    s = load_stock_data("000001")
    if s is None: return pd.date_range(start, end, freq="B").tolist()
    m = (s.index >= start) & (s.index <= end)
    return sorted(s.index[m].tolist())

def is_genuine_factory_fn(signals_df, industry, month_str):
    prior = signals_df[(signals_df['ind']==industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE','DEATH'])).sum() >= 2

# ═══════════════════════════════════════════════
# Scoring — Factory-style (slow-burn bias)
# ═══════════════════════════════════════════════

def factory_score(code, today, stock_cache, ind, month_str, signals_df, stage):
    """Factory-style scoring: slow-burn bias"""
    if code not in stock_cache:
        stock_cache[code] = load_stock_data(code)
    df = stock_cache.get(code)
    if df is None: return None
    hist = df[df.index <= today]
    if len(hist) < LOOKBACK_DAYS: return None

    close = hist["close"]; tc = float(close.iloc[-1])
    ret_30d = (tc / close.iloc[-min(31, len(close))] - 1) if len(close) >= 31 else 0
    ret_60d = (tc / close.iloc[-min(61, len(close))] - 1) if len(close) >= 61 else 0
    ma20 = close.rolling(20).mean().iloc[-1]; ma60 = close.rolling(60).mean().iloc[-1]
    vol_60d = float(close.pct_change().dropna().tail(60).std())

    score = 0
    if 0.02 <= ret_30d <= 0.20: score += 30
    elif ret_30d > 0.40: score -= 20
    elif ret_30d < -0.10: score -= 10
    if 0.05 <= ret_60d <= 0.40: score += 20
    elif ret_60d > 0.80: score -= 15
    if tc > ma20: score += 10
    if tc > ma60: score += 10
    if vol_60d < 0.025: score += 15
    elif vol_60d < 0.04: score += 5
    elif vol_60d > 0.06: score -= 10
    if code in PRIORITY_CODES: score += 50

    slow_burn = compute_slow_burn_score(hist, tc, ret_30d, vol_60d)
    is_genuine = is_genuine_factory_fn(signals_df, ind, month_str)
    is_fertilized = bool(len(close) >= 121 and (tc/close.iloc[-121]-1) > 0.15 and slow_burn > 0.5)

    return {'code': code, 'price': tc, 'score': score, 'ret_30d': ret_30d, 'ret_60d': ret_60d,
            'vol_60d': vol_60d, 'slow_burn_score': slow_burn, 'is_genuine_factory': is_genuine,
            'is_fertilized_egg': is_fertilized, 'ind': ind, 'stage': stage}

# ═══════════════════════════════════════════════
# Scoring — Position-style (power-law bias)
# ═══════════════════════════════════════════════

def position_score(code, today, stock_cache, ind, month_str, signals_df, stage):
    """Position-style scoring: acceleration + breakout bias"""
    if code not in stock_cache:
        stock_cache[code] = load_stock_data(code)
    df = stock_cache.get(code)
    if df is None: return None
    hist = df[df.index <= today]
    if len(hist) < 60: return None

    close = hist["close"]; tc = float(close.iloc[-1])
    ret_30d = (tc / close.iloc[-min(31, len(close))] - 1) if len(close) >= 31 else 0
    ret_60d = (tc / close.iloc[-min(61, len(close))] - 1) if len(close) >= 61 else 0
    ret_90d = (tc / close.iloc[-min(91, len(close))] - 1) if len(close) >= 91 else 0
    ma20 = close.rolling(20).mean().iloc[-1]
    vol_60d = float(close.pct_change().dropna().tail(60).std())

    # Acceleration-biased scoring
    score = 0
    # Prioritize strong momentum (opposite of factory's moderation bias)
    if ret_30d > 0.15: score += 35
    elif ret_30d > 0.05: score += 20
    if ret_60d > 0.20: score += 30
    elif ret_60d > 0.08: score += 15
    if ret_90d > 0.30: score += 20
    if tc > ma20: score += 10
    # Reward momentum more than calm
    score += min(30, max(0, ret_30d * 100))
    if code in PRIORITY_CODES: score += 30

    slow_burn = compute_slow_burn_score(hist, tc, ret_30d, vol_60d)
    is_genuine = is_genuine_factory_fn(signals_df, ind, month_str)
    is_fertilized = bool(len(close) >= 121 and (tc/close.iloc[-121]-1) > 0.15 and slow_burn > 0.5)
    # Higher power-law score for fertilized eggs
    pl_score = compute_power_law_score(is_genuine, stage, slow_burn, ret_60d, 0, is_fertilized)

    return {'code': code, 'price': tc, 'score': score, 'ret_30d': ret_30d, 'ret_60d': ret_60d,
            'vol_60d': vol_60d, 'slow_burn_score': slow_burn, 'is_genuine_factory': is_genuine,
            'is_fertilized_egg': is_fertilized, 'power_law_score': pl_score, 'ind': ind, 'stage': stage}


# ═══════════════════════════════════════════════
# Main Backtest
# ═══════════════════════════════════════════════

def run_dual_backtest(start_date="2013-01-01", end_date="2026-06-26", use_filter=True):
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    im = get_industry_mapping(strict=True)
    lc['ind'] = lc['code'].map(im).fillna('?')

    state_map, signal_available, signals = build_pit_signal_maps(lc, im)

    dates = get_trading_dates(start=start_date, end=end_date)
    logger.info(f"Dual-Engine Backtest: {len(dates)} days")

    cash = INITIAL_CAPITAL
    positions = {}
    equity_log = []
    regime_log = []
    trade_log = []
    stock_cache = {}
    recent_returns = []  # rolling trade returns for regime detection

    def get_price(code, d):
        if code not in stock_cache:
            stock_cache[code] = load_stock_data(code)
        df = stock_cache.get(code)
        if df is None: return None
        b = df[df.index <= d]
        return float(b["close"].iloc[-1]) if len(b) > 0 else None

    def current_equity():
        return cash + sum(p.get('market_value', 0) for p in positions.values())

    current_regime = "BROAD_BETA"
    current_pl_score = 0.3
    current_engine_weights = {'factory': 0.85, 'position': 0.15}
    days_since_regime_check = REGIME_CHECK_INTERVAL

    for day_idx, today in enumerate(dates):
        month_str = today.strftime("%Y-%m")
        signal_month = get_available_signal_month(today, signal_available)
        signal_context_month = signal_month or month_str
        ind_stages = state_map.get(signal_month, {}) if signal_month else {}

        # ── Regime Check ──
        days_since_regime_check += 1
        if days_since_regime_check >= REGIME_CHECK_INTERVAL and len(stock_cache) > 100:
            days_since_regime_check = 0
            # Compute market metrics from top 200 stocks
            sample_codes = list(stock_cache.keys())[:200]
            if len(sample_codes) >= 50:
                m = compute_market_metrics(today, stock_cache, sample_codes, im, recent_returns[-20:] if recent_returns else None)
                r = classify_market_structure(**m)
                current_regime = r.regime
                current_pl_score = r.power_law_score
                current_engine_weights = {'factory': r.factory_weight, 'position': r.position_weight}
                regime_log.append({'date': today, 'regime': r.regime,
                                   'pl_score': r.power_law_score, 'fw': r.factory_weight, 'pw': r.position_weight,
                                   **m})

        # ── Mark-to-market ──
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
            engine = pos.get('engine', 'factory')

            # Position sizing based on engine
            if engine == 'position':
                pd_d = compute_position(factory_stage=pos.get('entry_stage', 'ACTIVE'),
                    is_genuine_factory=pos.get('is_genuine_factory', False),
                    survival_days=hd, d60_return=d60_ret, d60_slope=d60_slope,
                    slow_burn_score=pos.get('slow_burn_score', 0),
                    power_law_score=pos.get('power_law_score', 0),
                    winner_score=0, is_fertilized_egg=pos.get('is_fertilized_egg', False))
                pos['_stop'] = pd_d.stop_threshold
                pos['_target_wt'] = pd_d.entry_weight * pd_d.upgrade_multiplier
            else:
                # Factory: simpler stop based on holding days
                if hd >= 360: pos['_stop'] = -0.30
                elif hd >= 180: pos['_stop'] = -0.25
                elif hd >= 60: pos['_stop'] = -0.18
                else: pos['_stop'] = -0.12
                if pos.get('slow_burn_score', 0) > 0.7 and hd < 180:
                    pos['_stop'] = -0.25
                pos['_target_wt'] = 0.08 if pos.get('slow_burn_score', 0) > 0.7 else 0.05

            exit_reason = None
            if cr <= pos.get('_stop', -0.15) and hd >= MIN_HOLD_DAYS:
                if not (pos.get('slow_burn_score', 0) > 0.7 and hd < WINNER_HOLD_DAYS):
                    exit_reason = 'HARD_STOP'
            if hd >= MAX_HOLD_DAYS: exit_reason = 'MAX_HOLD'
            stage_now = ind_stages.get(pos.get('ind', '?'), '?')
            if stage_now in ('DECLINE','DEATH') and hd >= MIN_HOLD_DAYS:
                exit_reason = f'FACTORY_{stage_now}'
            if exit_reason: pos['exit_signal'] = exit_reason

        # Execute exits
        for code in [c for c, p in positions.items() if p.get('exit_signal')]:
            pos = positions[code]
            sell_amt = pos['market_value']
            cash += sell_amt * (1 - COMMISSION)
            recent_returns.append(pos['cum_return'])
            if len(recent_returns) > 100: recent_returns = recent_returns[-100:]
            trade_log.append({'date': today, 'code': code, 'action': 'SELL',
                'reason': pos['exit_signal'], 'return': pos['cum_return'],
                'hold_days': pos['holding_days'], 'engine': pos.get('engine', '?'),
                'ind': pos.get('ind','?'), 'stage': pos.get('entry_stage','?')})
            del positions[code]

        # ── Upgrades ──
        eq_val = current_equity()
        for code, pos in positions.items():
            hd = pos.get('holding_days', 0)
            target_wt = pos.get('_target_wt', 0.05)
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

        # ── Fill slots ──
        n_pos = len(positions)
        total_slots = MAX_POSITIONS - n_pos
        if total_slots > 0 and ind_stages:
            trade_stages = {'EXPLOSION','ACTIVE','IGNITION','WARNING'}
            candidates = []

            for ind, stage in ind_stages.items():
                if stage not in trade_stages: continue
                if use_filter and stage == 'WARNING':
                    if not is_genuine_factory_fn(signals, ind, signal_context_month): continue
                recent = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90)) &
                           (lc['ind'] == ind)]
                recent = recent[(pd.Timestamp(today) - recent.index).days >= 14]
                recent = recent[recent['winner_flag'] == 'WINNER']
                for _, wrow in recent.iterrows():
                    code = wrow['code']
                    if code in positions: continue

                    # Use REGIME + power_law_score to pick scoring engine
                    sd = None
                    if current_regime == "POWER_LAW":
                        # Power-law: Position Engine dominates (80/20)
                        sd = position_score(code, today, stock_cache, ind, signal_context_month, signals, stage)
                        if sd: sd['engine'] = 'position'
                    elif current_regime == "TRANSITION":
                        # Transition: deterministic weighted blend for reproducible audits.
                        pw = current_engine_weights.get('position', 0.35)
                        sf = factory_score(code, today, stock_cache, ind, signal_context_month, signals, stage)
                        sp = position_score(code, today, stock_cache, ind, signal_context_month, signals, stage)
                        if sf is None:
                            sd = sp
                            if sd: sd['engine'] = 'position'
                        elif sp is None:
                            sd = sf
                            sd['engine'] = 'factory'
                        else:
                            sd = sf
                            sd['score'] = (1 - pw) * sf['score'] + pw * sp['score']
                            sd['power_law_score'] = sp.get('power_law_score', sf.get('power_law_score', 0))
                            sd['engine'] = 'blend'
                    else:  # BROAD_BETA
                        sd = factory_score(code, today, stock_cache, ind, signal_context_month, signals, stage)
                        if sd: sd['engine'] = 'factory'

                    if sd is None: continue
                    sd['score'] += STAGE_WEIGHTS.get(stage, 0.3) * 30
                    if sd.get('is_genuine_factory'): sd['score'] += 40
                    sd['ind'] = ind; sd['stage'] = stage
                    candidates.append(sd)

            seen = set(); unique = []
            for c in sorted(candidates, key=lambda x: x['score'], reverse=True):
                if c['code'] not in seen: seen.add(c['code']); unique.append(c)

            for c in unique:
                if total_slots <= 0: break
                engine = c.get('engine', 'factory')

                if engine == 'position':
                    pl = c.get('power_law_score', 0) or compute_power_law_score(
                        c.get('is_genuine_factory', False), c['stage'],
                        c.get('slow_burn_score', 0), c.get('ret_60d', 0), 0, c.get('is_fertilized_egg', False))
                    pd_entry = compute_position(factory_stage=c['stage'],
                        is_genuine_factory=c.get('is_genuine_factory', False),
                        slow_burn_score=c.get('slow_burn_score', 0),
                        power_law_score=pl, winner_score=0,
                        is_fertilized_egg=c.get('is_fertilized_egg', False))
                    entry_wt = pd_entry.entry_weight
                else:
                    entry_wt = 0.08 if c.get('slow_burn_score', 0) > 0.7 else 0.05

                target = eq_val * entry_wt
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
                    'slow_burn_score': c.get('slow_burn_score', 0),
                    'is_genuine_factory': c.get('is_genuine_factory', False),
                    'is_fertilized_egg': c.get('is_fertilized_egg', False),
                    'power_law_score': c.get('power_law_score', 0),
                    'engine': engine, 'upgraded': 0,
                }
                total_slots -= 1

        equity_log.append({'date': today, 'equity': current_equity()})
        if day_idx % 500 == 0:
            logger.debug(f"  {today.date()}  eq={current_equity():.0f}  pos={len(positions)}  regime={current_regime}")

    # ── Stats ──
    eq_series = pd.DataFrame(equity_log).set_index('date')['equity']
    total_ret = eq_series.iloc[-1] / eq_series.iloc[0] - 1
    days = (eq_series.index[-1] - eq_series.index[0]).days
    ann_ret = (1 + total_ret) ** (365 / max(days, 1)) - 1
    daily_rets = eq_series.pct_change().dropna()
    sharpe = float(daily_rets.mean() / daily_rets.std() * np.sqrt(252)) if daily_rets.std() > 0 else 0
    max_dd = float((eq_series / eq_series.cummax() - 1).min())
    sells = [t for t in trade_log if t['action'] == 'SELL']
    win_rate = sum(1 for t in sells if t['return'] > 0) / len(sells) if sells else 0
    avg_hold = np.mean([t['hold_days'] for t in sells]) if sells else 0

    yearly = {}
    for yr in range(eq_series.index[0].year, eq_series.index[-1].year + 1):
        yr_data = eq_series[eq_series.index.year == yr]
        if len(yr_data) >= 2:
            yr_ret = yr_data.iloc[-1] / yr_data.iloc[0] - 1
            yearly[yr] = {'ret': yr_ret}

    # Regime stats
    regime_df = pd.DataFrame(regime_log) if regime_log else pd.DataFrame()
    regime_pcts = {}
    if len(regime_df) > 0:
        for r in ['POWER_LAW', 'TRANSITION', 'BROAD_BETA']:
            regime_pcts[r] = sum(regime_df['regime'] == r) / len(regime_df)

    return {
        'total_return': total_ret, 'annual_return': ann_ret, 'sharpe': sharpe,
        'max_drawdown': max_dd, 'win_rate': win_rate,
        'trades': len(trade_log), 'sells': len(sells), 'avg_hold': avg_hold,
        'yearly': yearly, 'equity': eq_series, 'regime_pcts': regime_pcts,
        'regime_log': regime_df,
        'position_trades': sum(1 for t in sells if t.get('engine') == 'position'),
        'factory_trades': sum(1 for t in sells if t.get('engine') == 'factory'),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default="2026-06-26")
    parser.add_argument("--no-filter", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    result = run_dual_backtest(args.start, args.end, use_filter=not args.no_filter)
    t1 = time.time()

    print(f'\n{"="*70}')
    print(f'  DUAL-ENGINE BACKTEST (Regime-Switching)')
    print(f'  {args.start} ~ {args.end}  |  {t1-t0:.0f}s')
    print(f'{"="*70}')
    print(f'  Total Return: {result["total_return"]:+.1%}')
    print(f'  Annualized:   {result["annual_return"]:+.1%}')
    print(f'  Max DD:       {result["max_drawdown"]:.1%}')
    print(f'  Sharpe:       {result["sharpe"]:.3f}')
    print(f'  Win Rate:     {result["win_rate"]:.0%}')
    print(f'  Trades:       {result["trades"]} ({result["sells"]} sells)')
    print(f'  Avg Hold:     {result["avg_hold"]:.0f}d')
    print(f'  Position/Fct: {result["position_trades"]}/{result["factory_trades"]}')
    print(f'\n  Regime Distribution:')
    for r in ['POWER_LAW', 'TRANSITION', 'BROAD_BETA']:
        pct = result['regime_pcts'].get(r, 0)
        print(f'    {r:<15} {pct:.0%}')
    print(f'\n  Annual:')
    for yr in sorted(result['yearly'].keys()):
        y = result['yearly'][yr]
        print(f'    {yr}: {y["ret"]:+.1%}')
    print(f'{"="*70}\n')
