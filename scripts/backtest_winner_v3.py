#!/usr/bin/env python3
"""
Winner Engine Backtest — 基于 Factory v3 回测框架
保留全部风控(止损/持有期/Trust Zone/手续费/升级), 仅替换选股评分为 Winner Engine

对比: Factory v3 (原版) vs Winner Engine (新版)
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
from src.winner_engine import score_winner as winner_score_func

# ═══════════════════════════════════════════════
# Strategy Parameters (same as Factory v3)
# ═══════════════════════════════════════════════
INITIAL_CAPITAL = 1_000_000
MAX_POSITIONS = 10
CORE_PCT = 0.10
SATELLITE_PCT = 0.05
CASH_RESERVE = 0.15
COMMISSION = 0.0015  # same as Factory v3

LOOKBACK_DAYS = 120
STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'ACTIVE': 0.7, 'IGNITION': 0.5, 'WARNING': 0.3}
STAGE_ALLOC = {'EXPLOSION': 0.10, 'ACTIVE': 0.07, 'IGNITION': 0.05, 'WARNING': 0.03}
USE_WEIGHTED_ENTRY = False
ENTRY_FILTER = None
HARD_STOP = -0.15
MIN_HOLD_DAYS = 30
WINNER_HOLD_DAYS = 180
MAX_HOLD_DAYS = 540
UPGRADE_ENABLED = True
UPGRADE_TIERS = [
    (60, 0.07, False, False), (120, 0.08, True, False),
    (180, 0.10, True, True), (360, 0.12, True, True),
]
PRIORITY_CODES = {'601012','002460','300014','600760','603799','300017','300601',
                  '300274','300308','300059','002261','002466','300033','000977',
                  '300347','300604','600460','002463','002371','601127',
                  '002821','300122','300661','600171'}

STOP_SLOW_BURN = -0.25
STOP_ROCKET = -0.15
STOP_STAGE = {'EXPLOSION': -0.20, 'ACTIVE': -0.15,
              'IGNITION': -0.12, 'WARNING': -0.10}
STOP_TIME = [(60, -0.12), (120, -0.15), (180, -0.18), (250, -0.22), (360, -0.25)]

# ═══════════════════════════════════════════════
# Data loading (same as v3)
# ═══════════════════════════════════════════════

def load_stock_data(code):
    prefix = code[:3]
    frames = []
    for yr in range(2013, 2027):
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
    return df[~df.index.duplicated()]

def get_trading_dates(start="2013-01-01", end="2026-06-26"):
    """从平安银行(000001)获取交易日期"""
    s = load_stock_data("000001")
    if s is None: return pd.date_range(start, end, freq="B").tolist()
    m = (s.index >= start) & (s.index <= end)
    return sorted(s.index[m].tolist())

def get_stop_threshold(pos):
    hd = pos.get('holding_days', 0)
    if pos.get('is_slow_burn', False) and hd < WINNER_HOLD_DAYS:
        return STOP_SLOW_BURN
    stage = pos.get('entry_stage', 'ACTIVE')
    threshold = STOP_STAGE.get(stage, STOP_ROCKET)
    for day_thresh, stop in STOP_TIME:
        if hd >= day_thresh:
            threshold = stop
    return threshold

def is_genuine_factory(signals_df, industry, month_str):
    prior = signals_df[(signals_df['ind']==industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE','DEATH'])).sum() >= 2

# ═══════════════════════════════════════════════
# Winner Engine scoring (replaces compute_historical_score)
# ═══════════════════════════════════════════════

def compute_winner_score(code: str, today: pd.Timestamp, stock_cache: dict, ind: str, month_str: str) -> dict | None:
    """Winner Engine 评分，输出格式兼容 v3"""
    if code not in stock_cache:
        stock_cache[code] = load_stock_data(code)
    df = stock_cache.get(code)
    if df is None: return None

    hist = df[df.index <= today]
    if len(hist) < 31: return None

    close = hist["close"]
    tc = float(close.iloc[-1])

    r5 = (tc/float(close.iloc[-6])-1)*100 if len(close)>=6 else 0
    r10 = (tc/float(close.iloc[-11])-1)*100 if len(close)>=11 else 0
    r30_val = (tc/float(close.iloc[-31])-1)*100 if len(close)>=31 else 0

    diffs = close.diff(); g = diffs.clip(lower=0); l = -diffs.clip(upper=0)
    rsi6 = 100-100/(1+float(g.tail(6).mean())/float(l.tail(6).mean())) if float(l.tail(6).mean())>0 else 100

    vol5 = float(hist["volume"].tail(5).mean()) if "volume" in hist.columns else 1
    vol20 = float(hist["volume"].tail(20).mean()) if "volume" in hist.columns else 1
    vol_ratio = vol5/vol20 if vol20>0 else 1

    if 'high' in hist.columns:
        h20 = float(hist['high'].iloc[-20:].max())
        hit_20d = tc >= h20*0.99
    else:
        hit_20d = False

    chg = (tc/float(close.iloc[-2])-1)*100 if len(close)>=2 else 0
    ma20 = float(close.tail(20).mean())

    diag = winner_score_func(
        df=hist, code=code, factory_stage='ACTIVE',  # 工厂阶段在外部加
        r5=r5, r10=r10, r30=r30_val, rsi6=rsi6,
        vol_ratio=vol_ratio, hit_20d=hit_20d, chg=chg,
    )

    # Scale winner_score to match v3 score range (0-150)
    scaled_score = diag.winner_score * 120 + (5 if tc > ma20 else -5)
    # Momentum bonus
    scaled_score += min(20, max(0, r10)) * 0.3
    # Priority
    if code in PRIORITY_CODES:
        scaled_score += 10

    return {
        'code': code, 'price': tc,
        'score': round(scaled_score, 1),
        'winner_score_raw': diag.winner_score,
        'position_multiplier': diag.position_multiplier,
        'winner_stage': diag.winner_stage,
        'momentum_profile': diag.momentum_profile,
        'ret_30d_hist': r30_val/100, 'ret_60d_hist': r10/100,
        'vol_60d': float(close.pct_change().tail(60).std()) if len(close)>=60 else 0.03,
        'above_ma20': tc > ma20,
        'is_slow_burn': False,  # Winner 不做慢热
    }

# ═══════════════════════════════════════════════
# Main backtest
# ═══════════════════════════════════════════════

def run_winner_backtest(start_date="2013-01-01", end_date="2026-06-26", use_filter=True):
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    im = get_industry_mapping(strict=True)
    lc['ind'] = lc['code'].map(im).fillna('?')

    from collections import defaultdict as _dd
    ind_codes_map = _dd(set)
    for _c, _ind in im.items():
        ind_codes_map[_ind].add(_c)

    state_map, signal_available, signals = build_pit_signal_maps(lc, im)

    dates = get_trading_dates(start=start_date, end=end_date)
    logger.info(f"Winner Backtest: {len(dates)} days, filter={use_filter}")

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
        signal_month = get_available_signal_month(today, signal_available)
        signal_context_month = signal_month or month_str
        ind_stages = state_map.get(signal_month, {}) if signal_month else {}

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

            exit_reason = None
            stop_threshold = get_stop_threshold(pos)
            in_trust_zone = pos.get('trust_zone', False)
            if cr <= stop_threshold and hd >= MIN_HOLD_DAYS:
                if not (pos.get('is_slow_burn') and hd < WINNER_HOLD_DAYS):
                    if not in_trust_zone:
                        exit_reason = 'HARD_STOP'
            if hd >= MAX_HOLD_DAYS:
                exit_reason = 'MAX_HOLD'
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

        # ── Upgrade ──
        if UPGRADE_ENABLED:
            eq_val = current_equity()
            for code, pos in positions.items():
                hd = pos.get('holding_days', 0)
                stage = pos.get('entry_stage', '')
                is_qualified = stage in ('EXPLOSION', 'ACTIVE')
                cr = pos.get('cum_return', -999)
                target_pct = None
                for age_thresh, alloc, req_exp, req_profit in UPGRADE_TIERS:
                    if hd >= age_thresh:
                        if req_exp and not is_qualified: continue
                        if req_profit and cr <= 0: continue
                        target_pct = alloc
                        if age_thresh >= 360:
                            pos['trust_zone'] = True
                if target_pct is None: continue
                current_alloc = pos.get('market_value', 0) / eq_val if eq_val > 0 else 0
                if current_alloc < target_pct * 0.85:
                    needed = target_pct * eq_val - pos['market_value']
                    price = pos.get('current_price', 0)
                    if price > 0 and needed > 0 and cash > 0:
                        buy_amount = min(needed, cash * 0.4)
                        shares_to_add = int(buy_amount / price / 100) * 100
                        if shares_to_add >= 100:
                            cost = shares_to_add * price * (1 + COMMISSION)
                            if cost <= cash:
                                cash -= cost
                                pos['shares'] += shares_to_add
                                pos['market_value'] = pos['shares'] * price
                                pos['upgraded'] = pos.get('upgraded', 0) + 1

        # ── Fill slots (Winner Engine scoring) ──
        eq_val = current_equity()
        core_slots = max(0, int(MAX_POSITIONS * 0.6) - len(positions))
        sat_slots = max(0, MAX_POSITIONS - len(positions) - core_slots)
        total_slots = core_slots + sat_slots

        if total_slots > 0 and ind_stages:
            trade_stages = {'EXPLOSION','ACTIVE','IGNITION','WARNING'}
            candidates = []

            for ind, stage in ind_stages.items():
                if stage not in trade_stages: continue
                if use_filter and stage == 'WARNING':
                    if not is_genuine_factory(signals, ind, signal_context_month): continue

                recent = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90)) &
                           (lc['ind'] == ind)]
                recent = recent[(pd.Timestamp(today) - recent.index).days >= 14]
                recent = recent[recent['winner_flag'] == 'WINNER']

                for _, wrow in recent.iterrows():
                    code = wrow['code']
                    if code in positions: continue
                    score_data = compute_winner_score(code, today, stock_cache, ind, signal_context_month)
                    if score_data is None: continue
                    stage_wt = STAGE_WEIGHTS.get(stage, 0.3)
                    score_data['score'] += stage_wt * 30
                    if is_genuine_factory(signals, ind, signal_context_month): score_data['score'] += 20
                    score_data['ind'] = ind
                    score_data['stage'] = stage
                    candidates.append(score_data)

            # Dedup and rank
            seen = set()
            unique = []
            for c in sorted(candidates, key=lambda x: x['score'], reverse=True):
                if c['code'] not in seen:
                    seen.add(c['code'])
                    unique.append(c)

            # Buy
            for c in unique:
                if total_slots <= 0: break
                pct = SATELLITE_PCT
                if c.get('position_multiplier', 1.0) >= 1.8:
                    pct = CORE_PCT
                is_core = pct >= 0.07
                target = eq_val * pct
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
                    'trust_zone': False, 'upgraded': 0,
                    'winner_score': c.get('winner_score_raw', 0),
                    'position_multiplier': c.get('position_multiplier', 1.0),
                }
                if is_core: core_slots -= 1
                else: sat_slots -= 1
                total_slots -= 1

        # ── Log equity ──
        equity_log.append({'date': today, 'equity': current_equity()})

        if day_idx % 100 == 0:
            logger.debug(f"  {today.date()}  eq={current_equity():.0f}  pos={len(positions)}")

    # ── Compute stats ──
    eq_series = pd.DataFrame(equity_log).set_index('date')['equity']
    total_ret = eq_series.iloc[-1] / eq_series.iloc[0] - 1
    days = (eq_series.index[-1] - eq_series.index[0]).days
    ann_ret = (1 + total_ret) ** (365 / max(days, 1)) - 1
    daily_rets = eq_series.pct_change().dropna()
    sharpe = float(daily_rets.mean() / daily_rets.std() * np.sqrt(252)) if len(daily_rets) > 0 else 0
    cum_max = eq_series.cummax()
    dd = (eq_series - cum_max) / cum_max
    max_dd = float(dd.min())

    sells = [t for t in trade_log if t['action'] == 'SELL']
    win_rate = sum(1 for t in sells if t['return'] > 0) / len(sells) if sells else 0
    avg_hold = np.mean([t['hold_days'] for t in sells]) if sells else 0

    # Yearly
    yearly = {}
    for yr in range(eq_series.index[0].year, eq_series.index[-1].year + 1):
        yr_data = eq_series[eq_series.index.year == yr]
        if len(yr_data) >= 2:
            yr_ret = yr_data.iloc[-1] / yr_data.iloc[0] - 1
            yr_cum = yr_data.cummax()
            yr_dd = (yr_data - yr_cum) / yr_cum
            yearly[yr] = {'ret': yr_ret, 'max_dd': float(yr_dd.min())}

    return {
        'total_return': total_ret, 'annual_return': ann_ret, 'sharpe': sharpe,
        'max_drawdown': max_dd, 'win_rate': win_rate,
        'trades': len(trade_log), 'sells': len(sells), 'avg_hold': avg_hold,
        'yearly': yearly, 'equity': eq_series,
    }


# ═══════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2013-01-01")
    parser.add_argument("--end", default="2026-06-26")
    parser.add_argument("--no-filter", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    result = run_winner_backtest(args.start, args.end, use_filter=not args.no_filter)
    t1 = time.time()

    print(f'\n{"="*70}')
    print(f'  WINNER ENGINE BACKTEST (v3 framework)')
    print(f'  {args.start} ~ {args.end}  |  {t1-t0:.0f}s')
    print(f'{"="*70}')
    print(f'  Total Return: {result["total_return"]:+.1%}')
    print(f'  Annualized:   {result["annual_return"]:+.1%}')
    print(f'  Max DD:       {result["max_drawdown"]:.1%}')
    print(f'  Sharpe:       {result["sharpe"]:.3f}')
    print(f'  Win Rate:     {result["win_rate"]:.0%}')
    print(f'  Trades:       {result["trades"]} ({result["sells"]} sells)')
    print(f'  Avg Hold:     {result["avg_hold"]:.0f}d')
    print(f'\n  Annual Returns:')
    for yr in sorted(result['yearly'].keys()):
        y = result['yearly'][yr]
        print(f'    {yr}: {y["ret"]:+.1%}  (maxDD: {y["max_dd"]:.1%})')
    print(f'{"="*70}\n')
