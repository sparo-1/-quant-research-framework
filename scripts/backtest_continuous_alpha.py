#!/usr/bin/env python3
"""
Continuous Alpha Allocation v3

核心: final_signal = (1-α) * Factory + α * Position
  α = sigmoid(6*(power_law_score - 0.5)) * market_confirm

不再切换引擎, 而是连续混合。
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import time, argparse
import pandas as pd, numpy as np
from loguru import logger
from src.data_fetcher import get_industry_mapping
from src.factory_detector import build_pit_signal_maps, get_available_signal_month
from src.config import DAILY_DIR, DATA_DIR
from src.market_structure import classify_market_structure, compute_market_metrics
from src.position_function import compute_position, compute_slow_burn_score, compute_power_law_score
from src.early_power_law import compute_early_pl_score, compute_v4_alpha

INITIAL_CAPITAL = 1_000_000; MAX_POSITIONS = 10; CASH_RESERVE = 0.10; COMMISSION = 0.0015  # same as Factory v3
LOOKBACK_DAYS = 120; MIN_HOLD_DAYS = 30; WINNER_HOLD_DAYS = 180; MAX_HOLD_DAYS = 540
REGIME_CHECK_INTERVAL = 20
STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'ACTIVE': 0.7, 'IGNITION': 0.5, 'WARNING': 0.3}
PRIORITY_CODES = {'601012','002460','300014','600760','603799','300017','300601','300274','300308','300059','002261','002466','300033','000977','300347','300604','600460','002463','002371','601127','002821','300122','300661','600171','688041','688120','688981','688234','688008','688111','603986','300285'}

def load_stock_data(code):
    prefix = code[:3]; frames = []
    for yr in range(2013, 2027):
        f = DAILY_DIR / prefix / f'{code}_{yr}.parquet'
        if f.exists():
            df = pd.read_parquet(f)
            if 'date' in df.columns: df['date'] = pd.to_datetime(df['date']); df = df.set_index('date')
            frames.append(df)
    return pd.concat(frames).sort_index().pipe(lambda x: x[~x.index.duplicated()]) if frames else None

def get_trading_dates(start="2013-01-01", end="2026-06-26"):
    s = load_stock_data("000001")
    return sorted(s.index[(s.index >= start) & (s.index <= end)].tolist()) if s is not None else pd.date_range(start, end, freq="B").tolist()

def is_genuine(signals_df, industry, month_str):
    prior = signals_df[(signals_df['ind']==industry) & (signals_df['month'] < month_str)].tail(6)
    return (prior['signal_stage'].isin(['DECLINE','DEATH'])).sum() >= 2

def compute_alpha_weight(power_law_score, trend_strength):
    """sigmoid: 0→0, 0.5→0.5, 1→1. 然后乘以市场确认因子"""
    raw = 1.0 / (1.0 + np.exp(-6 * (power_law_score - 0.5)))
    confirm = 0.5 + 0.5 * trend_strength
    return round(min(1.0, max(0.0, raw * confirm)), 3)

def factory_score(code, today, stock_cache, ind, month_str, signals_df, stage):
    """Factory: slow-burn bias"""
    if code not in stock_cache: stock_cache[code] = load_stock_data(code)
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
    if 0.05 <= ret_60d <= 0.40: score += 20
    elif ret_60d > 0.80: score -= 15
    if tc > ma20: score += 10
    if tc > ma60: score += 10
    if vol_60d < 0.025: score += 15
    elif vol_60d < 0.04: score += 5
    if code in PRIORITY_CODES: score += 50
    sb = compute_slow_burn_score(hist, tc, ret_30d, vol_60d)
    gf = is_genuine(signals_df, ind, month_str)
    fe = bool(len(close) >= 121 and (tc/close.iloc[-121]-1) > 0.15 and sb > 0.5)
    return {'code':code,'price':tc,'score':score,'ret_30d':ret_30d,'ret_60d':ret_60d,
            'vol_60d':vol_60d,'slow_burn_score':sb,'is_genuine_factory':gf,'is_fertilized_egg':fe,'ind':ind,'stage':stage}

def position_score(code, today, stock_cache, ind, month_str, signals_df, stage):
    """Position: acceleration bias"""
    if code not in stock_cache: stock_cache[code] = load_stock_data(code)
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
    score = 0
    if ret_30d > 0.15: score += 35
    elif ret_30d > 0.05: score += 20
    if ret_60d > 0.20: score += 30
    elif ret_60d > 0.08: score += 15
    if ret_90d > 0.30: score += 20
    if tc > ma20: score += 10
    score += min(30, max(0, ret_30d * 100))
    if code in PRIORITY_CODES: score += 30
    sb = compute_slow_burn_score(hist, tc, ret_30d, vol_60d)
    gf = is_genuine(signals_df, ind, month_str)
    fe = bool(len(close) >= 121 and (tc/close.iloc[-121]-1) > 0.15 and sb > 0.5)
    pl = compute_power_law_score(gf, stage, sb, ret_60d, 0, fe)
    return {'code':code,'price':tc,'score':score,'ret_30d':ret_30d,'ret_60d':ret_60d,
            'vol_60d':vol_60d,'slow_burn_score':sb,'is_genuine_factory':gf,'is_fertilized_egg':fe,'power_law_score':pl,'ind':ind,'stage':stage}

# ═══════════════════════════════════════════════

def run_continuous_backtest(start_date="2013-01-01", end_date="2026-06-26", use_filter=True):
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet"); lc.index = pd.to_datetime(lc.index)
    im = get_industry_mapping(strict=True); lc['ind'] = lc['code'].map(im).fillna('?')
    state_map, signal_available, signals = build_pit_signal_maps(lc, im)
    dates = get_trading_dates(start=start_date, end=end_date)
    logger.info(f"Continuous Alpha: {len(dates)} days")

    cash = INITIAL_CAPITAL; positions = {}; equity_log = []; trade_log = []; stock_cache = {}
    recent_returns = []
    alpha_weight = 0.35  # default: slight factory bias
    power_law_score = 0.35
    days_since_check = REGIME_CHECK_INTERVAL

    def get_price(code, d):
        if code not in stock_cache: stock_cache[code] = load_stock_data(code)
        df = stock_cache.get(code)
        if df is None: return None
        b = df[df.index <= d]
        return float(b["close"].iloc[-1]) if len(b) > 0 else None

    def equity(): return cash + sum(p.get('market_value', 0) for p in positions.values())

    for day_idx, today in enumerate(dates):
        month_str = today.strftime("%Y-%m")
        signal_month = get_available_signal_month(today, signal_available)
        signal_context_month = signal_month or month_str
        ind_stages = state_map.get(signal_month, {}) if signal_month else {}

        # ── v4 Continuous Alpha Update (with Early PL Detection) ──
        days_since_check += 1
        if days_since_check >= REGIME_CHECK_INTERVAL and len(stock_cache) > 100:
            days_since_check = 0
            sample = list(stock_cache.keys())[:200]
            if len(sample) >= 50:
                m = compute_market_metrics(today, stock_cache, sample, im, recent_returns[-20:] if recent_returns else None)
                r = classify_market_structure(**m)
                power_law_score = r.power_law_score

                # ── v4: Compute Early PL features ──
                rets_30d = {}; vols_avg = {}
                for code in sample[:100]:
                    df = stock_cache.get(code)
                    if df is None or len(df) < 31: continue
                    hist = df[df.index <= today]
                    if len(hist) < 31: continue
                    c = hist['close']
                    rets_30d[code] = float(c.iloc[-1] / c.iloc[-31] - 1)
                    if 'volume' in hist.columns and len(hist) >= 20:
                        vols_avg[code] = float(hist['volume'].tail(20).mean())

                # Cross-correlation proxy: breadth change direction
                corr_current = m['market_breadth']
                corr_prior = locals().get('_last_corr', corr_current)
                _last_corr = corr_current

                epls = compute_early_pl_score(
                    stock_returns=rets_30d, stock_volumes=vols_avg,
                    cross_corr_current=corr_current, cross_corr_prior=corr_prior,
                    winner_dispersion=m.get('winner_dispersion', 0.3))

                trend_strength = min(1.0, max(0.1, m['market_breadth'] * 0.7 + (1 - m['volatility_dispersion'] / 0.05) * 0.3))
                volatility = m['volatility_dispersion']
                regime_conf = r.confidence

                # ── DAAC: Dynamic Alpha Allocation Controller ──
                # 三个 alpha 源同时存在，权重动态调整
                w_factory  = 0.50 * (1 + 0.5 * (1 - min(1.0, volatility / 0.04)))  # 低波 = Factory强
                w_position = 0.30 * (1 + 0.5 * max(0, power_law_score - 0.3))       # 高PL = Position强
                w_epls     = 0.20 * (1 + regime_conf * 0.5)                          # 高置信 = EPLS有效

                total_w = w_factory + w_position + w_epls
                w_factory /= total_w; w_position /= total_w; w_epls /= total_w

                # 最终 alpha_weight: Position + EPLS 权重合并(两者都是右尾信号)
                alpha_weight = round(w_position + w_epls * 0.5, 3)

        # ── Mark-to-market ──
        for code, pos in list(positions.items()):
            price = get_price(code, today)
            if price is None: continue
            pos['current_price'] = price
            pos['market_value'] = price * pos['shares']
            pos['cum_return'] = price / pos['entry_price'] - 1
            hd = (today.date() - pos['entry_date']).days; pos['holding_days'] = hd; cr = pos['cum_return']

            if hd >= 50 and hd <= 70 and 'd60_return' not in pos:
                pos['d60_return'] = cr
                df = stock_cache.get(code)
                if df is not None: b = df[df.index <= today]
                if len(b) >= 30: pos['d60_slope'] = float(b['close'].iloc[-1]/b['close'].iloc[-30]-1)/30

            d60_ret = pos.get('d60_return', cr if hd >= 60 else 0)
            d60_slope = pos.get('d60_slope', 0)

            # ── Continuous blend for position management ──
            pd_d = compute_position(factory_stage=pos.get('entry_stage','ACTIVE'),
                is_genuine_factory=pos.get('is_genuine_factory',False),
                survival_days=hd, d60_return=d60_ret, d60_slope=d60_slope,
                slow_burn_score=pos.get('slow_burn_score',0),
                power_law_score=pos.get('power_law_score',0),
                winner_score=0, is_fertilized_egg=pos.get('is_fertilized_egg',False))

            # Blend: factory-style + position-style, weighted by alpha
            factory_stop = -0.25 if (pos.get('slow_burn_score',0) > 0.7 and hd < 180) else \
                          (-0.30 if hd >= 360 else -0.25 if hd >= 180 else -0.18 if hd >= 60 else -0.12)
            pos_stop = pd_d.stop_threshold
            pos['_stop'] = (1 - alpha_weight) * factory_stop + alpha_weight * pos_stop

            factory_wt = 0.08 if pos.get('slow_burn_score',0) > 0.7 else 0.05
            pos_wt = pd_d.entry_weight * pd_d.upgrade_multiplier
            pos['_target_wt'] = (1 - alpha_weight) * factory_wt + alpha_weight * pos_wt

            exit_reason = None
            if cr <= pos.get('_stop', -0.15) and hd >= MIN_HOLD_DAYS:
                if not (pos.get('slow_burn_score', 0) > 0.7 and hd < WINNER_HOLD_DAYS):
                    exit_reason = 'HARD_STOP'
            if hd >= MAX_HOLD_DAYS: exit_reason = 'MAX_HOLD'
            if ind_stages.get(pos.get('ind','?'),'?') in ('DECLINE','DEATH') and hd >= MIN_HOLD_DAYS:
                exit_reason = 'FACTORY_EXIT'
            if exit_reason: pos['exit_signal'] = exit_reason

        for code in [c for c,p in positions.items() if p.get('exit_signal')]:
            pos = positions[code]; sell_amt = pos['market_value']
            cash += sell_amt * (1 - COMMISSION)
            recent_returns.append(pos['cum_return'])
            if len(recent_returns) > 100: recent_returns = recent_returns[-100:]
            trade_log.append({'date':today,'code':code,'action':'SELL','reason':pos['exit_signal'],
                'return':pos['cum_return'],'hold_days':pos['holding_days'],
                'ind':pos.get('ind','?'),'stage':pos.get('entry_stage','?'),
                'alpha_weight':alpha_weight,'pl_score':power_law_score})
            del positions[code]

        # ── Upgrades ──
        eq_val = equity()
        for code, pos in positions.items():
            hd = pos.get('holding_days', 0); target = pos.get('_target_wt', 0.05)
            current_wt = pos.get('market_value', 0) / eq_val if eq_val > 0 else 0
            if current_wt < target * 0.80 and hd >= 60:
                needed = target * eq_val - pos['market_value']
                price = pos.get('current_price', 0)
                if price > 0 and needed > 0 and cash > 0:
                    buy_amt = min(needed, cash * 0.3); shares = int(buy_amt / price / 100) * 100
                    if shares >= 100:
                        cost = shares * price * (1 + COMMISSION)
                        if cost <= cash: cash -= cost; pos['shares'] += shares; pos['market_value'] = pos['shares'] * price

        # ── Fill slots (continuous blend scoring) ──
        total_slots = MAX_POSITIONS - len(positions)
        if total_slots > 0 and ind_stages:
            candidates = []
            for ind, stage in ind_stages.items():
                if stage not in ('EXPLOSION','ACTIVE','IGNITION','WARNING'): continue
                if use_filter and stage == 'WARNING' and not is_genuine(signals, ind, signal_context_month): continue
                recent = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90)) & (lc['ind'] == ind)]
                recent = recent[(pd.Timestamp(today) - recent.index).days >= 14]
                recent = recent[recent['winner_flag'] == 'WINNER']
                for _, wrow in recent.iterrows():
                    code = wrow['code']
                    if code in positions: continue

                    # ── Continuous blend: compute both scores, blend by alpha_weight ──
                    sf = factory_score(code, today, stock_cache, ind, signal_context_month, signals, stage)
                    sp = position_score(code, today, stock_cache, ind, signal_context_month, signals, stage)

                    if sf is None and sp is None: continue
                    if sf is None: sd, engine = sp, 'position'
                    elif sp is None: sd, engine = sf, 'factory'
                    else:
                        # Continuous blend
                        blended_score = (1 - alpha_weight) * sf['score'] + alpha_weight * sp['score']
                        sd = sf  # use factory as base for metadata
                        sd['score'] = blended_score
                        engine = 'blend'

                    sd['score'] += STAGE_WEIGHTS.get(stage, 0.3) * 30
                    if sd.get('is_genuine_factory'): sd['score'] += 40
                    sd['ind'] = ind; sd['stage'] = stage; sd['engine'] = engine
                    candidates.append(sd)

            seen = set(); unique = []
            for c in sorted(candidates, key=lambda x: x['score'], reverse=True):
                if c['code'] not in seen: seen.add(c['code']); unique.append(c)

            for c in unique:
                if total_slots <= 0: break
                pl = c.get('power_law_score', 0) or compute_power_law_score(
                    c.get('is_genuine_factory',False), c['stage'], c.get('slow_burn_score',0),
                    c.get('ret_60d',0), 0, c.get('is_fertilized_egg',False))
                pd_entry = compute_position(factory_stage=c['stage'],
                    is_genuine_factory=c.get('is_genuine_factory',False),
                    slow_burn_score=c.get('slow_burn_score',0),
                    power_law_score=pl, is_fertilized_egg=c.get('is_fertilized_egg',False))
                factory_wt = 0.08 if c.get('slow_burn_score',0) > 0.7 else 0.05
                entry_wt = (1 - alpha_weight) * factory_wt + alpha_weight * pd_entry.entry_weight
                target = eq_val * entry_wt
                available = cash * (1 - CASH_RESERVE) / max(total_slots, 1)
                amount = min(target, available); shares = int(amount / c['price'] / 100) * 100
                if shares < 100: continue
                cost = shares * c['price'] * (1 + COMMISSION)
                if cost > cash: continue
                cash -= cost
                positions[c['code']] = {
                    'shares': shares, 'entry_price': c['price'],
                    'entry_date': today.date(), 'current_price': c['price'],
                    'market_value': shares * c['price'], 'cum_return': 0,
                    'holding_days': 0, 'ind': c['ind'], 'entry_stage': c['stage'],
                    'slow_burn_score': c.get('slow_burn_score',0),
                    'is_genuine_factory': c.get('is_genuine_factory',False),
                    'is_fertilized_egg': c.get('is_fertilized_egg',False),
                    'power_law_score': pl, 'upgraded': 0,
                }
                total_slots -= 1

        equity_log.append({'date': today, 'equity': equity()})

    # ── Stats ──
    eq_series = pd.DataFrame(equity_log).set_index('date')['equity']
    total_ret = eq_series.iloc[-1] / eq_series.iloc[0] - 1
    days_n = (eq_series.index[-1] - eq_series.index[0]).days
    ann_ret = (1 + total_ret) ** (365 / max(days_n, 1)) - 1
    daily = eq_series.pct_change().dropna()
    sharpe = float(daily.mean()/daily.std()*np.sqrt(252)) if daily.std()>0 else 0
    max_dd = float((eq_series/eq_series.cummax()-1).min())
    sells = [t for t in trade_log if t['action']=='SELL']
    wr = sum(1 for t in sells if t['return']>0)/len(sells) if sells else 0
    ah = np.mean([t['hold_days'] for t in sells]) if sells else 0
    yearly = {}
    for yr in range(eq_series.index[0].year, eq_series.index[-1].year+1):
        yd = eq_series[eq_series.index.year==yr]
        if len(yd)>=2: yearly[yr] = {'ret': yd.iloc[-1]/yd.iloc[0]-1}

    return {'total_return':total_ret,'annual_return':ann_ret,'sharpe':sharpe,'max_drawdown':max_dd,
            'win_rate':wr,'trades':len(trade_log),'sells':len(sells),'avg_hold':ah,'yearly':yearly,'equity':eq_series}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--start", default="2013-01-01"); p.add_argument("--end", default="2026-06-26")
    p.add_argument("--no-filter", action="store_true")
    args = p.parse_args()
    t0 = time.time(); r = run_continuous_backtest(args.start, args.end, use_filter=not args.no_filter); t1 = time.time()
    print(f'\n{"="*70}')
    print('  CONTINUOUS ALPHA vFinal (DAAC)')
    print('  Dynamic Alpha Allocation Controller')
    print('  Factory + Position + EPLS — 3-source continuous')
    print(f'  {args.start} ~ {args.end}  |  {t1-t0:.0f}s')
    print(f'{"="*70}')
    print(f'  Total Return: {r["total_return"]:+.1%}')
    print(f'  Annualized:   {r["annual_return"]:+.1%}')
    print(f'  Max DD:       {r["max_drawdown"]:.1%}')
    print(f'  Sharpe:       {r["sharpe"]:.3f}')
    print(f'  Win Rate:     {r["win_rate"]:.0%}')
    print(f'  Trades:       {r["trades"]} ({r["sells"]} sells)')
    print(f'  Avg Hold:     {r["avg_hold"]:.0f}d')
    print(f'\n  Annual:')
    for yr in sorted(r['yearly'].keys()): print(f'    {yr}: {r["yearly"][yr]["ret"]:+.1%}')
    print(f'{"="*70}\n')
