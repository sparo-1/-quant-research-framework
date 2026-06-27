"""Personal account 4 stocks deep analysis"""
import sys; sys.path.insert(0,'.')
import pandas as pd, numpy as np
from src.data_fetcher import download_daily_batch

holdings = [
    ('000100','TCL',4200,4.729,'Elec'),
    ('601138','foxconn',200,74.024,'Elec'),
    ('000977','inspur',200,64.151,'Elec'),
    ('603688','quartz',100,72.516,'Chem'),
]

codes = [h[0] for h in holdings]
print('Loading...')
data = download_daily_batch(codes)

for code, name, sh, cost, ind in holdings:
    if code not in data: continue
    df = data[code].sort_index().tail(60)
    c = df['close'].values; o = df['open'].values; h = df['high'].values; l = df['low'].values; v = df['volume'].values
    latest_c = c[-1]; latest_o = o[-1]; latest_h = h[-1]; latest_l = l[-1]

    ma5 = np.mean(c[-5:]); ma10 = np.mean(c[-10:]); ma20 = np.mean(c[-20:])
    ma60 = np.mean(c[-60:]) if len(c)>=60 else None

    d = np.diff(c[-7:]); gg = np.sum(d[d>0]); ll = -np.sum(d[d<0])
    rsi6 = 100-100/(1+gg/ll) if ll>0 else 100

    r5 = (c[-1]-c[-6])/c[-6]*100 if len(c)>=6 else 0
    r10 = (c[-1]-c[-11])/c[-11]*100 if len(c)>=11 else 0
    r20 = (c[-1]-c[-21])/c[-21]*100 if len(c)>=21 else 0

    vol5 = np.mean(v[-5:]); vol20_vol = np.mean(v[-20:])
    vol_ratio = v[-1] / vol5 if vol5>0 else 1

    bb_mid = ma20; bb_std = np.std(c[-20:])
    bb_pct = (latest_c - (bb_mid-2*bb_std)) / (4*bb_std) * 100

    body = latest_c - latest_o
    body_pct = body / latest_o * 100

    aligns = []
    if latest_c > ma5: aligns.append('c>MA5')
    if ma5 > ma10: aligns.append('MA5>MA10')
    if ma10 > ma20: aligns.append('MA10>MA20')
    if ma60 and ma20 > ma60: aligns.append('MA20>MA60')

    up_days = 0
    for i in range(len(c)-1, max(len(c)-8,-1), -1):
        if c[i] > c[i-1]: up_days += 1
        else: break

    pnl = (latest_c-cost)/cost*100
    mkt = latest_c*sh

    sw_low = min(l[-20:]); sw_high = max(h[-20:])
    fib_382 = sw_high - (sw_high-sw_low)*0.382
    fib_500 = sw_high - (sw_high-sw_low)*0.5

    print(f'--- {code} {name:10s} | {sh}sh | cost={cost:.3f} | PnL={pnl:+.1f}% | Mkt={mkt:,.0f} ---')
    print(f'  Candle: O:{latest_o:.2f} H:{latest_h:.2f} L:{latest_l:.2f} C:{latest_c:.2f} body:{body_pct:+.1f}%')
    print(f'  MA: {aligns} ({len(aligns)}/4) | c-MA20:{(latest_c-ma20)/ma20*100:+.1f}%')
    print(f'  RSI6:{rsi6:.0f} | r5:{r5:+.1f}% r10:{r10:+.1f}% r20:{r20:+.1f}%')
    print(f'  BB:{bb_pct:.0f}% | Vol:{vol_ratio:.2f}x | Streak:{up_days}d up')
    print(f'  20d: {sw_low:.2f}-{sw_high:.2f} | Fib 38.2%:{fib_382:.2f} 50%:{fib_500:.2f}')

    score = 0
    if len(aligns) >= 4: score += 2
    elif len(aligns) >= 3: score += 1
    if rsi6 < 60: score += 2
    elif rsi6 < 70: score += 1
    elif rsi6 > 85: score -= 2
    if up_days >= 6: score -= 2
    elif up_days >= 4: score -= 1
    if bb_pct > 100: score -= 1
    if body_pct < -3: score -= 1

    if score >= 4: vd = 'STRONG'
    elif score >= 2: vd = 'GOOD - hold'
    elif score >= 0: vd = 'OK - hold'
    elif score >= -2: vd = 'WEAK'
    else: vd = 'DANGER'

    # Position sizing analysis
    # Total asset ~165,369, so each position's % of total
    pos_pct = mkt / 165369 * 100
    target_core = 15000  # 10% of 150k for CORE
    target_sat = 7500    # 5% of 150k for SAT

    print(f'  Position: {pos_pct:.1f}% of total | VERDICT: {vd} (score={score})')
    print()
