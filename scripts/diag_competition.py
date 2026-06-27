"""Competition 12 stocks deep technical analysis"""
import sys; sys.path.insert(0,'.')
import pandas as pd, numpy as np
from src.data_fetcher import download_daily_batch

holdings = [
    ('601138','foxconn',19300,74.866,'Elec','CORE','SLOW'),
    ('000100','TCL',202300,4.405,'Elec','CORE','SLOW'),
    ('603688','quartz',12600,75.803,'Chem','SAT','ROCKET'),
    ('603259','wuxiapptec',7600,105.197,'Pharma','SAT','ROCKET'),
    ('300759','kanglong',33600,24.722,'Pharma','SAT','ROCKET'),
    ('300604','changchuan',2000,232.056,'Elec','SAT','ROCKET'),
    ('688041','haiguang',1500,329.105,'Elec','SAT','ROCKET'),
    ('688234','tianyue',2900,157.30,'Elec','SAT','ROCKET'),
    ('002371','nauras',600,662.344,'Elec','SAT','ROCKET'),
    ('300661','sgmicro',3000,106.159,'Elec','SAT','ROCKET'),
    ('002475','luxshare',5000,75.074,'Elec','SAT','SLOW'),
    ('600460','silan',4400,33.627,'Elec','SAT','ROCKET'),
]

codes = [h[0] for h in holdings]
print('Loading...')
data = download_daily_batch(codes)
print()

for code, name, sh, cost, ind, role, stype in holdings:
    if code not in data: continue
    df = data[code].sort_index().tail(60)
    c = df['close'].values; o = df['open'].values; h = df['high'].values; l = df['low'].values; v = df['volume'].values
    latest_c = c[-1]; latest_o = o[-1]; latest_h = h[-1]; latest_l = l[-1]

    ma5 = np.mean(c[-5:]); ma10 = np.mean(c[-10:]); ma20 = np.mean(c[-20:])
    ma60 = np.mean(c[-60:]) if len(c)>=60 else None

    d = np.diff(c[-7:]); gg = np.sum(d[d>0]); ll = -np.sum(d[d<0])
    rsi6 = 100-100/(1+gg/ll) if ll>0 else 100
    d14 = np.diff(c[-15:]); gg14 = np.sum(d14[d14>0]); ll14 = -np.sum(d14[d14<0])
    rsi14 = 100-100/(1+gg14/ll14) if ll14>0 else 100

    r5 = (c[-1]-c[-6])/c[-6]*100 if len(c)>=6 else 0
    r10 = (c[-1]-c[-11])/c[-11]*100 if len(c)>=11 else 0
    r20 = (c[-1]-c[-21])/c[-21]*100 if len(c)>=21 else 0

    vol5 = np.mean(v[-5:]); vol20_vol = np.mean(v[-20:])
    vol_today = v[-1]
    vol_ratio = vol_today / vol5 if vol5>0 else 1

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

    # Fib
    sw_low = min(l[-20:]); sw_high = max(h[-20:])
    fib_382 = sw_high - (sw_high-sw_low)*0.382
    fib_500 = sw_high - (sw_high-sw_low)*0.5

    print(f'--- {code} {name:12s} | {role:5s} {stype:6s} | {sh}sh | cost={cost:.3f} | PnL={pnl:+.1f}% | Mkt={mkt:,.0f} ---')
    print(f'  Candle: O:{latest_o:.2f} H:{latest_h:.2f} L:{latest_l:.2f} C:{latest_c:.2f} body:{body_pct:+.1f}%')
    print(f'  MA: {aligns} ({len(aligns)}/4) | c-MA20:{(latest_c-ma20)/ma20*100:+.1f}%')
    print(f'  RSI6:{rsi6:.0f} RSI14:{rsi14:.0f} | r5:{r5:+.1f}% r10:{r10:+.1f}% r20:{r20:+.1f}%')
    print(f'  BB:{bb_pct:.0f}% | Vol:{(vol_ratio):.2f}x | Streak:{up_days}d up')
    print(f'  20d range: {sw_low:.2f}-{sw_high:.2f} | Fib 38.2%={fib_382:.2f} 50%={fib_500:.2f}')

    # Verdict
    score = 0
    if len(aligns) >= 4: score += 2
    elif len(aligns) >= 3: score += 1
    elif len(aligns) <= 1: score -= 1
    if rsi6 < 60: score += 2
    elif rsi6 < 70: score += 1
    elif rsi6 > 85: score -= 2
    elif rsi6 > 75: score -= 1
    if up_days >= 6: score -= 2
    elif up_days >= 4: score -= 1
    if bb_pct > 100: score -= 1
    if body_pct < -3: score -= 1
    if pnl < -5: score -= 2
    elif pnl < 0: score -= 1

    if score >= 4: verdict = 'STRONG - add'
    elif score >= 2: verdict = 'GOOD - hold'
    elif score >= 0: verdict = 'OK - hold, watch'
    elif score >= -2: verdict = 'WEAK - watch closely'
    else: verdict = 'DANGER - consider reducing'
    print(f'  VERDICT: {verdict} (score={score})')
    print()
