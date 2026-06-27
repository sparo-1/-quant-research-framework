"""Sprint 6 stocks deep technical analysis"""
import sys; sys.path.insert(0,'.')
import pandas as pd, numpy as np
from src.data_fetcher import download_daily_batch

holdings = [
    ('603688','shiquartz',4600,75.936,'Chem','R2'),
    ('688183','shengyi',900,138.484,'Elec','R2'),
    ('300604','changchuan',400,275.609,'Elec','T1'),
    ('000100','TCL',20000,5.071,'Elec','R2'),
    ('002916','shennan',200,431.578,'Elec','R2'),
    ('688234','tianyue',400,157.229,'Elec','T1'),
]

codes = [h[0] for h in holdings]
print('Loading...')
data = download_daily_batch(codes)

names_map = {'603688':'quartz','688183':'shengyi','300604':'changchuan','000100':'TCL','002916':'shennan','688234':'tianyue'}
name_cn = {'603688':'shi quartz','688183':'sheng yi','300604':'chang chuan','000100':'TCL','002916':'shen nan','688234':'tian yue'}

for code, name, sh, cost, ind, layer in holdings:
    if code not in data: continue
    df = data[code].sort_index().tail(60)
    c = df['close'].values; o = df['open'].values; h = df['high'].values; l = df['low'].values; v = df['volume'].values

    latest_c = c[-1]; latest_o = o[-1]; latest_h = h[-1]; latest_l = l[-1]

    print(f'===== {code} {name_cn[code]} =====')
    print(f'Layer: {layer} | Industry: {ind}')
    print(f'Shares: {sh} | Cost: {cost} | Close: {latest_c} | PnL: {(latest_c-cost)/cost*100:+.1f}%')
    print()

    # Today's candle
    body = latest_c - latest_o
    upper = latest_h - max(latest_c, latest_o)
    lower = min(latest_c, latest_o) - latest_l
    body_pct = body / latest_o * 100
    print(f'--- Today candle ---')
    print(f'  Open:{latest_o:.2f} High:{latest_h:.2f} Low:{latest_l:.2f} Close:{latest_c:.2f}')
    print(f'  Body: {body_pct:+.1f}% | Upper wick: {upper/max(abs(body),0.01):.1f}x | Lower wick: {lower/max(abs(body),0.01):.1f}x')
    if body > 0: print(f'  >>> GREEN candle (bullish)')
    else: print(f'  >>> RED candle (bearish)')

    # MA alignment
    ma5 = np.mean(c[-5:]); ma10 = np.mean(c[-10:]); ma20 = np.mean(c[-20:])
    ma60 = np.mean(c[-60:]) if len(c)>=60 else None
    print(f'\n--- MA alignment ---')
    print(f'  MA5:{ma5:.2f} MA10:{ma10:.2f} MA20:{ma20:.2f} MA60:{ma60:.2f}' if ma60 else f'  MA5:{ma5:.2f} MA10:{ma10:.2f} MA20:{ma20:.2f}')
    aligns = []
    if latest_c > ma5: aligns.append('c>MA5')
    if ma5 > ma10: aligns.append('MA5>MA10')
    if ma10 > ma20: aligns.append('MA10>MA20')
    if ma60 and ma20 > ma60: aligns.append('MA20>MA60')
    if len(aligns) == 4: print(f'  >>> PERFECT BULL alignment (4/4)')
    elif len(aligns) >= 3: print(f'  >>> Strong bull alignment ({len(aligns)}/4): {aligns}')
    elif len(aligns) >= 2: print(f'  >> Mixed alignment ({len(aligns)}/4): {aligns}')
    else: print(f'  > Weak/Disturbed alignment ({len(aligns)}/4)')

    # MA squeeze/expansion
    ma_spread = (ma5 - ma20) / ma20 * 100
    ma10_20_spread = (ma10 - ma20) / ma20 * 100
    print(f'  MA5-MA20 spread: {ma_spread:+.1f}%')
    print(f'  MA10-MA20 spread: {ma10_20_spread:+.1f}%')

    # RSI
    d = np.diff(c[-7:]); gg = np.sum(d[d>0]); ll = -np.sum(d[d<0])
    rsi6 = 100-100/(1+gg/ll) if ll>0 else 100
    d14 = np.diff(c[-15:]); gg14 = np.sum(d14[d14>0]); ll14 = -np.sum(d14[d14<0])
    rsi14 = 100-100/(1+gg14/ll14) if ll14>0 else 100
    print(f'\n--- RSI ---')
    print(f'  RSI6:{rsi6:.1f} RSI14:{rsi14:.1f}')
    if rsi6 > 90: print(f'  >>> EXTREME overbought (RSI6>90)')
    elif rsi6 > 80: print(f'  >> Overbought (RSI6>80)')
    elif rsi6 > 70: print(f'  > Mild overbought')
    elif rsi6 < 30: print(f'  >>> OVERSOLD')
    elif rsi6 < 40: print(f'  > Cooling (RSI6<40)')
    else: print(f'  > Neutral')

    # Volume analysis
    vol5 = np.mean(v[-5:]); vol10 = np.mean(v[-10:]); vol20 = np.mean(v[-20:])
    vol_today = v[-1]
    vol_vs_5 = vol_today / vol5; vol_vs_20 = vol_today / vol20
    vol_trend = vol5 / vol10  # >1 = expanding, <1 = contracting
    print(f'\n--- Volume ---')
    print(f'  Today vol vs MA5: {vol_vs_5:.2f}x | vs MA20: {vol_vs_20:.2f}x')
    print(f'  Vol trend (5d/10d): {vol_trend:.2f}x', end='')
    if vol_trend > 1.2: print(' (EXPANDING)')
    elif vol_trend < 0.8: print(' (CONTRACTING)')
    else: print(' (stable)')

    # Price returns at different windows
    r3 = (c[-1]-c[-4])/c[-4]*100 if len(c)>=4 else None
    r5 = (c[-1]-c[-6])/c[-6]*100 if len(c)>=6 else None
    r10 = (c[-1]-c[-11])/c[-11]*100 if len(c)>=11 else None
    r20 = (c[-1]-c[-21])/c[-21]*100 if len(c)>=21 else None
    print(f'\n--- Price momentum ---')
    print(f'  r3:{r3:+.1f}% r5:{r5:+.1f}% r10:{r10:+.1f}% r20:{r20:+.1f}%')
    # acceleration
    if r3 and r5:
        accel = r3 - r5
        print(f'  Short-term accel (r3-r5): {accel:+.1f}%', end='')
        if accel > 3: print(' (ACCELERATING)')
        elif accel < -3: print(' (DECELERATING)')
        else: print(' (steady)')

    # Bollinger
    bb_mid = ma20; bb_std = np.std(c[-20:])
    bb_w = 4*bb_std/bb_mid*100  # bandwidth
    bb_pct = (latest_c - (bb_mid-2*bb_std)) / (4*bb_std) * 100
    print(f'\n--- Bollinger ---')
    print(f'  Bandwidth: {bb_w:.1f}% | Position: {bb_pct:.1f}%')
    if bb_pct > 100: print(f'  >>> ABOVE upper band (extreme extension)')
    elif bb_pct > 90: print(f'  >> Near upper band')
    elif bb_pct < 0: print(f'  >>> BELOW lower band')
    elif bb_pct < 10: print(f'  >> Near lower band (oversold)')
    else: print(f'  > Inside bands')

    # Support levels
    print(f'\n--- Key levels ---')
    print(f'  Support: MA20={ma20:.2f} | MA10={ma10:.2f}')
    # recent swing low (last 20 days)
    sw_low = min(l[-20:]); sw_high = max(h[-20:])
    print(f'  20d Range: {sw_low:.2f} - {sw_high:.2f} ({((sw_high-sw_low)/sw_low*100):.1f}%)')
    fib_382 = sw_high - (sw_high-sw_low)*0.382
    fib_500 = sw_high - (sw_high-sw_low)*0.5
    fib_618 = sw_high - (sw_high-sw_low)*0.618
    print(f'  Fib retrace (from high): 38.2%={fib_382:.2f} 50%={fib_500:.2f} 61.8%={fib_618:.2f}')
    if latest_c < fib_382: print(f'  >>> Price below 38.2% retrace (deep pullback)')
    elif latest_c < fib_500: print(f'  >> Below 50% retrace')

    # Consecutive up/down days
    up_days = 0; down_days = 0
    for i in range(len(c)-1, max(len(c)-8,-1), -1):
        if c[i] > c[i-1]: up_days += 1
        else: break
    for i in range(len(c)-1, max(len(c)-8,-1), -1):
        if c[i] < c[i-1]: down_days += 1
        else: break
    print(f'\n--- Streak ---')
    if up_days >= 3: print(f'  >>> {up_days} consecutive UP days (strong momentum)')
    elif down_days >= 3: print(f'  >>> {down_days} consecutive DOWN days (weak)')
    else: print(f'  Up streak:{up_days} Down streak:{down_days} (choppy)')

    # VERDICT
    print(f'\n--- VERDICT ---')
    signals = []
    # bullish signals
    if ma5 > ma10 > ma20: signals.append('+MA多头排列')
    else: signals.append('-MA紊乱')
    if rsi6 < 60: signals.append('+RSI冷却充分')
    elif rsi6 > 85: signals.append('-RSI严重过热')
    elif rsi6 > 70: signals.append('~RSI偏热')
    else: signals.append('~RSI中性')
    if vol_trend > 1.1: signals.append('+放量')
    elif vol_trend < 0.85: signals.append('-缩量')
    if r3 and r5 and (r3-r5) > 2: signals.append('+短期加速')
    elif r3 and r5 and (r3-r5) < -2: signals.append('-短期减速')
    if bb_pct > 100: signals.append('-突破布林上轨')
    elif bb_pct < 5: signals.append('+触及布林下轨')
    if up_days >= 4: signals.append('-连涨赶顶')
    elif down_days >= 3: signals.append('~连跌企稳中')
    if latest_c > ma20: signals.append('+站上MA20')

    score = sum(1 for s in signals if s.startswith('+')) - sum(1 for s in signals if s.startswith('-'))
    print(f'  Signals: {signals}')
    print(f'  Score: {score}')
    if score >= 3: print(f'  >>> BULLISH - good add candidate')
    elif score >= 1: print(f'  >> Mildly bullish - add cautiously')
    elif score >= -1: print(f'  > Neutral - hold, dont add')
    else: print(f'  >>> BEARISH - do not add')

    print(); print()
