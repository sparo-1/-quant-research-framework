"""Sprint position diagnosis"""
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
    ('300623','jiejie',1200,42.879,'Elec','T1'),
    ('300759','kanglong',1000,26.678,'Pharma','A3'),
]

codes = [h[0] for h in holdings]
print('Loading...')
data = download_daily_batch(codes)
print(f'Loaded {len(data)} stocks\n')

print(f"{'Code':<8} {'Close':>8} {'Cost':>8} {'PnL%':>7} {'MktVal':>10} {'MA20':>8} {'MA20%':>7} {'RSI6':>6} {'r5%':>7} {'r10%':>7} {'BB%':>6}")
print("-"*95)

for code, name, sh, cost, ind, layer in holdings:
    if code not in data:
        print(f'{code}: NO DATA')
        continue
    df = data[code].sort_index().tail(60)
    c = df['close'].values; v = df['volume'].values
    latest = c[-1]
    pnl = (latest-cost)/cost*100
    mkt = latest*sh
    ma20 = np.mean(c[-20:])
    ma20_pct = (latest-ma20)/ma20*100
    d = np.diff(c[-7:])
    g = np.sum(d[d>0]); l = -np.sum(d[d<0])
    rsi = 100-100/(1+g/l) if l>0 else 100
    r5 = (c[-1]-c[-6])/c[-6]*100 if len(c)>=6 else 0
    r10 = (c[-1]-c[-11])/c[-11]*100 if len(c)>=11 else 0
    bb_std = np.std(c[-20:])
    bb_upper = ma20+2*bb_std; bb_lower = ma20-2*bb_std
    bb_pct = (latest-bb_lower)/(bb_upper-bb_lower)*100 if bb_upper>bb_lower else 50
    print(f'{code:<8} {latest:>8.2f} {cost:>8.3f} {pnl:>+6.1f}% {mkt:>10,.0f} {ma20:>8.2f} {ma20_pct:>+6.1f}% {rsi:>5.1f} {r5:>+6.1f}% {r10:>+6.1f}% {bb_pct:>5.1f}%')

print()
total_mkt=0; total_cost=0; win=0; lose=0
for code,name,sh,cost,ind,layer in holdings:
    if code in data:
        p=float(data[code].sort_index().tail(1)['close'].values[0])
        total_mkt+=p*sh; total_cost+=cost*sh
        if p>cost: win+=1
        else: lose+=1
print(f'Mkt: {total_mkt:,.0f} | Cost: {total_cost:,.0f} | PnL: {(total_mkt-total_cost)/total_cost*100:+.1f}%')
print(f'Win: {win} | Lose: {lose}')
