#!/usr/bin/env python3
"""v2 回测全链路验证"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd, numpy as np
from datetime import date

trades = pd.read_csv('output/factory_v2_trades.csv')
equity = pd.read_csv('output/factory_v2_equity.csv')
sells = trades[trades['action']=='SELL'].copy()
buys = trades[trades['action']=='BUY'].copy()

print('=' * 70)
print('V2 回测全链路验证')
print('=' * 70)

# ═══════════════════════════════════════════
# 1. 按持有周期分档
# ═══════════════════════════════════════════
print('\n1. 持有周期 vs 收益')
bins = [(0,60,'<60d'),(60,120,'60-120d'),(120,180,'120-180d'),(180,270,'180-270d'),(270,360,'270-360d'),(360,540,'360-540d'),(540,9999,'>540d')]
for lo,hi,label in bins:
    s = sells[(sells['hold_days']>=lo)&(sells['hold_days']<hi)]
    if len(s)==0: continue
    avg_ret = s['return'].mean()*100
    win_rate = (s['return']>0).mean()*100
    bar = '|'*int(abs(avg_ret)/2)
    print(f'  {label:<12s} n={len(s):>4,d} avg_ret={avg_ret:>+6.1f}% win={win_rate:.0f}% {bar}')

# ═══════════════════════════════════════════
# 2. 按工厂信号类型分档
# ═══════════════════════════════════════════
print('\n2. 按买入时工厂阶段')
for stage in ['EXPLOSION','IGNITION','ACTIVE','WARNING']:
    stage_buys = buys[buys['reason'].str.contains(stage)]
    stage_sells = sells[sells.index.isin([i for i, r in sells.iterrows() if any(b['code']==r['code'] and abs(pd.Timestamp(b['date'])-pd.Timestamp(r['date'])).days<600 for _, b in stage_buys.iterrows())])]
    # Simpler: use direct join on code+date
    stage_codes = set(stage_buys['code'])
    ss = sells[sells['code'].isin(stage_codes)]
    if len(ss)==0: continue
    print(f'  {stage:<12s} buys={len(stage_buys):>4,d} sells={len(ss):>4,d} avg_ret={ss[\"return\"].mean()*100:>+6.1f}% win={(ss[\"return\"]>0).mean()*100:.0f}%')

# ═══════════════════════════════════════════
# 3. 按是否受精卵/重复冠军
# ═══════════════════════════════════════════
PRIORITY = {'601012','002460','300014','600760','603799','300017','300601','300274','300308','300059','002261','002466','300033','000977','300347','300604','600460','002463','002371','601127','002821','300122','300661','600171'}
sells['is_priority'] = sells['code'].isin(PRIORITY)
print('\n3. 受精卵/重复冠军 vs 普通')
for label, group in [('受精卵/冠军', sells[sells['is_priority']]), ('普通', sells[~sells['is_priority']])]:
    print(f'  {label:<14s} n={len(group):>4,d} avg_ret={group[\"return\"].mean()*100:>+6.1f}% win={(group[\"return\"]>0).mean()*100:.0f}% avg_hold={group[\"hold_days\"].mean():.0f}d')

# ═══════════════════════════════════════════
# 4. 按年分解
# ═══════════════════════════════════════════
print('\n4. 按年分解')
for y in range(2013,2027):
    ys = sells[pd.to_datetime(sells['date']).dt.year==y]
    if len(ys)==0: continue
    priority_s = ys[ys['is_priority']]
    print(f'  {y}: n={len(ys):>4,d} avg_ret={ys[\"return\"].mean()*100:>+6.1f}% win={(ys[\"return\"]>0).mean()*100:.0f}% priority_ret={priority_s[\"return\"].mean()*100:>+6.1f}%')

# ═══════════════════════════════════════════
# 5. 假信号分析: WARNING买入但最终盈利的
# ═══════════════════════════════════════════
print('\n5. WARNING阶段买入的卖出结果')
warn_buys = buys[buys['reason'].str.contains('WARNING')]
warn_codes = set(warn_buys['code'])
ws = sells[sells['code'].isin(warn_codes)]
if len(ws) > 0:
    print(f'   WARNING买入: {len(warn_buys)}笔, 卖出: {len(ws)}笔')
    print(f'   avg_ret={ws[\"return\"].mean()*100:+.1f}% win={(ws[\"return\"]>0).mean()*100:.0f}% avg_hold={ws[\"hold_days\"].mean():.0f}d')
    # Check: did any "false WARNING" become big winners?
    big_winners = ws[ws['return'] > 0.5]
    print(f'   >50%收益: {len(big_winners)}笔')
    for _, r in big_winners.iterrows():
        print(f'     {r[\"date\"][:10]} {r[\"code\"]} ret={r[\"return\"]*100:+.0f}% hold={r[\"hold_days\"]:.0f}d')

# ═══════════════════════════════════════════
# 6. 单工厂贡献 (按行业)
# ═══════════════════════════════════════════
print('\n6. 按行业贡献')
for ind, group in sells.groupby('ind'):
    if len(group) < 5: continue
    total_ret = group['return'].sum()
    print(f'  {ind:<12s} n={len(group):>4,d} sum_ret={total_ret*100:>+7.0f}% avg={group[\"return\"].mean()*100:>+6.1f}%')

# ═══════════════════════════════════════════
# 7. Monte Carlo 洗牌: 打乱卖出顺序
# ═══════════════════════════════════════════
print('\n7. Monte Carlo 洗牌 (100次, 打乱卖出顺序)')
np.random.seed(42)
returns = sells['return'].values
hold_days = sells['hold_days'].values
n_sells = len(returns)
original_geometric = np.prod(1 + returns * 0.1)  # ~10% position weight

shuffle_results = []
for _ in range(100):
    idx = np.random.permutation(n_sells)
    shuffled_ret = returns[idx]
    shuffled_hold = hold_days[idx]
    # Geometric return assuming equal weight per trade
    geo = np.prod(1 + shuffled_ret * 0.08)  # 8% avg position weight
    shuffle_results.append((geo - 1) * 100)

shuffle_results = np.array(shuffle_results)
print(f'  Original (ordered):   +{original_geometric*100:.0f}% (geometric, 10% weight)')
print(f'  Shuffle mean:         {shuffle_results.mean():.0f}%')
print(f'  Shuffle std:          {shuffle_results.std():.0f}%')
print(f'  Shuffle P10-P90:      {np.percentile(shuffle_results,10):.0f}% - {np.percentile(shuffle_results,90):.0f}%')
print(f'  Shuffle min-max:      {shuffle_results.min():.0f}% - {shuffle_results.max():.0f}%')
print(f'  Conclusion:           {\"收益来自持有周期, 非顺序依赖\" if shuffle_results.mean() > original_geometric*100*0.5 else \"收益部分依赖信号顺序\"}')

# ═══════════════════════════════════════════
# 8. 前四年 (2013-2016) 贡献
# ═══════════════════════════════════════════
print('\n8. 前四年 (2013-2016) 交易贡献')
early = sells[pd.to_datetime(sells['date']).dt.year <= 2016]
late = sells[pd.to_datetime(sells['date']).dt.year >= 2017]
print(f'  2013-2016: n={len(early)} avg_ret={early[\"return\"].mean()*100:+.1f}% sum_ret={early[\"return\"].sum()*100:+.0f}%')
print(f'  2017-2026: n={len(late)} avg_ret={late[\"return\"].mean()*100:+.1f}% sum_ret={late[\"return\"].sum()*100:+.0f}%')
print(f'  早期亏损被后期覆盖: {\"是\" if abs(early[\"return\"].sum()) < late[\"return\"].sum() else \"否\"}')

# ═══════════════════════════════════════════
# 9. 换手分析
# ═══════════════════════════════════════════
print('\n9. 换手分析')
eq2 = equity.copy()
eq2['year'] = pd.to_datetime(eq2['date']).dt.year
for y in range(2013,2027):
    ye = eq2[eq2['year']==y]
    if len(ye)<10: continue
    yb = buys[pd.to_datetime(buys['date']).dt.year==y]
    ys = sells[pd.to_datetime(sells['date']).dt.year==y]
    avg_pos = ye['positions'].mean()
    turnover = (len(yb)+len(ys))/2 / max(avg_pos, 1) if avg_pos>0 else 0
    print(f'  {y}: avg_pos={avg_pos:.1f} buys={len(yb):>3,d} sells={len(ys):>3,d} turnover={turnover:.1f}x/yr')

print('\n' + '=' * 70)
print('验证完成')
print('=' * 70)
