#!/usr/bin/env python3
"""Build DSM lookup table from backtest results"""
import pandas as pd, numpy as np, json

trades = pd.read_csv('C:/Users/98366/Desktop/stock-selector/output/factory_v3_trades_diffstop.csv')
sells = trades[trades['action']=='SELL'].copy()
buys = trades[trades['action']=='BUY'].copy()

def get_entry(sell_row):
    code = str(sell_row['code'])
    cb = buys[(buys['code'].astype(str)==code) & (buys['date']<sell_row['date'])]
    if len(cb)==0: return None,None
    b = cb.iloc[-1]
    return (bool(b['is_slow_burn']), str(b['reason']).split('_')[0])

sells[['is_slow','entry_stage']] = sells.apply(lambda r: pd.Series(get_entry(r)), axis=1)

F_STATES = ['WARNING','IGNITION','ACTIVE','EXPLOSION']
P_THRESHOLDS = [0, 60, 120, 180, 360, 540]
P_NAMES = ['Seed','Sprout','Growth','Winner','Trust','Legend']
baseline = (sells['hold_days']>=540).mean()

dsm = {}
for fs in F_STATES:
    dsm[fs] = {}
    for lo, name in zip(P_THRESHOLDS, P_NAMES):
        mask = (sells['entry_stage']==fs) & (sells['hold_days']>=lo)
        n = mask.sum()
        if n >= 3:
            subset = sells[mask]
            p_leg = (mask & (sells['hold_days']>=540)).sum()/n
            dsm[fs][name] = {
                'n': int(n),
                'win_rate': round(float((subset['return']>0).mean()), 3),
                'mean_ret': round(float(subset['return'].mean()), 3),
                'super_rate': round(float((subset['return']>=1.0).mean()), 3),
                'p_legend': round(float(p_leg), 3),
                'hs_rate': round(float((subset['reason']=='HARD_STOP').mean()), 3),
                'fd_rate': round(float((subset['reason'].str.contains('FACTORY')).mean()), 3),
            }

with open('C:/Users/98366/Desktop/stock-selector/src/dsm_table.py', 'w', encoding='utf-8') as f:
    f.write('# Auto-generated DSM lookup table\n')
    f.write(f'# Baseline P(Legend) = {baseline:.3f}\n')
    f.write(f'# Generated: 2026-06-12\n\n')
    f.write('DSM_TABLE = ')
    json.dump(dsm, f, indent=2, ensure_ascii=False)
    f.write('\n\n')
    f.write('def get_p_legend(factory_stage, position_stage):\n')
    f.write('    return DSM_TABLE.get(factory_stage, {}).get(position_stage, {}).get("p_legend", None)\n')
    f.write('\n')
    f.write('def get_dsm_stats(factory_stage, position_stage):\n')
    f.write('    return DSM_TABLE.get(factory_stage, {}).get(position_stage, {})\n')

print('DSM table saved.')
print(f'States: {sum(len(v) for v in dsm.values())}')
for fs in F_STATES:
    print(f'  {fs}: {list(dsm[fs].keys())}')
print(f'Baseline P(Legend) = {baseline:.1%}')
