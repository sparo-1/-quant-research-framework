#!/usr/bin/env python3
"""
全A五层扫描 — 5000+只全市场, Vibe数据层扩展
高效方案: Sina实时行情批量过滤 → Vibe K线深度分析 → 三层Gate判定
"""
import sys, os, io, json, time, requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np
from datetime import timedelta

DAILY_DIR = Path("data/daily")
DATA_DIR = Path("data")
MIN_AMOUNT = 50_000_000; MIN_PRICE = 5.0; MAX_PRICE = 500.0

PRIORITY_CODES = {
    '601012','002460','300014','600760','603799','300017','300601',
    '300274','300308','300059','002261','002466','300033','000977',
    '300347','300604','600460','002463','002371','601127',
    '002821','300122','300661','600171',
}
STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}

# ── Step 1: 全A实时行情 (Sina批量) ──
def fetch_all_realtime():
    """拉取全A股实时行情，返回有数据的股票列表"""
    # 生成所有可能的A股代码
    codes = set()
    for pf in ['000','001','002','003','300','301','600','601','603','605','688']:
        for i in range(0, 1000):
            codes.add(f'{pf}{i:03d}')

    results = {}
    batch_size = 80
    code_list = sorted(codes)
    total_batches = len(code_list) // batch_size + 1

    for bi in range(0, len(code_list), batch_size):
        batch = code_list[bi:bi+batch_size]
        # 构建Sina查询列表
        sina_codes = []
        for c in batch:
            if c[0]=='6': sina_codes.append(f'sh{c}')
            elif c[0] in '03': sina_codes.append(f'sz{c}')
            else: sina_codes.append(f'sz{c}')

        try:
            url = 'https://hq.sinajs.cn/list=' + ','.join(sina_codes)
            resp = requests.get(url, headers={'Referer':'https://finance.sina.com.cn'}, timeout=20)
            resp.encoding = 'gbk'
            for line in resp.text.strip().split('\n'):
                if '=' not in line or len(line) < 20: continue
                try:
                    prefix = line.split('=')[0].split('_')[-1]
                    data = line.split('"')[1] if '"' in line else ''
                    parts = data.split(',')
                    if len(parts) < 10: continue
                    name = parts[0]
                    prev_close = float(parts[2]) if parts[2] else 0
                    price = float(parts[3]) if parts[3] else 0
                    high = float(parts[4]) if parts[4] else 0
                    low = float(parts[5]) if parts[5] else 0
                    vol = float(parts[8]) if len(parts) > 8 and parts[8] else 0
                    amt = float(parts[9]) if len(parts) > 9 and parts[9] else 0
                    code = prefix[2:] if len(prefix) > 2 else prefix
                    if price <= 0 or prev_close <= 0: continue
                    if 'ST' in name or '退' in name: continue
                    if amt < MIN_AMOUNT or price < MIN_PRICE or price > MAX_PRICE: continue
                    chg = price / prev_close - 1
                    amp = (high - low) / prev_close if prev_close > 0 else 0
                    if amp < 0.005 and abs(chg) > 0.09: continue  # 一字板
                    results[code] = {
                        'code': code, 'name': name, 'price': price,
                        'prev_close': prev_close, 'chg': chg,
                        'high': high, 'low': low, 'amp': amp,
                        'vol': vol, 'amount': amt,
                        'market': '科创' if code.startswith('688') else ('创业板' if code.startswith('30') else ('上海' if code.startswith('6') else '深圳')),
                    }
                except (ValueError, IndexError):
                    continue
        except Exception:
            continue
        time.sleep(0.15)

    return results

# ── Step 2: K线深度分析 (现有DB + Vibe fallback) ──
def load_stock_data(code):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
            cols = ["close"]
            for c in ['volume','high']:
                if c in df.columns: cols.append(c)
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]

try:
    from experiments.sprint_overlay.data_vibe import VibeDataSource
    vibe = VibeDataSource()
    VIBE_OK = vibe.available
except:
    VIBE_OK = False

def get_kline(code, today, cache):
    if code in cache: return cache[code]
    df = load_stock_data(code)
    if df is None and VIBE_OK:
        start = (today - timedelta(days=200)).strftime("%Y-%m-%d")
        end = today.strftime("%Y-%m-%d")
        df = vibe.get_daily(code, start, end)
    if df is not None:
        cache[code] = df
    return df

def calc_momentum(code, today, cache):
    """从K线计算r5/r10/MA20/量比"""
    df = get_kline(code, today, cache)
    if df is None or len(df) < 20: return None
    hist = df[df.index <= today]
    close = hist['close']
    tc = float(close.iloc[-1])
    prev = float(close.iloc[-2]) if len(close) >= 2 else tc
    r5 = (tc / float(close.iloc[-min(6, len(close))]) - 1) if len(close) >= 6 else 0
    r10 = (tc / float(close.iloc[-min(11, len(close))]) - 1) if len(close) >= 11 else 0
    r30 = (tc / float(close.iloc[-min(31, len(close))]) - 1) if len(close) >= 31 else 0
    ma20 = float(close.rolling(20).mean().iloc[-1])
    vol = hist['volume']
    v5 = float(vol.tail(5).mean()) if len(vol) >= 5 else 0
    v20 = float(vol.tail(20).mean()) if len(vol) >= 20 else 0
    vol_ratio = v5 / v20 if v20 > 0 else 1
    hit_20d_high = False
    if 'high' in hist.columns:
        high20 = float(hist['high'].iloc[-20:].max())
        hit_20d_high = (tc >= high20 * 0.99)
    return {'r5':r5,'r10':r10,'r30':r30,'ma20_dist':tc/ma20-1,
            'vol_ratio':vol_ratio,'hit_20d_high':hit_20d_high,
            'above_ma20':tc>ma20}

def main():
    print("=" * 95)
    print("  全A五层扫描: Sina实时 → Vibe K线 → 三层Gate")
    print("=" * 95)

    # ── Step 1: 全A实时行情 ──
    print("\n  [1/3] 拉取全A实时行情...")
    rt = fetch_all_realtime()
    print(f"  有效股票: {len(rt)}只")
    if len(rt) < 500:
        print(f"  ⚠️ 数量异常少({len(rt)})，请检查网络")

    # ── Step 2: 快速过滤(Acceleration初筛) ──
    print("\n  [2/3] 初筛(成交量+振幅+涨跌)...")
    candidates = []
    for code, r in rt.items():
        # 硬过滤
        if r['amount'] < MIN_AMOUNT: continue
        if r['amp'] < 0.03: continue  # 振幅太小=没活力
        # 弹性预判: 今日涨>3% or 振幅>8%
        if r['chg'] < 0.03 and r['amp'] < 0.08: continue
        candidates.append(r)

    # 按成交额排序取Top300做深度分析(控制Vibe API调用量)
    candidates.sort(key=lambda x: x['amount'], reverse=True)
    deep_pool = candidates[:300]
    print(f"  初筛通过: {len(candidates)}只 → 深度分析Top300")

    # ── Step 3: 深度分析(三层Gate) ──
    print("\n  [3/3] 深度分析(K线动量+三层Gate)...")
    today = pd.Timestamp.now()

    # 加载WINNER数据
    lc = pd.read_parquet(DATA_DIR / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)
    recent_w = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
    recent_w = recent_w[(pd.Timestamp(today) - recent_w.index).days >= 14]
    recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
    winner_set = set(recent_w['code'].unique())

    # 加载Factory数据
    sig_path = DATA_DIR.parent / "output" / "factory_signals.parquet"
    signals_df = pd.read_parquet(sig_path) if sig_path.exists() else None
    prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")
    try:
        from src.data_fetcher import get_industry_mapping
        im = get_industry_mapping()
    except:
        im = {}

    kline_cache = {}
    scored = []

    for r in deep_pool:
        code = r['code']
        m = calc_momentum(code, today, kline_cache)
        if m is None: continue

        # Layer 1: WINNER
        is_winner = code in winner_set
        # Layer 2: Factory
        ind = im.get(code, "?")
        fs = "?"
        if signals_df is not None:
            row = signals_df[(signals_df["ind"] == ind) & (signals_df["month"] == prev_month)]
            fs = str(row.iloc[0]["signal_stage"]) if len(row) > 0 else "?"
        has_factory = fs in ('EXPLOSION','ACTIVE','IGNITION','WARNING')
        f_bonus = STAGE_WEIGHTS.get(fs, 0) * 30 if has_factory else 0
        # Layer 3: Acceleration
        accel = 0
        if m['r5'] > 0.15: accel += 1
        if m['r10'] > 0.20: accel += 1
        if m['vol_ratio'] > 2.0: accel += 1
        if m['hit_20d_high'] and r['chg'] > 0.03: accel += 1
        is_accel = accel > 0

        # Tier
        if is_winner and has_factory and is_accel: tier = 'S'
        elif is_winner and has_factory: tier = 'A'
        elif is_winner and is_accel: tier = 'B'
        elif has_factory and is_accel: tier = 'C'
        elif is_accel: tier = 'D'
        else: continue

        # Score
        score = m['r5']*3*30 + m['r10']*2*20
        score += (m['vol_ratio']-1)*1.5*10 if m['vol_ratio']>1 else 0
        score += 5 if m['above_ma20'] else -10
        score += r['chg'] * 50
        score += 5 if 0.05<=r['amp']<=0.12 else (3 if r['amp']>0.12 else 0)
        score += 15 if r['chg']>=0.095 else (5 if r['chg']>=0.05 else 0)
        score += 8 if r['amount']>5e8 else (5 if r['amount']>2e8 else (3 if r['amount']>1e8 else 0))
        if code.startswith('688') or code.startswith('30'): score += 5
        score += f_bonus
        if code in PRIORITY_CODES: score += 15

        scored.append({**r, **m, 'tier':tier, 'score':round(score,1),
                       'ind':ind, 'factory':fs, 'accel_flags':accel,
                       'is_winner':is_winner})

    scored.sort(key=lambda x: (0 if x['tier']=='S' else 1 if x['tier']=='A' else 2 if x['tier']=='B' else 3, -x['score']))

    # ── 输出 ──
    counts = {'S':sum(1 for s in scored if s['tier']=='S'),
              'A':sum(1 for s in scored if s['tier']=='A'),
              'B':sum(1 for s in scored if s['tier']=='B'),
              'C':sum(1 for s in scored if s['tier']=='C'),
              'D':sum(1 for s in scored if s['tier']=='D')}

    print(f"\n  全市场: {len(rt)}只 | 深度分析: {len(scored)}只")
    print(f"  S(全过)={counts['S']} A(W+F)={counts['A']} B(W+A)={counts['B']} C(F+A)={counts['C']} D(纯A)={counts['D']}")

    print(f"\n  {'Rank':<5} {'T':<3} {'Code':<10} {'Name':<10} {'Score':>7} {'r5':>7} {'r10':>7} {'MA20':>7} {'Vol':>6} {'Chg':>7} {'Amt亿':>7} {'Ind':<8} {'Fty':<8}")
    print(f"  {'─'*105}")

    for i, s in enumerate(scored[:30]):
        t = 'S' if s['tier']=='S' else 'A' if s['tier']=='A' else 'B' if s['tier']=='B' else 'C' if s['tier']=='C' else 'D'
        print(f"  {i+1:<5} {t:<3} {s['code']:<10} {s['name']:<10} {s['score']:>7.1f} {s['r5']:>+6.1%} {s['r10']:>+6.1%} {s['ma20_dist']:>+6.1%} {s['vol_ratio']:>5.1f} {s['chg']:>+6.2%} {s['amount']/1e8:>7.2f} {s['ind']:<8} {s['factory']:<8}")

    # Sprint持仓
    print(f"\n  {'─'*105}")
    print(f"  当前Sprint持仓:")
    holdings = {'002371':'北方华创','603688':'石英股份','603259':'药明康德','688041':'海光信息','600030':'中信证券'}
    for code, name in holdings.items():
        if code in rt:
            found = [s for s in scored if s['code']==code]
            if found:
                s = found[0]
                print(f"  {code} {name}: Tier={s['tier']} Rank={scored.index(s)+1}/{len(scored)} Score={s['score']}")
            else:
                print(f"  {code} {name}: 被Gate过滤(不在候选池)")

    print()

if __name__ == "__main__":
    main()
