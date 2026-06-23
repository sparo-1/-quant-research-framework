#!/usr/bin/env python3
"""
Overlay验证: 扩展Universe Top15 vs 原Sprint Top15 → forward收益对比
+ 太辰光高分归因
"""
import sys, os, io, json, time, requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import pandas as pd, numpy as np

DAILY_DIR = Path("data/daily")
CACHE_DIR = Path("data/sprint_overlay")
MIN_VOLUME_AMOUNT = 50_000_000
MIN_PRICE = 5.0
MAX_PRICE = 500.0

SCORING = {'r5_weight': 3.0, 'r10_weight': 2.0, 'vol_weight': 1.5, 'trend_weight': 1.5, 'fresh_weight': 1.0}

def load_stock_data(code):
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]); df.set_index("date", inplace=True)
            if "close" not in df.columns: continue
            cols = ["close"]
            if "volume" in df.columns: cols.append("volume")
            if "high" in df.columns: cols.append("high")
            if "low" in df.columns: cols.append("low")
            parts.append(df[cols].copy())
    if not parts: return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]

def fetch_daily_kline(code, days=120):
    cache_file = CACHE_DIR / f"{code}_kline.parquet"
    if cache_file.exists():
        try:
            df = pd.read_parquet(cache_file)
            if (pd.Timestamp.now() - pd.Timestamp(df.index.max())).days <= 1:
                return df
        except: pass
    if code.startswith('6'): symbol = f"sh{code}"
    elif code.startswith('0') or code.startswith('3'): symbol = f"sz{code}"
    elif code.startswith('8') or code.startswith('4'): symbol = f"bj{code}"
    else: symbol = f"sz{code}"
    try:
        url = f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={days}"
        resp = requests.get(url, timeout=10)
        data = json.loads(resp.text)
        if not data or len(data) < 5: return None
        records = [{'date': d['day'], 'open': float(d['open']), 'high': float(d['high']),
                     'low': float(d['low']), 'close': float(d['close']), 'volume': float(d['volume'])} for d in data]
        df = pd.DataFrame(records); df['date'] = pd.to_datetime(df['date']); df.set_index('date', inplace=True)
        df.sort_index(inplace=True)
        df.to_parquet(cache_file)
        return df
    except: return None

def compute_overlay_score_components(code, today, kline_cache):
    """返回分项得分, 用于归因"""
    kline = fetch_daily_kline(code, days=120)
    if kline is None or len(kline) < 20: return None
    kline_cache[code] = kline
    hist = kline[kline.index <= today]
    if len(hist) < 20: return None

    close = hist['close']
    tc = float(close.iloc[-1])
    r5 = (tc / float(close.iloc[-min(6, len(close))]) - 1) if len(close) >= 6 else 0
    r10 = (tc / float(close.iloc[-min(11, len(close))]) - 1) if len(close) >= 11 else 0
    r30 = (tc / float(close.iloc[-min(31, len(close))]) - 1) if len(close) >= 31 else 0
    ma20 = float(close.rolling(20).mean().iloc[-1])
    above_ma20 = tc > ma20

    vol = hist['volume']
    v5 = float(vol.tail(5).mean()) if len(vol) >= 5 else 0
    v20 = float(vol.tail(20).mean()) if len(vol) >= 20 else 0
    vol_ratio = v5 / v20 if v20 > 0 else 1

    # 今日行情 (从已有日线数据取)
    today_chg = (tc / float(close.iloc[-2]) - 1) if len(close) >= 2 else 0
    amp = (float(hist['high'].iloc[-1]) - float(hist['low'].iloc[-1])) / float(close.iloc[-2]) if len(close) >= 2 else 0

    amount = float(vol.iloc[-1]) * tc if len(vol) > 0 else 0

    components = {
        'r5_score': r5 * SCORING['r5_weight'] * 30,
        'r10_score': r10 * SCORING['r10_weight'] * 20,
        'vol_score': (vol_ratio - 1) * SCORING['vol_weight'] * 10 if vol_ratio > 1 else 0,
        'ma_score': 5 if above_ma20 else -10,
        'chg_score': today_chg * 50,
        'amp_score': 5 if 0.05 <= amp <= 0.12 else (3 if amp > 0.12 else 0),
        'limit_up_bonus': 15 if today_chg >= 0.095 else (5 if today_chg >= 0.05 else 0),
        'amount_score': 8 if amount > 5e8 else (5 if amount > 2e8 else (3 if amount > 1e8 else 0)),
        '20cm_bonus': 5 if (code.startswith('688') or code.startswith('30')) else 0,
        'r5': r5, 'r10': r10, 'r30': r30, 'vol_ratio': vol_ratio,
        'above_ma20': above_ma20, 'today_chg': today_chg, 'amp': amp, 'amount': amount,
    }
    components['total'] = sum(v for k, v in components.items() if k.endswith('_score') or k.endswith('_bonus'))
    return components

def forward_return(code, entry_date, n_days, kline_cache):
    df = kline_cache.get(code)
    if df is None: return None
    if entry_date not in df.index: return None
    entry_close = float(df.loc[entry_date, 'close'])
    future = df[df.index > entry_date]
    if len(future) < n_days: return None
    return float(future['close'].iloc[n_days-1]) / entry_close - 1

def main():
    print("=" * 90)
    print("  OVERLAY 验证: 扩展Universe vs 原Sprint → Forward收益 + 太辰光归因")
    print("=" * 90)

    # ── 获取全A代码 ──
    all_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit(): all_codes.add(code)
    # 补充: 创业板301xxx + 科创板688xxx via Sina
    extra_codes = set()
    for i in range(0, 1000):
        extra_codes.add(f"301{i:03d}")
    print(f"  现有DB: {len(all_codes)}只 | 补充301xxx: {len(extra_codes)}只")

    # ── 获取交易日期 ──
    sample = load_stock_data('000001')
    trading_days = sorted([d for d in sample.index if pd.Timestamp('2026-06-01') <= d <= pd.Timestamp('2026-06-17')])

    # ── 原Sprint scanner逻辑 ──
    lc = pd.read_parquet(Path("data") / "winner_lifecycle.parquet")
    lc.index = pd.to_datetime(lc.index)

    PRIORITY_CODES = {'601012','002460','300014','600760','603799','300017','300601','300274','300308','300059','002261','002466','300033','000977','300347','300604','600460','002463','002371','601127','002821','300122','300661','600171'}
    STAGE_WEIGHTS = {'EXPLOSION': 1.0, 'IGNITION': 0.7, 'ACTIVE': 0.5, 'WARNING': 0.3}

    sig_path = Path("output") / "factory_signals.parquet"
    signals_df = pd.read_parquet(sig_path) if sig_path.exists() else None

    from src.data_fetcher import get_industry_mapping
    im = get_industry_mapping()

    # ── Part 1: 太辰光 归因 ──
    print("\n" + "=" * 90)
    print("  Part 1: 太辰光 300570 高分归因")
    print("=" * 90)

    kline_cache = {}
    for day_str in ['2026-06-16', '2026-06-17', '2026-06-22']:
        today = pd.Timestamp(day_str)
        comp = compute_overlay_score_components('300570', today, kline_cache)
        if comp:
            print(f"\n  {day_str}:")
            print(f"    r5={comp['r5']:+.2%} → r5分={comp['r5_score']:+.1f}")
            print(f"    r10={comp['r10']:+.2%} → r10分={comp['r10_score']:+.1f}")
            print(f"    量比={comp['vol_ratio']:.2f} → 量能分={comp['vol_score']:+.1f}")
            print(f"    MA20={'上方' if comp['above_ma20'] else '下方'} → MA分={comp['ma_score']:+.0f}")
            print(f"    今日涨跌={comp['today_chg']:+.2%} → 涨跌分={comp['chg_score']:+.1f}")
            print(f"    振幅={comp['amp']:+.2%} → 振幅分={comp['amp_score']:+.0f}")
            print(f"    涨停奖励={comp['limit_up_bonus']:+.0f}")
            print(f"    成交额={comp['amount']/1e8:.1f}亿 → 成交分={comp['amount_score']:+.0f}")
            print(f"    20cm弹性加成={comp['20cm_bonus']:+.0f}")
            print(f"    {'─'*40}")
            print(f"    TOTAL SCORE = {comp['total']:.1f}")

    # ── Part 2: Forward收益对比 ──
    print("\n" + "=" * 90)
    print("  Part 2: Overlay Top15 vs Sprint Top15 → Forward收益对比")
    print("=" * 90)

    overlay_fwd5, overlay_fwd10 = [], []
    sprint_fwd5, sprint_fwd10 = [], []

    # 用现有数据库的股票做回测 (扩展Universe需要K线数据, 只对DB内股票可算forward)
    db_codes = sorted(all_codes)
    kline_db_cache = {}

    for today in trading_days:
        prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")

        # ── Overlay评分 (简化版, 用日线数据) ──
        overlay_scored = []
        for code in db_codes:
            kline = load_stock_data(code)
            if kline is None: continue
            kline_db_cache[code] = kline
            hist = kline[kline.index <= today]
            if len(hist) < 20: continue
            close = hist['close']
            tc = float(close.iloc[-1])
            r5 = (tc / float(close.iloc[-min(6, len(close))]) - 1) if len(close) >= 6 else 0
            r10 = (tc / float(close.iloc[-min(11, len(close))]) - 1) if len(close) >= 11 else 0
            ma20 = float(close.rolling(20).mean().iloc[-1])
            vol = hist['volume']
            v5 = float(vol.tail(5).mean()) if len(vol) >= 5 else 0
            v20 = float(vol.tail(20).mean()) if len(vol) >= 20 else 0
            vol_ratio = v5 / v20 if v20 > 0 else 1
            today_chg = (tc / float(close.iloc[-2]) - 1) if len(close) >= 2 else 0
            amount = float(vol.iloc[-1]) * tc if len(vol) > 0 else 0

            # 硬过滤
            if amount < MIN_VOLUME_AMOUNT: continue
            if tc < MIN_PRICE or tc > MAX_PRICE: continue

            score = r5 * SCORING['r5_weight'] * 30 + r10 * SCORING['r10_weight'] * 20
            score += (vol_ratio - 1) * SCORING['vol_weight'] * 10 if vol_ratio > 1 else 0
            score += 5 if tc > ma20 else -10
            score += today_chg * 50
            amp = 0.05  # default
            if 'high' in hist.columns and 'low' in hist.columns:
                amp = (float(hist['high'].iloc[-1]) - float(hist['low'].iloc[-1])) / float(close.iloc[-2])
            score += 5 if 0.05 <= amp <= 0.12 else (3 if amp > 0.12 else 0)
            score += 15 if today_chg >= 0.095 else (5 if today_chg >= 0.05 else 0)
            score += 8 if amount > 5e8 else (5 if amount > 2e8 else (3 if amount > 1e8 else 0))
            if code.startswith('688') or code.startswith('30'): score += 5
            overlay_scored.append({'code': code, 'score': score})

        overlay_scored.sort(key=lambda x: x['score'], reverse=True)
        overlay_top15 = overlay_scored[:15]

        # ── Sprint评分 (同原逻辑) ──
        recent_w = lc[(lc.index <= today) & (lc.index >= today - pd.Timedelta(days=90))]
        recent_w = recent_w[(pd.Timestamp(today) - recent_w.index).days >= 14]
        recent_w = recent_w[recent_w['winner_flag'] == 'WINNER']
        day_winner_codes = set(recent_w['code'].unique())

        sprint_scored = []
        for sd in overlay_scored:
            if sd['code'] not in day_winner_codes: continue
            ind = im.get(sd['code'], '?')
            if signals_df is not None:
                row = signals_df[(signals_df['ind'] == ind) & (signals_df['month'] == prev_month)]
                fs = str(row.iloc[0]['signal_stage']) if len(row) > 0 else '?'
            else:
                fs = '?'
            if fs not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'): continue
            sd['score'] += STAGE_WEIGHTS.get(fs, 0.3) * 30
            if sd['code'] in PRIORITY_CODES: sd['score'] += 30
            sprint_scored.append(sd)

        sprint_scored.sort(key=lambda x: x['score'], reverse=True)
        sprint_top15 = sprint_scored[:15]

        # ── Forward returns ──
        for sd in overlay_top15:
            f5 = forward_return(sd['code'], today, 5, kline_db_cache)
            if f5 is not None and not np.isnan(f5): overlay_fwd5.append(f5)
            f10 = forward_return(sd['code'], today, 10, kline_db_cache)
            if f10 is not None and not np.isnan(f10): overlay_fwd10.append(f10)

        for sd in sprint_top15:
            f5 = forward_return(sd['code'], today, 5, kline_db_cache)
            if f5 is not None and not np.isnan(f5): sprint_fwd5.append(f5)
            f10 = forward_return(sd['code'], today, 10, kline_db_cache)
            if f10 is not None and not np.isnan(f10): sprint_fwd10.append(f10)

    # ── 结果 ──
    print(f"\n  {'':35} {'N':>6} {'Mean':>10} {'Median':>10} {'Win%':>7} {'+10%':>7} {'+20%':>7}")
    print(f"  {'─'*85}")

    for label, data in [("Overlay Top15 (全A高弹性)", overlay_fwd5),
                         ("Sprint Top15 (WINNER+Factory)", sprint_fwd5)]:
        arr = np.array([x for x in data if not np.isnan(x)])
        print(f"  {label:<35} {len(arr):>6} {np.mean(arr):>+9.2%} {np.median(arr):>+9.2%} {(arr>0).mean():>6.1%} {(arr>0.10).mean():>6.1%} {(arr>0.20).mean():>6.1%}")

    print()
    for label, data in [("Overlay Top15 (全A高弹性)", overlay_fwd10),
                         ("Sprint Top15 (WINNER+Factory)", sprint_fwd10)]:
        arr = np.array([x for x in data if not np.isnan(x)])
        print(f"  {label:<35} {len(arr):>6} {np.mean(arr):>+9.2%} {np.median(arr):>+9.2%} {(arr>0).mean():>6.1%} {(arr>0.10).mean():>6.1%} {(arr>0.20).mean():>6.1%}")

    # 右尾增强?
    o5 = np.array([x for x in overlay_fwd5 if not np.isnan(x)])
    s5 = np.array([x for x in sprint_fwd5 if not np.isnan(x)])
    o10 = np.array([x for x in overlay_fwd10 if not np.isnan(x)])
    s10 = np.array([x for x in sprint_fwd10 if not np.isnan(x)])

    print(f"\n  {'='*90}")
    print(f"  右尾概率对比 (fwd5d)")
    print(f"  {'':20} {'Overlay':>10} {'Sprint':>10} {'Delta':>10}")
    for threshold in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        o_pct = (o5 > threshold).mean()
        s_pct = (s5 > threshold).mean()
        print(f"  P(return > {threshold:+.0%}):     {o_pct:>9.1%} {s_pct:>9.1%} {o_pct-s_pct:>+9.1%}")

    print(f"\n  {'='*90}")
    print(f"  右尾概率对比 (fwd10d)")
    for threshold in [0.05, 0.10, 0.15, 0.20, 0.30, 0.40]:
        o_pct = (o10 > threshold).mean()
        s_pct = (s10 > threshold).mean()
        print(f"  P(return > {threshold:+.0%}):     {o_pct:>9.1%} {s_pct:>9.1%} {o_pct-s_pct:>+9.1%}")

    print(f"\n  {'='*90}")
    print(f"  关键结论:")
    delta_mean = np.mean(o5) - np.mean(s5)
    if delta_mean > 0.02:
        print(f"  Overlay均值领先Sprint {delta_mean:+.2%} → 扩展Universe有效提升收益")
    else:
        print(f"  Overlay均值领先Sprint {delta_mean:+.2%} → 扩展Universe的改善在统计范围内")

    delta_tail = (o5 > 0.15).mean() - (s5 > 0.15).mean()
    if delta_tail > 0.05:
        print(f"  Overlay右尾(+15%)概率高出 {delta_tail:+.1%} → 正确增加了高弹性暴露")
    else:
        print(f"  Overlay右尾(+15%)概率相差 {delta_tail:+.1%} → 右尾改善不明显")
    print()

if __name__ == "__main__":
    main()
