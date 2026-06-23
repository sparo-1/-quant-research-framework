#!/usr/bin/env python3
"""
Sprint Overlay Scanner — 全A股高弹性扫描 (临时, 7/10赛后删除)
=============================================================
目标: 扩展Universe到全A股，无WINNER Gate，捕捉高弹性机会
原则: 不改Factory/实盘/9月比赛盘，独立临时模块
"""
import sys, os, io, json, time, requests
from pathlib import Path
from datetime import date, timedelta
sys.path.insert(0, str(Path(__file__).parent.parent))

if sys.platform == 'win32':
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    os.environ['PYTHONIOENCODING'] = 'utf-8'

import pandas as pd, numpy as np

DAILY_DIR = Path("data/daily")
CACHE_DIR = Path("data/sprint_overlay")
CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ═══════════════════════════════════════
# Sprint Overlay 参数
# ═══════════════════════════════════════
MIN_VOLUME_AMOUNT = 50_000_000   # 最小成交额5000万 (过滤僵尸股)
MIN_PRICE = 5.0                   # 最低价格 (过滤仙股)
MAX_PRICE = 500.0                 # 最高价格
DAILY_LIMIT_PCT = 0.20           # 创业板/科创板涨停板
LOOKBACK_DAYS = 60               # 历史数据窗口

SCORING = {
    'r5_weight': 3.0,     # 5日动量(最重要)
    'r10_weight': 2.0,    # 10日动量
    'vol_weight': 1.5,    # 量能扩张
    'trend_weight': 1.5,  # 趋势强度(MA位置)
    'fresh_weight': 1.0,  # 近期涨停/大阳线奖励
}


def get_stock_list():
    """获取全A股列表 (从Sina API)"""
    cache_file = CACHE_DIR / "stock_list.json"
    if cache_file.exists():
        with open(cache_file, 'r') as f:
            return json.load(f)

    # 从现有数据目录 + 补充生成
    codes = set()
    prefixes = []
    # 上海: 600, 601, 603, 605
    # 深圳主板: 000, 001, 002, 003
    # 创业板: 300, 301
    # 科创板: 688
    # 北交所: 83, 87, 43 (有流动性的)

    # 先从现有数据获取
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    codes.add(code)

    print(f"  现有数据库: {len(codes)} 只")

    # 补充: 使用Sina API拉取全市场列表
    # 这里用已知的A股代码范围生成
    # 上海主板
    for prefix in ['600', '601', '603', '605']:
        for i in range(0, 1000):
            codes.add(f"{prefix}{i:03d}")

    # 深圳主板
    for prefix in ['000', '001', '002', '003']:
        for i in range(0, 1000):
            codes.add(f"{prefix}{i:03d}")

    # 创业板
    for prefix in ['300', '301']:
        for i in range(0, 1000):
            codes.add(f"{prefix}{i:03d}")

    # 科创板
    for prefix in ['688']:
        for i in range(0, 1000):
            codes.add(f"{prefix}{i:03d}")

    # 北交所 (只含较活跃的)
    for prefix in ['83', '87', '43']:
        for i in range(0, 10000):
            codes.add(f"{prefix}{i:05d}")

    code_list = sorted([c for c in codes if len(c) == 6 and c.isdigit()])
    print(f"  理论全A股: {len(code_list)} 只")

    with open(cache_file, 'w') as f:
        json.dump(code_list, f)
    return code_list


def fetch_realtime_batch(codes):
    """批量拉取实时行情 (Sina API), 返回 list[dict]"""
    results = []
    sina_prefix = []
    for c in codes:
        if c.startswith('6'):
            sina_prefix.append(f"sh{c}")
        elif c.startswith('0') or c.startswith('3'):
            sina_prefix.append(f"sz{c}")
        elif c.startswith('8') or c.startswith('4'):
            sina_prefix.append(f"bj{c}")
        else:
            sina_prefix.append(f"sz{c}")

    batch_size = 60
    for i in range(0, len(sina_prefix), batch_size):
        batch = sina_prefix[i:i+batch_size]
        try:
            url = "https://hq.sinajs.cn/list=" + ",".join(batch)
            resp = requests.get(url, headers={'Referer': 'https://finance.sina.com.cn'}, timeout=15)
            resp.encoding = 'gbk'
            for line in resp.text.strip().split('\n'):
                if '=' not in line or len(line) < 20:
                    continue
                try:
                    prefix = line.split('=')[0].split('_')[-1]
                    data_str = line.split('"')[1] if '"' in line else ''
                    parts = data_str.split(',')
                    if len(parts) < 10:
                        continue

                    name = parts[0]
                    open_px = float(parts[1]) if parts[1] else 0
                    prev_close = float(parts[2]) if parts[2] else 0
                    price = float(parts[3]) if parts[3] else 0
                    high = float(parts[4]) if parts[4] else 0
                    low = float(parts[5]) if parts[5] else 0
                    volume = float(parts[8]) if len(parts) > 8 and parts[8] else 0
                    amount = float(parts[9]) if len(parts) > 9 and parts[9] else 0

                    if price <= 0 or prev_close <= 0:
                        continue

                    # 提取纯数字代码
                    code = prefix[2:] if len(prefix) > 2 else prefix

                    results.append({
                        'code': code, 'name': name, 'price': price,
                        'prev_close': prev_close, 'open': open_px,
                        'high': high, 'low': low,
                        'volume': volume, 'amount': amount,
                        'chg_pct': (price / prev_close - 1),
                        'amplitude': (high - low) / prev_close if prev_close > 0 else 0,
                    })
                except (ValueError, IndexError):
                    continue
        except Exception as e:
            continue
        time.sleep(0.3)

    return results


def fetch_daily_kline(code, days=60):
    """拉取个股日线数据 (Sina API)"""
    cache_file = CACHE_DIR / f"{code}_kline.parquet"

    # 先检查是否已有缓存
    if cache_file.exists():
        try:
            df = pd.read_parquet(cache_file)
            latest = pd.Timestamp(df.index.max())
            if (pd.Timestamp.now() - latest).days <= 1:
                return df
        except:
            pass

    # 确定Sina符号
    if code.startswith('6'):
        symbol = f"sh{code}"
    elif code.startswith('0') or code.startswith('3'):
        symbol = f"sz{code}"
    elif code.startswith('8') or code.startswith('4'):
        symbol = f"bj{code}"
    else:
        symbol = f"sz{code}"

    try:
        url = f"https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData?symbol={symbol}&scale=240&ma=no&datalen={days}"
        resp = requests.get(url, timeout=10)
        data = json.loads(resp.text)
        if not data or len(data) < 5:
            return None

        records = []
        for d in data:
            records.append({
                'date': d['day'],
                'open': float(d['open']),
                'high': float(d['high']),
                'low': float(d['low']),
                'close': float(d['close']),
                'volume': float(d['volume']),
            })

        df = pd.DataFrame(records)
        df['date'] = pd.to_datetime(df['date'])
        df.set_index('date', inplace=True)
        df.sort_index(inplace=True)

        # 缓存
        df.to_parquet(cache_file)
        return df
    except Exception:
        return None


def score_stock(rt, kline=None):
    """
    Sprint Overlay 评分:
    - 核心: 5日动量 + 量能扩张 + 趋势位置
    - 奖励: 近期涨停/大阳线 (游资偏好)
    - 惩罚: 一字板(无法买入), ST, 流动性不足
    """
    chg = rt['chg_pct']
    amp = rt['amplitude']
    amount = rt['amount']
    price = rt['price']
    code = rt['code']
    name = rt['name']

    # ── 硬过滤 ──
    if 'ST' in name or '*ST' in name:
        return None
    if amount < MIN_VOLUME_AMOUNT:
        return None
    if price < MIN_PRICE or price > MAX_PRICE:
        return None
    # 一字板(振幅<0.5%且涨停)无法买入
    if amp < 0.005 and abs(chg) > 0.09:
        return None

    # ── 基础分: 今日涨幅 ──
    score = chg * 50  # 涨10%=5分

    # ── 振幅奖励 (高弹性偏好) ──
    if 0.05 <= amp <= 0.12:
        score += 5  # 5-12%振幅健康
    elif amp > 0.12:
        score += 3  # 过大的振幅风险也大

    # ── 涨停/大阳线奖励 ──
    if chg >= 0.095:  # 接近涨停
        score += 15
    elif chg >= 0.05:
        score += 5

    # ── 成交量确认 ──
    if amount > 500_000_000:  # 5亿+
        score += 8
    elif amount > 200_000_000:  # 2亿+
        score += 5
    elif amount > 100_000_000:  # 1亿+
        score += 3

    # ── 如果有K线数据，加历史动量分 ──
    hist_bonus = 0
    if kline is not None and len(kline) >= 10:
        close = kline['close']
        tc = float(close.iloc[-1])

        # 5日动量
        r5 = (tc / float(close.iloc[-min(6, len(close))]) - 1) if len(close) >= 6 else 0
        # 10日动量
        r10 = (tc / float(close.iloc[-min(11, len(close))]) - 1) if len(close) >= 11 else 0

        # MA20位置
        ma20 = float(close.rolling(20).mean().iloc[-1]) if len(close) >= 20 else tc
        above_ma20 = tc > ma20

        # 量能趋势
        vol = kline['volume']
        v5 = float(vol.tail(5).mean()) if len(vol) >= 5 else 0
        v20 = float(vol.tail(20).mean()) if len(vol) >= 20 else 0
        vol_ratio = v5 / v20 if v20 > 0 else 1

        hist_bonus += r5 * SCORING['r5_weight'] * 30
        hist_bonus += r10 * SCORING['r10_weight'] * 20
        hist_bonus += (vol_ratio - 1) * SCORING['vol_weight'] * 10 if vol_ratio > 1 else 0
        hist_bonus += 5 if above_ma20 else -10

        # 科创板/创业板 20cm 弹性加成
        if code.startswith('688') or code.startswith('30'):
            hist_bonus += 5

    score += hist_bonus

    return {
        'code': code, 'name': name, 'price': price,
        'chg_pct': chg, 'amplitude': amp,
        'amount': amount, 'score': round(score, 1),
        'volume': rt['volume'],
    }


def main():
    print("\n" + "=" * 90)
    print("  SPRINT OVERLAY - 全A高弹性扫描 (7/10赛后自动归档)")
    print("  Universe: 全A股 | Gate: 无 | 目标: 高弹性+右尾收益")
    print("=" * 90)

    # 1. 获取实时行情
    print("\n  [1/3] 拉取全A实时行情...")
    # 专注高弹性池: 创业板+科创板+主板活跃股 + 现有数据库已有股票
    focus_prefixes = set()
    # 先从现有数据库收集 (最可靠, 有历史数据)
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    focus_prefixes.add(code)
    existing_count = len(focus_prefixes)
    # 补充创业板
    for i in range(0, 1000):
        focus_prefixes.add(f"300{i:03d}")
        focus_prefixes.add(f"301{i:03d}")
    # 补充科创板
    for i in range(0, 1000):
        focus_prefixes.add(f"688{i:03d}")

    focus_prefixes = sorted(focus_prefixes)
    print(f"  扫描范围: {len(focus_prefixes)} 只 (现有{existing_count} + 创业板+科创板补充)")
    rt_data = fetch_realtime_batch(focus_prefixes)
    print(f"  有效行情: {len(rt_data)} 只")

    # 2. 初筛 + 评分
    print("\n  [2/3] 评分...")
    scored = []
    kline_cache = {}

    for rt in rt_data:
        result = score_stock(rt)
        if result is None:
            continue
        # 只对高分候选拉取K线做深度评分
        if result['score'] > 10:
            kline = fetch_daily_kline(rt['code'], days=60)
            if kline is not None:
                kline_cache[rt['code']] = kline
                # 重新评分(含历史动量)
                result2 = score_stock(rt, kline)
                if result2 is not None:
                    scored.append(result2)
                    continue
        scored.append(result)

    scored.sort(key=lambda x: x['score'], reverse=True)

    # 3. 输出
    print(f"\n  [3/3] Top弹性候选")
    print(f"  {'─'*90}")
    print(f"  {'Rank':<6} {'Code':<10} {'Name':<10} {'Price':>8} {'Chg%':>8} {'Amp%':>7} {'Amt(亿)':>8} {'Score':>8} {'Market':>8}")
    print(f"  {'─'*90}")

    for i, s in enumerate(scored[:50]):
        market = ""
        if s['code'].startswith('688'): market = "科创"
        elif s['code'].startswith('30'): market = "创业板"
        elif s['code'].startswith('8'): market = "北交所"
        elif s['code'].startswith('60'): market = "上海"
        elif s['code'].startswith('00'): market = "深圳"

        print(f"  {i+1:<6} {s['code']:<10} {s['name']:<10} {s['price']:>8.2f} {s['chg_pct']:>+7.2%} {s['amplitude']:>6.2%} {s['amount']/1e8:>8.2f} {s['score']:>8.1f} {market:>8}")

    # 已有持仓对照
    print(f"\n  {'─'*90}")
    print(f"  当前Sprint持仓在扩展Universe中的位置:")
    current_holdings = {
        '002371': '北方华创', '603688': '石英股份', '002384': '东山精密',
        '000977': '浪潮信息', '600030': '中信证券'
    }
    for code, name in current_holdings.items():
        found = [s for s in scored if s['code'] == code]
        if found:
            rank = scored.index(found[0]) + 1
            print(f"    {code} {name}: 排名 {rank}/{len(scored)}, Score={found[0]['score']}")
        else:
            print(f"    {code} {name}: 不在Top50")

    # 冠军对标
    print(f"\n  冠军对标票:")
    champion_proxies = {'300570': '太辰光'}
    for code, name in champion_proxies.items():
        found = [s for s in scored if s['code'] == code]
        if found:
            rank = scored.index(found[0]) + 1
            print(f"    {code} {name}: 排名 {rank}/{len(scored)}, Score={found[0]['score']}")
        else:
            print(f"    {code} {name}: 不在候选池(可能在实时数据中不存在)")

    print()
    print(f"  [!] 临时模块 | experiments/sprint_overlay.py | 赛后(7/10)删除")
    print(f"  [!] 不做WINNER Gate | 不做Factory过滤 | 纯高弹性动量")
    print()

    return scored


if __name__ == "__main__":
    main()
