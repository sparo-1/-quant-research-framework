#!/usr/bin/env python3
"""
Phase 0 — 持仓日滚动诊断（只读，不写任何状态）

将 +573.3% 回测模型的三条核心规则应用到真实持仓：
  A. 慢热/火箭二分 (compute_historical_score)
  B. 时间梯度止损 (0-60d: -12%, 60-180d: -18%, 180d+: -25%)
  C. Trust Zone (D360+ 关闭硬止损, 慢热型 <180d 豁免)

用法:
  python scripts/run_position_diagnosis.py           # 只输出最新一天
  python scripts/run_position_diagnosis.py --full    # 完整日滚动，保存 CSV
  python scripts/run_position_diagnosis.py --start 2026-04-10  # 指定起始日
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import argparse, json
import pandas as pd, numpy as np
from datetime import date, timedelta
from collections import defaultdict

from src.data_fetcher import get_industry_mapping
from src.dsm_table import get_p_legend, get_dsm_stats
from src.config import DAILY_DIR, DATA_DIR

# ══════════════════════════════════════════════════════════
# 真实持仓配置（填入每只股票的入场日期和成本价）
# ══════════════════════════════════════════════════════════
POSITIONS = [
    {"code": "688120", "name": "华海清科", "shares": 100,
     "entry_date": "2026-05-20", "entry_price": 255.08, "note": "CMP抛光"},
    {"code": "300604", "name": "长川科技", "shares": 100,
     "entry_date": "2026-05-20", "entry_price": 223.35, "note": "测试设备"},
    {"code": "002409", "name": "雅克科技", "shares": 800,
     "entry_date": "2026-05-20", "entry_price": 117.78, "note": "前驱体/光刻胶"},
    {"code": "300285", "name": "国瓷材料", "shares": 500,
     "entry_date": "2026-05-20", "entry_price": 64.00, "note": "MLCC粉体"},
    {"code": "688111", "name": "金山办公", "shares": 1400,
     "entry_date": "2026-05-20", "entry_price": 237.66, "note": "AI办公"},
    {"code": "002475", "name": "立讯精密", "shares": 1000,
     "entry_date": "2026-05-20", "entry_price": 74.59, "note": "AI终端/车载"},
    {"code": "601138", "name": "工业富联", "shares": 4000,
     "entry_date": "2026-05-20", "entry_price": 78.55, "note": "AI服务器"},
]

# ══════════════════════════════════════════════════════════
# 模型参数（与回测 v3 完全一致）
# ══════════════════════════════════════════════════════════
STOP_SLOW_BURN = -0.25
STOP_ROCKET = -0.15
STOP_STAGE = {'EXPLOSION': -0.20, 'ACTIVE': -0.15, 'IGNITION': -0.12, 'WARNING': -0.10}
STOP_TIME = {(0, 60): -0.12, (60, 180): -0.18, (180, 9999): -0.25}
TRUST_ZONE_DAYS = 360
SLOW_BURN_PROTECT_DAYS = 180
LOOKBACK_DAYS = 120
PRIORITY_CODES = {
    '601012', '002460', '300014', '600760', '603799', '300017', '300601',
    '300274', '300308', '300059',
}

# SSM 六状态 → 天数区间
POSITION_STATES = [
    ("Seed",    0,   60),   # 0-59 天
    ("Sprout",  60,  120),  # 60-119 天
    ("Growth",  120, 180),  # 120-179 天
    ("Winner",  180, 360),  # 180-359 天
    ("Trust",   360, 540),  # 360-539 天
    ("Legend",  540, 9999), # 540+ 天
]

# ══════════════════════════════════════════════════════════
# 数据加载
# ══════════════════════════════════════════════════════════

def load_stock_data(code: str) -> pd.DataFrame | None:
    """加载单只股票全部历史日线"""
    parts = []
    for y in range(2013, 2027):
        f = DAILY_DIR / code[:3] / f"{code}_{y}.parquet"
        if f.exists():
            df = pd.read_parquet(f)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"])
                df.set_index("date", inplace=True)
            if "close" in df.columns:
                parts.append(df[["close"]].copy())
    if not parts:
        return None
    d = pd.concat(parts).sort_index()
    return d[~d.index.duplicated(keep="last")]


def get_trading_dates(start="2026-01-01", end=None):
    """获取交易日列表"""
    ref = load_stock_data("000001")
    if ref is None:
        return pd.date_range(start, end or date.today(), freq="B").tolist()
    if end is None:
        end = str(date.today())
    mask = (ref.index >= start) & (ref.index <= end)
    return sorted(ref.index[mask].tolist())


def load_factory_signals():
    """加载工厂信号"""
    fp = DATA_DIR.parent / "output" / "factory_signals.parquet"
    if not fp.exists():
        print("[WARN] factory_signals.parquet 不存在，请先运行 scripts/run_factory_detect.py")
        return None
    return pd.read_parquet(fp)


# ══════════════════════════════════════════════════════════
# 核心逻辑（与回测 v3 完全一致）
# ══════════════════════════════════════════════════════════

def compute_historical_score(code: str, today: pd.Timestamp, stock_cache: dict) -> dict | None:
    """
    慢热/火箭评分——仅使用 today 之前的历史数据。
    与 run_factory_backtest_v3.py 完全一致。
    """
    if code not in stock_cache:
        stock_cache[code] = load_stock_data(code)
    df = stock_cache.get(code)
    if df is None:
        return None

    hist = df[df.index <= today]
    if len(hist) < LOOKBACK_DAYS:
        return None

    close = hist["close"]
    today_close = float(close.iloc[-1])

    ret_30d = (today_close / close.iloc[-min(31, len(close))] - 1) if len(close) >= 31 else 0
    ret_60d = (today_close / close.iloc[-min(61, len(close))] - 1) if len(close) >= 61 else 0

    ma20 = float(close.rolling(20).mean().iloc[-1])
    above_ma20 = today_close > ma20

    daily_ret = close.pct_change().dropna()
    vol_60d = float(daily_ret.tail(60).std())

    # 评分
    score = 0
    if 0.02 <= ret_30d <= 0.20:
        score += 30
    elif ret_30d > 0.40:
        score -= 20
    elif ret_30d < -0.10:
        score -= 10

    if 0.05 <= ret_60d <= 0.40:
        score += 20
    elif ret_60d > 0.80:
        score -= 15

    if above_ma20:
        score += 10
    if float(close.iloc[-1]) > float(close.rolling(60).mean().iloc[-1]):
        score += 10

    if vol_60d < 0.025:
        score += 15
    elif vol_60d < 0.04:
        score += 5
    elif vol_60d > 0.06:
        score -= 10

    if code in PRIORITY_CODES:
        score += 50

    is_slow_burn = (0.02 <= ret_30d <= 0.20 and vol_60d < 0.04)

    return {
        "score": score,
        "is_slow_burn": is_slow_burn,
        "ret_30d": round(ret_30d, 4),
        "ret_60d": round(ret_60d, 4),
        "vol_60d": round(vol_60d, 4),
        "price": today_close,
        "ma20": round(ma20, 2),
        "above_ma20": above_ma20,
    }


def get_time_gradient_stop(holding_days: int, is_slow_burn: bool, factory_stage: str) -> dict:
    """
    时间梯度止损 — 与回测 v3 的 get_stop_threshold() 一致。

    返回:
      {threshold, is_exempt, is_trust_zone, reason}
    """
    # Trust Zone: D360+ 关闭硬止损
    if holding_days >= TRUST_ZONE_DAYS:
        return {
            "threshold": None,
            "is_exempt": True,
            "is_trust_zone": True,
            "reason": "Trust Zone — 硬止损已关闭"
        }

    # 慢热豁免: 慢热型 + <180d 不触发硬止损（仅记录阈值）
    if is_slow_burn and holding_days < SLOW_BURN_PROTECT_DAYS:
        # 仍计算阈值供参考
        for (lo, hi), t in STOP_TIME.items():
            if lo <= holding_days < hi:
                return {
                    "threshold": t,
                    "is_exempt": True,
                    "is_trust_zone": False,
                    "reason": f"慢热豁免 (D{holding_days} < D{SLOW_BURN_PROTECT_DAYS})"
                }

    # 时间梯度
    for (lo, hi), t in STOP_TIME.items():
        if lo <= holding_days < hi:
            return {
                "threshold": t,
                "is_exempt": False,
                "is_trust_zone": False,
                "reason": f"时间梯度 {lo}-{hi}d → {t:+.0%}"
            }

    return {"threshold": STOP_ROCKET, "is_exempt": False, "is_trust_zone": False, "reason": "默认"}


def get_position_stage(holding_days: int) -> str:
    """SSM 六阶段 — 基于持仓天数"""
    for name, lo, hi in POSITION_STATES:
        if lo <= holding_days < hi:
            return name
    return "Legend"


def get_factory_stage(ind: str, month_str: str, signals_df: pd.DataFrame | None) -> str:
    """查询某行业在指定月份的工厂阶段"""
    if signals_df is None:
        return "?"
    row = signals_df[(signals_df["ind"] == ind) & (signals_df["month"] == month_str)]
    if len(row) == 0:
        return "?"
    return str(row.iloc[0]["signal_stage"])


def get_dsm_verdict(factory_stage: str, position_stage: str) -> dict:
    """DSM 查表"""
    stats = get_dsm_stats(factory_stage, position_stage)
    p_legend = get_p_legend(factory_stage, position_stage)
    if not stats:
        return {"p_legend": None, "win_rate": None, "n": 0, "verdict": "无数据"}
    pl = p_legend or 0
    if pl >= 0.50:
        verdict = "[HI] 高概率长牛"
    elif pl >= 0.20:
        verdict = "[MID] 中等概率"
    elif pl >= 0.10:
        verdict = "[LO] 低于基线"
    else:
        verdict = "[X] 极低概率"
    return {
        "p_legend": pl,
        "win_rate": stats.get("win_rate"),
        "mean_ret": stats.get("mean_ret"),
        "n": stats.get("n", 0),
        "hs_rate": stats.get("hs_rate"),
        "fd_rate": stats.get("fd_rate"),
        "verdict": verdict,
    }


# ══════════════════════════════════════════════════════════
# 日滚动诊断
# ══════════════════════════════════════════════════════════

def diagnose_day(today: pd.Timestamp, positions: list, stock_cache: dict,
                 signals_df, im: dict) -> dict:
    """诊断某一天的全部持仓"""
    month_str = today.strftime("%Y-%m")
    # Use previous month for factory stage (1-month lag, same as backtest v3)
    prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")
    results = []

    for pos in positions:
        code = pos["code"]
        entry_date = pd.Timestamp(pos["entry_date"])
        entry_price = pos["entry_price"]
        shares = pos["shares"]

        # ── 1. 价格 & 持仓天数 ──
        df = stock_cache.get(code)
        if df is None:
            results.append({"code": code, "error": "无数据"})
            continue

        hist = df[df.index <= today]
        if len(hist) == 0:
            results.append({"code": code, "error": f"无 {today.date()} 之前的数据"})
            continue

        close_price = float(hist["close"].iloc[-1])
        holding_days = (today.date() - entry_date.date()).days
        cum_return = (close_price / entry_price - 1) if entry_price > 0 else 0
        market_value = shares * close_price

        # ── 2. 慢热/火箭分类 ──
        score_data = compute_historical_score(code, today, stock_cache)
        if score_data is None:
            is_slow_burn = False
            slow_score = None
        else:
            is_slow_burn = score_data["is_slow_burn"]
            slow_score = score_data["score"]

        # ── 3. 工厂阶段 ──
        ind = im.get(code, "?")
        factory_stage = get_factory_stage(ind, prev_month, signals_df)

        # ── 4. 时间梯度止损 ──
        stop_info = get_time_gradient_stop(holding_days, is_slow_burn, factory_stage)

        # ── 5. SSM 状态 ──
        position_stage = get_position_stage(holding_days)

        # ── 6. DSM 查表 ──
        dsm = get_dsm_verdict(factory_stage, position_stage)

        # ── 7. 综合状态 ──
        if stop_info["is_trust_zone"]:
            status = "[OK] Trust Zone — 安心持有"
        elif stop_info["is_exempt"]:
            status = f"[OK] 慢热豁免 (阈值 {stop_info['threshold']:+.0%} 仅记录)"
        elif cum_return <= (stop_info.get("threshold") or -99):
            status = f"[SELL] 触发止损! (cum={cum_return:+.1%} <= {stop_info['threshold']:+.0%})"
        elif cum_return < 0:
            status = f"[WARN] 浮亏中，距止损 {(stop_info['threshold'] or 0) - cum_return:.1%}"
        else:
            status = "[OK] 盈利持有"

        results.append({
            "code": code,
            "name": pos["name"],
            "shares": shares,
            "entry_date": pos["entry_date"],
            "entry_price": entry_price,
            "close": round(close_price, 2),
            "market_value": round(market_value, 0),
            "holding_days": holding_days,
            "cum_return": round(cum_return, 4),
            "is_slow_burn": is_slow_burn,
            "slow_score": slow_score,
            "industry": ind,
            "factory_stage": factory_stage,
            "position_stage": position_stage,
            "stop_threshold": stop_info["threshold"],
            "stop_reason": stop_info["reason"],
            "is_exempt": stop_info["is_exempt"],
            "is_trust_zone": stop_info["is_trust_zone"],
            "p_legend": dsm["p_legend"],
            "dsm_verdict": dsm["verdict"],
            "dsm_win_rate": dsm["win_rate"],
            "dsm_n": dsm["n"],
            "status": status,
        })

    # ── 汇总 ──
    total_value = sum(r.get("market_value", 0) for r in results)
    trust_count = sum(1 for r in results if r.get("is_trust_zone"))
    exempt_count = sum(1 for r in results if r.get("is_exempt") and not r.get("is_trust_zone"))
    alert_count = sum(1 for r in results if "[SELL]" in r.get("status", "") or "[WARN]" in r.get("status", ""))

    return {
        "date": today,
        "positions": results,
        "total_value": round(total_value, 0),
        "trust_count": trust_count,
        "exempt_count": exempt_count,
        "alert_count": alert_count,
    }


# ══════════════════════════════════════════════════════════
# 输出
# ══════════════════════════════════════════════════════════

def print_daily_report(day_result: dict):
    """打印单日诊断报告"""
    today = day_result["date"]
    print()
    print("=" * 72)
    print(f"  持仓诊断报告  {today.date()}  (第 {today.dayofyear} 天)")
    print("=" * 72)

    for r in day_result["positions"]:
        if "error" in r:
            print(f"  {r['code']}: ❌ {r['error']}")
            continue

        label = "慢热" if r["is_slow_burn"] else "火箭"
        ret_str = f"{r['cum_return']:+.1%}"
        print(f"\n  {r['code']} {r['name']}  {r['shares']}股  "
              f"成本{r['entry_price']}  现价{r['close']}  {ret_str}")
        print(f"    类型: {label}  |  持有: {r['holding_days']}天  |  "
              f"行业: {r['industry']}  工厂: {r['factory_stage']}")
        print(f"    SSM: {r['position_stage']}  |  "
              f"止损: {r['stop_threshold']:+.0%}" if r['stop_threshold'] is not None else f"    SSM: {r['position_stage']}  |  止损: Trust Zone(关闭)")
        print(f"    DSM: P(Legend)={r['p_legend']:.1%}" if r['p_legend'] is not None else f"    DSM: 无数据",
              f"| WinRate={r['dsm_win_rate']:.0%}" if r['dsm_win_rate'] is not None else "",
              f"| n={r['dsm_n']}" if r['dsm_n'] else "")
        print(f"    原因: {r['stop_reason']}")
        print(f"    状态: {r['status']}")

    print()
    print("-" * 72)
    print(f"  总市值: {day_result['total_value']:,.0f}  |  "
          f"Trust Zone: {day_result['trust_count']}只  |  "
          f"慢热豁免: {day_result['exempt_count']}只  |  "
          f"需关注: {day_result['alert_count']}只")
    print("=" * 72)


def run_full_rolling(start_date, end_date, positions, output_csv=None):
    """完整日滚动，输出 CSV"""
    print(f"\n日滚动模拟: {start_date} → {end_date}")
    print(f"持仓: {len(positions)} 只")
    print(f"加载数据中...")

    dates = get_trading_dates(str(start_date), str(end_date))
    print(f"交易日: {len(dates)} 天")

    stock_cache = {}
    signals_df = load_factory_signals()
    im = get_industry_mapping()

    # 预加载所有持仓数据
    for pos in positions:
        code = pos["code"]
        stock_cache[code] = load_stock_data(code)
        if stock_cache[code] is None:
            print(f"  [WARN] {code} {pos['name']}: 无历史数据")
        else:
            avail = stock_cache[code].index
            print(f"  {code} {pos['name']}: {len(avail)} 条日线 "
                  f"({avail[0].date()} ~ {avail[-1].date()})")

    all_rows = []
    milestone_interval = max(1, len(dates) // 10)

    for i, today in enumerate(dates):
        day_result = diagnose_day(today, positions, stock_cache, signals_df, im)

        # 收集 CSV 行
        for r in day_result["positions"]:
            all_rows.append({
                "date": today.date(),
                "code": r.get("code"),
                "name": r.get("name"),
                "shares": r.get("shares"),
                "entry_price": r.get("entry_price"),
                "close": r.get("close"),
                "market_value": r.get("market_value"),
                "holding_days": r.get("holding_days"),
                "cum_return": r.get("cum_return"),
                "is_slow_burn": r.get("is_slow_burn"),
                "slow_score": r.get("slow_score"),
                "industry": r.get("industry"),
                "factory_stage": r.get("factory_stage"),
                "position_stage": r.get("position_stage"),
                "stop_threshold": r.get("stop_threshold"),
                "is_exempt": r.get("is_exempt"),
                "is_trust_zone": r.get("is_trust_zone"),
                "p_legend": r.get("p_legend"),
                "status": r.get("status"),
            })

        if (i + 1) % milestone_interval == 0 or i == len(dates) - 1:
            print(f"  [{i+1}/{len(dates)}] {today.date()}  "
                  f"市值={day_result['total_value']:,.0f}  "
                  f"Trust={day_result['trust_count']}  豁免={day_result['exempt_count']}  "
                  f"关注={day_result['alert_count']}")

    # 保存 CSV
    df_out = pd.DataFrame(all_rows)
    if output_csv:
        df_out.to_csv(output_csv, index=False, encoding="utf-8-sig")
        print(f"\n完整记录已保存: {output_csv} ({len(df_out)} 行)")

    # 最后一天报告
    last_day = diagnose_day(dates[-1], positions, stock_cache, signals_df, im)
    print_daily_report(last_day)

    return df_out


# ══════════════════════════════════════════════════════════
# 入场扫描
# ══════════════════════════════════════════════════════════

def run_entry_scan(today: pd.Timestamp | None = None, top_n: int = 30):
    """全市场扫描：慢热型候选 + 工厂阶段过滤 → 排名输出"""
    if today is None:
        today = pd.Timestamp(date.today())

    print(f"\n全市场入场扫描 — {today.date()}")
    print("正在扫描可用股票...")

    signals_df = load_factory_signals()
    im = get_industry_mapping()
    prev_month = (today - pd.DateOffset(months=1)).strftime("%Y-%m")

    # 收集所有有数据的股票
    all_codes = set()
    for subdir in DAILY_DIR.iterdir():
        if subdir.is_dir() and len(subdir.name) == 3:
            for f in subdir.glob("*_2026.parquet"):
                code = f.stem.split("_")[0]
                if len(code) == 6 and code.isdigit():
                    all_codes.add(code)

    print(f"可用股票: {len(all_codes)} 只，正在评分...")

    stock_cache = {}
    candidates = []
    scanned = 0

    for code in sorted(all_codes):
        score_data = compute_historical_score(code, today, stock_cache)
        if score_data is None:
            continue
        scanned += 1

        ind = im.get(code, "?")
        factory_stage = get_factory_stage(ind, prev_month, signals_df)

        # 只在活跃工厂阶段选股（与回测一致）
        if factory_stage not in ('EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING'):
            continue

        position_stage = "Seed"  # 新入场 = Seed
        dsm = get_dsm_verdict(factory_stage, position_stage)

        candidates.append({
            "code": code,
            "score": score_data["score"],
            "is_slow_burn": score_data["is_slow_burn"],
            "ret_30d": score_data["ret_30d"],
            "vol_60d": score_data["vol_60d"],
            "price": score_data["price"],
            "industry": ind,
            "factory_stage": factory_stage,
            "p_legend": dsm["p_legend"],
            "dsm_verdict": dsm["verdict"],
            "dsm_win_rate": dsm["win_rate"],
        })

    # 排序：慢热优先，然后按分数
    candidates.sort(key=lambda x: (x["is_slow_burn"], x["score"]), reverse=True)

    # 输出
    print(f"扫描 {scanned} 只，活跃工厂候选 {len(candidates)} 只\n")
    print("=" * 90)
    print(f"  {'代码':<8} {'慢热':<5} {'评分':<5} {'30d收益':<8} {'波动':<7} {'行业':<10} {'工厂':<10} {'P(Legend)':<10}")
    print("-" * 90)

    slow_count = 0
    for i, c in enumerate(candidates[:top_n]):
        slow = "Y" if c["is_slow_burn"] else "-"
        if c["is_slow_burn"]:
            slow_count += 1
        pl = f"{c['p_legend']:.1%}" if c['p_legend'] is not None else "N/A"
        print(f"  {c['code']:<8} {slow:<5} {c['score']:<5} {c['ret_30d']:>+7.1%}  {c['vol_60d']:>5.1%}   {c['industry']:<10} {c['factory_stage']:<10} {pl:<10}")

    print("-" * 90)
    print(f"  Top {top_n}: 慢热 {slow_count} 只, 火箭 {top_n - slow_count} 只")
    print(f"  活跃工厂: {len(set(c['factory_stage'] for c in candidates[:top_n]))} 个行业")
    print("=" * 90)

    # 按行业汇总
    print(f"\n  活跃工厂行业汇总 ({prev_month}):")
    for stage in ['EXPLOSION', 'ACTIVE', 'IGNITION', 'WARNING']:
        stage_codes = [c for c in candidates if c['factory_stage'] == stage]
        if not stage_codes:
            continue
        inds = set(c['industry'] for c in stage_codes)
        slow_in = sum(1 for c in stage_codes if c['is_slow_burn'])
        print(f"    {stage}: {len(inds)} 个行业, {len(stage_codes)} 只候选, 慢热 {slow_in} 只")
        for ind in sorted(inds):
            ind_c = [c for c in stage_codes if c['industry'] == ind]
            print(f"      {ind}: {len(ind_c)} 只")

    return candidates


# ══════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Phase 0 — 持仓日滚动诊断 + 入场扫描")
    parser.add_argument("--start", default="2026-04-10",
                        help="起始日期 (默认 2026-04-10)")
    parser.add_argument("--end", default=None,
                        help="结束日期 (默认今天)")
    parser.add_argument("--full", action="store_true",
                        help="完整日滚动 + 保存 CSV")
    parser.add_argument("--csv", default=None,
                        help="CSV 输出路径 (默认 output/position_diagnosis.csv)")
    parser.add_argument("--scan", action="store_true",
                        help="全市场入场扫描")
    parser.add_argument("--top", type=int, default=30,
                        help="入场扫描输出 Top N (默认 30)")
    args = parser.parse_args()

    if args.scan:
        today = pd.Timestamp(args.end) if args.end else pd.Timestamp(date.today())
        run_entry_scan(today, args.top)
        return

    start_date = args.start
    end_date = args.end or str(date.today())

    if args.full:
        csv_path = args.csv or str(DATA_DIR.parent / "output" / "position_diagnosis.csv")
        run_full_rolling(start_date, end_date, POSITIONS, csv_path)
    else:
        # 单日模式
        print(f"\n持仓诊断 — 单日模式: {end_date}")
        stock_cache = {}
        signals_df = load_factory_signals()
        im = get_industry_mapping()
        for pos in POSITIONS:
            stock_cache[pos["code"]] = load_stock_data(pos["code"])
        today = pd.Timestamp(end_date)
        day_result = diagnose_day(today, POSITIONS, stock_cache, signals_df, im)
        print_daily_report(day_result)


if __name__ == "__main__":
    main()
