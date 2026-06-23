#!/usr/bin/env python3
"""
Factory Monitor — 基金经理日常监控面板

输出:
  1. 全行业工厂状态一览
  2. 活跃信号 (WARNING / IGNITION / EXPLOSION)
  3. 行业宽度 + 成交额趋势
  4. 布局建议

用法:
  python scripts/run_factory_monitor.py
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np
from datetime import date
from collections import defaultdict
from src.data_fetcher import get_industry_mapping
from src.factory_detector import (
    compute_monthly_metrics, detect_signals, get_active_alerts, DEFAULT_PARAMS
)


def compute_industry_breadth(industry_map: dict, current_month: str) -> dict:
    """Compute Breadth20 and volume for each industry in the latest month."""
    daily_dir = Path("data/daily")
    month_start = pd.Timestamp(current_month + "-01")
    month_end = month_start + pd.offsets.MonthEnd(1)

    ind_codes = defaultdict(list)
    for code, ind in industry_map.items():
        ind_codes[ind].append(code)

    results = {}
    for ind, codes in ind_codes.items():
        n_above_20 = 0
        n_total = 0
        total_vol = 0

        for code in codes:
            parts = []
            for y in [month_start.year - 1, month_start.year]:
                f = daily_dir / code[:3] / f"{code}_{y}.parquet"
                if f.exists():
                    df = pd.read_parquet(f)
                    if "date" in df.columns:
                        df["date"] = pd.to_datetime(df["date"])
                        df = df.set_index("date")
                    if "close" not in df.columns:
                        continue
                    cols = ["close"]
                    if "volume" in df.columns:
                        cols.append("volume")
                    parts.append(df[cols].copy())
            if not parts:
                continue
            df = pd.concat(parts).sort_index()
            df = df[~df.index.duplicated(keep="last")]

            # Get data up to month_end
            hist = df[df.index <= month_end]
            if len(hist) < 20:
                continue
            n_total += 1

            close = hist["close"]
            if len(close) >= 20:
                ma20 = close.rolling(20).mean().iloc[-1]
                if close.iloc[-1] > ma20:
                    n_above_20 += 1

            if "volume" in hist.columns:
                mvol = hist["volume"][
                    (hist.index >= month_start) & (hist.index <= month_end)
                ]
                total_vol += mvol.sum()

        b20 = n_above_20 / n_total * 100 if n_total > 0 else 0
        vol_bn = total_vol / 1e9

        results[ind] = {
            "breadth20": round(b20, 1),
            "volume_bn": round(vol_bn, 1),
            "n_stocks": n_total,
        }

    return results


def main():
    print("=" * 75)
    print(f"  FACTORY MONITOR — 基金经理日常监控  |  {date.today()}")
    print("=" * 75)

    # ── Load data ──
    lc_path = Path("data/winner_lifecycle.parquet")
    if not lc_path.exists():
        print("  ERROR: winner_lifecycle.parquet not found. Run build_winner_lifecycle.py first.")
        return

    df = pd.read_parquet(lc_path)
    im = get_industry_mapping()
    monthly = compute_monthly_metrics(df, im)
    signals = detect_signals(monthly)
    latest_month = signals["month"].max()

    # ── Current industry breadth ──
    print(f"\n  数据截止: {latest_month}")
    breadth = compute_industry_breadth(im, latest_month)

    # ── 1. Active Alerts ──
    alerts = get_active_alerts(signals)
    alerts_by_ind = {a["industry"]: a for a in alerts}

    priority_inds = set()
    if alerts:
        print(f"\n  *** 活跃工厂信号 ***")
        icons = {"EXPLOSION": "!!!", "IGNITION": "!!", "WARNING": "!", "ACTIVE": "~"}
        for a in sorted(alerts, key=lambda x: {"EXPLOSION": 0, "IGNITION": 1, "WARNING": 2, "ACTIVE": 3}.get(x["stage"], 99)):
            icon = icons.get(a["stage"], "?")
            br = breadth.get(a["industry"], {})
            b20 = br.get("breadth20", "?")
            vol = br.get("volume_bn", "?")
            print(f"  {icon} {a['industry']:<12s} {a['stage']:<12s} "
                  f"wr={a['win_rate']:.0%}  entries={a['entries']:>4,d}  "
                  f"b20={b20}%  vol={vol}bn")
            priority_inds.add(a["industry"])

    # ── 2. Full industry table ──
    print(f"\n  --- 全行业工厂状态 ---")
    print(f"  {'Industry':<14s} {'Stage':<12s} {'WinRate':>7s} {'Entries':>7s} {'540d+':>6s} {'B20':>5s} {'Vol(bn)':>7s}")
    print(f"  {'-' * 65}")

    latest_signals = signals[signals["month"] == latest_month].sort_values("entries", ascending=False)

    shown = set()
    for _, row in latest_signals.iterrows():
        ind = row["ind"]
        shown.add(ind)
        stage = row["signal_stage"]
        wr = row["win_rate"]
        e = int(row["entries"])
        d5 = int(row["d540_candidates"])
        br = breadth.get(ind, {})
        b20 = br.get("breadth20", "?")
        vol = br.get("volume_bn", "?")

        marker = " *" if ind in priority_inds else ""
        print(f"  {ind:<14s} {stage:<12s} {wr:>6.0%} {e:>6,d} {d5:>5,d} "
              f"{str(b20)+'%':>5s} {str(vol):>7s}{marker}")

    # Show industries not in latest signals
    for ind, br in breadth.items():
        if ind not in shown:
            print(f"  {ind:<14s} {'(no data)':<12s} {'-':>7s} {'-':>7s} {'-':>5s} "
                  f"{str(br.get('breadth20','?'))+'%':>5s} {str(br.get('volume_bn','?')):>7s}")

    # ── 3. Recent WARNING/IGNITION timeline (last 6 months) ──
    print(f"\n  --- 最近6个月信号时间线 ---")
    recent = signals[signals["month"] >= str(pd.Timestamp(latest_month) - pd.DateOffset(months=6))]
    recent_alerts = recent[recent["signal_stage"].isin(["WARNING", "IGNITION", "EXPLOSION"])]
    recent_alerts = recent_alerts.sort_values(["month", "ind"])

    if len(recent_alerts) > 0:
        icons = {"EXPLOSION": "!!!", "IGNITION": "!!", "WARNING": "!"}
        for _, row in recent_alerts.iterrows():
            icon = icons.get(row["signal_stage"], "?")
            print(f"  {icon} {row['month']} {row['ind']:<14s} {row['signal_stage']:<12s} "
                  f"wr={row['win_rate']:.0%} e={int(row['entries']):>4,d} d540={int(row['d540_candidates']):>4,d}")
    else:
        print("  (no recent alerts)")

    # ── 4. Breadth scan: industries with B20 > 60% but no signal yet ──
    print(f"\n  --- 宽度预警: B20>60% 但无信号的行业 (可能即将 SURGE) ---")
    found = False
    for ind, br in breadth.items():
        b20 = br.get("breadth20", 0)
        if b20 > 60 and ind not in priority_inds:
            ls = latest_signals[latest_signals["ind"] == ind]
            stage = ls.iloc[0]["signal_stage"] if len(ls) > 0 else "?"
            print(f"  >> {ind:<14s} B20={b20}% vol={br['volume_bn']}bn stage={stage} "
                  f"stocks={br['n_stocks']}")
            found = True
    if not found:
        print("  (无)")

    print(f"\n{'=' * 75}")
    print(f"  数据文件: data/winner_lifecycle.parquet | data/factory_signals.parquet")
    print(f"  下次更新: python scripts/build_winner_lifecycle.py --start 2013-01-01")
    print(f"{'=' * 75}")


if __name__ == "__main__":
    main()
