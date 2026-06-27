#!/usr/bin/env python3
"""
每日收盘工作流 — 一键运行全部预警 + 选股

流程:
  1. 增量更新日线数据
  2. AI产业链技术预警 (56只)
  3. 仓位日报
  4. 行业轮动排名
  5. 多因子选股打分 (Factory candidate pool)
  5p. Position Function Shadow (scoring/sizing, 不交易)
  5g. Shadow Mode (全链路记账)
  6. 退出系统 + Regime分类 + State同步 -> 日报

用法:
  python scripts/daily_workflow.py              # 完整流程
  python scripts/daily_workflow.py --skip-update # 跳过数据更新
  python scripts/daily_workflow.py --save        # 保存汇总报告
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import json
import os
import subprocess
import time
from datetime import datetime, date

import numpy as np
import pandas as pd
from loguru import logger

from src.config import DAILY_DIR, POOL_DIR, OUTPUT_DIR, INDEX_CODE
from src.data_fetcher import _load_cache, update_daily_watchlist

ROOT = Path(__file__).parent.parent

# ═══════════════════════════════════════════════
# Hang detection: dump traceback if stuck > 60s
# ═══════════════════════════════════════════════
try:
    import faulthandler
    faulthandler.enable()
    _hang_timeout = int(os.environ.get("WF_HANG_TIMEOUT", "60"))
    faulthandler.dump_traceback_later(_hang_timeout, repeat=True)
    logger.info(f"[INSTR] faulthandler enabled (dump every {_hang_timeout}s)")
except Exception:
    pass

# ═══════════════════════════════════════════════
# Timing probe helper
# ═══════════════════════════════════════════════
_STEP_TIMERS = {}

def _step_start(name: str):
    _STEP_TIMERS[name] = time.time()
    logger.info(f"[TIMER] START {name}")

def _step_end(name: str):
    elapsed = time.time() - _STEP_TIMERS.pop(name, time.time())
    logger.info(f"[TIMER] END   {name}  ({elapsed:.2f}s)")
    return elapsed


# ═══════════════════════════════════════════════
# Step 1: 数据更新
# ═══════════════════════════════════════════════

def step_update_data():
    """增量更新日线数据"""
    logger.info("=" * 60)
    logger.info("[1/6] 更新日线数据...")
    logger.info("=" * 60)

    pool_codes = set()
    for wl_name in ["watchlist_ai_chain.txt", "watchlist.txt"]:
        wl = ROOT / wl_name
        if wl.exists():
            for line in wl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    pool_codes.add(line[:6])

    codes = list(pool_codes)
    logger.info(f"  更新 {len(codes)} 只股票...")
    try:
        update_daily_watchlist(codes)
        logger.info("  数据更新完成")
    except Exception as ex:
        logger.warning(f"  数据更新部分失败: {ex}，继续后续步骤")

    return codes


# ═══════════════════════════════════════════════
# Step 1.5: 盘中实时行情 (--intraday)
# ═══════════════════════════════════════════════

def step_intraday_update():
    """盘中实时拉取关注池行情（adata 源，~2s/10只）"""
    logger.info("=" * 60)
    logger.info("[1.5] 盘中实时行情刷新...")
    logger.info("=" * 60)

    watchlist_codes = set()
    for wl_name in ["watchlist_ai_chain.txt", "watchlist.txt"]:
        wl = ROOT / wl_name
        if wl.exists():
            for line in wl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    watchlist_codes.add(line[:6])
    codes = sorted(watchlist_codes)
    if not codes:
        logger.warning("  关注池为空，跳过")
        return []

    logger.info(f"  拉取 {len(codes)} 只实时行情...")
    quotes = []
    t0 = time.time()

    try:
        sys.path.insert(0, str(ROOT / "intraday_monitor"))
        from data_sources import AdataSource
        ad = AdataSource()
        today_str = date.today().strftime("%Y-%m-%d")

        for code in codes:
            try:
                df = ad.fetch_daily(code, today_str, today_str)
                if df is not None and not df.empty:
                    r = df.iloc[-1]
                    chg = (r["close"] / r["open"] - 1) * 100 if r.get("open", 0) > 0 else 0
                    quotes.append({
                        "code": code,
                        "open": round(float(r.get("open", 0)), 2),
                        "high": round(float(r.get("high", 0)), 2),
                        "low": round(float(r.get("low", 0)), 2),
                        "close": round(float(r.get("close", 0)), 2),
                        "volume": int(r.get("volume", 0)),
                        "change_pct": round(chg, 2),
                    })
            except Exception:
                pass
    except Exception as e:
        logger.warning(f"  实时行情拉取失败: {e}")

    elapsed = time.time() - t0
    up = sum(1 for q in quotes if q["change_pct"] > 0)
    down = sum(1 for q in quotes if q["change_pct"] < 0)
    logger.info(f"  完成: {len(quotes)}/{len(codes)} 只, {elapsed:.1f}s, 涨{up}/跌{down}")

    return quotes


# ═══════════════════════════════════════════════
# Step 2: AI产业链预警
# ═══════════════════════════════════════════════

def step_ai_chain_alert() -> dict:
    """AI产业链技术预警"""
    logger.info("=" * 60)
    logger.info("[2/6] AI产业链技术预警...")
    logger.info("=" * 60)

    from scripts.daily_alert import (
        load_ai_chain_codes, compute_daily_indicators,
        check_daily_alerts, update_paper_pnl,
    )

    codes_dict = load_ai_chain_codes(watchlist_only=False)
    if not codes_dict:
        logger.error("无法加载AI链股票列表")
        return {}

    today = date.today()
    result = {
        "date": str(today),
        "paper": None,
        "alerts": [],
        "summary": {},
    }

    # 纸交盈亏
    paper = update_paper_pnl(codes_dict)
    if paper:
        result["paper"] = {
            "initial_capital": paper["initial_capital"],
            "total_value": paper["total_value"],
            "total_pnl": paper["total_pnl"],
            "total_return_pct": paper["total_return_pct"],
            "last_updated": paper.get("last_updated", ""),
        }
        positions = sorted(paper["positions"], key=lambda x: x.get("return_pct", 0), reverse=True)
        result["paper"]["top5"] = [
            {"code": p["code"], "name": p["name"], "return_pct": p.get("return_pct", 0)}
            for p in positions[:5]
        ]
        result["paper"]["bottom5"] = [
            {"code": p["code"], "name": p["name"], "return_pct": p.get("return_pct", 0)}
            for p in positions[-5:]
        ]

    # 技术预警
    summaries = []
    all_alerts = []

    for code, name in codes_dict.items():
        df = _load_cache(code, DAILY_DIR)
        if df is None or df.empty:
            continue
        if not isinstance(df.index, pd.DatetimeIndex):
            df.index = pd.to_datetime(df.index)
        df = df.sort_index()

        ind = compute_daily_indicators(df)
        if not ind:
            continue

        alerts = check_daily_alerts(code, name, ind)
        if alerts:
            all_alerts.append({"code": code, "name": name, "indicators": ind, "alerts": alerts})

        summaries.append({
            "code": code, "name": name,
            "close": ind["close"], "change_pct": ind["change_pct"],
            "rsi": ind["rsi_14"], "vol_ratio": ind["vol_ratio"],
        })

    result["alerts"] = []
    for item in all_alerts:
        for a in item["alerts"]:
            result["alerts"].append({
                "level": a["level"],
                "type": a["type"],
                "code": item["code"],
                "name": item["name"],
                "change_pct": item["indicators"]["change_pct"],
                "rsi": item["indicators"]["rsi_14"],
                "message": a["message"],
                "suggestion": a["suggestion"],
            })

    if summaries:
        changes = [s["change_pct"] for s in summaries]
        rsis = [s["rsi"] for s in summaries]
        result["summary"] = {
            "stock_count": len(summaries),
            "avg_change": round(np.mean(changes), 2),
            "up_count": sum(1 for c in changes if c > 0),
            "down_count": sum(1 for c in changes if c < 0),
            "avg_rsi": round(np.mean(rsis), 1),
            "overbought_count": sum(1 for r in rsis if r > 70),
            "oversold_count": sum(1 for r in rsis if r < 30),
        }

    return result


# ═══════════════════════════════════════════════
# Step 3: 仓位日报
# ═══════════════════════════════════════════════

def step_position_plan() -> dict:
    """仓位计划更新"""
    logger.info("=" * 60)
    logger.info("[3/6] 仓位日报...")
    logger.info("=" * 60)

    try:
        from scripts.update_position_plan import parse_plan_stocks, enrich_stocks

        stocks = parse_plan_stocks()
        enriched = enrich_stocks(stocks)

        # 统计
        valid = [s for s in enriched if s.get("close") is not None]
        reduces = [s for s in valid if s.get("signal") == "REDUCE"]
        watches = [s for s in valid if s.get("signal") == "WATCH"]
        adds = [s for s in valid if s.get("signal") == "ADD"]

        if valid:
            changes = [s["change_pct"] for s in valid]
            rsis = [s["rsi"] for s in valid if s["rsi"] is not None]
            total_value = sum(s["close"] * s.get("shares", 0) for s in valid)
            logger.info(
                f"  持仓: {len(stocks)}只 | 市值¥{total_value:,.0f} | "
                f"均价+{np.mean(changes):.2f}% | "
                f"RSI={np.mean(rsis):.1f} | "
                f"减{len(reduces)}/观{len(watches)}/加{len(adds)}"
            )
    except Exception as ex:
        logger.warning(f"仓位日报跳过: {ex}")
        enriched = []

    return {"stocks": enriched, "date": str(date.today())}


# ═══════════════════════════════════════════════
# Step 4: 行业轮动
# ═══════════════════════════════════════════════

def step_industry_ranking() -> dict:
    """行业轮动排名 — 调用 run_industry.py"""
    logger.info("=" * 60)
    logger.info("[4/6] 行业轮动排名...")
    logger.info("=" * 60)

    try:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "run_industry.py"), "--save"],
            capture_output=True, text=True, encoding="utf-8", errors="replace",
            timeout=120, cwd=str(ROOT),
            env={**dict(os.environ), "PYTHONIOENCODING": "utf-8"},
        )
        logger.info(f"  [TIMER] subprocess run_industry.py returned rc={proc.returncode}")

        # 从最新 ranking JSON 加载结果
        ranking_dir = OUTPUT_DIR / "industry"
        top5 = []
        regime = "?"
        if ranking_dir.exists():
            files = sorted(ranking_dir.glob("ranking_*.json"))
            if files:
                data = json.loads(files[-1].read_text(encoding="utf-8"))
                top5 = data.get("top_industries", [])
                if isinstance(top5, list) and top5 and isinstance(top5[0], dict):
                    pass  # already formatted
                elif isinstance(top5, list):
                    top5 = [{"rank": i+1, "industry": name, "total_score": 0}
                            for i, name in enumerate(top5)]
        return {
            "date": str(date.today()),
            "regime": regime,
            "top5": top5,
        }
    except Exception as ex:
        logger.error(f"行业轮动失败: {ex}")
        return {"date": str(date.today()), "top5": [], "error": str(ex)}


# ═══════════════════════════════════════════════
# Step 5: 选股模型
# ═══════════════════════════════════════════════

def step_stock_selection() -> dict:
    """选股漏斗 — 全市场扫描→主线匹配→打分→分散→watchlist"""
    logger.info("=" * 60)
    logger.info("[5/6] 选股漏斗 (Selection Funnel) — 全市场扫描...")
    logger.info("=" * 60)

    try:
        from src.stock_selector import run_selection_funnel
        from src.data_fetcher import _load_cache, get_industry_mapping
        from src.config import DAILY_DIR, DATA_DIR
        from src.cache_manager import CacheManager

        # ── 全市场扫描：从 parquet 缓存自动发现所有可用股票 ──
        cm = CacheManager(DATA_DIR)
        daily_root = DATA_DIR / "daily"
        all_codes = set()
        if daily_root.exists():
            for subdir in daily_root.iterdir():
                if not subdir.is_dir() or subdir.name == "idx":
                    continue
                for f in subdir.iterdir():
                    code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
                    if code.isdigit() and len(code) == 6:
                        all_codes.add(code)

        # 保留 AI 链关注池作为信息参考（不影响选股范围）
        pool_codes = set()
        for wl_name in ["watchlist_ai_chain.txt", "watchlist.txt"]:
            wl = ROOT / wl_name
            if wl.exists():
                for line in wl.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if line and not line.startswith("#"):
                        pool_codes.add(line[:6])

        # 全市场扫描 = 缓存中所有股票（去重后通常在 800-5000 只）
        scan_codes = list(all_codes)
        logger.info(f"  全市场扫描: {len(scan_codes)} 只股票可用 "
                    f"(watchlist 关注 {len(pool_codes)} 只)")

        if len(scan_codes) > 2000:
            # 超大池子时优先扫描有流动性的（用中证800近似：缓存里日期较新的）
            logger.info(f"  池子较大({len(scan_codes)}只)，按数据新鲜度预筛选...")
            # 快速加载并检查最新日期
            fresh_codes = []
            for code in scan_codes:
                df = cm.read_daily(code)
                if df is not None and not df.empty and len(df) > 20:
                    fresh_codes.append(code)
            scan_codes = fresh_codes
            logger.info(f"  预筛选后: {len(scan_codes)} 只有效数据")

        # 分批加载全市场日线数据（避免内存峰值）
        daily_data = {}
        stock_info = {}
        batch_size = 200
        for batch_start in range(0, len(scan_codes), batch_size):
            batch = scan_codes[batch_start:batch_start + batch_size]
            for code in batch:
                df = cm.read_daily(code)
                if df is not None and not df.empty and len(df) > 20:
                    daily_data[code] = df
                    stock_info[code] = code
            logger.info(f"  加载: {len(daily_data)}/{batch_start + len(batch)} 只")

        logger.info(f"  有效数据: {len(daily_data)} 只股票")

        # 获取股票名称
        try:
            from src.data_sources import get_source_pool
            sp = get_source_pool()
            for s in sp.sources:
                try:
                    names = s.get_stock_names(list(daily_data.keys())[:500])
                    if names:
                        stock_info.update(names)
                        break
                except Exception:
                    continue
        except Exception:
            pass

        # 行业映射
        try:
            industry_map = get_industry_mapping()
        except Exception:
            industry_map = {}

        # 跑漏斗
        funnel_result = run_selection_funnel(
            daily_data=daily_data,
            stock_info=stock_info,
            industry_map=industry_map,
            top_n=30,
        )

        selections = []
        for c in funnel_result.get("candidates", [])[:15]:
            selections.append({
                "rank": c.get("rank", 0),
                "code": c.get("code", ""),
                "name": c.get("name", ""),
                "industry": c.get("industry", ""),
                "score": c.get("score", 0),
                "model": c.get("model", ""),
            })

        funnel_stats = funnel_result.get("funnel_stats", {})
        logger.info(
            f"  Funnel: {funnel_stats.get('input_count',0)} → "
            f"{funnel_stats.get('scored_count',0)} → "
            f"{funnel_stats.get('output_count',0)} candidates"
        )
        logger.info(f"  Industries: {funnel_stats.get('industry_distribution', {})}")

        return {
            "date": str(date.today()),
            "selections": selections,
            "timing": {},
            "regime": funnel_stats.get("regime", "?"),
            "funnel_stats": funnel_stats,
            "watchlist_path": funnel_result.get("watchlist_path", ""),
        }
    except Exception as ex:
        logger.error(f"选股漏斗失败: {ex}")
        return {"date": str(date.today()), "selections": [], "error": str(ex)}


# ═══════════════════════════════════════════════
# Step 6: 退出系统 + Regime + State 同步
# ═══════════════════════════════════════════════

def step_state_sync(ai_result: dict = None, position_result: dict = None) -> dict:
    """退出系统诊断 + Regime分类 + 写入 state.json
    Args:
        ai_result: Step 2 AI链预警结果 (含 paper 账户)
        position_result: Step 3 仓位日报结果 (含持仓列表)
    """
    logger.info("=" * 60)
    logger.info("[6/6] 退出系统 + Regime + State 同步...")
    logger.info("=" * 60)

    # 提前获取 state manager（后续 Regime + State 块都需要）
    from src.state_manager import get_state
    sm = get_state()

    result = {
        "date": str(date.today()),
        "exit_system": {},
        "regime": {},
        "state_summary": "",
    }

    # 退出系统诊断
    try:
        from src.exit_system import run_exit_diagnosis, load_theme_config

        theme = load_theme_config()
        exit_result = run_exit_diagnosis()
        breadth = exit_result.breadth
        leaders = exit_result.leader_exhaustion if exit_result.leader_exhaustion else []
        corr = exit_result.correlation

        result["exit_system"] = {
            "breadth_pct": breadth.breadth_pct if breadth else 0,
            "breadth_trend": breadth.trend if breadth else "unknown",
            "adv_count": breadth.adv_count if breadth else 0,
            "dec_count": breadth.dec_count if breadth else 0,
            "leader_exhaustion_red": [l.leader_code for l in leaders if l.warning == "RED"],
            "leader_exhaustion_yellow": [l.leader_code for l in leaders if l.warning == "YELLOW"],
            "risk_overall": exit_result.overall_risk,
            "n_clusters": corr.n_clusters if corr else 0,
            "concentration": corr.concentration_risk if corr else "unknown",
        }
        logger.info(f"  退出系统: breadth={breadth.breadth_pct if breadth else 0:.1%} "
                    f"trend={breadth.trend if breadth else '?'} "
                    f"risk={exit_result.overall_risk}")
    except Exception as e:
        logger.warning(f"  退出系统跳过: {e}")

    # Regime 分类 + Drift
    try:
        from src.regime_classifier import run_regime_check
        logger.info("[TIMER] START 6a_regime_check")
        _rt0 = time.time()
        regime_result = run_regime_check()
        logger.info(f"[TIMER] END   6a_regime_check ({time.time()-_rt0:.2f}s)")
        result["regime"] = {
            "regime": regime_result.regime,
            "trendiness_score": regime_result.trendiness_score,
            "exposure_scale": regime_result.exposure_scale,
            "drift_velocity": regime_result.drift_velocity,
            "drift_direction": regime_result.drift_direction,
            "interpretation": regime_result.interpretation,
        }
        logger.info(f"  Regime: {regime_result.regime} "
                    f"trendiness={regime_result.trendiness_score:.2f} "
                    f"drift={regime_result.drift_direction}({regime_result.drift_velocity:+.4f}) "
                    f"conf={regime_result.drift_confidence} "
                    f"exposure={regime_result.exposure_scale:.0%}")

        # 权威暴露度
        allowed = sm.get("allowed_exposure", "")
        if allowed:
            logger.info(f"  ★ AllowedExposure: {float(allowed):.0%} = min(regime, risk, drawdown)")
    except Exception as e:
        logger.warning(f"  Regime跳过: {e}")

    # State 摘要 + 退出系统 → 决策
    try:
        result["state_summary"] = sm.summary()

        # ★ 权威暴露度读入结果
        ae = sm.get("allowed_exposure", "")
        if ae:
            result["allowed_exposure"] = float(ae)

        # ── 2.2 回撤追踪: 从纸交账户更新回撤状态 ──
        try:
            paper = ai_result.get("paper", {}) if ai_result else {}
            if paper and paper.get("total_value"):
                sm.update_drawdown(float(paper["total_value"]))
                dd = sm.get("drawdown_status") or {}
                if dd.get("tier", "normal") != "normal":
                    logger.warning(f"Drawdown: {dd['drawdown_pct']:.1%} → tier={dd['tier']}")
                    # 回撤触发时重新读取 allowed_exposure
                    ae = sm.get("allowed_exposure", "")
                    if ae:
                        result["allowed_exposure"] = float(ae)
        except Exception as e:
            logger.debug(f"回撤更新跳过: {e}")

        # ── 2.1 风险预算检查 ──
        try:
            position_stocks = position_result.get("stocks", []) if position_result else []
            if position_stocks:
                positions_for_budget = {}
                total_val = sum(
                    (s.get("close", 0) or 0) * (s.get("shares", 0) or 0)
                    for s in position_stocks if isinstance(s, dict)
                )
                for s in position_stocks:
                    if isinstance(s, dict) and total_val > 0:
                        code = s.get("code", "")
                        val = (s.get("close", 0) or 0) * (s.get("shares", 0) or 0)
                        positions_for_budget[code] = {
                            "weight": val / total_val,
                            "name": s.get("name", code),
                        }
                budget_check = sm.check_risk_budget(positions_for_budget)
                result["risk_budget_check"] = budget_check
                if not budget_check["passed"]:
                    logger.warning(f"RiskBudget VIOLATIONS: {len(budget_check['violations'])}")
                    for v in budget_check["violations"]:
                        logger.warning(f"  {v['message']}")
        except Exception as e:
            logger.debug(f"风险预算检查跳过: {e}")

        # 退出系统信号 → 自动决策建议
        exit_sys = result.get("exit_system", {})
        actions = []
        if exit_sys:
            breadth_trend = exit_sys.get("breadth_trend", "unknown")
            risk = exit_sys.get("risk_overall", "unknown")

            if breadth_trend == "contracting":
                actions.append({
                    "action": "reduce_concentration",
                    "reason": f"板块宽度收缩({exit_sys.get('breadth_pct',0):.1%}), 降低持仓集中度",
                    "suggestion": "top_n缩减至8只, 单票上限降至5%",
                })
            if exit_sys.get("leader_exhaustion_red"):
                codes = exit_sys["leader_exhaustion_red"]
                actions.append({
                    "action": "cut_leaders",
                    "reason": f"龙头衰竭红色: {codes}",
                    "suggestion": "减仓或清仓衰竭龙头, 转向跟风补涨",
                })
            if risk in ("critical", "high"):
                actions.append({
                    "action": "defensive_mode",
                    "reason": f"退出系统风险评级: {risk}",
                    "suggestion": "整体仓位降至30%以下, 仅保留最强alpha",
                })

        for act in actions:
            sm.add_auto_action(f"[退出系统] {act['reason']}: {act['suggestion']}")

        result["exit_actions"] = actions

        # ── Decision Journal: 写入状态→决策日志 ──
        try:
            from src.decision_journal import log_decision, backfill_outcomes
            regime_info = result.get("regime", {})
            exit_sys = result.get("exit_system", {})
            paper = ai_result.get("paper", {}) if ai_result else {}
            dd_status = sm.get("drawdown_status") or {}

            log_decision(
                regime=regime_info.get("regime", "?"),
                drift_direction=regime_info.get("drift_direction", "stable"),
                drift_confidence=regime_info.get("drift_confidence", "low"),
                trendiness=regime_info.get("trendiness_score", 0),
                allowed_exposure=float(ae) if (ae := sm.get("allowed_exposure", "")) else 0,
                risk_mode=sm.get("risk", "mode") or "normal",
                risk_overall=sm.get("risk", "overall") or "unknown",
                breadth_pct=exit_sys.get("breadth_pct", 0),
                breadth_trend=exit_sys.get("breadth_trend", "unknown"),
                leader_exhaustion_red=exit_sys.get("leader_exhaustion_red", []),
                exit_actions=[a["reason"] for a in actions],
                selections=select_result.get("selections", []),
                positions=position_result.get("stocks", []),
                paper_pnl=paper.get("total_return_pct") if paper else None,
                drawdown_pct=dd_status.get("drawdown_pct"),
            )
            # 回填历史 outcome
            backfill_outcomes()
            logger.info("  DecisionJournal: logged")
        except Exception as e:
            logger.debug(f"  DecisionJournal: {e}")

        # ── P0-6: Lifecycle Fields + P1-5: Exposure Velocity ──
        try:
            from src.lifecycle import LifecycleDetector
            from src.data_fetcher import _load_cache
            from src.config import DAILY_DIR, DATA_DIR
            from src.cache_manager import CacheManager

            logger.info("[TIMER] START 6e_lifecycle")
            _lt0 = time.time()

            # 全市场扫描（与 Step 5 保持一致，使用全部缓存股票）
            cm_lc = CacheManager(DATA_DIR)
            lc_codes = set()
            daily_lc_root = DATA_DIR / "daily"
            if daily_lc_root.exists():
                for subdir in daily_lc_root.iterdir():
                    if not subdir.is_dir() or subdir.name == "idx":
                        continue
                    for f in subdir.iterdir():
                        code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
                        if code.isdigit() and len(code) == 6:
                            lc_codes.add(code)

            # 只加载数据充足的股票（>60天用于lifecycle lookback）
            daily_lc = {}
            for code in lc_codes:
                df = cm_lc.read_daily(code)
                if df is not None and not df.empty and len(df) > 60:
                    daily_lc[code] = df
            logger.info(f"  Lifecycle universe: {len(daily_lc)} stocks (>{60}d data)")

            if daily_lc:
                detector = LifecycleDetector()
                # Use latest date from data
                dates_lc = sorted({d for df in daily_lc.values() for d in df.index})
                latest_date = max(dates_lc)

                # Build industry map
                try:
                    from src.data_fetcher import get_industry_mapping
                    ind_map = get_industry_mapping()
                except Exception:
                    ind_map = {}

                fields = detector.detect(daily_lc, ind_map, latest_date)
                sm.update_lifecycle(fields.to_dict())

                vel = sm.get_exposure_velocity()
                result["lifecycle"] = fields.to_dict()
                result["exposure_velocity"] = vel
                # ── Opportunity Quality (observation only) ──
                from src.lifecycle import compute_opportunity_quality
                oq = compute_opportunity_quality(fields)
                sm.update_opportunity_quality(oq)
                result["opportunity_quality"] = oq
                logger.info(
                    f"  Lifecycle: {fields.summary()} | "
                    f"velocity={vel['velocity_modifier']:+.3f} ({vel['direction']}) | "
                    f"oppty={oq['score']:.2f} ({oq['grade']})"
                )
            logger.info(f"[TIMER] END   6e_lifecycle ({time.time()-_lt0:.2f}s)")
        except Exception as e:
            logger.debug(f"  Lifecycle: {e}")
            logger.info(f"[TIMER] END   6e_lifecycle (error: {e})")

        # ── Holding Period: update portfolio entries ──
        try:
            from src.stock_selector import compute_holding_profile

            position_stocks = position_result.get("stocks", []) if position_result else []

            if position_stocks:
                # Compute regime modulation for holding profile
                regime_info_h = result.get("regime", {})
                trendiness_h = regime_info_h.get("trendiness_score", 0.5)
                from src.stock_selector import compute_regime_modulation
                regime_mod_h = compute_regime_modulation(
                    trendiness=trendiness_h,
                    drift_velocity=regime_info_h.get("drift_velocity", 0.0),
                    drift_direction=regime_info_h.get("drift_direction", "stable"),
                    drift_confidence=regime_info_h.get("drift_confidence", "low"),
                )

                entries = {}
                for s in position_stocks:
                    if not isinstance(s, dict):
                        continue
                    code = s.get("code", "")
                    if not code:
                        continue
                    profile = compute_holding_profile(regime_mod_h, score=60)

                    # Exit threshold modulation
                    from src.stock_selector import compute_exit_tolerance
                    exit_tol = compute_exit_tolerance(regime_mod_h["blend_factor"])

                    entries[code] = {
                        "min_hold_until": str(
                            date.today().replace(day=min(28, date.today().day + profile["min_holding"]))
                        ) if hasattr(date, 'today') else str(date.today()),
                        "optimal_hold_until": str(date.today()),
                        "min_holding": profile["min_holding"],
                        "optimal_holding": profile["optimal_holding"],
                        "max_holding": profile["max_holding"],
                        "exit_tolerance": profile["exit_tolerance"],
                        "exit_thresholds": {
                            "yellow": exit_tol["yellow"],
                            "orange": exit_tol["orange"],
                            "red": exit_tol["red"],
                        },
                    }

                sm.update_portfolio_entries(entries)

                # Build holding_info for exit checks
                holding_info = {}
                for code, info in entries.items():
                    days_held = sm.get_days_held(code)
                    holding_info[code] = {
                        "days_held": days_held,
                        "min_holding": info["min_holding"],
                        "exit_tolerance": info["exit_tolerance"],
                        "exit_thresholds": info.get("exit_thresholds", None),
                    }

                result["holding_info"] = holding_info
                logger.info(
                    f"  Holding: {len(entries)} positions tracked | "
                    f"regime={regime_mod_h['regime_label']} "
                    f"blend={regime_mod_h['blend_factor']:.2f}"
                )
        except Exception as e:
            logger.debug(f"  Holding: {e}")

        logger.info(f"  State: {result['state_summary']}")
        if actions:
            logger.info(f"  退出系统触发 {len(actions)} 条自动建议")
    except Exception as e:
        logger.warning(f"  State读取跳过: {e}")

    return result


# ═══════════════════════════════════════════════
# Step 5: 汇总打印
# ═══════════════════════════════════════════════

def print_summary(ai_result: dict, industry_result: dict, select_result: dict,
                  state_result: dict = None):
    """打印汇总报告"""
    today = date.today()

    print()
    print("=" * 70)
    print(f"   每日投资工作流  |  {today}  收盘")
    print("=" * 70)

    # ── Regime + State 概览 ──
    if state_result:
        regime = state_result.get("regime", {})
        if regime:
            drift_marker = {"deteriorating": "↓", "softening": "↘",
                            "stable": "→", "recovering": "↗", "improving": "↑"}
            d = regime.get("drift_direction", "stable")
            print(f"\n  [Regime] {regime.get('regime','?')} "
                  f"drift={d} {drift_marker.get(d,'')} "
                  f"trendiness={regime.get('trendiness_score',0):.2f} "
                  f"exposure={regime.get('exposure_scale',0):.0%}")
            print(f"  [State] {state_result.get('state_summary', '')}")
        # ★ 权威暴露度
        if "allowed_exposure" in state_result:
            ae = state_result["allowed_exposure"]
            print(f"  [AllowedExposure] ★ {ae:.0%} = min(regime, risk, drawdown)")

    # ── AI产业链 ──
    paper = ai_result.get("paper", {})
    if paper:
        print(f"\n  [AI产业链 纸交账户]")
        print(f"  市值: RMB{paper.get('total_value', 0):,.0f}  "
              f"盈亏: RMB{paper.get('total_pnl', 0):+,.0f}  "
              f"({paper.get('total_return_pct', 0):+.2f}%)")

        top5 = paper.get("top5", [])
        if top5:
            names = "  ".join([f"{p['name']}({p['return_pct']:+.1f}%)" for p in top5])
            print(f"  Top5: {names}")

    s = ai_result.get("summary", {})
    if s:
        ob = s.get("overbought_count", 0)
        os_count = s.get("oversold_count", 0)
        print(f"  板块: {s.get('up_count', 0)}up/{s.get('down_count', 0)}down  "
              f"均价+{s.get('avg_change', 0):.2f}%  "
              f"RSI={s.get('avg_rsi', 0)}  "
              f"超买{ob}只/超卖{os_count}只")

    # 橙色预警
    orange_alerts = [a for a in ai_result.get("alerts", []) if a["level"] == "orange"]
    if orange_alerts:
        print(f"\n  [减仓预警 Orange] {len(orange_alerts)}只")
        for a in orange_alerts:
            print(f"  ! {a['code']} {a['name']}  RSI={a.get('rsi','?')}  "
                  f"{a.get('change_pct', 0):+.2f}%  -> {a['suggestion']}")

    # 均线破位
    breakdowns = [a for a in ai_result.get("alerts", []) if a.get("type") == "breakdown"]
    if breakdowns:
        seen = set()
        unique_bd = []
        for a in breakdowns:
            if a["code"] not in seen:
                seen.add(a["code"])
                unique_bd.append(a)
        print(f"\n  [均线破位] {len(unique_bd)}只  -> 减仓1/3等企稳")
        names_bd = "  ".join([f"{a['code']} {a['name']}({a.get('change_pct',0):+.1f}%)"
                              for a in unique_bd[:10]])
        print(f"  {names_bd}")
        if len(unique_bd) > 10:
            print(f"  ...+{len(unique_bd)-10}只")

    # ── 行业轮动 ──
    top5_ind = industry_result.get("top5", [])
    if top5_ind:
        print(f"\n  [行业轮动 Top5]")
        names_ind = "  ->  ".join([
            f"#{i.get('rank', '?')} {i.get('industry', '?')}"
            for i in top5_ind
        ])
        print(f"  {names_ind}")

    # ── 选股模型 ──
    timing = select_result.get("timing", {})
    if timing:
        score = timing.get("score", timing) if isinstance(timing, dict) else timing
        pos = timing.get("position", "") if isinstance(timing, dict) else ""
        print(f"\n  [择时评分] {score}/100  ->  {pos}")

    selections = select_result.get("selections", [])
    funnel_stats = select_result.get("funnel_stats", {})
    if selections:
        stats_line = ""
        if funnel_stats:
            stats_line = (f"  {funnel_stats.get('input_count','?')} -> "
                         f"{funnel_stats.get('scored_count','?')} -> "
                         f"{funnel_stats.get('output_count','?')}")
        print(f"\n  [选股漏斗] {stats_line}  regime={select_result.get('regime', '?')}")
        for s in selections[:10]:
            print(f"  #{s['rank']:<3} {s['code']} {s['name']:<8s} "
                  f"{s['industry']:<6s}  Score={s['score']}")

    # ── 退出系统 ──
    if state_result:
        exit_sys = state_result.get("exit_system", {})
        if exit_sys:
            print(f"\n  [退出系统] "
                  f"breadth={exit_sys.get('breadth_pct',0):.1%} "
                  f"trend={exit_sys.get('breadth_trend','?')} "
                  f"risk={exit_sys.get('risk_overall','?')} ")
            red_leaders = exit_sys.get("leader_exhaustion_red", [])
            if red_leaders:
                print(f"  Leader Exhaustion RED: {red_leaders}")
            if exit_sys.get("concentration"):
                print(f"  Clusters: {exit_sys.get('n_clusters',0)} "
                      f"concentration={exit_sys.get('concentration','?')}")
        # 退出系统触发的自动建议
        exit_actions = state_result.get("exit_actions", [])
        if exit_actions:
            print(f"\n  [退出系统 自动建议]")
            for act in exit_actions:
                print(f"  ! {act['reason']}")
                print(f"    -> {act['suggestion']}")

    # ── 风险预算 ──
    if state_result:
        budget_check = state_result.get("risk_budget_check", {})
        if budget_check:
            passed = budget_check.get("passed", True)
            marker = "OK" if passed else "VIOLATION"
            print(f"\n  [风险预算] {marker}")
            if not passed:
                for v in budget_check.get("violations", []):
                    print(f"  ! {v['message']}")

    # ── 回撤状态 ──
    try:
        from src.state_manager import get_state
        sm = get_state()
        dd = sm.get("drawdown_status") or {}
        if dd.get("tier", "normal") != "normal":
            tier_icon = {"yellow": "黄", "red": "红", "survival": "生存"}
            print(f"\n  [回撤控制] {tier_icon.get(dd['tier'], '?')} "
                  f"dd={dd.get('drawdown_pct',0):.1%} "
                  f"peak={dd.get('peak_equity',0):,.0f} "
                  f"cap={dd.get('tier','normal')}")
    except Exception:
        pass

    print()
    print("=" * 70)
    print(f"  完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)


# ═══════════════════════════════════════════════
# 数据完整性校验
# ═══════════════════════════════════════════════

def check_data_integrity(codes: list, max_gap_days: int = 3,
                         max_jump_pct: float = 15.0) -> dict:
    """每日数据质量校验，异常时阻止 state sync"""
    from datetime import date
    from src.data_fetcher import _load_cache
    from src.config import DAILY_DIR

    results = {"passed": True, "checks": {}, "warnings": []}
    today = date.today()

    if not codes:
        return results

    missing = 0
    gaps = []
    jumps = 0
    total = 0

    for code in codes:
        df = _load_cache(code, DAILY_DIR)
        if df is None or df.empty or "close" not in df.columns:
            missing += 1
            continue
        total += 1
        if len(df) < 2:
            continue
        latest = df.index.max()
        gap = (today - pd.Timestamp(latest).date()).days
        gaps.append(max(0, gap))
        # 只检查最近5天的价格跳动（避免历史数据中的除权除息误报）
        recent = df["close"].iloc[-5:] if len(df) >= 5 else df["close"]
        daily_pct = recent.pct_change().abs() * 100
        jumps += int((daily_pct.dropna() > max_jump_pct).sum())

    total_codes = len(codes)
    missing_ratio = missing / max(total_codes, 1)
    max_gap = max(gaps) if gaps else 999
    avg_gap = sum(gaps) / len(gaps) if gaps else 999

    results["checks"] = {
        "missing_ratio": round(missing_ratio, 3),
        "missing_count": missing,
        "total_codes": total_codes,
        "max_gap_days": max_gap,
        "avg_gap_days": round(avg_gap, 1),
        "price_jumps": jumps,
    }

    if missing_ratio > 0.50:
        results["passed"] = False
        results["warnings"].append(f"数据缺失率{missing_ratio:.0%}, 超过50%阈值")
    if max_gap > max_gap_days:
        results["passed"] = False
        results["warnings"].append(f"数据最大延迟{max_gap}天, 超过{max_gap_days}天阈值")
    if jumps > total * 0.05:
        results["passed"] = False
        results["warnings"].append(f"价格异常跳动{jumps}次, 超过5%阈值")

    return results


# ═══════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════

def main():
    import argparse
    parser = argparse.ArgumentParser(description="每日收盘工作流")
    parser.add_argument("--skip-update", action="store_true", help="跳过数据更新")
    parser.add_argument("--intraday", action="store_true", help="盘中实时刷新关注池行情")
    parser.add_argument("--save", action="store_true", help="保存汇总报告JSON")
    args = parser.parse_args()

    t0 = time.time()

    # Step 0: 数据层初始化 + 健康检查
    from src.state_manager import get_state
    _step_start("0_init")

    # ── Explicit SourcePool init (with timeout) ──
    try:
        from src.data_sources import get_source_pool
        _step_start("0a_SourcePool_init")
        pool = get_source_pool(initialize=True, timeout=15.0)
        _step_end("0a_SourcePool_init")
        logger.info(f"  SourcePool: {len(pool.sources)} sources ready")
    except Exception as e:
        logger.warning(f"  SourcePool init skipped: {e}")

    # ── Health check (advisory only — does NOT block) ──
    try:
        from src.state_manager import run_health_check
        _step_start("0b_health_check")
        run_health_check(timeout=10.0)
        _step_end("0b_health_check")
    except Exception as e:
        logger.warning(f"  健康检查跳过: {e}")

    sm = get_state()
    dl = sm.get("system_health", "data_layer")
    _step_end("0_init")

    # ── Degraded mode: advisory failures don't stop workflow ──
    if dl == "down":
        logger.warning("  部分数据源不可用，Sina直连仍可工作 — 继续运行")
        degraded = False  # Sina fallback works even when others are down
    else:
        degraded = False

    # Step A: 数据完整性快照 (每次运行记录，不阻塞)
    _step_start("A_data_integrity")
    audit_log = {"date": str(date.today()), "steps": {}, "integrity": {}}
    try:
        total_codes = 0
        valid, empty, short, stale_count = 0, 0, 0, 0
        today_str = str(date.today())
        for subdir in DAILY_DIR.iterdir():
            if not subdir.is_dir() or subdir.name == "idx":
                continue
            for f in subdir.iterdir():
                code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
                if code.isdigit() and len(code) == 6:
                    total_codes += 1
        audit_log["integrity"] = {"universe_total": total_codes}
        logger.info(f"  Universe snapshot: {total_codes} stocks in cache")
    except Exception as e:
        logger.warning(f"  Integrity snapshot skipped: {e}")
        audit_log["integrity"] = {"error": str(e)}
    _step_end("A_data_integrity")

    # Step 1: 数据更新
    _step_start("1_update_data")
    if args.skip_update or degraded:
        reason = "--skip-update" if args.skip_update else "数据层不可用"
        logger.info(f"[1/6] 跳过数据更新 ({reason})")
    else:
        step_update_data()
    _step_end("1_update_data")

    # Step 1.5: 盘中实时行情
    _step_start("1.5_intraday")
    intraday_quotes = []
    if args.intraday:
        intraday_quotes = step_intraday_update()
    else:
        logger.info("[1.5] 跳过盘中实时行情 (--intraday 启用)")
    _step_end("1.5_intraday")

    # Step 2: AI产业链预警（V7: degraded/emergency 模式下跳过）
    _step_start("2_ai_chain_alert")
    from src.degraded_mode import get_mode_behaviors, assess_operating_mode
    _op_mode, _ = assess_operating_mode()
    _behaviors = get_mode_behaviors(_op_mode)
    if _behaviors.get("ai_chain"):
        ai_result = step_ai_chain_alert()
    else:
        logger.info(f"  AI chain SKIPPED (operating mode: {_op_mode})")
        ai_result = {"alerts": [], "paper": {}, "summary": {"stock_count": 0}}
    _step_end("2_ai_chain_alert")

    orange_count = sum(1 for a in ai_result.get("alerts", []) if a["level"] == "orange")
    bd_count = len(set(a["code"] for a in ai_result.get("alerts", []) if a.get("type") == "breakdown"))
    paper = ai_result.get("paper", {})
    s = ai_result.get("summary", {})
    logger.info(f"  AI链: {s.get('stock_count', 0)}只 | "
                f"纸交 {paper.get('total_return_pct', 0):+.2f}% | "
                f"Orange {orange_count} | 破位 {bd_count}")

    # Step 3: 仓位日报
    _step_start("3_position_plan")
    position_result = step_position_plan()
    _step_end("3_position_plan")

    # Step 3b: Position Lifecycle Registry (事实层快照)
    _step_start("3b_position_registry")
    try:
        from src.position_registry import record_snapshot, REGISTRY_PATH

        # Parse current holdings from position plan
        registry_holdings = {}
        for s in position_result.get("stocks", []):
            code = s.get("code", "")
            shares = s.get("shares", 0)
            if not code or not shares:
                continue
            # Preserve entry_date from previous registry snapshot
            entry_date = date.today()
            entry_price = s.get("close", 0) or 0
            if REGISTRY_PATH.exists():
                existing = pd.read_parquet(REGISTRY_PATH)
                prev = existing[existing["code"] == code]
                if not prev.empty:
                    prev_last = prev.sort_index().iloc[-1]
                    entry_date = prev_last.get("entry_date", date.today())
                    entry_price = prev_last.get("entry_price", entry_price)
            registry_holdings[code] = {
                "shares": shares,
                "entry_date": entry_date,
                "entry_price": entry_price,
            }

        if registry_holdings:
            record_snapshot(registry_holdings, snapshot_date=date.today())
    except Exception as e:
        logger.warning(f"  PositionRegistry: {e}")
    _step_end("3b_position_registry")

    # Step 3c: State Machine — classify positions (v1: based on holding_days)
    _step_start("3c_state_machine")
    try:
        from src.state_machine import update_states
        update_states(snapshot_date=date.today())
    except Exception as e:
        logger.warning(f"  StateMachine: {e}")
    _step_end("3c_state_machine")

    # Step 3d: Decision Engine — Day10/Winner/Exit/Allocation (V7 logic)
    _step_start("3d_decision_engine")
    try:
        from src.decision_engine import update_decisions
        update_decisions(snapshot_date=date.today())
    except Exception as e:
        logger.warning(f"  DecisionEngine: {e}")
    _step_end("3d_decision_engine")

    # Step 3e: Winner Registry — aggregate winner statistics
    _step_start("3e_winner_registry")
    try:
        from src.winner_registry import update_winner_registry
        update_winner_registry(snapshot_date=date.today())
    except Exception as e:
        logger.warning(f"  WinnerRegistry: {e}")
    _step_end("3e_winner_registry")

    # Step 3f: Environment Layer — NORMAL/CAUTION/DEFENSE
    _step_start("3f_env_layer")
    try:
        from src.env_layer import update_env_state
        update_env_state(snapshot_date=date.today())
    except Exception as e:
        logger.warning(f"  EnvLayer: {e}")
    _step_end("3f_env_layer")

    # Step 4: 行业轮动
    _step_start("4_industry_ranking")
    industry_result = step_industry_ranking()
    _step_end("4_industry_ranking")

    # Step 5: 选股模型
    _step_start("5_stock_selection")
    select_result = step_stock_selection()
    _step_end("5_stock_selection")

    # Step 5p: Position Function Shadow — Factory candidates → Position scoring/sizing
    # (inserted after Step 5, before Step 5g; shadow mode only, no real trading)
    _step_start("5p_position_shadow")
    try:
        from src.production_position_engine import (
            run_position_production, validate_frozen_industry_map,
            build_factory_candidate_pool, is_genuine_factory_signal,
        )
        from src.shadow_mode import capture_position
        from src.cache_manager import CacheManager
        from src.config import DATA_DIR

        # ── Frozen map validation ──
        cm = CacheManager(DATA_DIR)
        active_codes = set()
        daily_root = DATA_DIR / "daily"
        if daily_root.exists():
            for subdir in daily_root.iterdir():
                if not subdir.is_dir() or subdir.name == "idx":
                    continue
                for f in subdir.iterdir():
                    code = f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
                    if code.isdigit() and len(code) == 6:
                        active_codes.add(code)

        map_val = validate_frozen_industry_map(active_universe=active_codes)
        if not map_val["passed"]:
            logger.error(f"  Position Shadow ABORTED: frozen map validation failed")
            logger.error(f"  Errors: {map_val['errors']}")
        else:
            logger.info(
                f"  Frozen map: hash={map_val['actual_hash'][:16]}... "
                f"industries={map_val['industry_count']} "
                f"coverage={map_val['daily_coverage']:.2%}"
            )

            # ── Industry map (use frozen map, not legacy) ──
            industry_map = {}
            try:
                frozen_df = pd.read_parquet(DATA_DIR / "static" / "industry_map_sw_l1_frozen.parquet")
                for _, row in frozen_df.iterrows():
                    code = str(row['stock_code']).zfill(6)
                    industry_map[code] = row['industry']
            except Exception as e:
                raise RuntimeError(f"Frozen industry map reload failed: {e}") from e

            # ── Factory signals (rolling PIT) ──
            factory_signals = {}
            signal_month = None
            signal_history = pd.DataFrame()
            lifecycle_df = pd.DataFrame()
            try:
                from src.factory_detector import (
                    build_pit_signal_maps, get_available_signal_month,
                )
                lifecycle_path = DATA_DIR / "winner_lifecycle.parquet"
                if lifecycle_path.exists():
                    lifecycle_df = pd.read_parquet(lifecycle_path)
                    lifecycle_df.index = pd.to_datetime(lifecycle_df.index)
                    # Use frozen map for code→industry (not legacy get_industry_mapping)
                    lifecycle_df['ind'] = lifecycle_df['code'].map(industry_map).fillna('?')
                    state_map, signal_available, signal_history = build_pit_signal_maps(
                        lifecycle_df, industry_map
                    )
                    signal_month = get_available_signal_month(
                        pd.Timestamp(date.today()), signal_available
                    )
                    factory_signals = state_map.get(signal_month, {}) if signal_month else {}
                    logger.info(f"  Factory signals: {len(factory_signals)} industries "
                                f"(month={signal_month})")
                else:
                    logger.warning("  winner_lifecycle.parquet not found, using defaults")
            except Exception as e:
                logger.warning(f"  Factory signals skipped: {e}")

            # ── Build the real Factory PIT candidate universe ──
            market_data = {}
            candidate_codes = []
            if not lifecycle_df.empty and "winner_flag" in lifecycle_df.columns:
                cutoff = pd.Timestamp(date.today())
                ages = (cutoff - lifecycle_df.index).days
                winner_rows = lifecycle_df[
                    (lifecycle_df.index <= cutoff)
                    & (lifecycle_df.index >= cutoff - pd.Timedelta(days=90))
                    & (ages >= 14)
                    & (lifecycle_df["winner_flag"] == "WINNER")
                ]
                candidate_codes = sorted(
                    set(winner_rows["code"].astype(str).str.zfill(6).tolist())
                )
            candidate_codes = sorted(set(candidate_codes).union({
                s.get("code", "") for s in position_result.get("stocks", []) if s.get("code")
            }))
            for code in candidate_codes:
                df = cm.read_daily(code)
                if df is not None and not df.empty and len(df) > 60:
                    market_data[code] = df.sort_index()

            factory_candidates = build_factory_candidate_pool(
                trade_date=date.today(),
                lifecycle_df=lifecycle_df,
                market_data=market_data,
                industry_map=industry_map,
                factory_signals=factory_signals,
                signal_history=signal_history,
                signal_month=signal_month or "",
                stock_names={
                    s.get("code", ""): s.get("name", "")
                    for s in select_result.get("selections", [])
                },
                max_candidates=30,
            )
            logger.info(
                f"  Factory PIT pool: {len(factory_candidates)} candidates "
                f"from {len(candidate_codes)} lagged WINNER codes"
            )

            # ── Current positions ──
            current_positions = []
            registry_df = pd.DataFrame()
            try:
                from src.position_registry import read_registry
                registry_df = read_registry(end_date=date.today())
                if registry_df.index.name == "date":
                    registry_df = registry_df.reset_index()
                if not registry_df.empty:
                    registry_df["date"] = pd.to_datetime(registry_df["date"])
            except Exception as e:
                logger.warning(f"  Position lifecycle unavailable: {e}")
            for s in position_result.get("stocks", []):
                code = s.get("code", "")
                if code:
                    lifecycle = {}
                    if not registry_df.empty:
                        code_hist = registry_df[registry_df["code"] == code].sort_values("date")
                        if not code_hist.empty:
                            latest = code_hist.iloc[-1]
                            lifecycle = {
                                "holding_days": int(latest.get("holding_days", 0) or 0),
                                "cum_return": float(latest.get("cum_return", 0) or 0),
                                "winner_flag": latest.get("winner_flag", "NEUTRAL"),
                                "exit_signal": latest.get("exit_signal", "")
                                if pd.notna(latest.get("exit_signal", "")) else "",
                            }
                            if lifecycle["holding_days"] >= 60:
                                d60_idx = (code_hist["holding_days"] - 60).abs().idxmin()
                                lifecycle["d60_return"] = float(
                                    code_hist.loc[d60_idx].get("cum_return", lifecycle["cum_return"])
                                )
                                around = code_hist[
                                    code_hist["holding_days"].between(50, 70)
                                ]
                                if len(around) >= 2:
                                    lifecycle["d60_slope"] = float(
                                        around.iloc[-1]["cum_return"] - around.iloc[0]["cum_return"]
                                    )
                    current_positions.append({
                        "code": code,
                        "name": s.get("name", ""),
                        "shares": s.get("shares", 0),
                        "current_price": s.get("close", s.get("current_price", 0)),
                        "market_value": s.get("market_value",
                            s.get("shares", 0) * s.get("close", 0)),
                        "industry": industry_map.get(code, ""),
                        "is_genuine_factory": is_genuine_factory_signal(
                            signal_history,
                            industry_map.get(code, ""),
                            signal_month or "",
                        ),
                        **lifecycle,
                    })

            # ── Risk state ──
            risk_state = "NORMAL"
            try:
                from src.env_layer import get_current_env
                env = get_current_env()
                risk_state = env.get("env_state", "NORMAL")
            except Exception:
                pass

            # ── Run Position Production ──
            account_cash = position_result.get("cash")
            holdings_value = sum(p.get("market_value", 0) for p in current_positions)
            total_equity = holdings_value + (account_cash or 0)
            if total_equity <= 0:
                total_equity = 1_000_000

            pos_result = run_position_production(
                trade_date=date.today(),
                factory_candidates=factory_candidates,
                current_positions=current_positions,
                cash=account_cash,
                total_equity=total_equity,
                risk_state=risk_state,
                market_data=market_data,
                industry_map=industry_map,
                factory_signals=factory_signals,
                mode="shadow",
            )

            # ── Capture to shadow ──
            op_mode_str = "full"
            try:
                op_mode_str = str(_op_mode)
            except NameError:
                pass
            capture_position(
                position_result=pos_result,
                factory_result={
                    "selections": factory_candidates,
                    "source": "factory_v3_pit_winner_gate",
                },
                context={
                    "risk_state": risk_state,
                    "operating_mode": op_mode_str,
                },
            )

            logger.info(
                f"  Position Shadow: {pos_result.candidate_count} candidates → "
                f"{len(pos_result.selected)} selected, "
                f"{len(pos_result.orders)} orders"
            )
    except Exception as e:
        logger.warning(f"  Position Shadow: {e}")
        import traceback
        logger.debug(traceback.format_exc())
    _step_end("5p_position_shadow")

    # Step 5g: Shadow Mode — 记账不交易，验证全链路
    # (moved after Step 5 because it needs select_result)
    _step_start("5g_shadow_mode")
    try:
        from src.shadow_mode import run_shadow_capture
        run_shadow_capture(
            select_result=select_result,
            position_result=position_result,
        )
    except Exception as e:
        logger.warning(f"  Shadow: {e}")
    _step_end("5g_shadow_mode")

    # ── P0+P1 审计：填充 + 落盘 ──
    try:
        # Universe tracking
        uc = sorted(set(
            f.stem.split("_")[0] if "_" in f.stem else f.stem[:6]
            for subdir in DAILY_DIR.iterdir() if subdir.is_dir() and subdir.name != "idx"
            for f in subdir.iterdir()
            if f.stem.split("_")[0].isdigit() and len(f.stem.split("_")[0]) == 6
        ))
        audit_log["universe"] = {"count": len(uc)}
        audit_log["funnel"] = select_result.get("funnel_stats", {})
        selections = select_result.get("selections", [])
        audit_log["selection"] = {
            "top20": [s.get("code","") for s in selections],
            "count": len(selections),
        }
        audit_log["steps"] = {"total_time_s": round(time.time() - t0, 1)}
        # state_result comes later from step 6
        # Save
        ad = OUTPUT_DIR / "audit"; ad.mkdir(parents=True, exist_ok=True)
        ap = ad / f"audit_{date.today().strftime('%Y%m%d')}.json"
        ap.write_text(json.dumps(audit_log, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"审计日志: {ap} (universe={len(uc)}, top15={audit_log['funnel']['final_top15']})")
    except Exception as e:
        logger.warning(f"审计日志失败: {e}")

    # 数据完整性校验（state sync 之前，数据坏了就阻止写入）
    pool_codes = []
    for wl_name in ["watchlist_ai_chain.txt", "watchlist.txt"]:
        wl = ROOT / wl_name
        if wl.exists():
            for line in wl.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line and not line.startswith("#"):
                    pool_codes.append(line[:6])
    pool_codes = list(set(pool_codes))

    integrity = check_data_integrity(pool_codes, max_jump_pct=20.0)
    c = integrity.get("checks", {})
    logger.info(f"数据完整性: missing={c.get('missing_ratio', 1.0):.0%}({c.get('missing_count', '?')}/{c.get('total_codes', len(pool_codes))}) "
                f"gap={c.get('max_gap_days', '?')}d avg={c.get('avg_gap_days', '?')}d jumps={c.get('price_jumps', '?')}")
    if not integrity["passed"]:
        for w in integrity["warnings"]:
            logger.error(f"数据校验失败: {w}")
        logger.error("数据完整性不通过，跳过 state sync")
        state_result = {"date": str(date.today()), "error": "data_integrity_failed",
                        "integrity": integrity}
    else:
        # Step 6: 退出系统 + Regime + State 同步 → state.json
        _step_start("6_state_sync")
        state_result = step_state_sync(ai_result=ai_result, position_result=position_result)
        _step_end("6_state_sync")

        # Update audit log with state info
        try:
            audit_log["state"] = {"regime": state_result.get("regime", {}).get("regime", "?")}
            ap = OUTPUT_DIR / "audit" / f"audit_{date.today().strftime('%Y%m%d')}.json"
            ap.write_text(json.dumps(audit_log, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass

    # 汇总
    print_summary(ai_result, industry_result, select_result, state_result)

    # 保存
    if args.save:
        report_dir = OUTPUT_DIR / "daily"
        report_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "date": str(date.today()),
            "generated_at": datetime.now().isoformat(),
            "ai_chain": ai_result,
            "position_plan": position_result,
            "industry": industry_result,
            "selection": select_result,
            "state": state_result,
        }
        report_path = report_dir / f"workflow_{date.today().strftime('%Y%m%d')}.json"
        report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"汇总报告: {report_path}")

    # ── Behavioral Telemetry Snapshot ──
    try:
        from src.state_manager import get_state as _bsm
        bsm = _bsm()
        today_str = str(date.today())

        # Collect behavioral metrics
        regime_info = state_result.get("regime", {})
        lc = state_result.get("lifecycle", {})
        oq = state_result.get("opportunity_quality", {})
        vel = state_result.get("exposure_velocity", {})
        holding = state_result.get("holding_info", {})

        blend = regime_info.get("trendiness_score", 0.5)  # approximate
        try:
            from src.stock_selector import compute_regime_modulation
            rm = compute_regime_modulation(
                trendiness=regime_info.get("trendiness_score", 0.5),
                drift_velocity=regime_info.get("drift_velocity", 0.0),
                drift_direction=regime_info.get("drift_direction", "stable"),
                drift_confidence=regime_info.get("drift_confidence", "low"),
            )
            blend = rm["blend_factor"]
        except Exception:
            pass

        # Replacement vs yesterday
        today_codes = {s.get("code", "") for s in select_result.get("selections", [])}
        yesterday_codes = set(bsm.get("candidate_persistence", {}).get("codes", {}).keys())
        replacements = len(today_codes - yesterday_codes)
        overlap = len(today_codes & yesterday_codes)
        overlap_ratio = overlap / max(len(today_codes | yesterday_codes), 1)

        # Exit stance
        exit_stance = "normal"
        if holding:
            stances = [h.get("exit_tolerance", "normal") for h in holding.values()]
            if stances:
                from collections import Counter
                exit_stance = Counter(stances).most_common(1)[0][0]

        snapshot = {
            "date": today_str,
            "blend": round(blend, 4),
            "effective_trendiness": lc.get("fragmentation_score", 0.5),
            "regime_label": rm.get("regime_label", "?") if 'rm' in dir() else "?",
            "oq_score": oq.get("score", 0.5),
            "oq_grade": oq.get("grade", "normal"),
            "exit_stance": exit_stance,
            "allowed_exposure": float(state_result.get("allowed_exposure", state_result.get("allowed_exposure", 0.5))),
            "velocity_modifier": vel.get("velocity_modifier", 0.0),
            "candidate_count": len(today_codes),
            "replacements": replacements,
            "overlap_ratio": round(overlap_ratio, 4),
            "n_positions": len(position_result.get("stocks", [])),
            "lifecycle_fragmentation": lc.get("fragmentation_score", 0.5),
            "lifecycle_breadth": lc.get("breadth_quality", 0.5),
            "lifecycle_coherence": lc.get("coherence", 0.5),
            "risk_mode": state_result.get("risk", {}).get("mode", "normal") if isinstance(state_result.get("risk"), dict) else "normal",
        }

        # Append to behavioral CSV
        csv_path = OUTPUT_DIR / "telemetry" / "behavioral_snapshot.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        import csv
        is_new = not csv_path.exists()
        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=snapshot.keys())
            if is_new:
                writer.writeheader()
            writer.writerow(snapshot)

        logger.info(f"Behavioral snapshot: {csv_path} ({len(snapshot)} fields)")
    except Exception as e:
        logger.debug(f"Behavioral snapshot: {e}")

    elapsed = time.time() - t0
    logger.info(f"[TIMER] ====== TOTAL WORKFLOW: {elapsed:.1f}s ======")


if __name__ == "__main__":
    main()
