"""
退出系统 — 主线健康度检测 + 龙头衰竭 + 风险簇聚类

核心理念:
  不止选股，更要判断"什么时候该走"。
  当主线开始恶化时，系统主动提醒"你可能看错了"。

三个模块:
  1. 板块宽度恶化 (Breadth Deterioration) — P0
  2. 龙头衰竭检测 (Leader Exhaustion) — P1
  3. 持仓相关性面板 (Correlation Clustering) — P2
"""

import json
from pathlib import Path
from datetime import datetime, timedelta
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from loguru import logger

from src.config import DATA_DIR, DAILY_DIR, OUTPUT_DIR
from src.data_fetcher import _load_cache


# ═══════════════════════════════════════════════════════
# 主线配置
# ═══════════════════════════════════════════════════════

THEME_CONFIG_PATH = Path(__file__).parent.parent / "theme_config.json"

DEFAULT_THEME_CONFIG = {
    "current_theme": "AI产业链",
    "description": "算力底座 + 核心硬件 + 应用落地",
    "risk_mode": "aggressive",
    "position_cap_pct": 0.80,
    "max_single_stock_pct": 0.12,
    "themes": {
        "AI产业链": {
            "watchlist_files": ["watchlist_ai_chain.txt", "watchlist.txt"],
            "leader_codes": ["300308", "688256", "688041", "601138", "603986"],
            "follower_threshold": 0.50,        # 跟风股占比低于此值=宽度恶化
            "breadth_ma_window": 5,            # 宽度均线窗口
            "breadth_warning_level": 0.40,     # 宽度低于40% = 黄色预警
            "breadth_danger_level": 0.25,      # 宽度低于25% = 红色预警
        }
    }
}

def load_theme_config() -> dict:
    """加载主线配置，不存在则创建默认"""
    if THEME_CONFIG_PATH.exists():
        with open(THEME_CONFIG_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    else:
        with open(THEME_CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump(DEFAULT_THEME_CONFIG, f, ensure_ascii=False, indent=2)
        return DEFAULT_THEME_CONFIG


# ═══════════════════════════════════════════════════════
# 数据模型
# ═══════════════════════════════════════════════════════

@dataclass
class BreadthSignal:
    """板块宽度信号"""
    date: str
    theme: str
    breadth_pct: float           # 站上MA20的股票占比
    breadth_ma: float            # 宽度均线
    trend: str                   # expanding / stable / contracting
    above_10d: float             # 站上10日高点占比
    above_20d: float             # 站上20日高点占比
    adv_count: int               # 上涨家数
    dec_count: int               # 下跌家数
    total: int
    warning: str                 # "" / "yellow" / "red"


@dataclass
class LeaderExhaustionSignal:
    """龙头衰竭信号"""
    date: str
    leader_code: str
    leader_name: str
    leader_20d_high: bool        # 龙头是否20日新高
    follower_pct_10d: float      # 跟风股突破10日高点的占比
    volume_diffusion: float      # 成交额扩散度 (跟风股成交占比趋势)
    exhaustion_score: float      # 0-100, 越高越衰竭
    warning: str


@dataclass
class ClusterReport:
    """风险簇报告"""
    date: str
    n_stocks: int
    n_clusters: int              # 独立风险因子数量
    clusters: dict               # {cluster_name: [codes]}
    avg_correlation: float       # 平均股间相关性
    concentration_risk: str      # low / medium / high / extreme


# ═══════════════════════════════════════════════════════
# 模块一: 板块宽度恶化
# ═══════════════════════════════════════════════════════

class BreadthMonitor:
    """
    监测板块内股票站上关键均线/高点的比例。
    当宽度持续萎缩时 → 主线可能正在退潮。
    """

    def __init__(self, theme_config: dict = None):
        self.config = theme_config or load_theme_config()
        self.theme = self.config["current_theme"]
        self.theme_cfg = self.config["themes"].get(self.theme, {})

    def get_theme_codes(self) -> list[str]:
        """获取主线包含的所有股票代码"""
        codes = set()
        for wl_file in self.theme_cfg.get("watchlist_files", []):
            wl_path = Path(__file__).parent.parent / wl_file
            if wl_path.exists():
                for line in wl_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    code = line[:6] if len(line) >= 6 else line
                    codes.add(code)
        return list(codes)

    def compute_breadth(self, date_str: str = "") -> BreadthSignal:
        """
        计算板块宽度:
        - 站上MA20的占比
        - 站上10日/20日高点的占比
        - 涨跌家数比
        """
        codes = self.get_theme_codes()
        if not codes:
            return None

        today = date_str or datetime.now().strftime("%Y-%m-%d")
        ma20_pct = []
        above_10d = []
        above_20d = []
        adv = 0
        dec = 0
        total = 0

        for code in codes:
            df = _load_cache(code, DAILY_DIR)
            if df is None or df.empty:
                continue
            total += 1

            if "close" not in df.columns:
                continue

            close = df["close"]

            # MA20
            if len(close) >= 20:
                ma20 = close.rolling(20).mean().iloc[-1]
                ma20_pct.append(1 if close.iloc[-1] > ma20 else 0)

            # 10日高点
            if len(close) >= 10:
                high10 = close.iloc[-10:].max()
                above_10d.append(1 if close.iloc[-1] >= high10 * 0.98 else 0)

            # 20日高点
            if len(close) >= 20:
                high20 = close.iloc[-20:].max()
                above_20d.append(1 if close.iloc[-1] >= high20 * 0.98 else 0)

            # 涨跌
            if len(close) >= 2:
                if close.iloc[-1] > close.iloc[-2]:
                    adv += 1
                elif close.iloc[-1] < close.iloc[-2]:
                    dec += 1

        if total == 0:
            return None

        bp = sum(ma20_pct) / len(ma20_pct) if ma20_pct else 0
        a10 = sum(above_10d) / len(above_10d) if above_10d else 0
        a20 = sum(above_20d) / len(above_20d) if above_20d else 0

        # 趋势判断
        recent_bp = bp  # 后续可加历史对比
        if recent_bp > 0.55:
            trend = "expanding"
        elif recent_bp > 0.35:
            trend = "stable"
        else:
            trend = "contracting"

        # 预警
        warning = ""
        danger = self.theme_cfg.get("breadth_danger_level", 0.25)
        warn = self.theme_cfg.get("breadth_warning_level", 0.40)
        if recent_bp < danger:
            warning = "red"
        elif recent_bp < warn:
            warning = "yellow"

        return BreadthSignal(
            date=today,
            theme=self.theme,
            breadth_pct=round(bp, 4),
            breadth_ma=round(bp, 4),  # 简化: 单日即MA
            trend=trend,
            above_10d=round(a10, 4),
            above_20d=round(a20, 4),
            adv_count=adv,
            dec_count=dec,
            total=total,
            warning=warning,
        )

    def breadth_history(self, days: int = 20) -> pd.DataFrame:
        """回溯多日宽度变化趋势"""
        codes = self.get_theme_codes()
        rows = []
        for offset in range(days, 0, -1):
            d = (datetime.now() - timedelta(days=offset)).strftime("%Y-%m-%d")
            signal = self.compute_breadth(d)
            if signal:
                rows.append({
                    "date": signal.date,
                    "breadth_pct": signal.breadth_pct,
                    "adv": signal.adv_count,
                    "dec": signal.dec_count,
                    "warning": signal.warning,
                })
        return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════
# 模块二: 龙头衰竭检测
# ═══════════════════════════════════════════════════════

class LeaderExhaustionDetector:
    """
    检测龙头与跟风股的背离:
      - 龙头创20日新高
      - 但板块内 >50% 股票未突破10日高点
      - 成交额扩散减弱
    """

    def __init__(self, theme_config: dict = None):
        self.config = theme_config or load_theme_config()
        self.theme_cfg = self.config["themes"].get(
            self.config["current_theme"], {})
        self.leaders = self.theme_cfg.get("leader_codes", [])
        self.follower_threshold = self.theme_cfg.get("follower_threshold", 0.50)

    def _get_all_codes(self) -> list[str]:
        """获取全部主线股票"""
        codes = set(self.leaders[:])
        for wl_file in self.theme_cfg.get("watchlist_files", []):
            wl_path = Path(__file__).parent.parent / wl_file
            if wl_path.exists():
                for line in wl_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    codes.add(line[:6])
        return list(codes)

    def detect(self, date_str: str = "") -> list[LeaderExhaustionSignal]:
        """检测龙头衰竭信号"""
        codes = self._get_all_codes()
        followers = [c for c in codes if c not in self.leaders]
        today = date_str or datetime.now().strftime("%Y-%m-%d")

        signals = []
        for leader_code in self.leaders:
            leader_df = _load_cache(leader_code, DAILY_DIR)
            if leader_df is None or leader_df.empty or "close" not in leader_df.columns:
                continue

            close = leader_df["close"]
            if len(close) < 20:
                continue

            # 龙头是否20日新高
            high20 = close.iloc[-21:-1].max()
            leader_20d_high = close.iloc[-1] >= high20

            if not leader_20d_high:
                continue

            # 跟风股突破10日高点占比
            follower_10d = 0
            follower_total = 0
            for fc in followers:
                fdf = _load_cache(fc, DAILY_DIR)
                if fdf is None or fdf.empty or "close" not in fdf.columns:
                    continue
                fc_close = fdf["close"]
                if len(fc_close) < 10:
                    continue
                follower_total += 1
                if fc_close.iloc[-1] >= fc_close.iloc[-10:].max() * 0.98:
                    follower_10d += 1

            follower_pct = follower_10d / follower_total if follower_total > 0 else 1.0

            # 成交额扩散 (跟风股成交是否在萎缩)
            vol_diffusion = 1.0
            if follower_total > 0 and "amount" in leader_df.columns:
                leader_vol = leader_df["amount"].iloc[-5:].mean() if len(leader_df) >= 5 else leader_df["amount"].iloc[-1]
                follower_vols = []
                for fc in followers:
                    fdf = _load_cache(fc, DAILY_DIR)
                    if fdf is not None and not fdf.empty and "amount" in fdf.columns:
                        if len(fdf) >= 5:
                            follower_vols.append(fdf["amount"].iloc[-5:].mean())
                if follower_vols and leader_vol > 0:
                    avg_follower_vol = np.mean(follower_vols)
                    vol_diffusion = avg_follower_vol / leader_vol if leader_vol > 0 else 1.0

            # 衰竭评分
            score = 0
            score += (1 - follower_pct) * 60                    # 跟风弱 = 主要信号
            score += max(0, (1 - vol_diffusion)) * 40           # 成交扩散减弱
            score = min(score, 100)

            # 预警
            warning = ""
            if score >= 70:
                warning = "red"
            elif score >= 50:
                warning = "yellow"

            leader_name = self._get_stock_name(leader_code)
            signals.append(LeaderExhaustionSignal(
                date=today,
                leader_code=leader_code,
                leader_name=leader_name,
                leader_20d_high=True,
                follower_pct_10d=round(follower_pct, 3),
                volume_diffusion=round(vol_diffusion, 3),
                exhaustion_score=round(score, 1),
                warning=warning,
            ))

        return signals

    def _get_stock_name(self, code: str) -> str:
        df = _load_cache(code, DAILY_DIR)
        if df is not None and "stock_name" in df.columns:
            return str(df["stock_name"].iloc[0])
        return code


# ═══════════════════════════════════════════════════════
# 模块三: 持仓相关性面板
# ═══════════════════════════════════════════════════════

class CorrelationPanel:
    """
    计算持仓收益相关性 → 聚类 → 识别真正的独立风险因子数量。
    17只股票可能实际上只有2-3个风险簇。
    """

    def __init__(self, holdings: dict[str, str] = None):
        """
        holdings: {code: name}
        """
        self.holdings = holdings or {}

    def compute(self, lookback_days: int = 60) -> ClusterReport:
        """计算相关性矩阵并聚类"""
        codes = list(self.holdings.keys())
        returns = {}

        for code in codes:
            df = _load_cache(code, DAILY_DIR)
            if df is None or df.empty or "close" not in df.columns:
                continue
            if len(df) < lookback_days:
                continue
            ret = df["close"].pct_change().dropna().iloc[-lookback_days:]
            if len(ret) >= 30:
                returns[code] = ret

        if len(returns) < 5:
            return ClusterReport(
                date=datetime.now().strftime("%Y-%m-%d"),
                n_stocks=len(codes), n_clusters=0,
                clusters={}, avg_correlation=0,
                concentration_risk="unknown",
            )

        # 构建收益矩阵
        ret_df = pd.DataFrame(returns)
        corr_matrix = ret_df.corr()

        # 简单聚类: 相关性 > 0.6 的归为一簇
        threshold = 0.6
        assigned = set()
        clusters = {}
        cluster_id = 0

        for code in codes:
            if code in assigned or code not in corr_matrix.columns:
                continue
            cluster_id += 1
            # 找到与当前股票高相关的所有股票
            cluster_members = [code]
            assigned.add(code)
            for other in codes:
                if other in assigned or other not in corr_matrix.columns:
                    continue
                if corr_matrix.loc[code, other] >= threshold:
                    cluster_members.append(other)
                    assigned.add(other)

            name = f"Cluster_{cluster_id}"
            # 用第一个股票的名字命名
            first_name = self.holdings.get(cluster_members[0], cluster_members[0])
            clusters[name] = {
                "name": f"风险簇{cluster_id} ({first_name}系)",
                "codes": cluster_members,
                "stocks": [f"{c}({self.holdings.get(c, '?')})" for c in cluster_members],
                "avg_intra_corr": round(corr_matrix.loc[
                    cluster_members, cluster_members].values.mean(), 3),
                "weight_pct": round(len(cluster_members) / len(codes) * 100, 1),
            }

        avg_corr = corr_matrix.values[np.triu_indices_from(corr_matrix.values, 1)].mean()

        # 风险集中度
        if len(clusters) <= 2:
            risk = "extreme"
        elif len(clusters) <= 3:
            risk = "high"
        elif len(clusters) <= 5:
            risk = "medium"
        else:
            risk = "low"

        return ClusterReport(
            date=datetime.now().strftime("%Y-%m-%d"),
            n_stocks=len(codes),
            n_clusters=len(clusters),
            clusters=clusters,
            avg_correlation=round(float(avg_corr), 3),
            concentration_risk=risk,
        )


# ═══════════════════════════════════════════════════════
# 汇总: 退出系统一键诊断
# ═══════════════════════════════════════════════════════

@dataclass
class ExitSystemReport:
    """退出系统综合诊断报告"""
    timestamp: str
    theme: str
    breadth: Optional[BreadthSignal]
    leader_exhaustion: list[LeaderExhaustionSignal]
    correlation: Optional[ClusterReport]
    overall_risk: str          # low / medium / high / critical
    summary: str


def run_exit_diagnosis(holdings: dict[str, str] = None) -> ExitSystemReport:
    """
    运行完整的退出系统诊断
    """
    config = load_theme_config()
    theme = config["current_theme"]

    # 1. 板块宽度
    try:
        bm = BreadthMonitor(config)
        breadth = bm.compute_breadth()
    except Exception as e:
        logger.error(f"板块宽度计算失败: {e}")
        breadth = None

    # 2. 龙头衰竭
    try:
        led = LeaderExhaustionDetector(config)
        exhaustion = led.detect()
    except Exception as e:
        logger.error(f"龙头衰竭检测失败: {e}")
        exhaustion = []

    # 3. 相关性面板
    try:
        cp = CorrelationPanel(holdings)
        corr = cp.compute()
    except Exception as e:
        logger.error(f"相关性面板计算失败: {e}")
        corr = None

    # 4. 综合风险评级
    risk_signals = 0
    if breadth and breadth.warning == "red":
        risk_signals += 3
    elif breadth and breadth.warning == "yellow":
        risk_signals += 1

    for sig in exhaustion:
        if sig.warning == "red":
            risk_signals += 2
        elif sig.warning == "yellow":
            risk_signals += 1

    if corr and corr.concentration_risk in ("extreme", "high"):
        risk_signals += 2
    elif corr and corr.concentration_risk == "medium":
        risk_signals += 1

    if risk_signals >= 5:
        overall = "critical"
    elif risk_signals >= 3:
        overall = "high"
    elif risk_signals >= 1:
        overall = "medium"
    else:
        overall = "low"

    # 5. 摘要
    parts = [f"主线[{theme}]"]
    if breadth:
        parts.append(f"宽度={breadth.breadth_pct:.0%}({breadth.trend})")
        if breadth.warning:
            parts.append(f"宽度预警:{breadth.warning}")
    if exhaustion:
        reds = [s for s in exhaustion if s.warning == "red"]
        if reds:
            parts.append(f"龙头衰竭:{len(reds)}只红色")
    if corr:
        parts.append(f"风险簇={corr.n_clusters}个, 集中度={corr.concentration_risk}")
        parts.append(f"平均相关性={corr.avg_correlation:.2f}")
    parts.append(f"综合风险:{overall}")

    # 6. 同步到统一状态中心
    try:
        from src.state_manager import get_state
        sm = get_state()
        red_leaders = [s.leader_code for s in exhaustion if s.warning == "red"]
        ylw_leaders = [s.leader_code for s in exhaustion if s.warning == "yellow"]
        follower_pct = min([s.follower_pct_10d for s in exhaustion]) if exhaustion else 0.5
        sm.update_theme_health(
            breadth_pct=breadth.breadth_pct if breadth else 0,
            breadth_trend=breadth.trend if breadth else "unknown",
            red_leaders=red_leaders,
            yellow_leaders=ylw_leaders,
            follower_pct=follower_pct,
            clusters=corr.n_clusters if corr else 0,
            concentration=corr.concentration_risk if corr else "unknown",
            avg_corr=corr.avg_correlation if corr else 0,
        )
        if overall in ("critical", "high"):
            sm.add_warning(f"退出系统综合风险={overall}")
        if red_leaders:
            sm.add_warning(f"龙头衰竭RED: {red_leaders}")
        if breadth and breadth.trend == "contracting":
            sm.add_warning(f"板块宽度收缩: {breadth.breadth_pct:.0%}")
    except Exception as e:
        logger.debug(f"状态中心同步跳过: {e}")

    return ExitSystemReport(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        theme=theme,
        breadth=breadth,
        leader_exhaustion=exhaustion,
        correlation=corr,
        overall_risk=overall,
        summary=" | ".join(parts),
    )
