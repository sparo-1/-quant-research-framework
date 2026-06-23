"""
Vibe-Trading 数据层适配器 — Sprint Overlay 专用
================================================
独立实验模块，不修改 src/ 或 Factory 架构。
提供全A股(含北交所+301xxx)日线数据获取能力。

用法:
    from experiments.sprint_overlay.data_vibe import VibeDataSource
    ds = VibeDataSource()
    df = ds.get_daily("600460", "2026-06-01", "2026-06-23")
    batch = ds.get_batch(["600460","300570","839725"], "2026-06-01", "2026-06-23")
"""

import sys, os
from pathlib import Path
from typing import Optional

# 将 vibe-trading 所在的 site-packages 加入路径 (以防万一)
import site
for sp in site.getsitepackages():
    if sp not in sys.path:
        sys.path.insert(0, sp)

import pandas as pd
import logging
logging.getLogger("backtest").setLevel(logging.WARNING)  # 减少噪音


class VibeDataSource:
    """Vibe-Trading 数据加载器封装, 自动fallback多数据源"""

    def __init__(self, preferred_source: str = "auto"):
        """
        Args:
            preferred_source: "auto"(自动选最优), "tencent", "akshare", "sina", "eastmoney" 等
        """
        from backtest.loaders.registry import resolve_loader, FALLBACK_CHAINS
        self.preferred = preferred_source
        self._loader = None
        self._available = False
        self._init_error = None

        try:
            if preferred_source == "auto":
                self._loader = resolve_loader("a_share")
            else:
                from backtest.loaders.registry import get_loader_cls_with_fallback
                cls = get_loader_cls_with_fallback(preferred_source)
                self._loader = cls()
            self._available = self._loader.is_available()
        except Exception as e:
            self._init_error = str(e)
            self._available = False
            # 尝试逐级 fallback
            for name in ["tencent", "sina", "eastmoney", "akshare"]:
                try:
                    from backtest.loaders.registry import LOADER_REGISTRY, _ensure_registered
                    _ensure_registered()
                    if name in LOADER_REGISTRY:
                        inst = LOADER_REGISTRY[name]()
                        if inst.is_available():
                            self._loader = inst
                            self._available = True
                            self._init_error = None
                            break
                except Exception:
                    continue

    @property
    def available(self) -> bool:
        return self._available

    @property
    def source_name(self) -> str:
        return self._loader.name if self._loader else "none"

    @property
    def error(self) -> Optional[str]:
        return self._init_error

    @staticmethod
    def to_vibe_code(code: str) -> str:
        """将纯数字代码转为 Vibe 格式: '600460' → '600460.SH'"""
        code = code.strip()
        if '.' in code:
            return code
        if code.startswith('6'):
            return f"{code}.SH"
        elif code.startswith('0') or code.startswith('3'):
            return f"{code}.SZ"
        elif code.startswith('8') or code.startswith('4'):
            return f"{code}.BJ"
        return f"{code}.SZ"

    @staticmethod
    def from_vibe_code(vibe_code: str) -> str:
        """'600460.SH' → '600460'"""
        return vibe_code.split('.')[0]

    def get_daily(self, code: str, start_date: str, end_date: str) -> Optional[pd.DataFrame]:
        """获取单只股票日线数据"""
        result = self.get_batch([code], start_date, end_date)
        vibe_code = self.to_vibe_code(code)
        return result.get(vibe_code)

    def get_batch(self, codes: list[str], start_date: str, end_date: str) -> dict[str, pd.DataFrame]:
        """批量获取日线数据

        Returns:
            {vibe_code: DataFrame(index=date, columns=[open,high,low,close,volume])}
        """
        if not self._available:
            return {}

        vibe_codes = [self.to_vibe_code(c) for c in codes]
        try:
            result = self._loader.fetch(vibe_codes, start_date, end_date, interval="1D")
            return result if result else {}
        except Exception as e:
            return {}

    def get_close_series(self, code: str, start_date: str, end_date: str) -> Optional[pd.Series]:
        """获取收盘价序列 (便捷方法)"""
        df = self.get_daily(code, start_date, end_date)
        if df is not None and 'close' in df.columns:
            return df['close']
        return None

    def quick_score(self, code: str, lookback_days: int = 60) -> Optional[dict]:
        """快速计算动量指标 (r5, r10, r30, MA20位置, 量比)"""
        today = pd.Timestamp.now().strftime("%Y-%m-%d")
        start = (pd.Timestamp.now() - pd.Timedelta(days=lookback_days * 2)).strftime("%Y-%m-%d")
        df = self.get_daily(code, start, today)
        if df is None or len(df) < 20:
            return None

        close = df['close']
        tc = float(close.iloc[-1])
        r5 = (tc / float(close.iloc[-6]) - 1) if len(close) >= 6 else 0
        r10 = (tc / float(close.iloc[-11]) - 1) if len(close) >= 11 else 0
        r30 = (tc / float(close.iloc[-31]) - 1) if len(close) >= 31 else 0
        ma20 = float(close.rolling(20).mean().iloc[-1])
        ma20_dist = tc / ma20 - 1

        vol = df['volume']
        v5 = float(vol.tail(5).mean())
        v20 = float(vol.tail(20).mean())
        vol_ratio = v5 / v20 if v20 > 0 else 1

        return {
            'code': code, 'close': tc,
            'r5': r5, 'r10': r10, 'r30': r30,
            'ma20': ma20, 'ma20_dist': ma20_dist,
            'vol_ratio': vol_ratio,
            'above_ma20': tc > ma20,
        }


# ── 快速自检 ──
def self_test():
    """验证数据层是否可用"""
    ds = VibeDataSource()
    print(f"Vibe DataSource: available={ds.available}, source={ds.source_name}")
    if ds.error:
        print(f"  init error: {ds.error}")
    if ds.available:
        # 测试1: 普通A股
        df = ds.get_daily("600460", "2026-06-16", "2026-06-23")
        if df is not None and len(df) > 0:
            print(f"  TEST OK: 士兰微 {len(df)} rows")
        # 测试2: 北交所
        df2 = ds.get_daily("839725", "2026-06-16", "2026-06-23")
        if df2 is not None and len(df2) > 0:
            print(f"  TEST OK: 惠丰钻石(北交所) {len(df2)} rows")
        else:
            print(f"  TEST: 惠丰钻石(北交所) - 无数据(可能停牌)")
        # 测试3: 创业板301
        df3 = ds.get_daily("301217", "2026-06-16", "2026-06-23")
        if df3 is not None and len(df3) > 0:
            print(f"  TEST OK: 铜冠铜箔(301) {len(df3)} rows")
        else:
            print(f"  TEST: 铜冠铜箔(301) - 无数据")
    return ds


if __name__ == "__main__":
    self_test()
