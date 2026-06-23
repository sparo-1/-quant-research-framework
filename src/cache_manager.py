"""
本地缓存管理 — Parquet格式 + 增量合并 + 分片存储

相比旧CSV缓存:
  - 读写快5-10倍
  - 日线按年分片 (2024.parquet, 2025.parquet, 2026.parquet)
  - 增量更新自动合并去重
  - 缓存有效性标记
"""

from pathlib import Path
from datetime import datetime, timedelta, date
from typing import Optional

import pandas as pd
import numpy as np
from loguru import logger


class CacheManager:
    """统一缓存管理器"""

    def __init__(self, base_dir: Path):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)

    # ---- 底层读写 ----

    def _read_parquet(self, path: Path) -> pd.DataFrame | None:
        if not path.exists():
            return None
        try:
            df = pd.read_parquet(path)
            if df.empty:
                return None
            # 如果 index 是日期类型，确保正确
            if df.index.name in ("date", "time", "report_date"):
                try:
                    df.index = pd.to_datetime(df.index)
                except (ValueError, TypeError):
                    pass
            return df
        except Exception as e:
            logger.warning(f"读取缓存失败 {path.name}: {e}")
            return None

    def _write_parquet(self, df: pd.DataFrame, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(path)

    # ---- 日线缓存（按年分片）----

    def _daily_dir(self, code: str) -> Path:
        return self.base_dir / "daily" / code[:3]

    def _daily_path(self, code: str, year: int) -> Path:
        return self._daily_dir(code) / f"{code}_{year}.parquet"

    def _daily_meta_path(self, code: str) -> Path:
        return self._daily_dir(code) / "meta.json"

    def read_daily(self, code: str) -> pd.DataFrame | None:
        """读取某只股票的全部日线（直接路径构造，避免 Windows glob 扫描）"""
        d = self._daily_dir(code)
        if not d.exists():
            return None

        parts = []
        # Direct path construction — avoids slow glob() on Windows
        for year in range(2013, 2027):
            f = d / f"{code}_{year}.parquet"
            if f.exists():
                df = self._read_parquet(f)
                if df is not None:
                    parts.append(df)

        if not parts:
            return None
        combined = pd.concat(parts)
        combined = combined[~combined.index.duplicated(keep="last")]
        return combined.sort_index()

    def write_daily(
        self,
        code: str,
        df: pd.DataFrame,
        merge: bool = True,
    ):
        """写入日线，自动按年分片 + 与已有数据合并"""
        if df.empty:
            return
        if merge:
            existing = self.read_daily(code)
            if existing is not None and not existing.empty:
                df = pd.concat([existing, df])
                df = df[~df.index.duplicated(keep="last")]
                # Ensure datetime index before sorting
                if not isinstance(df.index, pd.DatetimeIndex):
                    df.index = pd.to_datetime(df.index)
                df = df.sort_index()

        # 按年分片写入
        for year, group in df.groupby(df.index.year):
            path = self._daily_path(code, year)
            # 如果已有该年文件，合并后写入
            existing_year = self._read_parquet(path)
            if existing_year is not None:
                group = pd.concat([existing_year, group])
                group = group[~group.index.duplicated(keep="last")]
                group = group.sort_index()
            self._write_parquet(group, path)

    def daily_last_date(self, code: str) -> pd.Timestamp | None:
        """获取某只股票缓存的最新日期"""
        df = self.read_daily(code)
        if df is not None and not df.empty:
            return df.index.max()
        return None

    def daily_date_range(self, code: str) -> tuple[pd.Timestamp, pd.Timestamp] | None:
        df = self.read_daily(code)
        if df is not None and not df.empty:
            return df.index.min(), df.index.max()
        return None

    # ---- 财务数据缓存 ----

    def _financial_path(self, code: str) -> Path:
        d = self.base_dir / "financial"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{code}.parquet"

    def read_financial(self, code: str) -> pd.DataFrame | None:
        return self._read_parquet(self._financial_path(code))

    def write_financial(self, code: str, df: pd.DataFrame):
        if df.empty:
            return
        existing = self.read_financial(code)
        if existing is not None and not existing.empty:
            # 确保索引类型一致，避免 concat 后混合类型无法排序
            if df.index.dtype != existing.index.dtype:
                try:
                    if "report_date" in df.columns:
                        df = df.set_index("report_date")
                    df.index = pd.to_datetime(df.index, errors="coerce")
                except Exception:
                    pass
            df = pd.concat([existing, df])
            df = df[~df.index.duplicated(keep="last")]
            try:
                df = df.sort_index()
            except TypeError:
                df.index = pd.to_datetime(df.index, errors="coerce")
                df = df.sort_index()
        self._write_parquet(df, self._financial_path(code))

    # ---- 估值数据缓存 ----

    def _valuation_path(self, code: str) -> Path:
        d = self.base_dir / "valuation"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{code}.parquet"

    def read_valuation(self, code: str) -> pd.DataFrame | None:
        return self._read_parquet(self._valuation_path(code))

    def write_valuation(self, code: str, df: pd.DataFrame):
        if df.empty:
            return
        existing = self.read_valuation(code)
        if existing is not None and not existing.empty:
            df = pd.concat([existing, df])
            df = df[~df.index.duplicated(keep="last")]
            df = df.sort_index()
        self._write_parquet(df, self._valuation_path(code))

    # ---- 成分股/行业等辅助数据 ----

    def _aux_path(self, name: str) -> Path:
        d = self.base_dir / "aux"
        d.mkdir(parents=True, exist_ok=True)
        return d / f"{name}.parquet"

    def read_aux(self, name: str) -> pd.DataFrame | None:
        return self._read_parquet(self._aux_path(name))

    def write_aux(self, name: str, df: pd.DataFrame):
        if df.empty:
            return
        self._write_parquet(df, self._aux_path(name))

    # ---- 缓存统计 ----

    def stats(self) -> dict:
        """返回缓存统计信息"""
        stats = {"daily_stocks": 0, "financial_stocks": 0, "valuation_stocks": 0}
        daily_dir = self.base_dir / "daily"
        if daily_dir.exists():
            stats["daily_stocks"] = len(list(daily_dir.rglob("*.parquet")))
        fin_dir = self.base_dir / "financial"
        if fin_dir.exists():
            stats["financial_stocks"] = len(list(fin_dir.glob("*.parquet")))
        val_dir = self.base_dir / "valuation"
        if val_dir.exists():
            stats["valuation_stocks"] = len(list(val_dir.glob("*.parquet")))
        return stats


# ============================================================
# CSV → Parquet 迁移工具
# ============================================================

def migrate_csv_to_parquet(csv_dir: Path, cache: CacheManager) -> int:
    """将旧的 CSV 缓存迁移到 Parquet 格式，返回迁移文件数"""
    count = 0
    for csv_file in csv_dir.glob("*.csv"):
        try:
            df = pd.read_csv(csv_file, index_col=0)
            if df.empty:
                continue
            try:
                df.index = pd.to_datetime(df.index)
            except (ValueError, TypeError):
                pass

            code = csv_file.stem  # 文件名即股票代码

            # 判断类型
            if "roe" in df.columns or "gross_margin" in df.columns:
                cache.write_financial(code, df)
            elif "pe_ttm" in df.columns or "pb" in df.columns:
                cache.write_valuation(code, df)
            elif "close" in df.columns or "收盘" in df.columns:
                cache.write_daily(code, df)
            else:
                cache.write_aux(code, df)
            count += 1
        except Exception as e:
            logger.warning(f"迁移失败 {csv_file.name}: {e}")
    return count
