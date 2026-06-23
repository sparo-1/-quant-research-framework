"""
全局配置 — 日频多因子选股策略
"""

from pathlib import Path

# ============ 路径 ============
ROOT_DIR = Path(__file__).parent.parent
DATA_DIR = ROOT_DIR / "data"
DAILY_DIR = DATA_DIR / "daily"
FINANCIAL_DIR = DATA_DIR / "financial"
POOL_DIR = DATA_DIR / "pool"
OUTPUT_DIR = ROOT_DIR / "output"
SIGNAL_DIR = OUTPUT_DIR / "signals"

# ============ 数据 ============
INDEX_CODE = "000906"
INDEX_NAME = "中证800"
START_DATE = "2024-09-24"
END_DATE = None
BENCHMARK_CODE = "000905"
BENCHMARK_NAME = "中证500"

# ============ 股票池过滤 ============
EXCLUDE_ST = True
EXCLUDE_SUSPEND = True
EXCLUDE_NEW_LISTING = True
MIN_LISTING_DAYS = 250
EXCLUDE_LIMIT = True
MIN_DAILY_AMOUNT = 50_000_000

# ============ 因子配置 ============
TURNOVER_OPTIMAL_LOW = 0.05
TURNOVER_OPTIMAL_HIGH = 0.15
WINSORIZE_SIGMA = 3.0
INDUSTRY_NEUTRALIZE = False

# ============ 策略库 ============

# ---- reversal_large：抄底策略（当前使用）----
# 基于2024.9-2026.5 IC分析：短期动量IC全为负，中期趋势IC为正
# 做多端(65): 中期趋势位置 + 超跌反弹
# 做空端(87): 短期追涨 + 超买 + 高波动 + 异常放量
# 回测: +22.10%(全市场Dropout30/3), 回撤-16.41%, 夏普0.49
REVERSAL_LARGE = {
    # === 做多（正IC）===
    "ma_10":        12.0,
    "ma_60":         8.0,
    "min_20":       10.0,
    "min_60":       10.0,
    "max_60":        6.0,
    "sumn_10":       8.0,
    "sumn_20":       6.0,
    "overnight_prem":5.0,

    # === 做空（负IC，负权重）===
    "roc_5":        -12.0,
    "mom_3d":       -10.0,
    "kmid":          -8.0,
    "rsv_10":        -8.0,
    "sump_10":       -7.0,
    "amplitude":     -6.0,
    "std_20":        -6.0,
    "turnover_rate": -6.0,
    "roc_20":        -5.0,
    "rsv_20":        -5.0,
    "rank_20":       -5.0,
    "klen":          -5.0,
    "vol_ratio":     -4.0,
}

# ---- alpha158_full：完整Alpha158镜像（80因子等权，IC分析用）----
ALPHA158_FULL = {}
_alpha158_operators = [
    "roc", "ma", "std", "rsv", "max", "min",
    "cntd", "sump", "sumn", "imax", "imin", "corr",
    "vma", "vstd", "rank", "resi",
]
_alpha158_windows = [5, 10, 20, 30, 60]
for _op in _alpha158_operators:
    for _w in _alpha158_windows:
        ALPHA158_FULL[f"{_op}_{_w}"] = 1.0

# ---- 行业赛道增强版：Top5行业(90天动量) + reversal_large个股 ----
# 回测: +42.47%, 回撤-15.65%, 夏普0.88
REVERSAL_INDUSTRY_90 = REVERSAL_LARGE  # 因子权重相同，行业筛选在backtest层

# ---- 三层次模型：行业基本面过滤 + 技术+基本面因子 + Dropout ----
# 21个 reversal_large 技术因子 + 5个基本面因子
THREE_LAYER = {
    # === 做多（技术）===
    "ma_10":           12.0,
    "ma_60":            8.0,
    "min_20":          10.0,
    "min_60":          10.0,
    "max_60":           6.0,
    "sumn_10":          8.0,
    "sumn_20":          6.0,
    "overnight_prem":   5.0,
    # === 做空（技术）===
    "roc_5":          -12.0,
    "mom_3d":         -10.0,
    "kmid":            -8.0,
    "rsv_10":          -8.0,
    "sump_10":         -7.0,
    "amplitude":       -6.0,
    "std_20":          -6.0,
    "turnover_rate":   -6.0,
    "roc_20":          -5.0,
    "rsv_20":          -5.0,
    "rank_20":         -5.0,
    "klen":            -5.0,
    "vol_ratio":       -4.0,
    # === 做多（基本面）===
    "ep":               8.0,
    "bp":               8.0,
    "roe":              6.0,
    "gross_margin":     5.0,
    "profit_yoy":       5.0,
}

# ---- 策略注册表 ----
STRATEGY_REGISTRY = {
    "reversal_large":       REVERSAL_LARGE,          # ★ 纯个股(全市场)
    "reversal_industry_90": REVERSAL_INDUSTRY_90,    # ★ 赛道增强(Top5/90天)
    "alpha158_full":        ALPHA158_FULL,           # 80因子等权
    "three_layer":          THREE_LAYER,             # ★ 三层次(行业基本面+技术+估值)
}

# ============ 选股 ============
TOP_N = 10
REBALANCE_FREQ = "D"

# ============ 回测 ============
INITIAL_CAPITAL = 1_000_000
COMMISSION_BUY = 0.00025
COMMISSION_SELL = 0.00025
STAMP_TAX = 0.001
STOP_LOSS = 0.06

# ============ 风控 ============
USE_ATR_STOP = False
ATR_MULTIPLIER = 2.0
ATR_PERIOD = 14
USE_MARKET_TIMING = False
MA_PERIOD = 20
MAX_POSITION_RATIO = 1.0

# ============ Dropout 调仓 ============
DEFAULT_TOP_N = 30
DEFAULT_USE_DROPOUT = True
DEFAULT_N_DROP = 3
DEFAULT_HOLD_THRESH = 1

# ============ 行业赛道筛选（实验性，默认关闭）============
USE_INDUSTRY_SELECTION = True     # 启用 90天赛道筛选
INDUSTRY_TOP_K = 5                # Top5 赛道
INDUSTRY_MOM_WINDOW = 90          # 90天动量窗口（最优）

# ============ IC权重（实验性，默认关闭）============
IC_ROLLING_DAYS = 20
IC_UPDATE_INTERVAL = 5

# ============ 市场择时 ============
MARKET_TIMING = {
    "enabled": True,
    "output_dir": str(OUTPUT_DIR / "timing"),
    "trend_ma_periods": [5, 10, 20, 60],
    "volume_window": 20,
    "breadth_window": 5,
    "volatility_window": 20,
    "max_drawdown_window": 20,
    "min_stocks_for_breadth": 200,
    "position_mapping": [
        (70, "重仓", 0.80),
        (50, "半仓", 0.50),
        (30, "轻仓", 0.30),
        (0, "轻仓", 0.20),
    ],
    "conservative_caps": {
        "high_vol_cap": 0.30,
        "poor_breadth_cap": 0.50,
        "panic_reduction": 0.10,
    },
}

# ============ 当前激活 ============
ACTIVE_STRATEGY = "reversal_large"
FACTOR_WEIGHTS = STRATEGY_REGISTRY[ACTIVE_STRATEGY]
