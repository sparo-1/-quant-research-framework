# Stock-Selector 量化选股系统 — 架构全景文档

## 零、当前状态 (2026-05-28)

### 实盘持仓 (17只, 800万可部署)

| 代码 | 名称 | 板块 | 备注 |
|------|------|------|------|
| 300308 | 中际旭创 | 光模块 | |
| 300502 | 新易盛 | 光模块 | |
| 002281 | 光迅科技 | 光模块 | |
| 688256 | 寒武纪 | AI芯片 | |
| 688041 | 海光信息 | x86/DCU | |
| 603986 | 兆易创新 | 存储/MCU | |
| 688008 | 澜起科技 | 内存接口 | |
| 002371 | 北方华创 | 半导体设备 | |
| 688120 | 华海清科 | CMP设备 | |
| 300604 | 长川科技 | 测试设备 | |
| 002409 | 雅克科技 | 前驱体/光刻胶 | |
| 300285 | 国瓷材料 | MLCC粉体 | |
| 002842 | 翔鹭钨业 | 钨材料 | 游资一日游, 计划清仓 |
| 688111 | 金山办公 | 办公软件 | |
| 300442 | 润泽科技 | AIDC | |
| 002475 | 立讯精密 | AI终端/车载 | |
| 601138 | 工业富联 | AI服务器 | |

### 纸交账户 (100万, 56只AI产业链)
- 2026-05-26 启动, 初始 100万
- 当前 +6.21%
- 关注池: watchlist_ai_chain.txt (56只) + watchlist.txt (每日选股结果)

---

## 一、策略体系

### 1.1 当前激活策略: reversal_large (全市场反转)

**做多端 (正IC, 65分):**
| 因子 | 权重 | 含义 |
|------|:----:|------|
| ma_10 | +12.0 | 收盘价/MA10 |
| ma_60 | +8.0 | 收盘价/MA60 |
| min_20 | +10.0 | 距20日最低点 |
| min_60 | +10.0 | 距60日最低点 |
| max_60 | +6.0 | 距60日最高点 |
| sumn_10 | +8.0 | 10日下跌强度 |
| sumn_20 | +6.0 | 20日下跌强度 |
| overnight_prem | +5.0 | 隔夜溢价 |

**做空端 (负IC, 87分):**
| 因子 | 权重 | 含义 |
|------|:----:|------|
| roc_5 | -12.0 | 5日动量 |
| mom_3d | -10.0 | 3日动量 |
| kmid | -8.0 | K线实体 |
| rsv_10 | -8.0 | 10日RSV |
| sump_10 | -7.0 | 10日上涨强度 |
| amplitude | -6.0 | 振幅 |
| std_20 | -6.0 | 20日标准差 |
| turnover_rate | -6.0 | 换手率 |
| roc_20 | -5.0 | 20日动量 |
| rsv_20 | -5.0 | 20日RSV |
| rank_20 | -5.0 | 20日分位数 |
| klen | -5.0 | K线影线 |
| vol_ratio | -4.0 | 量比 |

**回测:** +22.10% (全市场/Dropout30/3), 回撤 -16.41%, 夏普 0.49

### 1.2 赛道增强版: reversal_industry_90

与 reversal_large 相同因子权重, 叠加 Top5 行业(90天动量)筛选。

**回测:** +42.47%, 回撤 -15.65%, 夏普 0.88

### 1.3 三层模型: three_layer

reversal_large 全部21个技术因子 + 5个基本面因子:
- ep (盈利收益率): 8.0
- bp (市净率): 8.0
- roe: 6.0
- gross_margin (毛利率): 5.0
- profit_yoy (利润增速): 5.0

### 1.4 Alpha158 全量 (80因子等权, 仅IC分析用)

16个算子 × 5个窗口 (5,10,20,30,60) = 80因子, 等权1.0。算子: roc, ma, std, rsv, max, min, cntd, sump, sumn, imax, imin, corr, vma, vstd, rank, resi。

---

## 二、因子计算引擎 (factor_calculator.py)

26个因子: 21个技术因子 + 5个基本面因子

**技术因子详解:**
- **动量类**: roc_5, roc_20 (收盘价比值), mom_3d (3日变化率)
- **均线位置**: ma_10, ma_60 (收盘价/均线)
- **波动率**: std_20 (波动率/价格)
- **随机指标**: rsv_10, rsv_20 (收盘价在N日区间位置)
- **K线形态**: kmid (实体), klen (影线), kmid2, kup/kup2, klow/klow2, ksft/ksft2 (共9个)
- **极值距离**: max_20, max_60, min_20, min_60
- **Aroon**: imax_20, imin_20
- **涨跌强度**: sump_10, sump_20, sumn_10, sumn_20
- **涨跌计数**: cntd_10, cntd_20
- **成交量**: vol_ratio, vol_ratio_3d, vma_5, vma_10, vstd_10
- **价量相关**: corr_10, corr_20
- **残差偏离**: resi_20
- **分位数**: rank_20
- **隔夜溢价**: overnight_prem
- **换手率**: turnover (原始值+最优区间得分)
- **连涨天数**: consecutive_up
- **日均成交额**: avg_amount_20d

**预处理:** MAD winsorization (3-sigma), 横截面 z-score 标准化, 行业中性化可选(默认关闭)。

---

## 三、选股引擎 (stock_selector.py)

### 状态分类器
每只股票被分类为 "趋势" (收盘价>MA20 且相对行业强度>1.0) 或 "反转" (其余)。

### 模型A: 趋势延续 (阈值 ≥60)
- **趋势质量 (40%)**: MA斜率, 斐波那契38.2%回调, 相对行业强度
- **量价关系 (35%)**: 涨放量vs跌缩量, 回调天数, 量比
- **资金确认 (25%)**: 成交量趋势, 缩量情况

### 模型B: 底部反转 (阈值 ≥55)
- **底部结构 (25%)**: 距60日高点跌幅, 波动率收缩, 盘整天数
- **量价突破 (40%)**: 突破强度, 量比>1.2x, 分时强度
- **资金确认 (20%)**: 放量趋势, 近5日放量天数
- **强度质量 (15%)**: 行业领涨, 连阳天数

### 模型C: 逃顶判断 (卖出信号)
- **技术恶化 (35%)**: 跌破MA20, MACD顶背离, 高/低点下移
- **量价背离 (30%)**: 放量滞涨, 反弹缩量, 高位长上影
- **资金出逃 (20%)**: 连跌放量, 缩量阴跌
- **结构破坏 (15%)**: 单日跌>7%且放量, 跌破MA60
- 分级: 黄(≥40,关注) / 橙(≥60,减仓1/3-1/2) / 红(≥80,清仓)

### Regime 驱动参数

| Regime | top_n | max/行业 | A阈值调整 | 逻辑 |
|--------|:-----:|:--------:|:---------:|------|
| trend (趋势) | ≤10 | 不限 | -5 | 集中追涨 |
| range (震荡) | 20 | 6 | 默认60 | 常规分散 |
| down (下跌) | ≤8 | ≥3 | +8 | 精选防守 |

### 波动率风控
- CSI500 4周波动率>28% + 回撤>12% → stress (阈值+6)
- CSI500 4周波动率>22% + 回撤>8% → elevated (阈值+3)

---

## 四、市场择时 (market_timing.py)

四维评分系统 (满分100分):

| 维度 | 分值 | 指标 |
|------|:----:|------|
| 趋势强度 | 40 | 价格vs MA20/MA60, MA5/MA20, MA20/MA60斜率 |
| 成交量分析 | 25 | 量比, 方向性偏差, 成交量趋势, 高潮检测 |
| 市场宽度 | 20 | 涨跌比, 站上MA20比例, 新高vs新低 |
| 波动率风险 | 15 | 波动率状态, 最大回撤, 连跌天数 |

**仓位映射:** ≥70重仓(80%) / ≥50半仓(50%) / ≥30轻仓(30%) / <30极轻(20%)

**最新 (2026-05-27):** 评分 39.0/100 — 轻仓(30%), regime=down。涨跌比 186:598, 市场宽度仅3/20。

---

## 五、行业轮动 (industry_selector.py)

- 行业等权90天动量排名
- 行业基本面过滤 (排除ROE<0或利润增速<0)
- 最新 (2026-05-27): 1.电子(100分/+24.96%) → 2.综合(87.5) → 3.公用事业(75) → 4.家用电器(62.5) → 5.钢铁
- 已知问题: 趋势市中 dual-momentum 过滤太严, 31个行业仅1-2个通过, 其余得分为0

---

## 六、回测 (backtest.py)

75周 (2024.9 - 2026.5) / 1023个信号:
- 趋势延续信号: 988个, 1周回报+1.42% (胜率49.18%), 4周回报+2.91% (胜率60%)
- 反转信号: 35个, 1周回报-1.15% (胜率31.43%)
- 最强行业: 国防军工(+6.15%, 胜率64.7%), 机械设备(+5.47%), 传媒(+5.09%)
- 最弱行业: 美容护理(-3.86%), 社会服务(-2.51%), 食品饮料(-2.20%)

**全系统回测 (v3, 74周, 2024.9-2026.5):**
- 累计收益: +137.2%, 周均+1.30%
- vs CSI500 alpha: +0.69%/周, Info Ratio 1.18
- 最大回撤: -23.8%

---

## 七、盘中监控 (两套系统)

### 旧版 (intraday_monitor.py + run_monitor.py)
- 每60秒拉取分钟K线 (EastMoney push2his接口)
- RSI(14), 布林带(20,2), 均线偏离, 量比异动
- **已废弃原因:** 分钟K线接口触发风控 → RemoteDisconnected → IP封禁

### 新版 (quote_monitor.py + run_quote_monitor.py) ★
- 每6秒拉取轻量行情 quote (push2.eastmoney.com, 行情页原生接口)
- 本地 tick buffer → 合成分钟线
- 告警类型: 急涨急跌/放量/VWAP偏离/连续拉升回撤
- 状态机去重 (False→True 才触发, 120秒冷却)
- 随机抖动 ±1.5s 避免被识别为固定频率

---

## 八、退出系统 (exit_system.py) ★ NEW 2026-05-28

核心理念: 不止选股，更要判断"什么时候该走"。当主线开始恶化时，系统主动提醒"你可能看错了"。

### 8.1 板块宽度恶化 (Breadth Deterioration)

监测板块内股票站上关键均线/高点的比例。跟风股先于龙头倒下 — 这是主线退潮的最早期信号。

| 指标 | 含义 |
|------|------|
| Above MA20 % | 站上20日均线的股票占比 |
| Above 10d/20d high % | 突破近期高点的占比 |
| Advance/Decline | 涨跌家数比 |
| Breadth trend | expanding / stable / contracting |

预警阈值: <40% 黄色, <25% 红色。

### 8.2 龙头衰竭检测 (Leader Exhaustion)

检测龙头与跟风股的背离: 龙头创新高，但跟风股不跟 → 阶段尾声信号。

- 龙头创20日新高 且 跟风股突破10日高点占比 <50%
- 成交额扩散度: 跟风股成交是否在萎缩
- 综合评分 0-100, ≥50 黄色, ≥70 红色

### 8.3 持仓相关性面板 (Correlation Clustering)

17 只持仓到底映射到几个独立风险因子？相关性 >0.6 归为一簇。

| 风险簇 | 股票 | 簇内相关 |
|--------|------|:--:|
| 光模块 | 中际旭创 + 新易盛 | 0.84 |
| AI芯片 | 海光信息 + 澜起科技 | 0.81 |
| 存储+材料 | 兆易创新 + 雅克科技 | 0.82 |
| 半导体设备 | 北方华创 + 长川科技 | 0.84 |
| 软件+AIDC | 金山办公 + 润泽科技 | 0.81 |

### 8.4 综合风险评级

板块宽度 + 龙头衰竭 + 相关性集中度 → low / medium / high / critical

**最新诊断 (2026-05-28 12:41):** 综合风险 = **high**
- 板块宽度: 68.8% above MA20, expanding — OK
- 龙头衰竭: 中际旭创 [RED] 70/100, 工业富联 [YELLOW] 64/100 — 跟风仅 29%
- 风险簇: 16只有效, 11个簇, 平均相关 0.35

### 8.5 使用方式

```bash
python scripts/run_exit_check.py             # 综合诊断
python scripts/run_exit_check.py --breadth   # 只看宽度
python scripts/run_exit_check.py --leaders   # 只看龙头衰竭
python scripts/run_exit_check.py --corr      # 只看相关性
```

### 8.6 主线配置 (theme_config.json)

```json
{
  "current_theme": "AI产业链",
  "risk_mode": "aggressive",
  "position_cap_pct": 0.80,
  "themes": {
    "AI产业链": {
      "leader_codes": ["300308", "688256", "688041", "601138", "603986"],
      "breadth_warning_level": 0.40,
      "breadth_danger_level": 0.25
    }
  }
}
```

切换主线: 修改 `current_theme` 字段，系统自动调整行业权重和集中度上限。

---

## 八点五、统一状态中心 (state_manager.py) ★ NEW 2026-05-28

解决各模块"各自为战"问题 — 所有状态写入 `state.json`，模块间共享。

### 状态结构

```json
{
  "market_state": {"regime": "down", "composite_score": 39, "position_pct": 0.30},
  "theme": {"health_score": 0.61, "breadth_pct": 0.69, "leader_exhaustion": {...}},
  "system_health": {"eastmoney": "down", "ifind": "degraded"},
  "risk": {"overall": "high", "mode": "defensive", "position_override": 0.20},
  "decisions": {"auto_actions": [...]}
}
```

### 反馈闭环

```
exit_system (退出诊断)  ──→  state.json  ──→  stock_selector (自适应调参)
market_timing (择时)    ──→             ──→  daily_workflow (降级决策)
health_check (健康检查) ──→             ──→  run_quote_monitor (功能降级)
```

### 风险模式自动调节

| mode | 触发条件 | top_n | 阈值调整 | 仓位上限 |
|------|---------|:-----:|:--------:|:-------:|
| normal | 无风险 | 默认 | 0 | 80% |
| cautious | 1-2个风险信号 | 默认 | +2 | 默认 |
| defensive | 3-4个风险信号 | ≤8 | +5 | 20% |
| emergency | ≥5风险信号 | ≤5 | +10 | 10% |

### 使用方式

```bash
python scripts/run_state.py             # 查看当前状态
python scripts/run_state.py --sync      # 完整诊断 + 同步
python scripts/run_state.py --health    # 健康检查
```

---

## 九、数据架构

### 数据源池 (SourcePool)
- eastmoney_direct (优先级2): 直接HTTP, push2his (历史日线) + push2 (实时行情)
- akshare (优先级3): 底层也是东财, 保留兼容
- iFinD MCP (优先级0): 同花顺, 财务+风险+ESG+智能选股

### 容错机制
- CircuitBreaker: 每源独立熔断, 6次失败触发, 120秒冷却
- RateLimiter: 自适应限速, 基础0.5-1.2s, 限流后3-6s
- retry_with_backoff: 指数退避 + 随机抖动
- 全局 socket.setdefaulttimeout(15)

### 已知限制
- **东财分钟K线盘中限流**: push2his 1分钟K线触发风控封IP
- **东财实时行情正常**: push2.eastmoney.com quote接口可用 (轻量)
- **iFinD 高频指标盘中不可用**: get_stock_financials/risk/esg 返回空JSON, 需15:15后
- **iFinD get_stock_summary**: 单股票查询可用, 多股票查询返回空

---

## 十、日常操作流程

```
收盘后:
  python scripts/daily_workflow.py --save
  → 更新数据 → AI链预警 → 仓位日报 → 行业排名 → 选股打分 → 汇总报告
  python scripts/run_state.py --sync
  → 退出系统诊断 + 市场择时 → 写入 state.json → 影响次日选股行为

15:15后:
  python scripts/download_ifind.py --watchlist --skip-ohlcv
  → 拉取iFinD财务(20+指标) + 风险(Sharpe/Beta) + ESG

盘中监控:
  python scripts/run_quote_monitor.py
  → 6秒quote轮询 → 本地合成分钟线 → 行为告警 → PushPlus微信推送

周日:
  python scripts/run_industry.py --save  → 行业排名
  python scripts/run_select.py --save    → 选股清单 → 更新watchlist.txt
```

## 十一、通知系统

PushPlus 微信推送:
- `push_alert()`: 盘中预警 (同股同类型30分钟去重)
- `push_batch()`: 批量推送 Markdown格式
- `push_daily_summary()`: 盘后文本摘要

---

## 十二、当前已知问题 (2026-05-28)

1. **IP被东财封禁**: 上午监控反复重试分钟K线接口触发, 午休期间未解封, 预计13:00前恢复
2. **iFinD财务/风险/ESG盘中+午休均不可用**: 高频指标需15:15收盘后 (已验证午休也不行)
3. **iFinD多股票查询失败**: get_stock_summary 单票可查但多票为空, 盘中回退机制已加
4. ~~量比算法~~ → 新版 quote_monitor 已改用实时量比, 不依赖全天均量线性缩放
5. ~~MA计算错误~~ → 新版 quote_monitor 已移除假MA, 改用本地合成分钟线
6. **行业 dual-momentum 过滤过严**: 31行业仅1-2个通过 (未修, 待三层轮动时一起改)
7. ~~无策略层状态机~~ → 新版 quote_monitor 已加, exit_system 也有状态管理
8. **002842翔鹭钨业**: 无OHLCV/财务数据, 游资一日游, 计划清仓
9. **中际旭创龙头衰竭 RED**: 今日盘中检测到, 龙头20日新高但跟风股仅29%突破 — 需关注
10. **Quote监控未验证**: 代码完成但IP封着无法实盘测试, 需等解封
