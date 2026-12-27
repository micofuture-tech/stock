# A 股量化选股与每日分析增强版（第一阶段使用指南）

本模块基于 [InStock (`myhhub/stock`)](https://github.com/myhhub/stock) 进行模块化扩展，所有新增能力均独立封装在 `instock/quant/` 下，便于日后随时同步上游仓库更新。

---

## 一、第一阶段新增能力总览

1. **A 股多数据源自动兜底与熔断（`instock/quant/data_provider.py`）**
   * 修复原 `instock/core/crawling/stock_hist_em.py` 中每次拉 K 线前多余调用全市场代码表的限流 Bug。
   * 当东方财富接口限流或 Cookie 失效时，自动按顺序切换：**东财 → 腾讯财经 → 新浪财经 →（可选）AkShare / Baostock / Tushare**，并输出与 InStock 完全一致的 11 列标准日线结构。
   * 内置单源连续失败熔断机制，避免批量跑全市场股票时卡死。
   * 可通过环境变量自定义数据源优先级：`QUANT_DATA_SOURCES=tencent,eastmoney,sina`。

2. **买卖点位计算与量化评分引擎（`instock/quant/signal_engine.py`）**
   * 纯 NumPy/Pandas 计算 MA、MACD、KDJ、RSI、BOLL、ATR14、量比、20 日量价成本（VWAP20）与乖离率（不强依赖本地编译 C 版 TA-Lib）。
   * 自动输出 **0–100 综合评分、建议动作、低吸买点区间（防追高乖离）、双层支撑/压力位、止损位、第一/第二止盈目标、盈亏比、ATR 动态建议仓位**，以及贴合 A 股规则（T+1、主板 10%/创业科创 20%/北交所 30%/ST 5%）的操作纪律清单。

3. **大模型 AI 每日研判与日报推送（`instock/quant/ai_analyzer.py`、`daily_report.py`）**
   * 支持任意 OpenAI 兼容接口（DeepSeek / 通义千问 / OpenAI / Gemini 兼容端点 / 本地 Ollama）。
   * 未配置 API Key 或接口异常时自动降级为确定性规则研判，保证每日任务 0 成本稳定输出 Markdown + JSON 日报。
   * 支持通过 Webhook 推送到飞书 / 企业微信 / 钉钉。

4. **模拟盘跟踪与实盘预留层（`broker_base.py`、`paper_broker.py`、`qmt_broker.py`）**
   * 剥离已因合规下架的 `easytrader` 依赖路径，新增本地 SQLite 模拟盘（`PaperBroker`）：严格执行 **A 股 T+1、100 股整数手、佣金（最低 5 元）+ 卖出千 0.5 印花税 + 过户费、单票 20% 仓位上限、单日 3% 亏损熔断** 与止盈止损巡检。
   * 预留国内合规券商 **miniQMT（`xtquant`）** 适配器（`MiniQMTBroker`），默认开启 `allow_live_orders=False` 安全锁；后续开通券商 QMT 后可平滑切换实盘。

---

## 二、快速上手

### 1. 检测当前网络可用的 A 股数据源
```bash
python3 -m instock.quant.cli test-sources --code 000001
```

### 2. 运行每日分析、买卖点位计算与日报生成
```bash
# 不配置大模型 Key 也可直接运行（自动规则研判）
python3 -m instock.quant.cli analyze --codes 600519,000001,300750 --output instock/reports

# 如需开启 AI 研判（以 DeepSeek 为例，按需替换为任意 OpenAI 兼容模型）
export QUANT_LLM_API_KEY="your-api-key"
export QUANT_LLM_BASE_URL="https://api.deepseek.com/v1"
export QUANT_LLM_MODEL="deepseek-chat"
python3 -m instock.quant.cli analyze --codes 600519,000001,300750 --ai-top-n 5 --output instock/reports
```

可选推送环境变量（运行 `analyze` 时加 `--notify`）：
```bash
export QUANT_WEBHOOK_URL="https://open.feishu.cn/open-apis/bot/v2/hook/xxxx"
export QUANT_WEBHOOK_CHANNEL="feishu"   # feishu / wecom / dingtalk
```

### 3. 模拟盘记账与风控验证
```bash
# 模拟买入（自动校验 100 股整数倍、单票 20% 仓位上限、可用资金与手续费）
python3 -m instock.quant.cli paper-buy \
  --code 000001 --name 平安银行 --qty 1000 --price 11.20 \
  --stop-loss 10.60 --take-profit 12.50 --date 2026-12-28

# 查看账户资产与 T+1 可卖持仓
python3 -m instock.quant.cli paper-status

# 次日卖出（同日卖出会被 T+1 风控拦截）
python3 -m instock.quant.cli paper-sell \
  --code 000001 --qty 1000 --price 11.80 --date 2026-12-29
```

---

## 三、后续接入券商 miniQMT 实盘说明（第二阶段）

1. 向支持量化的国内券商申请开通 **QMT / miniQMT** 权限，并在 Windows 交易机上登录极速策略交易端。
2. 在该环境安装 `xtquant` 后，使用 `instock/quant/qmt_broker.py` 中的 `MiniQMTBroker`：
   ```python
   from instock.quant.qmt_broker import MiniQMTBroker, MiniQMTConfig

   cfg = MiniQMTConfig(
       userdata_path=r"C:\你的券商QMT目录\userdata_mini",
       account_id="你的资金账号",
       allow_live_orders=False,  # 联调阶段保持 False，确认无误后再改为 True
   )
   broker = MiniQMTBroker(cfg)
   broker.connect()
   ```
3. 实盘发单前必须经过至少 1–2 个月的模拟盘正向验证，并保留 `RiskConfig` 中的单票仓位上限与单日亏损熔断限制。

---

## Core 1.2 全市场选股（`screen-core12`）

依据《Core 1.2 交易规则》实现的全市场筛选器：`instock/quant/core12_screener.py`。

```bash
python3 -m instock.quant.cli screen-core12 \
    --min-amount-yi 1.0 --workers 16 --top-n 25 --output instock/reports
```

流程：新浪全市场快照与市场广度 → 剔除停牌/ST/退市 → 成交额过滤 → 260 日预热（腾讯前复权日线 + 周线重采样）→ 唯一主模型 A/B/C/D → 统一 2+5 硬闸门（两必要 + 结构确认 + ≥2/5 细节 + 计费后保守 R:R ≥ 1.5）→ 0.25%/0.75%/1% 风险仓位、三情景与反方证据 → Markdown/JSON 报告。

注意：趋势模板、VCP、酒田标签、心理状态均为 Q/C 项，不计入 2+5 分数；未完成个人心理自评时，报告结果一律为研究候选，不构成实盘准入。
