# CryptoRadar — 加密 + A股 盯盘与钉钉强信号推送

> 两个模块互不影响，共用同一个钉钉机器人 Webhook（Secrets 里的 `DINGTALK_WEBHOOK`）。

## 一、加密盯盘（radar.py）

多因子打分（4h/1h/15m 三周期：趋势25+MACD15+RSI15+布林15+量能15+资金费率15），给交易计划，只在出现**强烈信号 / 异动预警 / 回测占优形态**时推钉钉。

- 云端：`.github/workflows/monitor.yml`，每 5 分钟自动 `radar.py --notify` → `radar.py --site`（钉钉触发阈值不变，只是巡检更勤）
- 手机看板：`https://fanbgu.github.io/crypto-radar/`（页面带「🔄 刷新页面」和「▶ 立即运行一轮（GitHub）」按钮）
- 本地：`.\.venv\Scripts\python.exe radar.py`（扫描）/ `--site` / `--notify` / `--watch` / `--backtest`

## 二、A股盯盘（cnradar.py）

数据源：东方财富公开行情接口（指数 / 行业与概念板块资金流 / 个股主力净流入榜 / 涨停跌停池 / 日K），免费免 key。

### 盯什么
1. **大盘与情绪**：上证/深证/创业板/科创50 + 规则化情绪分 0~100（指数表现30 + 两市主力净流入25 + 涨停情绪25 + 赚钱效应15 + 成长相对强度5）
2. **大资金动向**：行业板块主力净流入/净流出 Top5、概念题材主力净流入 Top5、全市场个股主力净流入 Top12（含超大单/大单/中单/小单合计）
3. **强势板块**：涨幅30 + 资金流入25 + 主力净占比20 + 涨跌家数15 + 换手10 → Top8
4. **强势个股**：主力净占比20 + 主力净额15 + 涨幅20 + 量比10 + 换手10 + 主线所属板块25 + 日线技术面20（站上MA20/均线多头/20日新高/RSI健康）→ Top10
5. **每日收盘总结 + 下一交易日预判**：情绪分、大资金、板块、个股、明日情景概率（偏多/震荡/偏空）、上证关键支撑压力、重点方向与操作思路（规则模板，非投资建议）

### 运行方式
| 场景 | 命令 | 频率 |
|---|---|---|
| 盘中巡检（云端，免开机） | `.github/workflows/ashare.yml` → `cnradar.py --notify` | 交易时段每 5 分钟（GitHub cron 最小粒度） |
| 盘后总结+预判（云端） | `ashare.yml` 15:10 那次 → `cnradar.py --close` | 交易日 15:10 左右 |
| 本地秒级盯盘 | `.\.venv\Scripts\python.exe cnradar.py --watch` | 默认每 15 秒（`cn_config.json → watch_interval_sec`） |
| 手动生成看板/报告 | `cnradar.py --site` / `cnradar.py --close --dry-run --force` | 随时 |

- A股手机看板：`https://fanbgu.github.io/crypto-radar/ashare.html`（同样带刷新与立即运行按钮）
- 盘中推送触发：指数 ±0.6%/轮急拉急跌、情绪分突变 ≥8、新晋强势板块 Top6、强势个股涨 ≥7% 或涨停、大资金新进主力净流入 Top10；同一事件当日只推一次
- 说明：网页按钮不能越过 GitHub 安全限制去「直接执行」云端任务；「立即运行一轮」会打开该工作流在 GitHub 的页面，登录后点一次 Run workflow 即可手动触发；你也可以直接对豆包说「跑一轮」由我来触发
- 可在 `cn_config.json` 调整阈值和 `watchlist` 自选股
- 仅在交易日/交易时段运行（脚本自查：用上证指数日线确认交易日、9:30-11:30/13:00-15:00 为盘中）

### 已知限制
- 东方财富对短时高频请求会断开连接：脚本已加 0.25s 节流 + 3 次重试；云端 runner 与家庭宽带出口不同，实际可用性以 Actions 日志为准
- 云主机（VM）出口无法访问东方财富接口，故 1 分钟级巡检不走云主机；需要更高频请本地 `--watch` 或后续换可访问东财的服务器

## 第二阶段（多因子 / 新因子 / 风险面板）

- **加密**：六因子权重重构（可由 `config.json → phase2.factor_weights` 配置）；Gate 永续资金费率/基差/持仓量 24h 变化/多空账户比 → 拥挤度 0~100，修正置信度并提示拥挤风险；`radar.py --backtest` 计算 1h 因子 IC 并写 `reports/crypto_factor_ic.json`，看板按 IC 建议权重与基础权重按 `ic_blend` 融合（单因子上限 `max_weight_mult` 防漂移），新增风险面板（波动率/广度/拥挤度/建议总仓位/回测摘要）。
- **A股**：情绪分加入 ETF 主力资金流与融资余额/融资净买入因子；个股打分改为 资金/动量/量能换手/主线板块/技术面 5 因子权重（`cn_config.json → phase2.factor_weights`）；新增风险面板（情绪/涨跌停/主力资金/ETF/融资 → 风险等级与建议仓位）；`cnradar.py --backtest` 对指数日线做因子 IC 与简单择时回测，写 `reports/cn_factor_ic.json`。
- **自动研究**：`.github/workflows/research.yml` 每交易日北京时间 16:15 自动跑加密 + A股回测与因子 IC 并提交报告，也可在 Actions 手动触发。

## 风险提示

本工具输出均由公开行情数据自动计算，仅用于学习研究，**不构成任何投资建议**。