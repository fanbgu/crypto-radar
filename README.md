# CryptoRadar — 加密 + A股 盯盘与钉钉强信号推送

> 两个模块互不影响，共用同一个钉钉机器人 Webhook（Secrets 里的 `DINGTALK_WEBHOOK`）。

## 一、加密盯盘（radar.py）

多因子打分（4h/1h/15m 三周期：趋势25+MACD15+RSI15+布林15+量能15+资金费率15），给交易计划，只在出现**强烈信号 / 异动预警 / 回测占优形态**时推钉钉。

- 云端：`.github/workflows/monitor.yml`，每 5 分钟自动 `radar.py --notify` → `radar.py --site`（钉钉触发阈值不变，只是巡检更勤）
- 手机看板：`https://fanbgu.github.io/crypto-radar/`（页面带「🔄 刷新页面」和「▶ 立即运行一轮（GitHub）」按钮）
- 本地：`.\.venv\Scripts\python.exe radar.py`（扫描）/ `--site` / `--notify` / `--watch` / `--backtest`
- 高频巡检：GitHub Actions 自带 cron 最短只能 5 分钟，且经常延迟；在 Cloudflare Worker（`worker/worker.js`）配置 Cron Trigger `* * * * *` 后，每分钟检查一次、上一轮结束才触发下一轮（实际约 2~3 分钟一轮），页面每 2 分钟自动刷新；GitHub 自带 5 分钟定时仍保留作兜底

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

## 第二阶段补充（机构化 A 股推送与因子升级）

- **盘中推送重构**：A股改为一条「资金雷达」（默认每 30 分钟或情绪/风险/主线变化时推 1 条），包含两市主力/超大单/大单、ETF/融资、主线板块 Top3（近 3 日资金延续性+龙头）和排除涨停追高的个股机会 Top10；个股涨停/普涨异动不再单独推送。
- **P1 强机会卡**：同时满足评分≥82、置信度≥75、主力净占比≥8%、所属主线 Top3、未涨停且涨幅<7%、站上 MA20、RSI 50~80、公告舆情不偏空，才单独即时推；同票冷却 120 分钟，单轮 1 条、每日最多 4 条。
- **收盘复盘**：资金全景 + 主线轮动 + 明日观察池（含入场/止损/目标/仓位）+ 风险提醒 + 信号成绩单（1/3/5 日胜率与均值）+ 次日预判。
- **新因子**：板块近 3 日主力净流入延续性（`reports/cn_board_history.json`）；新浪成交额前 1000 活跃股横截面分位；个股近 30 天公告标题规则化舆情因子（6 因子权重：资金 27 / 动量 15 / 量能 15 / 板块 20 / 技术 16 / 公告舆情 7）。
- **滚动 IC 调权**：每日记录强势股因子快照 `reports/cn_factor_panel.json`，对相邻交易日计算横截面 Spearman IC，写入 `reports/cn_stock_factor_ic.json`；满足最少 3 组日期对/30 样本后按 30% 融合自动调权（单因子 0.71x~1.4x 限幅），否则使用基础权重。
- **个股机会 Top10（严格优先 + 备选观察补位）**：A股看板在「强势板块 Top8」和「强势个股 Top10」之间新增机会面板，钉钉资金雷达同步展示；严格机会要求上涨不追高、未涨停、主力净流入为正、评分达标、站上 MA20（缺少技术数据时技术因子≥20）且带交易计划。严格机会不足 10 只时，从备选池按评分补位，**最多补 2 只、总数严格不超过 10 只**，备选股在页面与钉钉里用橙色徽标/`【备选观察个股】` 显眼标注，并说明其优先级低于严格机会；若强势股全部涨停（如收盘时涨停潮），机会池会如实显示 0 只。
- **稳定性**：东方财富行情接口多节点轮换 + 板块缓存 + 个股新浪备用源；任何降级都会在推送与看板中明确标注。

## 第三阶段（LightGBM 因子组合 + 大模型公告摘要与每日复盘）

- **共享 LightGBM 工具（`radar_ml.py`）**：按时间 walk-forward 滚动训练，计算样本外 AUC、方向准确率、按日期分组 Rank IC、Top10 超额与特征重要性；只有样本外验证通过（AUC、Rank IC、Top10 超额同时达标）才 `active=True` 并与规则评分融合（默认 25% 权重），否则自动退回规则模型。模型文件为 `reports/crypto_lgbm.txt`、`reports/cn_lgbm.txt`，元数据为 `reports/crypto_ml.json`、`reports/cn_ml.json`。
- **加密端**：`radar.py --ml` 训练并输出次日上涨概率，`analyze_symbol` 实时加载模型给每个币种附加 `ml.prob` 并纳入综合评分；看板展示 ML 概率与模型指标。`.github/workflows/research.yml` 每交易日 16:15 自动训练加密 + A股模型。
- **A股端**：`cnradar.py --ml` 对 79 只活跃股日K价量特征滚动训练，输出 `reports/cn_ml.json` 并对观察池/强势股附加 `ml.prob`（P1 门槛仍由规则因子控制，ML 作为融合排序与概率参考）。当前样本外指标：AUC 0.507 / Rank IC 0.052 / Top10 次日均值 0.75% vs 全样本 0.27%（验证通过，已启用 25% 融合）。
- **大模型调用（`radar_ai.py`）**：OpenAI 兼容接口，读取 GitHub Secret `CRYPTO_RADAR_KEY`（本地可放 `.env`）；配置在 `config.json` / `cn_config.json` 的 `ai` 段（默认 `base_url=https://wap.ruizhixiong.com/v1`、`model=deepseek-v4.1-flash-1214`、`review_max_tokens=2400`）。限流/超时自动重试 3 次，仍失败则降级为规则文本，不影响主流程。
- **加密每日 AI 复盘**：`radar.py --review` 在 `monitor.yml` 每轮巡检后调用（每天只生成一次，当天成功生成后跳过；若降级为规则摘要则 30 分钟后重试）；复盘推送钉钉并写入 `reports/crypto-daily-review.md`，手机看板新增「AI 每日复盘」面板。
- **A股公告 AI 摘要**：盘中巡检对 P1 强机会与观察池个股的近 30 天公告标题做 LLM 摘要，结果按 `日期:代码` 缓存到 `reports/cn_news_ai.json`，写入 P1 卡片、资金雷达和看板个股卡（标注 偏利好/中性/偏利空）。
- **A股每日 AI 复盘**：收盘任务 `cnradar.py --close` 生成机构视角复盘，写入 `reports/cn-daily-review.md`、`reports/cn-llm_review.json`，并展示在钉钉收盘推送、`reports/cn-close.md`（第六节）与 `docs/ashare.html`（🤖 AI 机构复盘）。每天成功生成后缓存复用；手动强制重生成：`cnradar.py --close --force --dry-run --ai-review`。
- **Secrets 清单**：GitHub 仓库 Settings → Secrets and variables → Actions 需配置 `DINGTALK_WEBHOOK`、`DINGTALK_SECRET`、`CRYPTO_RADAR_KEY`（三个工作流均已引用）；`requirements.txt` 已加入 `lightgbm`。

## 风险提示

本工具输出均由公开行情数据自动计算，仅用于学习研究，**不构成任何投资建议**。