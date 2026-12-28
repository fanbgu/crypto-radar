# CryptoRadar — 加密盯盘 + 钉钉强信号推送

> 多因子打分（4h/1h/15m 三周期：趋势 25 + MACD 15 + RSI 15 + 布林 15 + 量能 15 + 资金费率 15），自动给出交易计划（入场/止损/止盈/仓位），只在出现**强烈信号 / 异动预警 / 回测占优形态**时推钉钉。

## 云端自动运行（GitHub Actions，电脑关机也跑）

- 每 30 分钟自动跑一次 `.github/workflows/monitor.yml`：`radar.py --notify`（触发才推钉钉）→ `radar.py --site`（生成手机看板）
- 看板地址（开启 Pages 后）：`https://fanbgu.github.io/crypto-radar/`
- 需要先在仓库 Settings → Secrets and variables → Actions 添加 Secret：`DINGTALK_WEBHOOK`（值为钉钉机器人 Webhook；如用加签再添加 `DINGTALK_SECRET`）
- 开启看板：Settings → Pages → Build and deployment → Source 选 `Deploy from a branch`，分支 `main`，目录 `/docs`，保存
- 手动跑一次：Actions → CryptoRadar 盯盘（每30分钟）→ Run workflow

## 推送触发条件（config.json → notify.rules）

| 类型 | 条件 |
|---|---|
| 强烈信号 | 综合分 ≥72 强烈看多 或 ≤28 强烈看空 |
| 高胜率形态 | 空头：分数≤30 且收盘<EMA50；多头：分数≥70 且站上 EMA50、RSI<70、量比>1 |
| 分数突变 | 与上一轮（30 分钟前）比分数变化 ≥12 |
| 突破/跌破 | 刚突破近 20 根 1h 高点 / 跌破近 20 根 1h 低点 |
| RSI 极端 | 刚进入 RSI ≥75 或 ≤25 |
| 放量 | 量比 ≥3 |

没触发时不发任何消息，只在 `reports/notify.log` 记一行。

## 本地使用

```powershell
cd C:\Users\86130\Doubao\chats\2026-12-27\new-chat-3\crypto-radar
.\.venv\Scripts\python.exe radar.py              # 扫描并生成 reports/latest.md
.\.venv\Scripts\python.exe radar.py --site       # 生成 docs/index.html 看板
.\.venv\Scripts\python.exe radar.py --notify     # 巡检一轮（触发才推钉钉）
.\.venv\Scripts\python.exe radar.py --watch      # 本地循环盯盘+告警
.\.venv\Scripts\python.exe radar.py --backtest   # 历史回测
```

本地触发推送需要在 `.env` 写一行 `DINGTALK_WEBHOOK=https://oapi.dingtalk.com/robot/send?access_token=xxx`（不要提交到仓库）。

## 风险提示

本工具输出均由公开行情数据自动计算，仅用于学习研究，不构成任何投资建议。