# 云主机（Linux）部署说明 —— 电脑关机也能收：每 30 分钟巡检 + 钉钉只推强信号

> 适用：电脑关机时也要收推送。本目录部署在云主机 `/home/user/Doubao/chats/38462338819269634/crypto-radar`，由系统 crontab 每 30 分钟跑一次 `radar.py --notify`。
> 行情源：云主机上 ccxt 被出口证书拦住，故 `config.json` 设 `"prefer_gate_rest": true`，程序直接用 `requests` 调 Gate.io 公共 REST（K 线 + 资金费率），实测 1 个币约 7 秒。

## 1. 目录里需要的东西

```
crypto-radar/
├─ radar.py
├─ config.json
├─ requirements.txt
├─ .env              # 只放一行：DINGTALK_WEBHOOK=https://oapi.dingtalk.com/robot/send?access_token=xxx
└─ reports/          # 运行日志：notify.log、notify_state.json（自动生成）
```

## 2. 首次安装（已经装好，可跳过）

```bash
cd /home/user/Doubao/chats/38462338819269634/crypto-radar
uv venv .venv --python python3
uv pip install --python .venv/bin/python ccxt pandas requests
```

## 3. 钉钉 Webhook

`.env` 里写：

```
DINGTALK_WEBHOOK=https://oapi.dingtalk.com/robot/send?access_token=你的token
```

- 钉钉机器人安全设置：自定义关键词填 **CryptoRadar**（消息标题/正文里固定带这个词）
- 如果用的是「加签」模式：再写一行 `DINGTALK_SECRET=SECxxxx`，程序会自动算 timestamp+sign
- 也可以不写 .env，改为在 crontab 行里 `DINGTALK_WEBHOOK=...` 直接给（不推荐，crontab 可见）

## 4. 常用命令

```bash
cd /home/user/Doubao/chats/38462338819269634/crypto-radar
.venv/bin/python radar.py --notify-test          # 发一条测试消息到钉钉
.venv/bin/python radar.py --notify --dry-run     # 看本轮有没有触发（不真发、不写状态）
.venv/bin/python radar.py --notify               # 巡检一轮，有触发才真发
.venv/bin/python radar.py                        # 生成完整报告（AI 解读在云主机默认不开）
tail -n 20 reports/notify.log                    # 看巡检日志
```

## 5. 定时任务（crontab）

```cron
SHELL=/bin/bash
*/30 * * * * cd /home/user/Doubao/chats/38462338819269634/crypto-radar && /usr/bin/flock -n /tmp/crypto-radar.lock .venv/bin/python radar.py --notify >> reports/cron.log 2>&1
```

查看已装：`crontab -l`；停掉：`crontab -r`（只删自己的定时任务）。

## 6. 推送规则（config.json → notify.rules）

| 触发类型 | 条件 |
|---|---|
| 强烈信号 | 综合分 ≥72 强烈看多 或 ≤28 强烈看空 |
| 高分形态 / 高胜率 | 空头：分数≤30 且收盘<EMA50；多头：分数≥70 且站上 EMA50、RSI<70、量比>1（回测中相对占优） |
| 预警·分数突变 | 与上一轮（30 分钟前）比分数变化 ≥12 |
| 预警·突破 | 刚突破近 20 根 1h 高点 / 跌破近 20 根 1h 低点 |
| 预警·RSI 极端 | 刚进入 RSI ≥75 或 ≤25 |
| 预警·放量 | 量比 ≥3 |

没触发时**不发任何消息**，只在 `reports/notify.log` 记一行「巡检 N 币种，无触发，不推送」。

## 7. 注意

- 云主机需保持开机/联网，cron 才会按时跑；如果平台会在闲置时休眠云主机，定时任务会漏跑（可看 `reports/notify.log` 时间戳确认）。
- 改币种/阈值：改 `config.json` 后无需重启，下次 cron 生效。
- 本工具只做信号提示，不构成投资建议。