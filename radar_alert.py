"""任务失败 / 数据源超时 / 看板失联 钉钉告警（P0-④、P2-⑪）。
用法：
  python radar_alert.py --workflow monitor --status failure --run-url ...
  python radar_alert.py --stale-check
环境变量：DINGTALK_WEBHOOK / DINGTALK_SECRET（GitHub Secrets 已配置）。
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import sys
import time
import urllib.parse
from datetime import datetime, timezone, timedelta
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
CN_TZ = timezone(timedelta(hours=8))


def _now():
    return datetime.now(CN_TZ)


def _load_cfg():
    try:
        return json.loads((BASE / "config.json").read_text(encoding="utf-8"))
    except Exception:
        return {}


def _webhook():
    cfg = _load_cfg()
    dt = ((cfg.get("notify") or {}).get("dingtalk") or {})
    env_name = dt.get("webhook_env", "DINGTALK_WEBHOOK")
    return (os.environ.get(env_name) or os.environ.get("DINGTALK_WEBHOOK") or dt.get("webhook") or "").strip()


def send(title, text):
    url = _webhook()
    if not url:
        print("[alert] 未配置 DINGTALK_WEBHOOK，跳过发送", file=sys.stderr)
        return False
    keyword = "CryptoRadar"
    if keyword not in title and keyword not in text:
        text = f"【{keyword}】\n" + text
    secret = (os.environ.get("DINGTALK_SECRET") or "").strip()
    if secret:
        ts = str(round(time.time() * 1000))
        sign = base64.b64encode(hmac.new(
            secret.encode("utf-8"), f"{ts}\n{secret}".encode("utf-8"), digestmod=hashlib.sha256
        ).digest()).decode()
        url += ("&" if "?" in url else "?") + f"timestamp={ts}&sign={urllib.parse.quote_plus(sign)}"
    payload = {"msgtype": "markdown", "markdown": {"title": title, "text": text}}
    try:
        r = requests.post(url, json=payload, timeout=20)
        j = r.json()
        ok = j.get("errcode") == 0
        print(f"[alert] {'发送成功' if ok else '发送失败: ' + str(j)}")
        return ok
    except Exception as e:
        print(f"[alert] 发送异常: {e}", file=sys.stderr)
        return False


def _age_min(ts_str):
    try:
        dt = datetime.strptime(str(ts_str)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ)
        return (_now() - dt).total_seconds() / 60.0
    except Exception:
        return None


def stale_check():
    health_path = REPORTS / "health.json"
    if not health_path.exists():
        send("CryptoRadar 健康告警：缺少运行状态", "### CryptoRadar 健康告警\n\n- 未找到 `reports/health.json`，数据源/看板状态未知\n- 请检查 Actions 与 Cloudflare Worker 调度")
        return 1
    try:
        h = json.loads(health_path.read_text(encoding="utf-8"))
    except Exception as e:
        send("CryptoRadar 健康告警：状态文件损坏", f"### CryptoRadar 健康告警\n\n- `reports/health.json` 解析失败：{e}")
        return 1
    now = _now()
    is_weekday = now.weekday() < 5
    hhmm = now.hour * 100 + now.minute
    in_cn_session = is_weekday and ((930 <= hhmm <= 1135) or (1300 <= hhmm <= 1515))
    problems = []
    crypto = h.get("crypto") or {}
    if crypto:
        age = _age_min(crypto.get("ts"))
        if age is not None and age > 25:
            problems.append(f"加密盯盘最近成功更新在 {crypto.get('ts')}，已超过 {age:.0f} 分钟（阈值 25 分钟）")
        if crypto.get("degraded"):
            problems.append(f"加密数据源降级：{crypto.get('note', '')}")
    else:
        problems.append("缺少加密盯盘健康记录")
    cn = h.get("cn") or {}
    if in_cn_session:
        if cn:
            age = _age_min(cn.get("ts"))
            if age is not None and age > 30:
                problems.append(f"A股盯盘最近成功更新在 {cn.get('ts')}，已超过 {age:.0f} 分钟（阈值 30 分钟）")
            if cn.get("degraded"):
                problems.append(f"A股数据源降级：{cn.get('note', '')}")
        else:
            problems.append("缺少 A股盯盘健康记录")
    if not problems:
        print(f"[alert] 健康检查通过 {now.strftime('%Y-%m-%d %H:%M')}")
        return 0
    text = "### CryptoRadar 健康告警\n\n" + "\n".join(f"- {p}" for p in problems) + \
           f"\n\n- 检查时间：{now.strftime('%Y-%m-%d %H:%M')}（北京时间）\n- 看板：https://fanbgu.github.io/crypto-radar/ ｜ https://fanbgu.github.io/crypto-radar/ashare.html"
    send("CryptoRadar 健康告警", text)
    return 1


def workflow_failure(wf, status, run_url, message=""):
    now = _now().strftime("%Y-%m-%d %H:%M")
    text = (
        f"### CryptoRadar 任务异常告警\n\n"
        f"- 工作流：**{wf}**\n- 状态：{status or 'failure'}\n- 时间：{now}（北京时间）\n"
        + (f"- 说明：{message}\n" if message else "")
        + (f"- 查看日志：{run_url}\n" if run_url else "")
        + "\n- 影响：本轮数据可能未更新，系统将在下一调度周期自动重试；若持续失败请检查数据源或 Actions 日志。"
    )
    send(f"CryptoRadar 任务异常：{wf}", text)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stale-check", action="store_true")
    ap.add_argument("--workflow", default="monitor")
    ap.add_argument("--status", default="failure")
    ap.add_argument("--run-url", default="")
    ap.add_argument("--message", default="")
    a = ap.parse_args()
    if a.stale_check:
        return stale_check()
    return workflow_failure(a.workflow, a.status, a.run_url, a.message)


if __name__ == "__main__":
    sys.exit(main())