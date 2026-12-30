"""任务失败 / 数据源超时 / 看板失联钉钉告警。

用法：
  python radar_alert.py --workflow monitor --status failure --run-url ...
  python radar_alert.py --stale-check

环境变量：DINGTALK_WEBHOOK / DINGTALK_SECRET（GitHub Secrets 已配置）。
告警去重状态写入 reports/alert_state.json，由工作流提交回仓库；同一故障在
冷却窗口内不重复刷屏，恢复时最多发送一次恢复通知。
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
STATE_FILE = REPORTS / "alert_state.json"
CN_TZ = timezone(timedelta(hours=8))
STALE_REPEAT_HOURS = float(os.environ.get("ALERT_REPEAT_HOURS", "4") or 4)
FAILURE_REPEAT_MIN = float(os.environ.get("FAILURE_ALERT_REPEAT_MIN", "30") or 30)


def _now():
    return datetime.now(CN_TZ)


def _now_str():
    return _now().strftime("%Y-%m-%d %H:%M:%S")


def _parse(s):
    try:
        return datetime.strptime(str(s)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ)
    except Exception:
        return None


def _load_state():
    try:
        return json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_state(data):
    REPORTS.mkdir(parents=True, exist_ok=True)
    tmp = STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)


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
    dt = _parse(ts_str)
    if dt is None:
        return None
    return (_now() - dt).total_seconds() / 60.0


def _fingerprint(problems):
    norm = []
    for p in problems:
        s = str(p).split(": ", 1)[-1]
        # 去掉持续变化的分钟数，保留故障类型与市场。
        if "分钟" in s:
            s = s.split("分钟", 1)[0]
        norm.append(s)
    raw = "|".join(sorted(norm))
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def stale_check():
    import radar_health

    now = _now()
    is_weekday = now.weekday() < 5
    hhmm = now.hour * 100 + now.minute
    in_cn_session = is_weekday and ((930 <= hhmm <= 1135) or (1300 <= hhmm <= 1515))
    problems = []

    crypto = radar_health.load_health("crypto")
    if crypto:
        age = _age_min(crypto.get("ts"))
        if age is not None and age > 25:
            problems.append(f"crypto_stale: 加密盯盘最近更新 {crypto.get('ts')}，已超过 {age:.0f} 分钟")
        if crypto.get("degraded"):
            problems.append(f"crypto_degraded: {crypto.get('note', '')}")
        if int(crypto.get("consecutive_failures") or 0) >= 2:
            problems.append(f"crypto_failures: 连续失败 {crypto.get('consecutive_failures')} 次")
    else:
        problems.append("crypto_missing: 缺少加密盯盘健康记录")

    if in_cn_session:
        cn = radar_health.load_health("cn")
        if cn:
            age = _age_min(cn.get("ts"))
            if age is not None and age > 30:
                problems.append(f"cn_stale: A股盯盘最近更新 {cn.get('ts')}，已超过 {age:.0f} 分钟")
            if cn.get("degraded"):
                problems.append(f"cn_degraded: {cn.get('note', '')}")
            if int(cn.get("consecutive_failures") or 0) >= 2:
                problems.append(f"cn_failures: 连续失败 {cn.get('consecutive_failures')} 次")
        else:
            problems.append("cn_missing: 交易时段缺少 A股盯盘健康记录")

    state = _load_state()
    stale_state = state.get("stale") if isinstance(state.get("stale"), dict) else {}
    fp = _fingerprint(problems) if problems else ""
    last_fp = stale_state.get("fingerprint") or ""
    last_sent = _parse(stale_state.get("last_sent"))
    should_alert = False
    recovered = False

    if problems:
        repeat_gap = timedelta(hours=STALE_REPEAT_HOURS)
        if fp != last_fp:
            should_alert = True
        elif last_sent is None or _now() - last_sent >= repeat_gap:
            should_alert = True
        stale_state = {
            "fingerprint": fp,
            "since": stale_state.get("since") if fp == last_fp else _now_str(),
            "last_sent": _now_str() if should_alert else stale_state.get("last_sent"),
            "last_problems": problems[-10:],
        }
    else:
        if last_fp:
            recovered = True
        stale_state = {}

    state["stale"] = stale_state
    state["updated_at"] = _now_str()
    _save_state(state)

    if recovered:
        send(
            "CryptoRadar 健康恢复",
            "### CryptoRadar 健康恢复\n\n- 加密/A股数据源与更新延迟已恢复正常\n"
            f"- 恢复时间：{_now_str()}（北京时间）",
        )
        print("[alert] 已发送恢复通知")
        return 0

    if not problems:
        print(f"[alert] 健康检查通过 {_now_str()}")
        return 0

    if not should_alert:
        print(f"[alert] 故障仍在冷却窗口，跳过重复通知：{fp}")
        return 0

    text = "### CryptoRadar 健康告警\n\n" + "\n".join(f"- {p.split(': ', 1)[-1]}" for p in problems[:10]) + \
           f"\n\n- 检查时间：{_now_str()}（北京时间）\n" \
           "- 看板：https://fanbgu.github.io/crypto-radar/ ｜ https://fanbgu.github.io/crypto-radar/ashare.html"
    ok = send("CryptoRadar 健康告警", text)
    if not ok:
        stale_state["last_sent"] = None
        state["stale"] = stale_state
        _save_state(state)
    return 0


def workflow_failure(wf, status, run_url, message="", dedupe_key=""):
    key = "wf:" + (dedupe_key or wf)
    state = _load_state()
    wf_state = state.get("workflow") if isinstance(state.get("workflow"), dict) else {}
    item = wf_state.get(key) if isinstance(wf_state.get(key), dict) else {}
    last_sent = _parse(item.get("last_sent"))
    now = _now()
    if last_sent and now - last_sent < timedelta(minutes=FAILURE_REPEAT_MIN):
        print(f"[alert] {wf} 失败告警处于 {FAILURE_REPEAT_MIN:.0f} 分钟去重窗口，跳过")
        return 0

    text = (
        f"### CryptoRadar 任务异常告警\n\n"
        f"- 工作流：**{wf}**\n- 状态：{status or 'failure'}\n- 时间：{_now_str()}（北京时间）\n"
        + (f"- 说明：{message}\n" if message else "")
        + (f"- 查看日志：{run_url}\n" if run_url else "")
        + "\n- 影响：本轮数据可能未更新，系统将在下一调度周期自动重试；同类失败 30 分钟内不重复提醒。"
    )
    ok = send(f"CryptoRadar 任务异常：{wf}", text)
    if ok:
        wf_state[key] = {"last_sent": _now_str(), "run_url": run_url, "status": status}
        state["workflow"] = wf_state
        state["updated_at"] = _now_str()
        _save_state(state)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stale-check", action="store_true")
    ap.add_argument("--workflow", default="monitor")
    ap.add_argument("--status", default="failure")
    ap.add_argument("--run-url", default="")
    ap.add_argument("--message", default="")
    ap.add_argument("--dedupe-key", default="")
    a = ap.parse_args()
    if a.stale_check:
        return stale_check()
    return workflow_failure(a.workflow, a.status, a.run_url, a.message, a.dedupe_key)


if __name__ == "__main__":
    sys.exit(main())
