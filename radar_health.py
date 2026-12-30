"""数据源健康、任务延迟与历史快照（P0-④ / P2-⑪）。"""
from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from html import escape
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
HEALTH_FILE = REPORTS / "health.json"
HISTORY_FILE = REPORTS / "health_history.json"
CN_TZ = timezone(timedelta(hours=8))


def _now():
    return datetime.now(CN_TZ)


def _load(path, default):
    p = Path(path)
    if p.exists():
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(j, dict):
                return j
        except Exception:
            pass
    return default


def _save(path, data):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def record_health(market, status="ok", failures=0, count=0, degraded=False, note="", extra=None, latency_sec=None):
    """记录一轮运行的健康状态与精简历史快照。"""
    now = _now()
    data = _load(HEALTH_FILE, {})
    old = data.get(market) or {}
    ts = now.strftime("%Y-%m-%d %H:%M:%S")
    prev_fail = int(old.get("consecutive_failures", 0) or 0)
    if status != "ok" or failures > 0:
        prev_fail += max(1, int(failures or 0))
    else:
        prev_fail = 0
    rec = {
        "market": market, "status": status, "ts": ts, "count": int(count or 0),
        "failures": int(failures or 0), "consecutive_failures": prev_fail,
        "degraded": bool(degraded), "note": str(note or ""),
        "latency_sec": round(float(latency_sec), 1) if latency_sec is not None else old.get("latency_sec"),
        "last_ok_ts": ts if status == "ok" and not failures else old.get("last_ok_ts", ""),
        "extra": extra or {},
    }
    data[market] = rec
    data["updated_at"] = ts
    _save(HEALTH_FILE, data)
    # 精简历史快照（最多保留 120 条/市场）
    hist = _load(HISTORY_FILE, {})
    arr = hist.get(market) or []
    arr.append({
        "ts": ts, "status": status, "count": int(count or 0), "failures": int(failures or 0),
        "degraded": bool(degraded), "latency_sec": rec.get("latency_sec"),
        "note": str(note or "")[:120], "extra": extra or {},
    })
    hist[market] = arr[-120:]
    hist["updated_at"] = ts
    _save(HISTORY_FILE, hist)
    return rec


def _age_min(ts_str):
    try:
        dt = datetime.strptime(str(ts_str)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ)
        return max(0.0, (_now() - dt).total_seconds() / 60.0)
    except Exception:
        return None


def health_panel_html(market):
    h = (_load(HEALTH_FILE, {}).get(market) or {})
    if not h:
        return ""
    age = _age_min(h.get("ts"))
    bad = bool(h.get("degraded")) or int(h.get("consecutive_failures", 0) or 0) > 0
    c = "#ea3943" if int(h.get("consecutive_failures", 0) or 0) >= 2 else ("#d29922" if bad else "#16c784")
    status = "降级运行" if bad else "正常"
    hist = (_load(HISTORY_FILE, {}).get(market) or [])[-24:]
    ok_cnt = sum(1 for x in hist if x.get("status") == "ok" and not x.get("degraded"))
    latency = h.get("latency_sec")
    latest = hist[-1] if hist else {}
    extra = h.get("extra") or {}
    src = extra.get("sources") or []
    lines = [
        '<div class="panel"><h2>🩺 数据源健康与任务延迟</h2>',
        f'<div class="tags"><span class="tag" style="color:{c}">状态：{escape(status)}</span>'
        f'<span class="tag">最近成功 {escape(str(h.get("last_ok_ts") or h.get("ts") or "-"))}</span>'
        + (f'<span class="tag">距今 {age:.1f} 分钟</span>' if age is not None else "")
        + (f'<span class="tag">本轮耗时 {float(latency):.1f}s</span>' if latency is not None else "")
        + f'<span class="tag">连续失败 {h.get("consecutive_failures", 0)} 次</span>'
        f'<span class="tag">近 {len(hist)} 轮健康率 {ok_cnt}/{len(hist)}</span></div>',
    ]
    if src:
        lines.append(f'<div class="sm2" style="margin-top:6px">数据源：{escape(" / ".join(str(s) for s in src))}</div>')
    if h.get("note"):
        lines.append(f'<div class="sm2" style="color:#ff9f6b;margin-top:4px">提示：{escape(str(h.get("note")))}</div>')
    lines.append(f'<div class="sm2" style="margin-top:4px">历史快照保留最近 {len(hist)} 轮（每轮时间/状态/数量/耗时），用于排查延迟与降级。</div></div>')
    return "".join(lines)