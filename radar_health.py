"""数据源健康、任务延迟与历史快照。

状态按市场拆分，避免加密/A股两个并发工作流同时 read-modify-write 同一个
health.json 时互相覆盖。health.json 仅作为旧版兼容的聚合镜像，告警与看板优先
读取 health_{market}.json。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from html import escape
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
CN_TZ = timezone(timedelta(hours=8))


def _now():
    return datetime.now(CN_TZ)


def health_file(market):
    return REPORTS / f"health_{market}.json"


def history_file(market):
    return REPORTS / f"health_history_{market}.json"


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
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(p)


def _legacy_health(market):
    old = _load(REPORTS / "health.json", {})
    rec = old.get(market) if isinstance(old, dict) else None
    return rec if isinstance(rec, dict) else {}


def load_health(market):
    rec = _load(health_file(market), {})
    if not rec:
        rec = _legacy_health(market)
    return rec if isinstance(rec, dict) else {}


def record_health(market, status="ok", failures=0, count=0, degraded=False, note="", extra=None, latency_sec=None):
    """记录一轮运行的健康状态与精简历史快照。"""
    now = _now()
    old = load_health(market)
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
    _save(health_file(market), rec)

    hist = _load(history_file(market), {})
    arr = hist.get("items") if isinstance(hist, dict) else None
    if not isinstance(arr, list):
        # 兼容更早的 {market: [...]} 结构
        legacy = _load(REPORTS / "health_history.json", {})
        arr = (legacy.get(market) if isinstance(legacy, dict) else None) or []
    arr.append({
        "ts": ts, "status": status, "count": int(count or 0), "failures": int(failures or 0),
        "degraded": bool(degraded), "latency_sec": rec.get("latency_sec"),
        "note": str(note or "")[:120], "extra": extra or {},
    })
    hist_data = {"market": market, "updated_at": ts, "items": arr[-160:]}
    _save(history_file(market), hist_data)

    # 旧版聚合文件仅作镜像；并发覆盖不影响按市场文件的权威性。
    try:
        agg = _load(REPORTS / "health.json", {})
        if not isinstance(agg, dict):
            agg = {}
        agg[market] = rec
        agg["updated_at"] = ts
        _save(REPORTS / "health.json", agg)
    except Exception:
        pass
    return rec


def _age_min(ts_str):
    try:
        dt = datetime.strptime(str(ts_str)[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ)
        return max(0.0, (_now() - dt).total_seconds() / 60.0)
    except Exception:
        return None


def health_panel_html(market):
    h = load_health(market)
    if not h:
        return ""
    age = _age_min(h.get("ts"))
    bad = bool(h.get("degraded")) or int(h.get("consecutive_failures", 0) or 0) > 0
    c = "#ea3943" if int(h.get("consecutive_failures", 0) or 0) >= 2 else ("#d29922" if bad else "#16c784")
    status = "降级运行" if bad else "正常"
    hist_doc = _load(history_file(market), {})
    hist = hist_doc.get("items") if isinstance(hist_doc, dict) else []
    if not isinstance(hist, list):
        hist = []
    hist = hist[-24:]
    ok_cnt = sum(1 for x in hist if x.get("status") == "ok" and not x.get("degraded"))
    latency = h.get("latency_sec")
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
    lines.append(f'<div class="sm2" style="margin-top:4px">历史快照保留最近 {len(hist)} 轮；状态按市场独立存储，避免加密/A股并发覆盖。</div></div>')
    return "".join(lines)
