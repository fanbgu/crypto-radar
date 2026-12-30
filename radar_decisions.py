"""推送决策日志：记录“为什么推 / 为什么没推”的关键原因。

只记录 ML 否决、风控拦截、冷却、分级不足、进入候选/实际推送等关键决策，
并对同一原因做 6 小时去重，避免每 2 分钟写爆仓库。
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
CN_TZ = timezone(timedelta(hours=8))
STATE_FILE = REPORTS / "decision_dedupe.json"
MAX_LINES = 4000
DEDUP_HOURS = 6


def _now():
    return datetime.now(CN_TZ)


def _file(market):
    return REPORTS / f"decision_log_{market}.jsonl"


def _load_json(path, default):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return default


def _save_json(path, data):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass


def _reason_bucket(text):
    s = str(text or "")
    s = re.sub(r"[-+]?\d+(?:\.\d+)?%?", "#", s)
    return s[:80]


def record_round(market, rows, dedupe_hours=DEDUP_HOURS):
    """追加一轮决策。rows: [{symbol,name,decision,reason,score,level,pushed}]。"""
    if not rows:
        return 0
    REPORTS.mkdir(parents=True, exist_ok=True)
    state = _load_json(STATE_FILE, {})
    if not isinstance(state, dict):
        state = {}
    key_state = state.get(market) if isinstance(state.get(market), dict) else {}
    now = _now()
    cutoff = now - timedelta(hours=dedupe_hours)
    changed = 0
    path = _file(market)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            if not isinstance(r, dict) or not r.get("decision"):
                continue
            pushed = bool(r.get("pushed"))
            bucket = _reason_bucket(r.get("reason"))
            dkey = f"{r.get('symbol') or '-'}|{r.get('decision')}|{bucket}"
            last_s = key_state.get(dkey)
            last_dt = None
            try:
                last_dt = datetime.strptime(last_s, "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ) if last_s else None
            except Exception:
                last_dt = None
            # 实际推送不受去重限制；同类抑制原因 6 小时内只留一条。
            if not pushed and last_dt and last_dt > cutoff:
                continue
            row = {
                "ts": now.strftime("%Y-%m-%d %H:%M:%S"),
                "symbol": str(r.get("symbol") or "-"),
                "name": str(r.get("name") or r.get("symbol") or "-"),
                "decision": str(r.get("decision")),
                "reason": str(r.get("reason") or "")[:240],
                "score": r.get("score"),
                "level": r.get("level"),
                "pushed": pushed,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            key_state[dkey] = row["ts"]
            changed += 1
    if changed:
        # 清理过期去重键，控制状态文件。
        fresh = {}
        for k, ts in key_state.items():
            try:
                dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ)
                if dt >= cutoff:
                    fresh[k] = ts
            except Exception:
                continue
        state[market] = fresh
        _save_json(STATE_FILE, state)
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
            if len(lines) > MAX_LINES:
                path.write_text("\n".join(lines[-MAX_LINES:]) + "\n", encoding="utf-8")
        except Exception:
            pass
    return changed


def recent(market, limit=14):
    path = _file(market)
    if not path.exists():
        return []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()[-max(1, int(limit)):]
        out = []
        for line in reversed(lines):
            try:
                out.append(json.loads(line))
            except Exception:
                continue
        return out
    except Exception:
        return []


def panel_html(market):
    from html import escape
    rows = recent(market, 14)
    if not rows:
        return (
            '<div class="panel"><h2>🧾 推送决策明细</h2>'
            '<div class="sm2">暂无关键拦截/推送记录；ML 否决、风控拦截、冷却和分级不足会在这里留痕。</div></div>'
        )
    trs = []
    color = {
        "已推送": "#16c784", "进入推送队列": "#16c784", "P1候选": "#16c784",
        "ML否决": "#d29922", "风控拦截": "#ea3943", "冷却抑制": "#8b949e",
        "分级不足": "#8b949e", "未达门槛": "#8b949e", "摘要冷却": "#8b949e",
    }
    for r in rows:
        c = color.get(r.get("decision"), "#58a6ff")
        trs.append(
            "<tr>"
            f"<td>{escape(str(r.get('ts') or '')[5:16])}</td>"
            f"<td>{escape(str(r.get('name') or r.get('symbol') or '-'))}</td>"
            f'<td style="color:{c}">{escape(str(r.get("decision") or "-"))}</td>'
            f"<td>{escape(str(r.get('reason') or '-'))}</td>"
            "</tr>"
        )
    return (
        '<div class="panel"><h2>🧾 推送决策明细（为什么推/没推）</h2>'
        '<div class="table-wrap"><table><thead><tr><th>时间</th><th>标的</th><th>决策</th><th>依据</th></tr></thead>'
        f'<tbody>{"".join(trs)}</tbody></table></div>'
        '<div class="sm2" style="margin-top:5px">同类抑制原因 6 小时内只记录一次；实际推送始终记录。</div></div>'
    )
