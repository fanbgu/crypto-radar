"""信号归因日志 + 冠军挑战者影子评估 + 漂移/回退监控（阶段 1 & 5）。

设计目标：
- 每轮巡检把候选/信号（含规则分、ML 概率、市场状态、策略卡参数）写入轻量 JSON；
- 后续巡检/收盘用最新价更新结果（触及止损/止盈/到期），避免只看“推送过的好信号”；
- 归因报告按置信度、ML 概率、市场状态、板块、退出原因分组统计净收益/胜率；
- 同时对比“规则冠军 / ML挑战者”在真实前瞻样本上的表现，为 2~4 周影子运行和自动回退提供依据。

仅依赖标准库 + numpy/pandas（可选）。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
CN_TZ = None  # 使用本地日期字符串，避免引入 pytz


def _now_str():
    try:
        from datetime import timezone
        # 与主程序一致的北京时间
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _today():
    return _now_str()[:10]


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


def journal_path(market):
    return REPORTS / f"attribution_{market}.json"


def report_path(market):
    return REPORTS / f"attribution-{market}.md"


def _f(x, default=None):
    try:
        if x is None or x == "":
            return default
        v = float(x)
        return v if v == v else default
    except Exception:
        return default


def log_records(market, records, max_records=5000, meta=None):
    """记录一轮候选/信号；同一标的同一天同方向只保留一条并更新最新评分。

    records: list[dict]，至少含 symbol, price, direction/score 等。
    returns: (新增/更新条数, journal_data)
    """
    path = journal_path(market)
    data = _load(path, {"market": market, "records": [], "meta": {}})
    recs = data.get("records") if isinstance(data.get("records"), list) else []
    existing = {r.get("id"): r for r in recs if r.get("id")}
    now_ts = _now_str()
    today = now_ts[:10]
    n_changed = 0
    for raw in records or []:
        sym = str(raw.get("symbol") or "").strip()
        px = _f(raw.get("price"))
        if not sym or not px or px <= 0:
            continue
        direction = int(raw.get("direction", 1) or 0)
        if direction == 0:
            # 观望/仅观察不记入前瞻多空信号，避免污染归因统计
            continue
        date = str(raw.get("date") or today)
        rid = raw.get("id") or f"{market}:{date}:{sym}:{direction}"
        old = existing.get(rid)
        if old and old.get("status") == "closed":
            continue
        base = {
            "id": rid,
            "market": market,
            "date": date,
            "symbol": sym,
            "name": raw.get("name") or sym,
            "direction": direction,
            "price": round(px, 6 if px < 10 else 4),
            "entry": _f(raw.get("entry"), px),
            "stop": _f(raw.get("stop")),
            "tp1": _f(raw.get("tp1")),
            "tp2": _f(raw.get("tp2")),
            "score": _f(raw.get("score"), 50.0),
            "rule_score": _f(raw.get("rule_score"), _f(raw.get("score"), 50.0)),
            "confidence": _f(raw.get("confidence"), 50.0),
            "ml_prob": _f(raw.get("ml_prob")),
            "meta_prob": _f(raw.get("meta_prob")),
            "level": raw.get("level") or "P3",
            "regime": raw.get("regime") or "",
            "sector": raw.get("sector") or raw.get("board") or raw.get("industry") or "",
            "tags": list(raw.get("tags") or [])[:10],
            "cost_pct": _f(raw.get("cost_pct"), 0.22 if market == "cn" else 0.15),
            "max_hold_days": _f(raw.get("max_hold_days"), 8 if market == "cn" else 3),
            "horizon": raw.get("horizon") or "",
            "model_version": raw.get("model_version") or "",
            "is_candidate": bool(raw.get("is_candidate", True)),
            "status": "open",
            "first_ts": now_ts,
            "last_ts": now_ts,
            "first_price": round(px, 6 if px < 10 else 4),
            "best_score": _f(raw.get("score"), 50.0),
            "max_favorable_pct": 0.0,
            "max_adverse_pct": 0.0,
            "outcome_ret_pct": None,
            "outcome_net_pct": None,
            "win": None,
            "exit_reason": None,
            "closed_at": None,
        }
        if old:
            first_ts = old.get("first_ts") or now_ts
            first_price = old.get("first_price", base["first_price"])
            base["first_ts"] = first_ts
            base["first_price"] = first_price
            base["best_score"] = round(max(_f(old.get("best_score"), 0), _f(base["score"], 0)), 2)
            # 保留更早的建仓/计划，更新评分与概率
            for k in ("stop", "tp1", "tp2", "entry"):
                if base.get(k) is None:
                    base[k] = old.get(k)
            existing[rid] = base
            recs = [base if r.get("id") == rid else r for r in recs]
        else:
            recs.append(base)
            existing[rid] = base
        n_changed += 1
    if len(recs) > max_records:
        recs = recs[-max_records:]
    data["records"] = recs
    data["market"] = market
    data["updated_at"] = now_ts
    if meta:
        m = data.get("meta") if isinstance(data.get("meta"), dict) else {}
        m.update(meta)
        data["meta"] = m
    _save(path, data)
    return n_changed, data


def update_outcomes(market, price_map, now_ts=None, max_records=5000):
    """用当前价格更新前瞻结果：触及止损/止盈或到期按当前价平仓，计算方向净收益。"""
    path = journal_path(market)
    data = _load(path, {"market": market, "records": []})
    recs = data.get("records") if isinstance(data.get("records"), list) else []
    now_ts = now_ts or _now_str()
    try:
        now_dt = datetime.strptime(now_ts[:19], "%Y-%m-%d %H:%M:%S")
    except Exception:
        now_dt = datetime.now()
    changed = 0
    for r in recs:
        if r.get("status") != "open":
            continue
        sym = r.get("symbol")
        px = _f((price_map or {}).get(sym))
        if not px or px <= 0:
            continue
        entry = _f(r.get("entry")) or _f(r.get("price"))
        if not entry or entry <= 0:
            continue
        d = int(r.get("direction", 1) or 1)
        # 记录有利/不利波动
        fav = (px / entry - 1.0) * 100.0 * d
        r["max_favorable_pct"] = round(max(_f(r.get("max_favorable_pct"), 0.0), fav), 2)
        r["max_adverse_pct"] = round(min(_f(r.get("max_adverse_pct"), 0.0), fav), 2)
        r["last_price"] = round(px, 6 if px < 10 else 4)
        r["last_update_ts"] = now_ts
        stop = _f(r.get("stop"))
        tp1 = _f(r.get("tp1"))
        exit_px, reason = None, None
        if stop:
            if d > 0 and px <= stop:
                exit_px, reason = stop, "stop"
            elif d < 0 and px >= stop:
                exit_px, reason = stop, "stop"
        if exit_px is None and tp1:
            if d > 0 and px >= tp1:
                exit_px, reason = tp1, "tp1"
            elif d < 0 and px <= tp1:
                exit_px, reason = tp1, "tp1"
        elapsed_ok = False
        first_ts = str(r.get("first_ts") or r.get("date") or now_ts)
        try:
            fdt = datetime.strptime(first_ts[:19], "%Y-%m-%d %H:%M:%S")
            elapsed_days = (now_dt - fdt).total_seconds() / 86400.0
            elapsed_ok = elapsed_days >= float(r.get("max_hold_days") or 3)
        except Exception:
            elapsed_ok = str(r.get("date") or "")[:10] < now_ts[:10]
        if exit_px is None and elapsed_ok:
            exit_px, reason = px, "time"
        if exit_px is not None:
            gross = (exit_px / entry - 1.0) * 100.0 * d
            net = gross - float(r.get("cost_pct") or 0.0)
            r["status"] = "closed"
            r["closed_at"] = now_ts
            r["exit_price"] = round(exit_px, 6 if exit_px < 10 else 4)
            r["exit_reason"] = reason
            r["outcome_ret_pct"] = round(float(gross), 3)
            r["outcome_net_pct"] = round(float(net), 3)
            r["win"] = bool(net > 0)
            changed += 1
        else:
            changed += 1
    if len(recs) > max_records:
        recs = recs[-max_records:]
    data["records"] = recs
    data["market"] = market
    data["updated_at"] = now_ts
    _save(path, data)
    return changed, data


def open_positions(market):
    """当前未平仓信号（用于看板止盈止损跟踪）。"""
    data = _load(journal_path(market), {"records": []})
    out = []
    for r in (data.get("records") or []):
        if r.get("status") != "open":
            continue
        entry = _f(r.get("entry")) or _f(r.get("price"))
        px = _f(r.get("last_price")) or entry
        d = int(r.get("direction", 1) or 1)
        pnl = ((px / entry - 1.0) * 100.0 * d) if entry else 0.0
        stop = _f(r.get("stop"))
        tp1 = _f(r.get("tp1"))
        dist_stop = ((px - stop) / px * 100.0 * d) if (stop and px) else None
        dist_tp1 = ((tp1 - px) / px * 100.0 * d) if (tp1 and px) else None
        out.append({
            "id": r.get("id"), "symbol": r.get("symbol"), "name": r.get("name") or r.get("symbol"),
            "direction": d, "entry": entry, "price": px, "stop": stop, "tp1": tp1, "tp2": _f(r.get("tp2")),
            "pnl_pct": round(pnl, 2), "dist_stop_pct": round(dist_stop, 2) if dist_stop is not None else None,
            "dist_tp1_pct": round(dist_tp1, 2) if dist_tp1 is not None else None,
            "first_ts": r.get("first_ts"), "level": r.get("level"), "max_hold_days": r.get("max_hold_days"),
            "win_prob": r.get("meta_prob") or r.get("ml_prob"),
            "near_stop": bool(dist_stop is not None and dist_stop <= 0.6),
            "near_tp1": bool(dist_tp1 is not None and dist_tp1 <= 0.6),
        })
    return out


def pop_closed_alerts(market, mark=True):
    """取出尚未推送的已平仓信号（止损/止盈/到期），可选标记已推送，用于钉钉跟踪提醒。"""
    path = journal_path(market)
    data = _load(path, {"market": market, "records": []})
    recs = data.get("records") if isinstance(data.get("records"), list) else []
    fresh = []
    for r in recs:
        if r.get("status") == "closed" and not r.get("push_notified"):
            fresh.append(r)
    if fresh and mark:
        for r in fresh:
            r["push_notified"] = True
        data["records"] = recs
        _save(path, data)
    return fresh


def tracking_panel_html(market):
    """手机看板：持仓跟踪（止盈/止损距离、浮盈亏）+ 最近平仓提醒（P2-⑨）。"""
    from html import escape
    opens = open_positions(market)
    data = _load(journal_path(market), {"records": []})
    closed = [r for r in (data.get("records") or []) if r.get("status") == "closed"]
    closed.sort(key=lambda r: str(r.get("closed_at") or ""), reverse=True)
    recent = closed[:5]
    lines = ['<div class="panel"><h2>🎯 止盈止损跟踪与失效条件</h2>']
    if opens:
        for o in opens[:10]:
            d_txt = "做多" if o["direction"] > 0 else "做空"
            c = "#16c784" if o["pnl_pct"] >= 0 else "#ea3943"
            flags = []
            if o.get("near_stop"):
                flags.append('<span class="tag" style="color:#ea3943">接近止损</span>')
            if o.get("near_tp1"):
                flags.append('<span class="tag" style="color:#16c784">接近止盈1</span>')
            lines.append(
                f'<div class="sm2" style="margin-top:5px"><b>{escape(str(o.get("symbol") or "-"))}</b> {d_txt}'
                f'｜入场 {o.get("entry")} → 现价 {o.get("price")}｜浮动 <span style="color:{c}">{o.get("pnl_pct"):+.2f}%</span>'
                f'｜距止损 {o.get("dist_stop_pct")}%｜距止盈1 {o.get("dist_tp1_pct")}% {"".join(flags)}</div>'
            )
    else:
        lines.append('<div class="sm2">当前没有未平仓的已记录信号；触发的 P1/P2 信号会在此跟踪至止损/止盈/到期。</div>')
    if recent:
        lines.append('<div class="sm2" style="margin-top:7px"><b>最近平仓</b></div>')
        for r in recent:
            d_txt = "做多" if int(r.get("direction", 1) or 1) > 0 else "做空"
            rsn = {"stop": "止损", "tp1": "止盈1", "time": "到期"}.get(str(r.get("exit_reason")), str(r.get("exit_reason") or "平仓"))
            net = _f(r.get("outcome_net_pct"), 0.0)
            lines.append(
                f'<div class="sm2">{escape(str(r.get("symbol") or "-"))} {d_txt} {escape(rsn)}'
                f'｜净收益 <span style="color:{"#16c784" if net >= 0 else "#ea3943"}">{net:+.2f}%</span>'
                f'｜{escape(str(r.get("closed_at") or "-"))}</div>'
            )
    lines.append('<div class="sm2" style="margin-top:5px">失效条件在每张信号卡的交易计划中给出；触发止损/止盈/到期后自动在此跟踪并推送提醒。</div></div>')
    return "".join(lines)


def manual_positions(market):
    """读取用户手动录入的真实持仓 reports/manual_positions.json。

    支持 {"positions":[{"market":"cn",...}]} 或直接数组。该文件只做展示与风控核对，
    不会被程序自动覆盖；用户可按 manual_positions.example.json 格式维护。
    """
    p = REPORTS / "manual_positions.json"
    if not p.exists():
        return []
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return []
    rows = data.get("positions") if isinstance(data, dict) else data
    if not isinstance(rows, list):
        return []
    out = []
    for r in rows:
        if not isinstance(r, dict) or str(r.get("market") or market) != market:
            continue
        if r.get("active", True) is False:
            continue
        out.append(r)
    return out


_WORKER_BASE = "https://crypto-radar-run.han416881-d29.workers.dev"

_MP_EDITOR_JS = r"""
(function(){
  var M='__MARKET__', W='__WORKER__', TK='crypto_radar_cmd_token';
  var ta=document.getElementById('mp-text-'+M), st=document.getElementById('mp-status-'+M);
  var other=[];
  function token(){
    var v='';
    try{ v=localStorage.getItem(TK)||''; }catch(e){}
    if(!v){ v=prompt('\u8bf7\u8f93\u5165\u547d\u4ee4\u4ee4\u724c\uff08Cloudflare COMMAND_TOKEN\uff0c\u4e0e\u76ef\u76ef\u56de\u8c03\u5730\u5740\u91cc\u7684 token \u76f8\u540c\uff09\uff1a',''); if(v) v=v.trim(); if(v){ try{ localStorage.setItem(TK,v); }catch(e){} } }
    return v||'';
  }
  function say(t,c){ st.textContent=t; st.style.color=c||'#8b949e'; }
  function load(){
    var t=token(); if(!t){ say('\u9700\u8981\u4ee4\u724c\u624d\u80fd\u8bfb\u53d6\u4e91\u7aef\u6301\u4ed3','#d29922'); return; }
    say('\u6b63\u5728\u8bfb\u53d6\u4e91\u7aef\u6301\u4ed3\u2026');
    fetch(W+'/positions?token='+encodeURIComponent(t),{cache:'no-store'}).then(function(r){ return r.json(); }).then(function(j){
      if(!j||!j.ok){ say('\u8bfb\u53d6\u5931\u8d25\uff1a'+((j&&j.error)||'\u672a\u77e5'),'#ea3943'); return; }
      var mine=(j.positions||[]).filter(function(p){ return p.market===M; });
      other=(j.positions||[]).filter(function(p){ return p.market!==M; });
      ta.value=JSON.stringify(mine.length?mine:[{market:M,symbol:'',name:'',direction:1,entry:0,qty:0,stop:0,tp1:0,note:''}],null,1);
      say('\u5df2\u8bfb\u53d6\uff1a\u5f53\u524d\u5e02\u573a '+mine.length+' \u6761\u3002\u4fee\u6539\u540e\u70b9\u4fdd\u5b58\u3002','#58a6ff');
    }).catch(function(e){ say('\u8bfb\u53d6\u5931\u8d25\uff1a'+(e.message||e),'#ea3943'); });
  }
  function save(){
    var t=token(); if(!t){ say('\u9700\u8981\u4ee4\u724c','#d29922'); return; }
    var mine;
    try{ mine=JSON.parse(ta.value||'[]'); }catch(e){ say('\u4e0d\u662f\u5408\u6cd5\u7684 JSON \u6570\u7ec4','#ea3943'); return; }
    if(!Array.isArray(mine)){ say('\u8bf7\u586b\u5199 JSON \u6570\u7ec4','#ea3943'); return; }
    mine=mine.filter(function(p){ return p && String(p.symbol||'').trim(); });
    say('\u6b63\u5728\u4fdd\u5b58\u2026');
    fetch(W+'/positions?token='+encodeURIComponent(t),{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({positions:other.concat(mine)})})
      .then(function(r){ return r.json(); }).then(function(j){
        if(j&&j.ok){ say('\u2705 \u5df2\u4fdd\u5b58 '+j.count+' \u6761\uff0c\u4e0b\u4e00\u8f6e\u5de1\u68c0\u540e\u770b\u677f\u66f4\u65b0','#3ddc97'); }
        else{ say('\u4fdd\u5b58\u5931\u8d25\uff1a'+((j&&j.error)||'\u672a\u77e5'),'#ea3943'); }
      }).catch(function(e){ say('\u4fdd\u5b58\u5931\u8d25\uff1a'+(e.message||e),'#ea3943'); });
  }
  var b1=document.getElementById('mp-load-'+M), b2=document.getElementById('mp-save-'+M);
  if(b1) b1.addEventListener('click',load);
  if(b2) b2.addEventListener('click',save);
})();
"""


def manual_positions_panel_html(market):
    from html import escape
    rows = manual_positions(market)
    trs = []
    for r in rows[:20]:
        d = int(r.get("direction", 1) or 1)
        dtxt = "多" if d >= 0 else "空"
        entry = _f(r.get("entry") or r.get("cost"))
        stop = _f(r.get("stop"))
        tp = _f(r.get("tp1") or r.get("take_profit"))
        qty = r.get("qty") or r.get("shares") or "-"
        trs.append(
            f"<tr><td>{escape(str(r.get('name') or r.get('symbol') or '-'))}</td>"
            f"<td>{dtxt}</td><td>{entry:g}</td><td>{escape(str(qty))}</td>"
            f"<td>{stop:g}</td><td>{tp:g}</td><td>{escape(str(r.get('note') or ''))}</td></tr>"
        )
    table = (
        '<div class="table-wrap"><table><thead><tr><th>标的</th><th>方向</th><th>成本</th><th>数量</th><th>止损</th><th>止盈</th><th>备注</th></tr></thead>'
        f'<tbody>{"".join(trs)}</tbody></table></div>'
    ) if trs else '<div class="sm2">尚未录入真实持仓；可在下方手机录入后保存到云端。</div>'
    js = _MP_EDITOR_JS.replace("__MARKET__", market).replace("__WORKER__", _WORKER_BASE)
    editor = (
        '<details style="margin-top:8px"><summary class="sm2" style="cursor:pointer">✏️ 手机录入 / 修改持仓</summary>'
        f'<div class="sm2" style="margin-top:6px">每行一只标的，数组格式：market、symbol（A股6位代码或 BTC/USDT）、name、direction（1多/-1空）、entry（成本）、qty（数量）、stop（止损）、tp1（止盈）、note。'
        '保存会写入 GitHub 仓库 reports/manual_positions.json（公开仓库可见），仅用于看板核对，不会自动交易。</div>'
        '<div style="display:flex;gap:8px;margin:6px 0"><button class="btn" type="button" id="mp-load-'
        + market + '">从云端读取</button><button class="btn primary" type="button" id="mp-save-' + market + '">保存到云端</button></div>'
        f'<textarea id="mp-text-{market}" rows="8" spellcheck="false" style="width:100%;box-sizing:border-box;background:#0d1117;color:#c9d1d9;border:1px solid #30363d;border-radius:8px;padding:8px;font-family:monospace;font-size:12px"></textarea>'
        f'<div class="sm2" id="mp-status-{market}" style="margin-top:4px"></div>'
        f'<script>{js}</script></details>'
    )
    return (
        '<div class="panel"><h2>👤 我的真实持仓（手动录入）</h2>'
        + table
        + '<div class="sm2" style="margin-top:5px">读取 reports/manual_positions.json；仅用于持仓核对，不会被自动交易或覆盖。</div>'
        + editor + '</div>'
    )


def history_panel_html(market):
    """最近前瞻信号成绩单（已平仓样本），用于看板直接查看命中率与盈亏比。"""
    from html import escape
    data = _load(journal_path(market), {"records": []})
    recs = data.get("records") if isinstance(data, dict) else []
    closed = [r for r in recs if r.get("status") == "closed" and r.get("outcome_net_pct") is not None]
    st = _stats(closed)
    if st.get("n", 0) <= 0:
        return (
            '<div class="panel"><h2>📈 信号命中率与推送历史</h2>'
            '<div class="sm2">暂无已到期平仓样本；系统会按止损/止盈/到期自动累计前瞻成绩。</div></div>'
        )
    recent = sorted(closed, key=lambda r: str(r.get("closed_at") or r.get("date") or ""), reverse=True)[:8]
    rows = []
    for r in recent:
        net = _f(r.get("outcome_net_pct"))
        color = "#16c784" if net > 0 else "#ea3943"
        reason = {"stop": "止损", "tp1": "止盈", "tp2": "止盈2", "time": "到期"}.get(r.get("exit_reason"), r.get("exit_reason") or "-")
        rows.append(
            f"<tr><td>{escape(str(r.get('symbol') or '-'))}</td>"
            f"<td>{escape(str(r.get('level') or '-'))}</td>"
            f"<td>{escape(reason)}</td>"
            f'<td style="color:{color}">{net:+.2f}%</td>'
            f"<td>{escape(str(r.get('closed_at') or '')[:16])}</td></tr>"
        )
    by_level = {}
    for lv in ("P1", "P2", "P3"):
        ls = _stats([r for r in closed if str(r.get("level") or "") == lv])
        if ls.get("n"):
            by_level[lv] = ls
    lv_txt = "｜".join(
        f"{lv}: {x['n']}笔/胜率{x['win_rate']}%/均{x['avg_net_pct']:+.2f}%" for lv, x in by_level.items()
    ) or "暂无分级统计"
    return (
        '<div class="panel"><h2>📈 信号命中率与推送历史</h2>'
        '<div class="tags">'
        f'<span class="tag">已平仓 {st["n"]} 笔</span>'
        f'<span class="tag">胜率 {st["win_rate"]}%</span>'
        f'<span class="tag">平均净收益 {st["avg_net_pct"]:+.2f}%</span>'
        f'<span class="tag">累计 {st["total_net_pct"]:+.1f}%</span>'
        f'<span class="tag">盈亏比 {st.get("profit_factor") or "-"}</span></div>'
        f'<div class="sm2" style="margin:6px 0">{escape(lv_txt)}</div>'
        '<div class="table-wrap"><table><thead><tr><th>标的</th><th>级别</th><th>退出</th><th>净收益</th><th>时间</th></tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table></div>'
        '<div class="sm2" style="margin-top:5px">统计口径为扣成本后的前瞻模拟结果；未推送的 P3/风控拦截/ML 否决不会计入推送命中率。</div></div>'
    )


def _stats(items):
    rets = [_f(r.get("outcome_net_pct")) for r in items if r.get("status") == "closed" and _f(r.get("outcome_net_pct")) is not None]
    rets = [x for x in rets if x is not None]
    if not rets:
        return {"n": 0, "win": None, "avg": None}
    wins = [x for x in rets if x > 0]
    losses = [x for x in rets if x <= 0]
    avg_win = sum(wins) / len(wins) if wins else 0.0
    avg_loss = abs(sum(losses) / len(losses)) if losses else 0.0
    pf = (sum(wins) / abs(sum(losses))) if losses and abs(sum(losses)) > 1e-9 else None
    return {
        "n": len(rets),
        "wins": len(wins),
        "win_rate": round(len(wins) / len(rets) * 100, 1),
        "avg_net_pct": round(sum(rets) / len(rets), 3),
        "total_net_pct": round(sum(rets), 2),
        "avg_win_pct": round(avg_win, 3),
        "avg_loss_pct": round(avg_loss, 3),
        "profit_factor": round(pf, 2) if pf is not None else None,
    }


def _bucket(v, cuts, labels):
    if v is None:
        return "未知"
    for c, lab in zip(cuts, labels):
        if v < c:
            return lab
    return labels[-1]


def champion_challenger(records):
    """按自然日比较：规则分 TopN / ML 概率 TopN / 融合分 TopN 的真实前瞻表现。"""
    closed = [r for r in records if r.get("status") == "closed" and r.get("outcome_net_pct") is not None]
    by_day = {}
    for r in closed:
        by_day.setdefault(str(r.get("date") or "")[:10], []).append(r)
    modes = {"rule": [], "ml": [], "blend": []}
    for day, items in by_day.items():
        for mode in modes:
            if mode == "rule":
                cand = sorted(items, key=lambda x: -(_f(x.get("rule_score"), 0) or 0))[:5]
            elif mode == "ml":
                cand = [x for x in items if _f(x.get("ml_prob")) is not None]
                cand = sorted(cand, key=lambda x: -(_f(x.get("ml_prob"), 0) or 0))[:5]
            else:
                cand = [x for x in items if _f(x.get("ml_prob")) is not None]
                cand = sorted(cand, key=lambda x: -((_f(x.get("rule_score"), 50) or 50) * 0.7 + (_f(x.get("ml_prob"), 0.5) or 0.5) * 100 * 0.3))[:5]
            modes[mode].extend(cand)
    out = {"status": "观察期", "days": len(by_day), "closed": len(closed), "modes": {}}
    for k, arr in modes.items():
        out["modes"][k] = _stats(arr)
    if len(by_day) >= 10 and len(closed) >= 30:
        out["status"] = "可评估"
    return out


def rollback_decision(records, min_samples=30, min_win_rate=0.42, min_avg_net=-0.1):
    """自动回退判断：最近 30 条已平仓信号胜率/均值明显恶化则触发。"""
    closed = [r for r in records if r.get("status") == "closed" and r.get("outcome_net_pct") is not None]
    recent = closed[-int(min_samples):]
    if len(recent) < int(min_samples):
        return {"triggered": False, "n": len(recent), "reason": f"样本不足({len(recent)}/{min_samples})"}
    st = _stats(recent)
    wr = (st.get("win_rate") or 0) / 100.0
    avg = _f(st.get("avg_net_pct"), 0.0) or 0.0
    triggered = bool(wr < min_win_rate or avg < min_avg_net)
    return {
        "triggered": triggered,
        "n": len(recent),
        "win_rate": st.get("win_rate"),
        "avg_net_pct": st.get("avg_net_pct"),
        "reason": (f"近期{len(recent)}条胜率{st.get('win_rate')}%/均值{st.get('avg_net_pct'):+.2f}%不达标"
                   if triggered else "近期表现正常"),
    }


def build_report(market, data=None, extra=None):
    if data is None:
        data = _load(journal_path(market), {"market": market, "records": [], "meta": {}})
    records = data.get("records") or []
    closed = [r for r in records if r.get("status") == "closed"]
    open_recs = [r for r in records if r.get("status") != "closed"]
    report = {
        "market": market,
        "updated_at": _now_str(),
        "total": len(records),
        "closed": len(closed),
        "open": len(open_recs),
        "overall": _stats(closed),
        "by_level": {},
        "by_confidence": {},
        "by_ml_prob": {},
        "by_regime": {},
        "by_sector": {},
        "by_exit": {},
        "champion_challenger": champion_challenger(records),
        "rollback": rollback_decision(records),
        "drift": (extra or {}).get("drift"),
        "meta": data.get("meta") or {},
    }
    for lv in ("P1", "P2", "P3"):
        report["by_level"][lv] = _stats([r for r in closed if r.get("level") == lv])
    buckets = [("高≥70", lambda r: (_f(r.get("confidence"), 0) or 0) >= 70),
               ("中55~70", lambda r: 55 <= (_f(r.get("confidence"), 0) or 0) < 70),
               ("低<55", lambda r: (_f(r.get("confidence"), 0) or 0) < 55)]
    for name, fn in buckets:
        report["by_confidence"][name] = _stats([r for r in closed if fn(r)])
    mlb = [("高≥0.65", lambda r: (_f(r.get("ml_prob"), 0) or 0) >= 0.65),
           ("中0.50~0.65", lambda r: 0.5 <= (_f(r.get("ml_prob"), 0) or 0) < 0.65),
           ("低<0.50", lambda r: _f(r.get("ml_prob")) is not None and (_f(r.get("ml_prob"), 0) or 0) < 0.5),
           ("无ML", lambda r: _f(r.get("ml_prob")) is None)]
    for name, fn in mlb:
        report["by_ml_prob"][name] = _stats([r for r in closed if fn(r)])
    regs = {}
    for r in closed:
        reg = str(r.get("regime") or "未知")
        regs.setdefault(reg, []).append(r)
    report["by_regime"] = {k: _stats(v) for k, v in regs.items()}
    secs = {}
    for r in closed:
        sec = str(r.get("sector") or "未分类")
        secs.setdefault(sec, []).append(r)
    report["by_sector"] = {k: _stats(v) for k, v in sorted(secs.items(), key=lambda kv: -len(kv[1]))[:10]}
    exs = {}
    for r in closed:
        ex = str(r.get("exit_reason") or "unknown")
        exs.setdefault(ex, []).append(r)
    report["by_exit"] = {k: _stats(v) for k, v in exs.items()}
    # 写回 JSON 的简化版（不含全部记录，避免重复巨大文件）
    slim = {k: v for k, v in report.items()}
    slim["records"] = records[-1000:]
    _save(REPORTS / f"attribution_{market}_summary.json", slim)
    md = render_md(report, market)
    report_path(market).write_text(md, encoding="utf-8")
    return report


def render_md(report, market):
    title = "加密" if market == "crypto" else "A股"
    o = report.get("overall") or {}
    lines = [
        f"# CryptoRadar {title}信号归因与影子评估 · {report.get('updated_at', '')}",
        "",
        f"- 记录总数：{report.get('total', 0)}（已平仓 {report.get('closed', 0)} / 观察中 {report.get('open', 0)}）",
    ]
    if o.get("n"):
        lines.append(
            f"- 已平仓净收益（扣成本）：均值 **{o.get('avg_net_pct'):+.2f}%**｜胜率 **{o.get('win_rate'):.1f}%**｜"
            f"盈亏比 {o.get('profit_factor', '-')}｜累计 {o.get('total_net_pct'):+.1f}%（{o.get('n', 0)} 条）"
        )
    else:
        lines.append("- 已平仓统计：暂无到期样本（日志已开始积累，后续自动更新）")
    rb = report.get("rollback") or {}
    lines.append(f"- 自动回退检查：{'⚠️ 触发' if rb.get('triggered') else '正常'} — {rb.get('reason', '')}")
    dr = report.get("drift") or {}
    if dr:
        lines.append(f"- 特征漂移：等级 {dr.get('level', '-')}｜最大 PSI {dr.get('max_psi', '-')}｜均值 PSI {dr.get('mean_psi', '-')}")
    lines += ["", "## 分组归因（已平仓，扣成本）", "", "| 分组 | 维度 | 样本 | 胜率 | 平均净收益 | 盈亏比 |", "|---|---|---|---|---|---|"]
    def add_group(name, d):
        for k, st in (d or {}).items():
            if st.get("n"):
                lines.append(f"| {name} | {k} | {st.get('n')} | {st.get('win_rate')}% | {st.get('avg_net_pct'):+}% | {st.get('profit_factor', '-')} |")
    add_group("等级", report.get("by_level"))
    add_group("置信度", report.get("by_confidence"))
    add_group("ML概率", report.get("by_ml_prob"))
    add_group("市场状态", report.get("by_regime"))
    add_group("板块", report.get("by_sector"))
    add_group("退出原因", report.get("by_exit"))
    cc = report.get("champion_challenger") or {}
    lines += ["", f"## 冠军-挑战者影子对比（{cc.get('status')}，已观察 {cc.get('days', 0)} 天 / {cc.get('closed', 0)} 条平仓）", "",
              "| 策略 | 样本 | 胜率 | 平均净收益 | 盈亏比 |", "|---|---|---|---|---|"]
    for mode, lab in (("rule", "规则冠军 Top5"), ("ml", "ML挑战者 Top5"), ("blend", "融合(70/30) Top5")):
        st = (cc.get("modes") or {}).get(mode) or {}
        lines.append(f"| {lab} | {st.get('n', 0)} | {st.get('win_rate', '-')}% | {st.get('avg_net_pct', '-')}% | {st.get('profit_factor', '-')} |")
    lines += [
        "", "## 说明", "",
        "- 日志记录每轮候选（含未推送的观察股）并在后续巡检更新：触及止损/止盈或到期平仓，按方向净收益扣除双边成本。",
        "- 归因用于模型/参数迭代与自动回退，不是投资建议；样本少时统计波动大，至少观察 2~4 周（10 个交易日/30 条平仓）再评估。",
        "- 冠军-挑战者对比按自然日候选 Top5 的真实前瞻结果计算，避免用样本内回测自证。",
    ]
    return "\n".join(lines) + "\n"