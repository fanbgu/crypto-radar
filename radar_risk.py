"""组合层风控与账户级熔断（P0 / P1）。
- 读取归因日志中的已平仓记录，计算滚动回撤、连亏与冷却期；
- 对推送/看板候选做总仓位、单标的上限、相关性分组/板块集中度约束；
- 输出可展示的风控状态与组合回测报告（由 radar_portfolio.py 调用）。
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
import json
import math

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
STATE_FILE = REPORTS / "portfolio_state.json"

DEFAULTS = {
    "crypto": {
        "enabled": True,
        "max_total_position_pct": 60.0,
        "max_single_position_pct": 30.0,
        "groups": [
            {"name": "major", "symbols": ["BTC/USDT", "ETH/USDT"], "max_pct": 35.0},
            {"name": "alt", "symbols": ["SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT"], "max_pct": 40.0},
        ],
        "max_drawdown_pct": 8.0,
        "max_consecutive_losses": 4,
        "cooldown_hours": 12.0,
        "recent_window": 30,
    },
    "cn": {
        "enabled": True,
        "max_total_position_pct": 70.0,
        "max_single_position_pct": 20.0,
        "max_per_sector": 3,
        "max_sector_position_pct": 30.0,
        "max_drawdown_pct": 10.0,
        "max_consecutive_losses": 5,
        "cooldown_hours": 24.0,
        "recent_window": 30,
    },
}


def _now():
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("Asia/Shanghai"))
    except Exception:
        return datetime.now()


def _f(x, default=0.0):
    try:
        if x is None or x == "":
            return default
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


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


def _parse_dt(s):
    try:
        return datetime.strptime(str(s)[:19], "%Y-%m-%d %H:%M:%S")
    except Exception:
        return None


def account_risk(market, cfg=None):
    """基于归因已平仓记录估算账户风险：回撤、连亏、冷却暂停、仓位缩放系数。"""
    defaults = DEFAULTS.get(market, DEFAULTS["crypto"])
    pcfg = dict(defaults)
    if isinstance(cfg, dict) and isinstance(cfg.get("portfolio"), dict):
        pcfg.update(cfg["portfolio"])
    jp = REPORTS / f"attribution_{market}.json"
    data = _load(jp, {"records": []})
    closed = [r for r in (data.get("records") or []) if r.get("status") == "closed"]
    closed.sort(key=lambda r: str(r.get("closed_at") or r.get("first_ts") or ""))
    window = int(pcfg.get("recent_window", 30) or 30)
    recent = closed[-window:]
    equity = 100.0
    peak = 100.0
    max_dd = 0.0
    returns = []
    for r in recent:
        net = _f(r.get("outcome_net_pct"), None)
        if net is None:
            net = _f(r.get("outcome_ret_pct"), 0.0) - _f(r.get("cost_pct"), 0.2)
        returns.append(net)
        equity *= (1.0 + net / 100.0)
        peak = max(peak, equity)
        dd = (equity / peak - 1.0) * 100.0 if peak > 0 else 0.0
        max_dd = min(max_dd, dd)
    streak_losses = 0
    for net in reversed(returns):
        if net <= 0:
            streak_losses += 1
        else:
            break
    last_close = None
    if recent:
        last_close = _parse_dt(recent[-1].get("closed_at"))
    now = _now().replace(tzinfo=None)
    cooldown_h = _f(pcfg.get("cooldown_hours"), 12.0)
    dd_breach = max_dd <= -abs(_f(pcfg.get("max_drawdown_pct"), 8.0))
    streak_breach = streak_losses >= int(pcfg.get("max_consecutive_losses", 4) or 4)
    in_cooldown = bool(last_close and (now - last_close) <= timedelta(hours=cooldown_h))
    paused = bool(dd_breach or streak_breach) and in_cooldown
    risk_scale = 1.0
    if paused:
        risk_scale = 0.0
    elif dd_breach or streak_breach:
        risk_scale = 0.5
    reasons = []
    if dd_breach:
        reasons.append(f"滚动回撤 {max_dd:.2f}% 触及阈值 -{abs(_f(pcfg.get('max_drawdown_pct'), 8.0)):.1f}%")
    if streak_breach:
        reasons.append(f"连亏 {streak_losses} 笔达到上限")
    if paused and last_close:
        remain = cooldown_h - (now - last_close).total_seconds() / 3600.0
        reasons.append(f"风控冷却中，剩余约 {max(0.0, remain):.1f} 小时")
    elif (dd_breach or streak_breach) and not paused:
        reasons.append("风控冷却期已过，但风险状态未解除：仓位自动减半")
    return {
        "market": market, "enabled": bool(pcfg.get("enabled", True)),
        "closed_samples": len(closed), "window": len(recent),
        "equity": round(equity, 2), "max_drawdown_pct": round(max_dd, 2),
        "consecutive_losses": int(streak_losses),
        "paused": bool(paused), "risk_scale": round(risk_scale, 2),
        "dd_breach": bool(dd_breach), "streak_breach": bool(streak_breach),
        "cooldown_hours": cooldown_h, "reasons": reasons,
        "updated_at": _now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def _scale_plan(item, factor, note, market):
    """按比例缩放候选/分析的仓位字段，并追加风控说明。"""
    plan = item.get("plan") or {}
    if not isinstance(plan, dict):
        return
    old_pct = _f(plan.get("position_pct"), 0.0)
    new_pct = max(0.0, round(old_pct * factor, 2))
    for k in ("qty", "notional"):
        if plan.get(k) is not None:
            plan[k] = round(_f(plan.get(k), 0.0) * factor, 4 if k == "qty" else 2)
    plan["position_pct"] = new_pct
    plan["risk_scale"] = round(factor, 2)
    if new_pct <= 0:
        plan["position"] = "0（风控观望）"
        item["trade_blocked"] = True
        item["level"] = "P3"
        if market == "crypto":
            item["level_label"] = "P3 观察"
    else:
        plan["position"] = f"{new_pct:.1f}%"
    if note:
        old_note = str(plan.get("strategy_note") or plan.get("note") or "")
        if note not in old_note:
            plan["strategy_note"] = (old_note + "；" if old_note else "") + note
            plan["note"] = plan["strategy_note"]
        risks = item.get("risks")
        if isinstance(risks, list) and note not in risks:
            risks.insert(0, note)


def apply_portfolio_limits(market, items, cfg=None):
    """对候选/分析列表实施组合级风控，原地修改并返回汇总。

    market: 'crypto' 或 'cn'。
    对 crypto，每个 item 是 analyze_symbol/apply_crypto_phase1 返回的分析字典；
    对 cn，每个 item 是 score_stocks 返回的个股字典。
    """
    defaults = DEFAULTS.get(market, DEFAULTS["crypto"])
    pcfg = dict(defaults)
    if isinstance(cfg, dict) and isinstance(cfg.get("portfolio"), dict):
        pcfg.update(cfg["portfolio"])
    acct = account_risk(market, cfg)
    guard = {
        "enabled": bool(pcfg.get("enabled", True)),
        "market": market,
        "account": acct,
        "paused": acct.get("paused", False),
        "risk_scale": acct.get("risk_scale", 1.0),
        "max_total_position_pct": _f(pcfg.get("max_total_position_pct"), 60.0),
        "total_position_pct": 0.0,
        "group_positions": {},
        "dropped": [],
        "capped": [],
        "updated_at": _now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    if not guard["enabled"]:
        _save_state(market, guard)
        return guard

    if acct.get("paused"):
        for it in items:
            _scale_plan(it, 0.0, "组合风控暂停：" + "；".join(acct.get("reasons") or ["回撤/连亏触发"]), market)
            try:
                if str((it.get("plan") or {}).get("direction", "")) not in ("观望", ""):
                    it["trade_blocked"] = True
                    it["level"] = "P3"
                    if market == "crypto":
                        it["level_label"] = "P3 观察"
                    it["risks"] = (["组合风控暂停：回撤/连亏冷却期，不开新仓"] + list(it.get("risks") or []))[:4]
            except Exception:
                pass
        _save_state(market, guard)
        return guard

    # 候选优先级：P1 > P2，置信度高的优先
    def _prio(x):
        lv = str(x.get("level") or "P3")
        return (0 if lv == "P1" else (1 if lv == "P2" else 2), -_f(x.get("confidence"), 0.0), -_f(x.get("score"), 0.0))

    cands = [it for it in items if _f((it.get("plan") or {}).get("position_pct"), 0.0) > 0 and not it.get("trade_blocked")]
    cands.sort(key=_prio)
    max_single = _f(pcfg.get("max_single_position_pct"), 30.0)
    max_total = _f(pcfg.get("max_total_position_pct"), 60.0) * float(acct.get("risk_scale", 1.0))
    groups = pcfg.get("groups") if market == "crypto" else None
    sym_group = {}
    group_cap = {}
    for g in (groups or []):
        for s in (g.get("symbols") or []):
            sym_group[str(s)] = g.get("name")
        group_cap[g.get("name")] = _f(g.get("max_pct"), 30.0)
    total = 0.0
    gpos = {}
    sector_pos = {}
    sector_cnt = {}
    max_sector_cnt = int(pcfg.get("max_per_sector", 3) or 3)
    max_sector_pct = _f(pcfg.get("max_sector_position_pct"), 30.0)

    for it in cands:
        plan = it.get("plan") or {}
        old = _f(plan.get("position_pct"), 0.0)
        if old <= 0:
            continue
        new = min(old, max_single)
        reasons = []
        if new < old - 1e-6:
            reasons.append(f"单标的上限 {max_single:.0f}%")
        if market == "crypto":
            gname = sym_group.get(str(it.get("symbol") or ""))
            if gname:
                gcap = group_cap.get(gname, max_single)
                remain_g = max(0.0, gcap - gpos.get(gname, 0.0))
                if new > remain_g:
                    new = remain_g
                    reasons.append(f"相关性组[{gname}]上限 {gcap:.0f}%")
        else:
            sector = str(it.get("industry") or it.get("sector") or it.get("board") or "").strip()
            if sector and sector not in ("未分类", "未知", "-"):
                if sector_cnt.get(sector, 0) >= max_sector_cnt:
                    new = 0.0
                    reasons.append(f"同板块数量上限 {max_sector_cnt} 只")
                else:
                    remain_s = max(0.0, max_sector_pct - sector_pos.get(sector, 0.0))
                    if new > remain_s:
                        new = remain_s
                        reasons.append(f"同板块仓位上限 {max_sector_pct:.0f}%")
        remain_total = max(0.0, max_total - total)
        if new > remain_total:
            new = remain_total
            reasons.append(f"组合总仓位上限 {max_total:.0f}%")
        if new < 0.05:
            _scale_plan(it, 0.0, "组合风控：超过组合/板块/单标的上限", market)
            guard["dropped"].append({"symbol": it.get("symbol") or it.get("code") or "", "reason": "；".join(reasons) or "仓位不足"})
            continue
        factor = new / old if old > 0 else 0.0
        if factor < 0.999:
            _scale_plan(it, factor, "组合风控：" + "；".join(reasons), market)
            guard["capped"].append({"symbol": it.get("symbol") or it.get("code") or "", "from": round(old, 2), "to": round(new, 2), "reason": "；".join(reasons)})
        total += new
        if market == "crypto":
            gname = sym_group.get(str(it.get("symbol") or ""))
            if gname:
                gpos[gname] = round(gpos.get(gname, 0.0) + new, 2)
        else:
            sector = str(it.get("industry") or it.get("sector") or it.get("board") or "").strip()
            if sector and sector not in ("未分类", "未知", "-"):
                sector_pos[sector] = round(sector_pos.get(sector, 0.0) + new, 2)
                sector_cnt[sector] = sector_cnt.get(sector, 0) + 1
    guard["total_position_pct"] = round(total, 2)
    guard["group_positions"] = gpos
    guard["sector_positions"] = sector_pos
    guard["sector_counts"] = sector_cnt
    _save_state(market, guard)
    return guard


def _save_state(market, guard):
    data = _load(STATE_FILE, {})
    data[market] = guard
    data["updated_at"] = _now().strftime("%Y-%m-%d %H:%M:%S")
    _save(STATE_FILE, data)


def load_state(market=None):
    data = _load(STATE_FILE, {})
    if market:
        return data.get(market) or {}
    return data


def risk_panel_html(market):
    """看板用：组合风控/账户熔断摘要（纯 HTML 片段）。"""
    from html import escape
    guard = load_state(market)
    acct = guard.get("account") or account_risk(market)
    if not guard and not acct:
        return ""
    paused = bool(acct.get("paused"))
    status_c = "#ea3943" if paused else ("#d29922" if acct.get("risk_scale", 1.0) < 1.0 else "#16c784")
    status = "暂停开新仓（冷却）" if paused else ("风险减半" if _f(acct.get("risk_scale"), 1.0) < 1.0 else "正常")
    lines = [
        f'<div class="panel"><h2>🧱 组合风控与账户熔断</h2>',
        f'<div class="tags"><span class="tag" style="color:{status_c}">风控状态：{escape(status)}</span>'
        f'<span class="tag">滚动回撤 {acct.get("max_drawdown_pct", 0):.2f}%</span>'
        f'<span class="tag">连亏 {acct.get("consecutive_losses", 0)} 笔</span>'
        f'<span class="tag">仓位缩放 ×{acct.get("risk_scale", 1.0):.2f}</span>'
        f'<span class="tag">已平仓样本 {acct.get("closed_samples", 0)}</span></div>',
        f'<div class="sm2" style="margin-top:6px">组合总仓位上限 {guard.get("max_total_position_pct", "-")}%'
        f'｜当前计划总仓位 {guard.get("total_position_pct", 0):.1f}%'
        + (f'｜分组仓位 {escape(json.dumps(guard.get("group_positions") or {}, ensure_ascii=False))}' if market == "crypto" else
           f'｜板块仓位 {escape(json.dumps(guard.get("sector_positions") or {}, ensure_ascii=False))}')
        + '</div>',
    ]
    if acct.get("reasons"):
        lines.append(f'<div class="sm2" style="color:#ff9f6b;margin-top:4px">风控提示：{escape("；".join(acct["reasons"]))}</div>')
    if guard.get("capped") or guard.get("dropped"):
        parts = []
        for c in (guard.get("capped") or [])[:4]:
            parts.append(f"{c.get('symbol')} {c.get('from')}%→{c.get('to')}%（{c.get('reason')}）")
        for c in (guard.get("dropped") or [])[:4]:
            parts.append(f"{c.get('symbol')} 暂不进场（{c.get('reason')}）")
        lines.append(f'<div class="sm2" style="margin-top:4px">本轮风控调整：{escape("；".join(parts))}</div>')
    lines.append(f'<div class="sm2" style="margin-top:4px">规则：回撤或连亏触及阈值后进入冷却期，冷却期不开新仓；冷却结束后自动半仓，直到滚动指标恢复。</div></div>')
    return "".join(lines)


def portfolio_backtest(market, cfg=None, initial_capital=100000.0, cost_buffer_pct=0.05):
    """基于归因日志的组合级简化回测：等风险分配、最大并发/单标的上限、换手与成本敏感性。

    说明：归因日志是实盘前瞻记录，样本量取决于运行天数；没有足够样本时会如实标注。
    交易成本已包含在每条记录的 outcome_net_pct（成本模型），这里额外模拟冲击缓冲与并发约束。
    """
    jp = REPORTS / f"attribution_{market}.json"
    data = _load(jp, {"records": []})
    closed = [r for r in (data.get("records") or []) if r.get("status") == "closed"]
    closed.sort(key=lambda r: str(r.get("first_ts") or r.get("date") or ""))
    pcfg = dict(DEFAULTS.get(market, DEFAULTS["crypto"]))
    if isinstance(cfg, dict) and isinstance(cfg.get("portfolio"), dict):
        pcfg.update(cfg["portfolio"])
    max_total = _f(pcfg.get("max_total_position_pct"), 60.0) / 100.0
    max_single = _f(pcfg.get("max_single_position_pct"), 30.0) / 100.0
    max_positions = max(1, int(round(max_total / max(max_single, 0.01))))
    # 事件驱动模拟：按 first_ts 入场，按 closed_at 退出，等权分配当前可用槽位
    events = []
    for i, r in enumerate(closed):
        entry_ts = _parse_dt(r.get("first_ts") or (str(r.get("date") or "") + " 15:00:00"))
        exit_ts = _parse_dt(r.get("closed_at")) or entry_ts
        if not entry_ts or not exit_ts:
            continue
        net = _f(r.get("outcome_net_pct"), None)
        if net is None:
            net = _f(r.get("outcome_ret_pct"), 0.0) - _f(r.get("cost_pct"), 0.2)
        events.append((entry_ts, "entry", i, float(net)))
        events.append((exit_ts, "exit", i, float(net)))
    events.sort(key=lambda x: (x[0], 0 if x[1] == "exit" else 1))
    active = {}
    equity = float(initial_capital)
    peak = equity
    max_dd = 0.0
    realized = 0.0
    trade_rets = []
    turnover = 0.0
    skipped = 0
    for ts, kind, idx, net in events:
        if kind == "exit":
            if idx in active:
                pos, amt = active.pop(idx)
                pnl = amt * net / 100.0 - amt * cost_buffer_pct / 100.0
                equity += pnl
                realized += pnl
                trade_rets.append(net - cost_buffer_pct)
                peak = max(peak, equity)
                max_dd = min(max_dd, (equity / peak - 1.0) * 100.0 if peak > 0 else 0.0)
        else:
            if len(active) >= max_positions:
                skipped += 1
                continue
            slot = min(equity * max_single, equity * max_total / max_positions)
            if slot <= 0:
                skipped += 1
                continue
            active[idx] = (ts, slot)
            turnover += slot
    wins = sum(1 for x in trade_rets if x > 0)
    losses = [x for x in trade_rets if x <= 0]
    gains = [x for x in trade_rets if x > 0]
    pf = (sum(gains) / abs(sum(losses))) if losses and abs(sum(losses)) > 1e-9 else None
    avg = sum(trade_rets) / len(trade_rets) if trade_rets else 0.0
    return {
        "market": market, "closed_samples": len(closed), "simulated_trades": len(trade_rets),
        "skipped_due_to_concurrency": skipped,
        "max_concurrent": max_positions,
        "initial_capital": initial_capital, "final_equity": round(equity, 2),
        "total_return_pct": round((equity / initial_capital - 1.0) * 100.0, 2),
        "max_drawdown_pct": round(max_dd, 2),
        "win_rate": round(wins / len(trade_rets), 4) if trade_rets else 0.0,
        "avg_trade_net_pct": round(avg, 3),
        "profit_factor": round(pf, 2) if pf is not None else None,
        "turnover": round(turnover, 2),
        "cost_buffer_pct": cost_buffer_pct,
        "note": "基于归因日志前瞻记录的简化组合回测；样本量等于已平仓信号数，样本少时仅供方向性参考。",
        "ts": _now().strftime("%Y-%m-%d %H:%M:%S"),
    }


def render_backtest_md(res):
    title = "加密" if res["market"] == "crypto" else "A股"
    lines = [
        f"# CryptoRadar {title}组合级回测 · {res.get('ts', '')}", "",
        f"- 已平仓样本：{res['closed_samples']} 条；模拟成交：{res['simulated_trades']} 笔；并发上限 {res['max_concurrent']} 个仓位",
        f"- 初始资金：{res['initial_capital']:.0f}；期末权益：{res['final_equity']:.2f}；组合收益率：**{res['total_return_pct']:+.2f}%**",
        f"- 最大回撤：**{res['max_drawdown_pct']:.2f}%**；胜率：{res['win_rate']*100:.1f}%；单笔平均净收益：{res['avg_trade_net_pct']:+.3f}%；盈亏比：{res['profit_factor']}",
        f"- 因并发/总仓位限制跳过：{res['skipped_due_to_concurrency']} 条；累计建仓金额：{res['turnover']:.0f}",
        f"- 额外冲击缓冲成本：{res['cost_buffer_pct']:.2f}%/次（在原成本模型之外）；{res['note']}", "",
        "> 说明：该回测直接使用前瞻归因日志，未模拟同标的多次加仓、盘中止损跳空与涨跌停无法卖出等极端情形；样本不足时请勿据此判断策略显著性。",
    ]
    return "\n".join(lines) + "\n"