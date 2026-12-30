"""A股数据治理与 point-in-time 演进（P0-① / P1-⑤）。

免费数据源无法直接提供历史时点的成分股/行业/ST 变更数据库，本模块采取可落地子集：
1) 每个交易日保存一份真实股票池快照（代码、名称、成交额、价格、来源），逐步积累 point-in-time 样本；
2) 记录当日 ST/退市整理、停牌/零成交数量与行情源降级情况，供看板与训练报告披露；
3) 训练端已在 cn_model_v3 中启用“规模/流动性中性”标签并修复历史成交额字段，降低小盘风格暴露；
4) 明确列出尚未覆盖的治理缺口（历史行业分类、历史公告时点、精确复权因子）。
"""
from __future__ import annotations

from datetime import datetime, timezone, timedelta
from html import escape
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
HIST = REPORTS / "cn_universe_history.json"
CN_TZ = timezone(timedelta(hours=8))


def _now():
    return datetime.now(CN_TZ)


def _load(path, default):
    if Path(path).exists():
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except Exception:
            pass
    return default


def _save(data):
    REPORTS.mkdir(parents=True, exist_ok=True)
    HIST.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def record_cn_universe(ranks, stocks_source="eastmoney", boards_cached=False, max_rows=1200):
    """记录当日真实股票池快照（同日只写一次，最多保留 90 个交易日）。"""
    today = _now().strftime("%Y-%m-%d")
    data = _load(HIST, {"days": [], "updated_at": ""})
    days = data.get("days") if isinstance(data.get("days"), list) else []
    rows = []
    st_cnt = 0
    suspended = 0
    for code, r in (ranks or {}).items():
        nm = str(r.get("name") or "")
        if "ST" in nm.upper() or "退" in nm:
            st_cnt += 1
        px = float(r.get("price") or 0)
        amt = float(r.get("amount") or 0)
        if px <= 0 or amt <= 0:
            suspended += 1
        rows.append({
            "code": str(code), "name": nm[:16], "amount": round(amt, 1),
            "price": round(px, 3), "chg": round(float(r.get("chg") or 0), 2),
        })
    rows.sort(key=lambda x: -x["amount"])
    rows = rows[:max_rows]
    rec = {
        "date": today, "source": stocks_source, "boards_cached": bool(boards_cached),
        "pool_count": len(ranks or {}), "recorded_rows": len(rows),
        "st_or_delisting": st_cnt, "suspended_or_zero_amount": suspended,
        "rows": rows,
    }
    if days and days[-1].get("date") == today:
        # 同日盘中不重复落盘，避免每 2 分钟提交大文件；只保留首次快照作为当日时点样本
        return _status(days, today)
    days.append(rec)
    days = days[-90:]
    _save({"days": days, "updated_at": _now().strftime("%Y-%m-%d %H:%M:%S")})
    return _status(days, today)


def _status(days, today=None):
    today = today or _now().strftime("%Y-%m-%d")
    cur = next((d for d in reversed(days) if d.get("date") == today), days[-1] if days else {})
    return {
        "history_days": len(days),
        "first_date": days[0].get("date") if days else "",
        "last_date": days[-1].get("date") if days else "",
        "today_recorded": bool(cur and cur.get("date") == today),
        "pool_count": cur.get("pool_count", 0),
        "st_or_delisting": cur.get("st_or_delisting", 0),
        "suspended_or_zero_amount": cur.get("suspended_or_zero_amount", 0),
        "source": cur.get("source", ""),
        "limitations": [
            "历史成分股/行业分类尚未接入严格 point-in-time 数据，当前按每日真实股票池快照逐步积累",
            "未接入历史公告与财报发布时点，事件特征仅实时打分阶段参考",
            "复权因子依赖免费行情接口，除权处理可能不完全精确",
        ],
    }


def governance_panel_html():
    st = _status(_load(HIST, {"days": []}).get("days") or [])
    if not st.get("history_days"):
        return ""
    lines = [
        '<div class="panel"><h2>🗂️ A股数据治理（Point-in-time 演进）</h2>',
        f'<div class="tags"><span class="tag">已积累 {st["history_days"]} 个交易日股票池快照</span>'
        f'<span class="tag">{escape(st.get("first_date", "-"))} ~ {escape(st.get("last_date", "-"))}</span>'
        f'<span class="tag">今日池 {st.get("pool_count", 0)} 只</span>'
        f'<span class="tag">ST/退市整理 {st.get("st_or_delisting", 0)} 只</span>'
        f'<span class="tag">停牌/零成交 {st.get("suspended_or_zero_amount", 0)} 只</span></div>',
        '<div class="sm2" style="margin-top:5px">已落地：每日真实股票池快照、来源降级标记、ST/停牌统计；训练标签启用规模/流动性中性并修复历史成交额截面字段。</div>',
        '<div class="sm2" style="color:#ff9f6b;margin-top:4px">待补齐：历史行业分类、历史公告时点、精确复权因子仍受免费源限制，回测报告已明确披露。</div></div>',
    ]
    return "".join(lines)