"""A股增量资金行为因子：龙虎榜净买入、涨停晋级率。

免费接口可能限频或字段调整，所有函数均 fail-open：失败返回空结构，不影响主流程。
结果做短缓存，避免对每只候选股重复请求。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests
import pandas as pd

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
CN_TZ = timezone(timedelta(hours=8))
LHB_CACHE = REPORTS / "cn_lhb_cache.json"
LHB_HISTORY_CSV = REPORTS / "cn_lhb_history.csv"
LADDER_CACHE = REPORTS / "cn_limit_ladder_cache.json"
POOL_HISTORY = REPORTS / "cn_limit_pool_history.json"
POOL_BACKFILL = REPORTS / "cn_limit_pool_backfill.json"
POOL_HISTORY_MAX_DAYS = 90

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
    "Referer": "https://data.eastmoney.com/",
}


def _now():
    return datetime.now(CN_TZ)


def _f(x, default=0.0):
    try:
        if x in (None, "", "-"):
            return default
        return float(x)
    except Exception:
        return default


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save(path, data):
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(path).with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass


def _get_json(url, params, timeout=10):
    r = requests.get(url, params=params, headers=HEADERS, timeout=timeout)
    r.raise_for_status()
    return r.json()


def _latest_trade_dates(now=None):
    """返回最近工作日与上一工作日（不处理法定节假日，接口无数据时自然降级）。"""
    now = now or _now()
    dates = []
    d = now.date()
    while len(dates) < 4:
        if d.weekday() < 5:
            dates.append(d.strftime("%Y%m%d"))
        d -= timedelta(days=1)
    return dates


def fetch_lhb_map(force=False):
    """最新龙虎榜个股净买入映射。缓存 2 小时；盘后数据稳定后可重复使用。"""
    cached = _load(LHB_CACHE)
    ts = str(cached.get("ts") or "")
    if not force and cached.get("map") and ts:
        try:
            dt = datetime.strptime(ts[:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ)
            if _now() - dt < timedelta(hours=2):
                return cached["map"]
        except Exception:
            pass

    rows = []
    for report in ("RPT_DAILYBILLBOARD_DETAILS", "RPT_DAILYBILLBOARD_DETAILSNEW"):
        try:
            j = _get_json(
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                {
                    "reportName": report,
                    "columns": "ALL",
                    "sortColumns": "TRADE_DATE",
                    "sortTypes": -1,
                    "pageSize": 200,
                    "pageNumber": 1,
                    "source": "WEB",
                    "client": "WEB",
                },
                timeout=10,
            )
            rows = ((j.get("result") or {}).get("data") or [])
            if rows:
                break
        except Exception:
            continue

    if not rows:
        return cached.get("map") or {}

    latest_date = str(rows[0].get("TRADE_DATE") or "")[:10]
    out = {}
    for r in rows:
        code = str(r.get("SECURITY_CODE") or r.get("CODE") or "").zfill(6)
        if not code:
            continue
        net = _f(r.get("BILLBOARD_NET_AMT") or r.get("NET_BUY_AMT") or r.get("BILLBOARD_NET_BUY_AMT"))
        buy = _f(r.get("BILLBOARD_BUY_AMT") or r.get("BUY_AMT"))
        sell = _f(r.get("BILLBOARD_SELL_AMT") or r.get("SELL_AMT"))
        reason = str(r.get("EXPLANATION") or r.get("EXPLAIN") or r.get("CHANGE_REASON") or "")
        old = out.get(code)
        # 同一股票可能因多个上榜原因出现多行，保留净买入绝对值最大的一条并累加净额。
        if old:
            old["net"] += net
            old["buy"] += buy
            old["sell"] += sell
            if reason and reason not in old["reason"]:
                old["reason"] = (old["reason"] + "；" + reason)[:120]
        else:
            out[code] = {
                "date": str(r.get("TRADE_DATE") or latest_date)[:10],
                "name": str(r.get("SECURITY_NAME_ABBR") or r.get("NAME") or ""),
                "net": net,
                "buy": buy,
                "sell": sell,
                "reason": reason[:120],
            }
    data = {"ts": _now().strftime("%Y-%m-%d %H:%M:%S"), "trade_date": latest_date, "map": out}
    _save(LHB_CACHE, data)
    return out


def lhb_adjustment(code):
    """返回个股龙虎榜加减分；只在显著净买入/净卖出时影响排序。"""
    try:
        row = (fetch_lhb_map() or {}).get(str(code).zfill(6))
    except Exception:
        return None
    if not row:
        return None
    net_yi = row["net"] / 1e8
    if net_yi >= 2.0:
        return {"delta": 3.0, "tag": f"龙虎榜净买{net_yi:.1f}亿", "reason": f"龙虎榜净买入 {net_yi:.2f} 亿元"}
    if net_yi >= 0.5:
        return {"delta": 1.5, "tag": f"龙虎榜净买{net_yi:.1f}亿", "reason": f"龙虎榜净买入 {net_yi:.2f} 亿元"}
    if net_yi <= -2.0:
        return {"delta": -2.0, "tag": f"龙虎榜净卖{abs(net_yi):.1f}亿", "risk": f"龙虎榜净卖出 {abs(net_yi):.2f} 亿元"}
    return None


def _zt_pool(date_str):
    try:
        j = _get_json(
            "https://push2ex.eastmoney.com/getTopicZTPool",
            {
                "ut": "7eea3edcaed734bea9cbfc24409ed989",
                "dpt": "wz.ztzt",
                "Pageindex": 0,
                "pagesize": 400,
                "sort": "fbt:asc",
                "date": date_str,
            },
            timeout=8,
        )
        data = j.get("data") or {}
        pool = data.get("pool") or []
        codes = {str(x.get("c") or "").zfill(6) for x in pool if x.get("c")}
        max_lbc = max([int(_f(x.get("lbc"), 1)) for x in pool] or [0])
        return {"req_date": date_str, "qdate": str(data.get("qdate") or date_str),
                "count": int(data.get("tc") or len(codes)),
                "codes": codes, "max_boards": max_lbc}
    except Exception:
        return None


def _load_pool_history():
    h = _load(POOL_HISTORY)
    return h if isinstance(h, dict) else {}


def _load_pool_backfill():
    """K线重建的长历史涨停集合；文件结构为 {"days": {YYYYMMDD: {...}}}。"""
    h = _load(POOL_BACKFILL)
    if isinstance(h, dict) and isinstance(h.get("days"), dict):
        return h["days"]
    return h if isinstance(h, dict) else {}


def _merged_pool_days():
    """回填历史为底，线上逐日快照覆盖同日（真实涨停池口径优先）。"""
    merged = {}
    for d, row in _load_pool_backfill().items():
        if isinstance(row, dict) and row.get("codes"):
            merged[str(d)] = row
    for d, row in _load_pool_history().items():
        if isinstance(row, dict) and row.get("codes"):
            merged[str(d)] = row
    return dict(sorted(merged.items()))


_LHB_HIST_CACHE = {"mtime": None, "df": None}


def lhb_history_frame():
    """读取按日回填的龙虎榜历史 CSV（date,code,name,net,buy,sell）。"""
    try:
        if not LHB_HISTORY_CSV.exists():
            return pd.DataFrame(columns=["date", "code", "net", "buy", "sell"])
        mtime = LHB_HISTORY_CSV.stat().st_mtime
        if _LHB_HIST_CACHE["mtime"] == mtime and _LHB_HIST_CACHE["df"] is not None:
            return _LHB_HIST_CACHE["df"]
        df = pd.read_csv(LHB_HISTORY_CSV, dtype={"code": str, "date": str})
        df["code"] = df["code"].astype(str).str.zfill(6)
        df["date"] = df["date"].astype(str).str.replace("-", "", regex=False)
        for c in ("net", "buy", "sell"):
            df[c] = pd.to_numeric(df.get(c), errors="coerce").fillna(0.0)
        _LHB_HIST_CACHE["mtime"] = mtime
        _LHB_HIST_CACHE["df"] = df
        return df
    except Exception:
        return pd.DataFrame(columns=["date", "code", "net", "buy", "sell"])


def _record_pool_snapshot(latest):
    """每个交易日把当日涨停池代码落一份本地快照，供次日晋级率计算。

    免费历史接口在部分时段不可靠，本地快照是更稳的“前一交易日”来源。
    同一交易日盘中会随涨停增加而更新（取并集），收盘后的快照最完整。
    """
    qdate = str(latest.get("qdate") or "")
    if not qdate or len(qdate) != 8 or not latest.get("count"):
        return
    hist = _load_pool_history()
    old = hist.get(qdate) if isinstance(hist.get(qdate), dict) else {}
    old_codes = set(old.get("codes") or [])
    new_codes = sorted(old_codes | set(latest.get("codes") or set()))
    hist[qdate] = {
        "count": len(new_codes),
        "max_boards": max(int(_f(old.get("max_boards"), 0)), int(_f(latest.get("max_boards"), 0))),
        "codes": new_codes,
        "ts": _now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    # 只保留最近 N 个交易日
    keys = sorted(hist.keys())
    if len(keys) > POOL_HISTORY_MAX_DAYS:
        hist = {k: hist[k] for k in keys[-POOL_HISTORY_MAX_DAYS:]}
    _save(POOL_HISTORY, hist)


def _prev_from_history(latest_qdate):
    hist = _merged_pool_days()
    prev_dates = [k for k in hist.keys() if k < latest_qdate and (hist[k] or {}).get("count")]
    if not prev_dates:
        return None, None
    d = max(prev_dates)
    row = hist[d]
    return {"qdate": d, "count": int(row.get("count") or 0),
            "codes": {str(c).zfill(6) for c in (row.get("codes") or [])},
            "max_boards": row.get("max_boards")}, d


def promotion_series():
    """按日涨停晋级率（%）：当日涨停股中前一交易日也涨停的占比。

    数据来自 K线重建长历史 reports/cn_limit_pool_backfill.json 与本地逐日涨停池快照
    reports/cn_limit_pool_history.json（同日快照优先），供 A股 ML 作为市场情绪特征使用；
    只有两日都有快照且前一日涨停数不少于 3 时才会产出数值。
    """
    hist = _merged_pool_days()
    keys = sorted(k for k, v in hist.items() if isinstance(v, dict) and v.get("count"))
    out = {}
    for i in range(1, len(keys)):
        prev_row, cur_row = hist[keys[i - 1]], hist[keys[i]]
        prev_codes = {str(c).zfill(6) for c in (prev_row.get("codes") or [])}
        cur_codes = {str(c).zfill(6) for c in (cur_row.get("codes") or [])}
        if len(prev_codes) >= 3:
            out[str(keys[i])] = round(len(prev_codes & cur_codes) / len(prev_codes) * 100.0, 1)
    return out


def limit_promotion(force=False):
    """涨停晋级率：最近交易日涨停股中，仍在下一交易日涨停的比例。

    前一交易日涨停池优先取本地逐日快照（最可靠），其次才回退到免费历史接口。
    非交易时段/接口无历史数据时返回 ok=False，不影响情绪分。
    """
    cached = _load(LADDER_CACHE)
    if not force and cached.get("ts"):
        try:
            dt = datetime.strptime(cached["ts"][:19], "%Y-%m-%d %H:%M:%S").replace(tzinfo=CN_TZ)
            if _now() - dt < timedelta(minutes=30):
                cached["ok"] = True
                return cached
        except Exception:
            pass

    dates = _latest_trade_dates()
    latest = _zt_pool(dates[0])
    if latest and latest.get("count"):
        try:
            _record_pool_snapshot(latest)
        except Exception:
            pass
    prev = None
    used_prev_date = None
    if latest and latest.get("count"):
        latest_q = str(latest.get("qdate") or "")
        prev, used_prev_date = _prev_from_history(latest_q)
        if prev is None:
            for d in dates[1:]:
                cand = _zt_pool(d)
                # 免费接口在部分盘后时段会忽略历史 date 参数并回最新日；
                # qdate 相同说明不是上一交易日，不能用同一天集合计算“晋级率”。
                if cand and cand.get("count") and str(cand.get("qdate") or "") != latest_q:
                    prev, used_prev_date = cand, d
                    break
    if not latest or not latest.get("count") or not prev or not prev.get("count"):
        return {"ok": False, "ts": _now().strftime("%Y-%m-%d %H:%M:%S")}

    promoted = len(latest["codes"] & prev["codes"])
    rate = promoted / max(1, len(prev["codes"])) * 100.0
    out = {
        "ok": True,
        "ts": _now().strftime("%Y-%m-%d %H:%M:%S"),
        "date": latest.get("qdate"),
        "prev_date": prev.get("qdate") or used_prev_date,
        "prev_zt": prev["count"],
        "latest_zt": latest["count"],
        "promoted": promoted,
        "promotion_rate": round(rate, 1),
        "max_boards": latest.get("max_boards"),
    }
    _save(LADDER_CACHE, out)
    return out
