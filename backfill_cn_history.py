"""A股历史数据回填：

1) 涨停晋级率：用全市场日K按板块涨跌停阈值重建每日涨停集合，输出
   reports/cn_limit_pool_backfill.json。训练面板本身也能临时推算，但该文件可让
   看板/实时截面与历史日期拥有统一的长历史来源（K线近似口径，非涨停池明细）。

2) 龙虎榜：按交易日调用东财数据中心 RPT_DAILYBILLBOARD_DETAILS，聚合为
   reports/cn_lhb_history.csv（date,code,name,net,buy,sell），供 ML 按 code+date 对齐。

所有网络失败均跳过并可重跑；已完成日期/股票通过 checkpoint 续跑。
用法：
    python backfill_cn_history.py promotion --days 700
    python backfill_cn_history.py lhb --days 700
    python backfill_cn_history.py all --days 700
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

import cnradar as c

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
TMP_DIR = REPORTS / ".backfill_tmp"
POOL_OUT = REPORTS / "cn_limit_pool_backfill.json"
POOL_CKPT = TMP_DIR / "zt_codes_checkpoint.json"
LHB_CSV = REPORTS / "cn_lhb_history.csv"
LHB_STATE = TMP_DIR / "lhb_done.json"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
    "Referer": "https://data.eastmoney.com/",
}


def _save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def _load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


# ---------------- 涨停晋级率 K 线重建 ----------------

def _zt_dates_for_code(code: str, days: int) -> tuple[str, list[str]]:
    try:
        rows = c.fetch_stock_kline_sina(code, days=days)
        if not rows or len(rows) < 30:
            return code, []
        df = pd.DataFrame(rows).sort_values("date").drop_duplicates("date").reset_index(drop=True)
        close = pd.to_numeric(df["close"], errors="coerce")
        prev = close.shift(1)
        pct = (close / prev - 1.0) * 100.0
        lim = float(c.limit_pct(code))
        hit = pct >= (lim - 0.3)
        dates = df["date"].astype(str).str.replace("-", "", regex=False)
        return code, dates[hit.fillna(False)].tolist()
    except Exception:
        return code, []


def run_promotion(days: int, workers: int = 12):
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    ranks = c.fetch_universe_ranks(max_pages=60)
    codes = []
    for code, r in (ranks or {}).items():
        name = str((r or {}).get("name", ""))
        if "ST" in name.upper() or "退" in name:
            continue
        codes.append(str(code).zfill(6))
    codes = sorted(set(codes))

    ckpt = _load_json(POOL_CKPT, {"done": [], "sets": {}})
    done = set(ckpt.get("done") or [])
    sets = {str(k): list(v) for k, v in (ckpt.get("sets") or {}).items()}
    pending = [x for x in codes if x not in done]
    print(f"[zt-backfill] universe={len(codes)} done={len(done)} pending={len(pending)}", flush=True)

    processed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_zt_dates_for_code, code, days): code for code in pending}
        for fut in as_completed(futs):
            code, zt_dates = fut.result()
            done.add(code)
            for d in zt_dates:
                sets.setdefault(d, []).append(code)
            processed += 1
            if processed % 200 == 0:
                _save_json(POOL_CKPT, {"done": sorted(done), "sets": sets})
                print(f"[zt-backfill] {processed}/{len(pending)} codes, days={len(sets)}", flush=True)
    _save_json(POOL_CKPT, {"done": sorted(done), "sets": sets})

    days_out = {}
    for d in sorted(sets.keys()):
        uniq = sorted(set(str(x).zfill(6) for x in sets[d]))
        if uniq:
            days_out[d] = {"count": len(uniq), "codes": uniq, "source": "kline"}
    out = {
        "source": "kline_reconstructed",
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "note": "按日K涨幅与板块涨跌停阈值近似重建；不含一字板/封单金额，ST与新股口径可能有小幅误差。",
        "days": days_out,
    }
    _save_json(POOL_OUT, out)
    promo = 0
    keys = sorted(days_out.keys())
    for i in range(1, len(keys)):
        prev = set(days_out[keys[i - 1]]["codes"])
        cur = set(days_out[keys[i]]["codes"])
        if len(prev) >= 3:
            promo += 1
    print(f"[zt-backfill] saved {POOL_OUT} trade_days={len(keys)} promo_days={promo}", flush=True)


# ---------------- 龙虎榜历史 ----------------

def _fetch_lhb_date(day: str) -> list[dict]:
    url = "https://datacenter-web.eastmoney.com/api/data/v1/get"
    out_rows = []
    page = 1
    while True:
        params = {
            "reportName": "RPT_DAILYBILLBOARD_DETAILS",
            "columns": "ALL",
            "sortColumns": "BILLBOARD_NET_AMT",
            "sortTypes": -1,
            "pageSize": 200,
            "pageNumber": page,
            "source": "WEB",
            "client": "WEB",
            "filter": f"(TRADE_DATE>='{day}')(TRADE_DATE<='{day}')",
        }
        data = None
        for attempt in range(3):
            try:
                r = requests.get(url, params=params, headers=HEADERS, timeout=15)
                r.raise_for_status()
                j = r.json()
                if not j.get("success"):
                    raise RuntimeError(str(j.get("message"))[:120])
                data = (j.get("result") or {}).get("data") or []
                pages = int((j.get("result") or {}).get("pages") or 1)
                break
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(1.2 * (attempt + 1))
        if not data:
            break
        for r in data:
            code = str(r.get("SECURITY_CODE") or r.get("CODE") or "").zfill(6)
            if not code:
                continue
            out_rows.append({
                "date": day,
                "code": code,
                "name": str(r.get("SECURITY_NAME_ABBR") or r.get("NAME") or ""),
                "net": float(r.get("BILLBOARD_NET_AMT") or r.get("NET_BUY_AMT") or 0.0),
                "buy": float(r.get("BILLBOARD_BUY_AMT") or r.get("BUY_AMT") or 0.0),
                "sell": float(r.get("BILLBOARD_SELL_AMT") or r.get("SELL_AMT") or 0.0),
            })
        if page >= pages:
            break
        page += 1
        time.sleep(0.15)
    return out_rows


def run_lhb(days: int):
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    state = _load_json(LHB_STATE, {"done": []})
    done = set(state.get("done") or [])
    end = pd.Timestamp.now(tz="Asia/Shanghai").date()
    cal = pd.bdate_range(end=end, periods=int(days * 1.5)).strftime("%Y-%m-%d").tolist()
    cal = cal[-days:] if len(cal) > days else cal
    pending = [d for d in cal if d not in done]
    print(f"[lhb-backfill] calendar_days={len(cal)} done={len(done)} pending={len(pending)}", flush=True)

    write_header = not LHB_CSV.exists()
    total_rows = 0
    for i, day in enumerate(pending, 1):
        try:
            raw = _fetch_lhb_date(day)
            agg = {}
            for r in raw:
                old = agg.get(r["code"])
                if old is None:
                    agg[r["code"]] = dict(r)
                else:
                    # 同一股票可能因多个上榜原因返回多行，且净额可能是同一个龙虎榜总额；
                    # 历史特征取绝对值最大的一条，避免把同一总额重复累加。
                    if abs(r["net"]) > abs(old["net"]):
                        agg[r["code"]] = dict(r)
            rows = list(agg.values())
            if rows:
                pd.DataFrame(rows)[["date", "code", "name", "net", "buy", "sell"]].to_csv(
                    LHB_CSV, mode="a", index=False, header=write_header, encoding="utf-8-sig")
                write_header = False
                total_rows += len(rows)
            done.add(day)
            if i % 20 == 0 or i == len(pending):
                _save_json(LHB_STATE, {"done": sorted(done)})
                print(f"[lhb-backfill] {i}/{len(pending)} {day} stocks={len(rows)} new_rows={total_rows}", flush=True)
            time.sleep(0.12)
        except Exception as e:
            print(f"[lhb-backfill] FAIL {day}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            time.sleep(0.8)
    _save_json(LHB_STATE, {"done": sorted(done)})
    print(f"[lhb-backfill] saved {LHB_CSV} new_rows={total_rows}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["promotion", "lhb", "all"])
    ap.add_argument("--days", type=int, default=700)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.mode in ("promotion", "all"):
        run_promotion(args.days, args.workers)
    if args.mode in ("lhb", "all"):
        run_lhb(args.days)


if __name__ == "__main__":
    main()
