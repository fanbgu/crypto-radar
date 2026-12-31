#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CryptoRadar · A股模块（cnradar）
数据源：东方财富公开行情接口（push2 / push2his / push2ex），仅用 requests，免 key。
功能：
  --notify   盘中巡检（交易时段内每分钟/每5分钟跑一次），只在异动/强信号时推钉钉
  --close    收盘后总结 + 下一交易日预判（15:10 后跑），写报告并推钉钉
  --site     生成手机看板 docs/ashare.html 与 reports/cn-latest.md
  --watch    本地循环盯盘（默认每 15 秒，Ctrl+C 退出）

⚠️ 所有输出均由公开行情自动计算，仅用于学习研究，不构成投资建议。
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta

import requests

from radar import (
    BASE, load_env_file, now_cn, send_dingtalk, RUN_UI_CSS, run_ui_html,
    phase1_cfg, confidence_label, level_label, signal_history_file,
    load_signal_history, save_signal_history, record_signal,
    update_signal_history, summarize_signal_history, render_signal_summary_md,
    signal_summary_html, save_factor_ic, _spearman_ic,
)
import radar_cn_funds

CN_CFG_DEFAULT = {
    "indices": [
        {"secid": "1.000001", "name": "上证指数"},
        {"secid": "0.399001", "name": "深证成指"},
        {"secid": "0.399006", "name": "创业板指"},
        {"secid": "1.000688", "name": "科创50"},
    ],
    "rules": {
        "index_jump": 0.6,
        "stock_chg_alert": 7.0,
        "stock_inflow_top": 10,
        "score_jump": 8.0,
        "strong_board_top": 6,
    },
    "notify_v3": {
        "enabled": True,
        "digest_interval_min": 30,
        "p1_min_score": 82,
        "p1_min_confidence": 75,
        "p1_min_main_pct": 8.0,
        "p1_max_chg": 7.0,
        "p1_cooldown_min": 120,
        "p1_per_round": 1,
        "p1_daily_max": 4,
        "digest_top_boards": 3,
        "digest_top_stocks": 10,
        "opportunity_backup_max": 2,
        "opportunity_backup_min_score": 58,
    },
    "site_total_stocks": 10,
    "site_top_boards": 8,
    "watch_interval_sec": 15,
    "watchlist": [],
}

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Referer": "https://quote.eastmoney.com/"}
_SESSION = requests.Session()
_SESSION.headers.update(UA)
_LAST_CALL = [0.0]
_MIN_INTERVAL = 0.25


def _throttle():
    dt = time.time() - _LAST_CALL[0]
    if dt < _MIN_INTERVAL:
        time.sleep(_MIN_INTERVAL - dt)
    _LAST_CALL[0] = time.time()


def load_cn_cfg():
    p = BASE / "cn_config.json"
    cfg = json.loads(json.dumps(CN_CFG_DEFAULT))
    if p.exists():
        try:
            user = json.loads(p.read_text(encoding="utf-8"))
            for k, v in user.items():
                if isinstance(v, dict) and isinstance(cfg.get(k), dict):
                    cfg[k].update(v)
                else:
                    cfg[k] = v
        except Exception as e:
            print(f"[warn] cn_config.json 读取失败: {e}", file=sys.stderr)
    return cfg


# ----------------------------------------------------------------------------
# 第二阶段：情绪/ETF/融资新因子、股票多因子权重、风险面板
# ----------------------------------------------------------------------------
CN_P2_DEFAULTS = {
    "enabled": True,
    "sentiment_weights": {"index": 24, "flow": 20, "limit": 20, "breadth": 12, "growth": 4, "etf": 12, "margin": 8},
    "factor_weights": {"capital": 27, "momentum": 15, "volume": 15, "sector": 20, "technical": 16, "news": 7},
    "p1_min_score": 82,
    "auto_ic": True,
    "ic_blend": 0.30,
    "min_ic_samples": 30,
    "min_ic_pairs": 3,
    "ic_lookback_pairs": 10,
    "ic_max_mult": 1.4,
    "ic_max_age_days": 30,
}

CN_FACTOR_KEYS = ("capital", "momentum", "volume", "sector", "technical", "news")
CN_FACTOR_NAMES = {"capital": "资金", "momentum": "动量", "volume": "量能", "sector": "板块", "technical": "技术", "news": "舆情"}


def cn_notify_cfg(cfg):
    d = json.loads(json.dumps(CN_CFG_DEFAULT["notify_v3"]))
    u = (cfg or {}).get("notify_v3") or {}
    if isinstance(u, dict):
        d.update(u)
    return d


def cn_phase2_cfg(cfg):
    d = json.loads(json.dumps(CN_P2_DEFAULTS))
    u = (cfg or {}).get("phase2") or {}
    if isinstance(u, dict):
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                d[k].update(v)
            else:
                d[k] = v
    return d


def _normalize_cn_weights(w, keys):
    clean = {k: max(0.0, float((w or {}).get(k, 0) or 0)) for k in keys}
    total = sum(clean.values()) or 1.0
    return {k: clean[k] / total * 100.0 for k in keys}


def _load_json_file(path, default):
    try:
        p = path
        if p.exists():
            j = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(j, dict):
                return j
    except Exception:
        pass
    return json.loads(json.dumps(default))


def _save_json_file(path, data):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"[warn] 写入 {path.name} 失败: {e}", file=sys.stderr)


def _rank_corr(xs, ys):
    """小样本 Spearman 秩相关（n>=6 即可用）。"""
    n = len(xs)
    if n < 6 or n != len(ys):
        return 0.0
    def _rank(a):
        order = sorted(range(n), key=lambda i: a[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and a[order[j + 1]] == a[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1.0
            for k in range(i, j + 1):
                r[order[k]] = avg
            i = j + 1
        return r
    rx, ry = _rank(xs), _rank(ys)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((rx[i] - mx) * (ry[i] - my) for i in range(n))
    dx = sum((rx[i] - mx) ** 2 for i in range(n)) ** 0.5
    dy = sum((ry[i] - my) ** 2 for i in range(n)) ** 0.5
    if dx <= 0 or dy <= 0:
        return 0.0
    return num / (dx * dy)


# ----------------------------------------------------------------------------
# 板块资金持续性 / 全市场活跃股分位 / 公告舆情 / 滚动因子 IC
# ----------------------------------------------------------------------------
def update_board_history(boards, date_str=None, save=True):
    """记录每日板块主力净流入，给板块补充近 3 日资金延续性。"""
    p = BASE / "reports" / "cn_board_history.json"
    hist = _load_json_file(p, {"dates": {}})
    dates = hist.setdefault("dates", {})
    if save:
        d = date_str or now_cn().strftime("%Y-%m-%d")
        dates[d] = {b["name"]: round(float(b.get("main_net", 0)), 2) for b in boards if b.get("name")}
        for k in sorted(dates)[:-12]:
            dates.pop(k, None)
        _save_json_file(p, hist)
    keys = sorted(dates)[-3:]
    for b in boards:
        vals = [float(dates[k].get(b["name"], 0)) for k in keys if b["name"] in dates[k]]
        b["main_net_3d"] = round(sum(vals), 2) if vals else float(b.get("main_net", 0))
        b["flow_days_3d"] = len(vals)
        b["flow_pos_days_3d"] = sum(1 for v in vals if v > 0)
    return boards


def fetch_universe_ranks(max_pages=10):
    """用新浪成交额排序的 A 股活跃池构建横截面分位。

    默认前 1000 只（盘中巡检用）；ML 训练可传 max_pages=60 获取全市场约 5200 只，
    用于历史时点全股票池截面（仍受当前上市名单限制，报告中会披露幸存者偏差）。
    """
    base = ("https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
            "Market_Center.getHQNodeData?page={}&num=100&sort=amount&asc=0&node=hs_a&symbol=&_s_a=page")
    mp = max(1, int(max_pages or 10))
    def _page(p):
        try:
            return _sina_get_json(base.format(p), timeout=8) or []
        except Exception:
            return []
    workers = min(12, max(2, mp))
    with ThreadPoolExecutor(max_workers=workers) as ex:
        pages = list(ex.map(_page, range(1, mp + 1)))
    rows = []
    seen = set()
    for pg in pages:
        for r in (pg or []):
            sym = str(r.get("symbol") or "")
            code = str(r.get("code") or sym[2:])
            if sym.startswith(("sh", "sz")) and code not in seen:
                seen.add(code)
                rows.append(r)
    if not rows:
        return {}
    n = len(rows)
    out = {}
    for i, r in enumerate(rows):
        code = str(r.get("code") or str(r.get("symbol"))[2:])
        out[code] = {
            "amount_top_pct": round((i + 1) / n * 100.0, 1), "pool": n,
            "name": str(r.get("name") or ""),
            "amount": _fnum(r.get("amount")),
            "price": _fnum(r.get("trade")),
            "chg": _fnum(r.get("changepercent")),
        }
    for field, key in (("changepercent", "chg_pct"), ("turnoverratio", "turnover_pct")):
        ordered = sorted(rows, key=lambda r: _fnum(r.get(field)))
        for i, r in enumerate(ordered):
            code = str(r.get("code") or str(r.get("symbol"))[2:])
            if code in out:
                out[code][key] = round((i + 1) / n * 100.0, 1)
    return out


_NEWS_CACHE = {}
_NEWS_POS = ("回购", "增持", "中标", "签订", "重大合同", "预增", "扭亏", "涨价", "提价", "获批", "批准",
             "战略合作", "股权激励", "分红", "预盈", "量产", "订单", "突破")
_NEWS_NEG = ("减持", "预亏", "亏损", "问询", "立案", "处罚", "诉讼", "质押", "解禁", "风险提示",
             "终止", "失败", "下调", "退市", "违规", "警示", "商誉减值")


def fetch_stock_news(code, days=30):
    """个股近 30 天公告标题规则化打分（50 中性，>62 偏利好，<38 偏利空）。"""
    code = str(code)
    if code in _NEWS_CACHE:
        return _NEWS_CACHE[code]
    res = {"ok": False, "score": 50.0, "label": "中性", "pos": 0, "neg": 0, "items": []}
    try:
        r = _SESSION.get(
            "https://np-anotice-stock.eastmoney.com/api/security/ann",
            params={"sr": -1, "page_size": 12, "page_index": 1, "ann_type": "A",
                    "client_source": "web", "stock_list": code},
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://data.eastmoney.com/"},
            timeout=8,
        )
        r.raise_for_status()
        lst = ((r.json().get("data") or {}).get("list") or [])
        now_naive = now_cn().replace(tzinfo=None)
        delta, pos, neg, items = 0.0, 0, 0, []
        for a in lst:
            title = str(a.get("title") or "")
            ds = str(a.get("display_time") or a.get("notice_date") or "")[:10]
            recent = 1.0
            if ds:
                try:
                    age = (now_naive - datetime.strptime(ds, "%Y-%m-%d")).days
                    if age > days:
                        continue
                    if age <= 3:
                        recent = 1.2
                except Exception:
                    pass
            p_hit = any(k in title for k in _NEWS_POS)
            n_hit = any(k in title for k in _NEWS_NEG)
            tone = "中性"
            if p_hit and not n_hit:
                delta += 8.0 * recent
                pos += 1
                tone = "利好"
            elif n_hit and not p_hit:
                delta -= 10.0 * recent
                neg += 1
                tone = "利空"
            if tone != "中性":
                items.append({"title": title[:48], "date": ds, "tone": tone})
        score = round(_clip(50.0 + delta, 0, 100), 1)
        label = "利好" if score >= 62 else ("利空" if score <= 38 else "中性")
        res.update(ok=True, score=score, label=label, pos=pos, neg=neg, items=items[:3])
    except Exception:
        pass
    _NEWS_CACHE[code] = res
    return res


def _factor_panel_file():
    return BASE / "reports" / "cn_factor_panel.json"


def _stock_ic_file():
    return BASE / "reports" / "cn_stock_factor_ic.json"


def record_factor_panel(snap):
    """每日收盘/巡检记录强势股因子快照，用于后续计算因子 IC 与滚动权重。"""
    if not snap.get("strong_stocks"):
        return
    data = _load_json_file(_factor_panel_file(), {"dates": {}})
    dates = data.setdefault("dates", {})
    d = snap.get("date") or now_cn().strftime("%Y-%m-%d")
    stocks = {}
    for s in snap["strong_stocks"][:30]:
        fs = s.get("factor_scores") or {}
        px = s.get("price")
        if not fs or not px:
            continue
        stocks[str(s["code"])] = {
            "name": s.get("name", ""),
            "price": round(float(px), 3),
            "factors": {k: round(float(fs.get(k, 50.0) or 0), 2) for k in CN_FACTOR_KEYS},
        }
    if stocks:
        dates[d] = stocks
        for k in sorted(dates)[:-60]:
            dates.pop(k, None)
        _save_json_file(_factor_panel_file(), data)


def compute_and_save_stock_ic(cfg=None):
    p2 = cn_phase2_cfg(cfg or {})
    data = _load_json_file(_factor_panel_file(), {"dates": {}})
    dates = sorted((data.get("dates") or {}).items())
    pairs = []
    for (d1, s1), (d2, s2) in zip(dates, dates[1:]):
        codes = [c for c in s1 if c in s2 and s1[c].get("price") and s2[c].get("price")]
        if len(codes) < 6:
            continue
        rets = [s2[c]["price"] / s1[c]["price"] - 1.0 for c in codes]
        if max(rets) - min(rets) < 1e-9:
            continue
        ic_map = {}
        for k in CN_FACTOR_KEYS:
            vals = [float((s1[c].get("factors") or {}).get(k, 50.0)) for c in codes]
            if len(set(vals)) >= 3:
                ic_map[k] = round(_rank_corr(vals, rets), 4)
        if ic_map:
            pairs.append({"date": d1, "next": d2, "n": len(codes), "ic": ic_map})
    pairs = pairs[-int(p2.get("ic_lookback_pairs", 10)):]
    samples = sum(p["n"] for p in pairs)
    factor_ic = {}
    for k in CN_FACTOR_KEYS:
        vals = [p["ic"][k] for p in pairs if k in p["ic"]]
        if vals:
            factor_ic[k] = round(sum(vals) / len(vals), 4)
    base = _normalize_cn_weights(p2.get("factor_weights"), CN_FACTOR_KEYS)
    report = {
        "ts": now_cn().strftime("%Y-%m-%d %H:%M:%S"),
        "dates": [d for d, _ in dates],
        "pairs": len(pairs),
        "samples": samples,
        "factor_ic": factor_ic,
        "base_weights": base,
        "suggested_weights": base,
        "active_weights": base,
        "enough": False,
    }
    if len(pairs) >= int(p2.get("min_ic_pairs", 3)) and samples >= int(p2.get("min_ic_samples", 30)):
        max_mult = float(p2.get("ic_max_mult", 1.4))
        blend = float(p2.get("ic_blend", 0.3))
        raw = {}
        for k in CN_FACTOR_KEYS:
            ic = float(factor_ic.get(k, 0.0))
            mult = max(1.0 / max_mult, min(max_mult, 1.0 + ic * 4.0))
            raw[k] = base[k] * mult
        sug = _normalize_cn_weights(raw, CN_FACTOR_KEYS)
        act = _normalize_cn_weights({k: base[k] * (1 - blend) + sug[k] * blend for k in CN_FACTOR_KEYS}, CN_FACTOR_KEYS)
        report.update(suggested_weights=sug, active_weights=act, enough=True)
    _save_json_file(_stock_ic_file(), report)
    return report


def active_cn_factor_weights(cfg):
    p2 = cn_phase2_cfg(cfg or {})
    base = _normalize_cn_weights(p2.get("factor_weights"), CN_FACTOR_KEYS)
    meta = {"source": "base", "base_weights": base, "active_weights": base}
    if not p2.get("auto_ic", True):
        return base, meta
    rep = _load_json_file(_stock_ic_file(), {})
    if rep:
        meta.update(report_ts=rep.get("ts"), pairs=rep.get("pairs"), samples=rep.get("samples"),
                    factor_ic=rep.get("factor_ic"), enough=rep.get("enough"))
    if not rep.get("enough"):
        return base, meta
    try:
        ts = datetime.strptime(rep.get("ts", ""), "%Y-%m-%d %H:%M:%S")
        age = (now_cn().replace(tzinfo=None) - ts).total_seconds() / 86400.0
        if age > float(p2.get("ic_max_age_days", 30)):
            return base, meta
    except Exception:
        pass
    act = _normalize_cn_weights(rep.get("active_weights") or base, CN_FACTOR_KEYS)
    meta.update(source="rolling_ic", active_weights=act)
    return act, meta


CN_ML_BASE_FEATURES = [
    "ret1", "ret3", "ret5", "ret10", "ret20", "ret60",
    "ma5_dist", "ma10_dist", "ma20_dist", "ma60_dist", "ma5_slope", "ma20_slope",
    "rsi14", "vol_ratio", "amt_ratio", "amp_pct", "vol20", "vol60", "atr14_pct",
    "bb_pct", "high20_dist", "low20_dist", "price", "log_amount",
]
CN_ML_CROSS_FEATURES = [
    "mkt_ret1", "mkt_ret5", "mkt_ret20", "mkt_vol20", "mkt_breadth", "mkt_above_ma20",
    "mkt_limit_up_ratio", "mkt_regime_score", "mkt_zt_promotion", "mkt_sentiment",
    "lhb_net_yi", "lhb_active",
    "rel_ret5", "rel_ret10", "rel_ret20",
    "cs_rank_ret5", "cs_rank_ret10", "cs_rank_ret20", "cs_rank_vol20",
    "cs_rank_vol_ratio", "cs_rank_amt", "cs_rank_amp", "cs_rank_price", "cs_rank_amount",
    "mom_comp", "is_candidate",
]
CN_ML_FEATURES = CN_ML_BASE_FEATURES + CN_ML_CROSS_FEATURES


def _cn_ml_meta_path():
    return BASE / "reports" / "cn_ml.json"


def _cn_ml_model_path():
    return BASE / "reports" / "cn_lgbm.txt"


def fetch_stock_kline_sina(code, days=120):
    """新浪日 K（保留给旧调用方；A股ML已改用东方财富长历史日K）。"""
    code = str(code)
    prefix = "sh" if code.startswith(("6", "5", "9")) else "sz"
    r = _SESSION.get(
        "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData",
        params={"symbol": prefix + code, "scale": 240, "ma": "no", "datalen": int(days)},
        headers={"User-Agent": UA["User-Agent"], "Referer": "https://finance.sina.com.cn/"},
        timeout=10,
    )
    r.raise_for_status()
    raw = r.json()
    if not isinstance(raw, list) or len(raw) < 30:
        raise RuntimeError(f"Sina K线不足({code})")
    rows = []
    for it in raw:
        try:
            rows.append({
                "date": str(it.get("day") or "")[:10],
                "open": _fnum(it.get("open")), "high": _fnum(it.get("high")),
                "low": _fnum(it.get("low")), "close": _fnum(it.get("close")),
                "volume": _fnum(it.get("volume")),
            })
        except Exception:
            continue
    if len(rows) < 30:
        raise RuntimeError(f"Sina K线解析不足({code})")
    return rows


def _cn_ml_feature_frame(df):
    """从日 K DataFrame 计算时序特征（输入需含 open/high/low/close/volume/amount）。"""
    import numpy as np
    import pandas as pd

    d = df.copy()
    for c in ("open", "high", "low", "close", "volume"):
        d[c] = pd.to_numeric(d[c], errors="coerce")
    if "amount" in d.columns:
        d["amount"] = pd.to_numeric(d["amount"], errors="coerce")
    else:
        d["amount"] = d["close"] * d["volume"]
    c = d["close"]
    f = pd.DataFrame(index=d.index)
    for n in (1, 3, 5, 10, 20, 60):
        f[f"ret{n}"] = c.pct_change(n) * 100.0
    for n in (5, 10, 20, 60):
        ma = c.rolling(n).mean()
        f[f"ma{n}_dist"] = (c / ma - 1.0) * 100.0
        if n in (5, 20):
            f[f"ma{n}_slope"] = (ma / ma.shift(3) - 1.0) * 100.0
    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1 / 14, adjust=False).mean()
    al = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = ag / al.replace(0, np.nan)
    f["rsi14"] = (100 - 100 / (1 + rs)).fillna(50.0)
    f["vol_ratio"] = (d["volume"] / d["volume"].rolling(20).mean().replace(0, np.nan)).fillna(1.0)
    f["amt_ratio"] = (d["amount"] / d["amount"].rolling(20).mean().replace(0, np.nan)).fillna(1.0)
    f["amp_pct"] = ((d["high"] - d["low"]) / c.shift(1).replace(0, np.nan) * 100.0).fillna(0.0)
    ret = c.pct_change()
    f["vol20"] = ret.rolling(20).std() * 100.0
    f["vol60"] = ret.rolling(60).std() * 100.0
    prev_c = c.shift(1)
    tr = pd.concat([d["high"] - d["low"], (d["high"] - prev_c).abs(), (d["low"] - prev_c).abs()], axis=1).max(axis=1)
    f["atr14_pct"] = tr.rolling(14, min_periods=5).mean() / c.replace(0, np.nan) * 100.0
    f["atr"] = tr.rolling(14, min_periods=5).mean().bfill()
    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    up = ma20 + 2 * std20
    lo = ma20 - 2 * std20
    f["bb_pct"] = ((c - lo) / (up - lo).replace(0, np.nan)).clip(-0.5, 1.5)
    f["high20_dist"] = (c / c.rolling(20).max() - 1.0) * 100.0
    f["low20_dist"] = (c / c.rolling(20).min() - 1.0) * 100.0
    f["price"] = c
    f["log_amount"] = np.log1p(d["amount"].clip(lower=0))
    return f.replace([np.inf, -np.inf], np.nan)


def _cn_ml_add_cross_section(panel):
    """横截面与市场状态特征：市场动量/波动/宽度/站上MA20/涨停比例、相对指数超额、截面排名、
    复合动量候选、A股市场状态模型（risk_on/neutral/risk_off）。"""
    import numpy as np
    import pandas as pd
    import radar_alpha

    d = panel.copy()
    by_date = d["date"]
    means = d.groupby("date")[["ret1", "ret5", "ret20", "vol20"]].transform("mean")
    d["mkt_ret1"] = means["ret1"]
    d["mkt_ret5"] = means["ret5"]
    d["mkt_ret20"] = means["ret20"]
    d["mkt_vol20"] = means["vol20"]
    d["mkt_breadth"] = (d["ret1"] > 0).astype(float).groupby(by_date).transform("mean")
    if "ma20_dist" in d.columns:
        d["mkt_above_ma20"] = (d["ma20_dist"] > 0).astype(float).groupby(by_date).transform("mean")
    else:
        d["mkt_above_ma20"] = 0.5
    if "is_limit_up" in d.columns:
        d["mkt_limit_up_ratio"] = pd.to_numeric(d["is_limit_up"], errors="coerce").fillna(0).groupby(by_date).transform("mean")
    else:
        d["mkt_limit_up_ratio"] = 0.0
    d["mkt_ret10"] = d.groupby("date")["ret10"].transform("mean")
    d["rel_ret10"] = d["ret10"] - d["mkt_ret10"]
    d["rel_ret5"] = d["ret5"] - d["mkt_ret5"]
    d["rel_ret20"] = d["ret20"] - d["mkt_ret20"]
    grp = d.groupby("date")
    d["cs_rank_ret5"] = grp["ret5"].rank(pct=True)
    d["cs_rank_ret10"] = grp["ret10"].rank(pct=True)
    d["cs_rank_ret20"] = grp["ret20"].rank(pct=True)
    d["cs_rank_vol20"] = grp["vol20"].rank(pct=True)
    d["cs_rank_vol_ratio"] = grp["vol_ratio"].rank(pct=True)
    d["cs_rank_amt"] = grp["amt_ratio"].rank(pct=True)
    d["cs_rank_amp"] = grp["amp_pct"].rank(pct=True)
    if "price" in d.columns:
        d["cs_rank_price"] = grp["price"].rank(pct=True)
    else:
        d["cs_rank_price"] = 0.5
    if "log_amount" in d.columns:
        d["cs_rank_amount"] = grp["log_amount"].rank(pct=True)
    else:
        d["cs_rank_amount"] = 0.5
    d["mom_comp"] = (d["cs_rank_ret10"] + d["cs_rank_vol_ratio"] + d["cs_rank_amt"]) / 3.0
    # 元标签候选池：当日流动性前 30%（成交额 70% 分位以上，聚焦可成交活跃股）
    if "log_amount" in d.columns:
        liq_q = d["log_amount"].groupby(by_date).transform(lambda s: float(s.quantile(0.70)))
        d["is_candidate"] = (d["log_amount"] >= liq_q).astype(float)
    else:
        d["is_candidate"] = 1.0
    # 市场状态模型（按日聚合后规则分类，再映射回个股）
    mkt = d.groupby("date")[["mkt_ret20", "mkt_breadth", "mkt_above_ma20", "mkt_vol20"]].first().reset_index()
    code_map, label_map, score_map, mult_map = {}, {}, {}, {}
    for _, row in mkt.iterrows():
        try:
            dt = str(int(row["date"]))
        except Exception:
            dt = str(row["date"]).split(".")[0]
        st = radar_alpha.classify_cn_regime(row.to_dict())
        code_map[dt] = {"risk_off": 0, "neutral": 1, "risk_on": 2}.get(st["code"], 1)
        label_map[dt] = st["label"]
        score_map[dt] = st["score"]
        mult_map[dt] = st["position_mult"]
    ds = d["date"].astype(str)
    d["mkt_regime_code"] = ds.map(code_map).fillna(1).astype(int)
    d["mkt_regime_label"] = ds.map(label_map).fillna("震荡分化")
    d["mkt_regime_score"] = ds.map(score_map).fillna(50.0).astype(float)
    d["mkt_regime_mult"] = ds.map(mult_map).fillna(0.8).astype(float)
    # ---- P0 市场情绪特征：涨停晋级率 + 综合情绪分 ----
    # 涨停晋级率：当日涨停股中前一交易日也涨停的比例（%）。
    # 1) 优先用本地逐日涨停池快照（reports/cn_limit_pool_history.json，radar_cn_funds.promotion_series 生成）；
    # 2) 历史训练面板内可多日推算（需 code/is_limit_up）；3) 单日实时截面回退到最新一次 limit_promotion() 或中性值 20。
    promo_by_date = {}
    try:
        import radar_cn_funds
        promo_by_date = radar_cn_funds.promotion_series() or {}
    except Exception:
        promo_by_date = {}
    if promo_by_date:
        d["mkt_zt_promotion"] = ds.str.replace("-", "", regex=False).map(promo_by_date)
    else:
        d["mkt_zt_promotion"] = np.nan
    if ("is_limit_up" in d.columns) and ("code" in d.columns) and (d["date"].nunique() > 1):
        try:
            tmp = d[["date", "code", "is_limit_up"]].dropna().copy()
            tmp["_zt"] = pd.to_numeric(tmp["is_limit_up"], errors="coerce").fillna(0.0) > 0.5
            zt_sets = tmp[tmp["_zt"]].groupby("date")["code"].apply(
                lambda s: set(pd.to_numeric(s, errors="coerce").dropna().astype(int)))
            zt_dates = sorted(zt_sets.index.tolist())
            inferred = {}
            for i in range(1, len(zt_dates)):
                prev_set, cur_set = zt_sets[zt_dates[i - 1]], zt_sets[zt_dates[i]]
                if len(prev_set) >= 3:
                    inferred[str(zt_dates[i])] = round(len(prev_set & cur_set) / len(prev_set) * 100.0, 1)
            if inferred:
                d["mkt_zt_promotion"] = d["mkt_zt_promotion"].fillna(
                    d["date"].astype(str).map(inferred))
        except Exception:
            pass
    last_promo = None
    single_date = d["date"].nunique() == 1
    # 最新实时晋级率只能用于单日实时截面；多日训练面板若用“当前值”回填早期缺失，
    # 会把未来市场状态泄漏到历史样本。历史缺口统一用中性值，或保留面板内推算结果。
    if single_date:
        try:
            import radar_cn_funds
            lp = radar_cn_funds.limit_promotion()
            if isinstance(lp, dict) and lp.get("ok") and lp.get("promotion_rate") is not None:
                last_promo = float(lp.get("promotion_rate"))
        except Exception:
            last_promo = None
        if last_promo is None and promo_by_date:
            last_promo = float(list(promo_by_date.values())[-1])
    fill_promo = last_promo if last_promo is not None else 20.0
    d["mkt_zt_promotion"] = pd.to_numeric(d["mkt_zt_promotion"], errors="coerce").fillna(
        fill_promo).astype(float).clip(0.0, 100.0)
    # 综合情绪分 0~100：市场状态分(45%) + 涨跌宽度(25%) + 涨停占比 + 晋级率溢价
    d["mkt_sentiment"] = (
        0.45 * d["mkt_regime_score"]
        + 25.0 * (2.0 * d["mkt_breadth"] - 1.0)
        + 250.0 * d["mkt_limit_up_ratio"]
        + 0.15 * (d["mkt_zt_promotion"] - 20.0)
    ).clip(0.0, 100.0)

    # ---- 龙虎榜净买入因子：历史按 code+date 对齐，单日实时截面补当日缓存 ----
    d["lhb_net_yi"] = 0.0
    d["lhb_active"] = 0.0
    try:
        import radar_cn_funds
        date8 = ds.str.replace("-", "", regex=False)
        code_num = pd.to_numeric(d.get("code"), errors="coerce")
        code6 = code_num.astype("Int64").astype(str).str.zfill(6)
        code6 = code6.where(code_num.notna(), d.get("code", "").astype(str).str.zfill(6))

        hist = radar_cn_funds.lhb_history_frame()
        if hist is not None and len(hist):
            hh = hist.groupby(["date", "code"], as_index=False)["net"].sum()
            hv = pd.Series(
                (hh["net"] / 1e8).to_numpy(dtype=float),
                index=pd.MultiIndex.from_frame(hh[["date", "code"]]),
            )
            idx = pd.MultiIndex.from_arrays([date8.to_numpy(), code6.to_numpy()])
            d["lhb_net_yi"] = np.nan_to_num(hv.reindex(idx).to_numpy(dtype=float), nan=0.0)

        # 训练面板为多日；只有单日实时/候选截面才读取当日龙虎榜缓存，避免训练时额外网络请求。
        if d["date"].nunique() == 1:
            cur_map = {}
            for code, row in (radar_cn_funds.fetch_lhb_map() or {}).items():
                try:
                    cur_map[str(code).zfill(6)] = float((row or {}).get("net", 0.0)) / 1e8
                except Exception:
                    continue
            if cur_map:
                cur_vals = code6.map(cur_map).fillna(0.0).to_numpy(dtype=float)
                old_vals = pd.to_numeric(d["lhb_net_yi"], errors="coerce").fillna(0.0).to_numpy()
                # 历史回填已有该日数据时以历史为准；缺失（如当日盘后尚未回填）才用实时缓存。
                d["lhb_net_yi"] = np.where(old_vals != 0.0, old_vals, cur_vals)

        d["lhb_net_yi"] = pd.to_numeric(d["lhb_net_yi"], errors="coerce").fillna(0.0).clip(-20.0, 20.0)
        d["lhb_active"] = (d["lhb_net_yi"].abs() >= 0.5).astype(float)
    except Exception:
        d["lhb_net_yi"] = 0.0
        d["lhb_active"] = 0.0

    # 兼容旧字段名称（供展示/调试）
    d["y_comp"] = d["is_candidate"]
    return d


def load_cn_ml_meta(max_age_days=5):
    p = _cn_ml_meta_path()
    if not p.exists():
        return {"active": False, "reason": "尚未训练 A股ML模型"}
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
        if not meta.get("active"):
            return meta
        if meta.get("auto_rollback"):
            meta = dict(meta)
            meta["active"] = False
            meta["reason"] = "自动回退：" + str((meta.get("rollback") or {}).get("reason") or "漂移/归因异常")
            return meta
        ts = datetime.strptime(meta.get("ts", ""), "%Y-%m-%d %H:%M:%S")
        age_d = (now_cn().replace(tzinfo=None) - ts).total_seconds() / 86400.0
        if age_d > float(max_age_days):
            meta = dict(meta)
            meta["active"] = False
            meta["reason"] = f"模型过期({age_d:.1f}天)"
        return meta
    except Exception as e:
        return {"active": False, "reason": f"模型读取失败: {e}"}


def _cn_ml_predict_frame(model, row, cols=None):
    import radar_ml
    cols = cols or CN_ML_FEATURES
    if row is None or any(c not in row.columns for c in cols):
        return None
    if bool(row[cols].isna().any().any()):
        return None
    out = radar_ml.predict_prob(model, row[cols])
    return float(out[0]) if len(out) else None


def _cn_ml_rank_auc(y_true, score):
    """轻量 AUC（Mann-Whitney 秩统计），不依赖 sklearn。"""
    import numpy as np
    y = np.asarray(y_true, dtype=float)
    s = np.asarray(score, dtype=float)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = y[m], s[m]
    n1 = int((y > 0).sum())
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), dtype=float)
    ranks[order] = np.arange(1, len(s) + 1, dtype=float)
    # 处理并列：同分取平均秩
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    if (counts > 1).any():
        sums = np.bincount(inv, weights=ranks)
        ranks = (sums / counts)[inv]
    sum_rank_pos = ranks[y > 0].sum()
    return float((sum_rank_pos - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _cn_ml_eval(oos, topn=10):
    """按可交易口径评估：每个交易日按预测分选 TopN，统计 T+1 开盘买→隔日收盘卖的超额。"""
    import numpy as np

    by_day = []
    ics = []
    for _, g in oos.groupby("date"):
        g = g.sort_values("pred", ascending=False)
        if len(g) >= 5:
            by_day.append(float(g.head(topn)["r_ex"].mean()))
        if len(g) >= 10:
            a = g["pred"].rank().to_numpy(dtype=float)
            b = g["r_ex"].rank().to_numpy(dtype=float)
            if a.std() > 1e-12 and b.std() > 1e-12:
                ics.append(float(np.corrcoef(a, b)[0, 1]))
    arr = np.array(by_day, dtype=float)
    return {
        "top10_excess": round(float(arr.mean()), 4) if len(arr) else 0.0,
        "top10_win": round(float((arr > 0).mean()), 4) if len(arr) else 0.0,
        "top10_mean_ret": round(float(arr.mean()), 4) if len(arr) else 0.0,
        "all_mean_ret": 0.0,
        "oos_days": int(len(arr)),
        "rank_ic": round(float(np.mean(ics)), 4) if ics else 0.0,
        "auc": round(_cn_ml_rank_auc(oos["y_comp"], oos["pred"]), 4),
        "accuracy": round(float((arr > 0).mean()), 4) if len(arr) else 0.0,
    }


def run_cn_ml(cfg, snapshot=None):
    """A股模型 v3（见 cn_model_v3.py）：全市场历史时点 + 可交易三重障碍标签 + 成本模型
    + 元标签过滤 + 市场状态模型 + 分状态专家模型 + 漂移/回退。"""
    import cn_model_v3
    return cn_model_v3.run_cn_ml(cfg, snapshot=snapshot)

# ----------------------------------------------------------------------------
# 东财数据接口
# ----------------------------------------------------------------------------
_PUSH2_ALIASES = ["8.push2", "20.push2", "39.push2", "40.push2", "45.push2", "47.push2",
                  "48.push2", "49.push2", "53.push2", "55.push2", "58.push2", "59.push2",
                  "60.push2", "2.push2", "80.push2", "push2delay"]
_PUSH2_LAST_GOOD = [None]
_PUSH2_COOLDOWN_UNTIL = [0.0]


def _get_json(url, params, timeout=10, tries=8):
    """带节流 + 重试 + 多备用节点（东财单节点会断连/502，数字子域名各自独立可用）"""
    last = None
    urls = [url]
    is_push2 = url.startswith("https://push2.eastmoney.com")
    if is_push2:
        # 整组节点都连不上时先熔断 180 秒，避免同一次任务里每个接口都重复慢重试
        if time.time() < _PUSH2_COOLDOWN_UNTIL[0]:
            raise RuntimeError(f"{url} 请求失败: 东财节点暂不可用（熔断中）")
        timeout = min(timeout, 8)
        tries = min(tries, 5)
        suffix = url[len("https://push2.eastmoney.com"):]
        urls += [f"https://{h}.eastmoney.com{suffix}" for h in _PUSH2_ALIASES]
    if len(urls) > 1:
        good = _PUSH2_LAST_GOOD[0]
        ordered = ([good] if good in urls else []) + [u for u in urls if u != good]
    else:
        ordered = urls
    for i in range(tries):
        target = ordered[i % len(ordered)]
        try:
            _throttle()
            r = _SESSION.get(target, params=params, timeout=timeout, verify=True)
            r.raise_for_status()
            data = r.json()
            if len(urls) > 1:
                _PUSH2_LAST_GOOD[0] = target
            return data
        except Exception as e:  # noqa: PERF203
            last = e
            if target == _PUSH2_LAST_GOOD[0]:
                _PUSH2_LAST_GOOD[0] = None
            if i < tries - 1:
                time.sleep(min(3.0, 0.6 * (i + 1)))
    if is_push2:
        _PUSH2_COOLDOWN_UNTIL[0] = time.time() + 180
    raise RuntimeError(f"{url} 请求失败: {last}")


def _load_boards_cache():
    try:
        p = BASE / "reports" / "cn_boards_cache.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(d, list) and d:
                return d, d[0].get("ts")
    except Exception:
        pass
    return None, None


def _save_boards_cache(boards):
    try:
        p = BASE / "reports" / "cn_boards_cache.json"
        p.parent.mkdir(exist_ok=True)
        top = sorted(boards, key=lambda x: -x.get("main_net", 0))[:120]
        stamp = now_cn().strftime("%Y-%m-%d %H:%M:%S")
        rows = [{**b, "ts": stamp} for b in top]
        p.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        print(f"[warn] 板块缓存写入失败: {e}", file=sys.stderr)


def _cached_indices(cfg):
    """东财指数接口全部节点都失败时，回退到上一次巡检写入的状态，避免整轮巡检直接失败。"""
    try:
        p = BASE / "reports" / "cn_state.json"
        if not p.exists():
            return []
        st = json.loads(p.read_text(encoding="utf-8"))
        chg_map = st.get("indices") or {}
        price_map = st.get("index_prices") or {}
        out = []
        for ic in cfg["indices"]:
            code = ic["secid"].split(".")[-1]
            if code not in chg_map:
                continue
            out.append({
                "secid": ic["secid"], "code": code, "name": ic.get("name") or code,
                "price": _fnum(price_map.get(code)), "chg": _fnum(chg_map.get(code)),
                "chg_amt": 0.0, "amount": 0.0, "cached": True,
            })
        return out
    except Exception:
        return []


def _fnum(x, default=0.0):
    try:
        if x is None or x == "-" or x == "":
            return default
        return float(x)
    except Exception:
        return default


def fetch_indices(cfg):
    secids = ",".join(i["secid"] for i in cfg["indices"])
    try:
        j = _get_json(
            "https://push2.eastmoney.com/api/qt/ulist.np/get",
            {"fltt": 2, "invt": 2, "fields": "f1,f2,f3,f4,f6,f12,f14,f104,f105", "secids": secids},
        )
    except Exception as e:
        cached = _cached_indices(cfg)
        if cached:
            print(f"[warn] 指数接口失败，使用上次缓存: {e}", file=sys.stderr)
            return cached
        raise
    out = []
    diff = (j.get("data") or {}).get("diff") or []
    by_code = {str(d.get("f12")): d for d in diff}
    for ic in cfg["indices"]:
        code = ic["secid"].split(".")[-1]
        d = by_code.get(code)
        if not d:
            continue
        out.append(
            {
                "secid": ic["secid"],
                "code": code,
                "name": ic.get("name") or d.get("f14"),
                "price": _fnum(d.get("f2")),
                "chg": _fnum(d.get("f3")),
                "chg_amt": _fnum(d.get("f4")),
                "amount": _fnum(d.get("f6")),
            }
        )
    return out


def fetch_boards(kind="industry", po=1, fid="f62", pz=100, pn=1):
    """kind: industry(行业) / concept(概念)"""
    fs = "m:90+t:2" if kind == "industry" else "m:90+t:3"
    j = _get_json(
        "https://push2.eastmoney.com/api/qt/clist/get",
        {
            "pn": pn,
            "pz": pz,
            "po": po,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": fid,
            "fs": fs,
            "fields": "f12,f14,f2,f3,f8,f62,f104,f105,f184",
        },
    )
    data = j.get("data") or {}
    diff = data.get("diff") or []
    total = int(data.get("total") or 0)
    rows = []
    for d in diff:
        rows.append(
            {
                "code": d.get("f12"),
                "name": d.get("f14"),
                "chg": _fnum(d.get("f3")),
                "turnover": _fnum(d.get("f8")),
                "main_net": _fnum(d.get("f62")),
                "main_pct": _fnum(d.get("f184")),
                "up": int(_fnum(d.get("f104"))),
                "down": int(_fnum(d.get("f105"))),
                "kind": kind,
            }
        )
    return rows, total


def fetch_all_boards(max_pages=6):
    """取行业板块：盘中只取第 1 页（按主力净流入排序前 100），收盘取全部页"""
    all_rows, pn, total = [], 1, None
    while pn <= max_pages:
        try:
            rows, t = fetch_boards("industry", po=1, fid="f62", pz=100, pn=pn)
        except Exception as e:
            print(f"[warn] 板块第{pn}页获取失败，用已取到的{len(all_rows)}个继续: {e}", file=sys.stderr)
            break
        total = t if total is None else total
        all_rows.extend(rows)
        if len(all_rows) >= total or not rows:
            break
        pn += 1
    # 去重
    seen, out = set(), []
    for r in all_rows:
        if r["code"] in seen:
            continue
        seen.add(r["code"])
        out.append(r)
    return out


def fetch_stock_rank(fid="f62", pz=100, pn=1):
    """沪深京 A 股（剔除北交所可自行筛）：按 fid 排序（f62 主力净流入 / f3 涨幅）"""
    j = _get_json(
        "https://push2.eastmoney.com/api/qt/clist/get",
        {
            "pn": pn,
            "pz": pz,
            "po": 1,
            "np": 1,
            "fltt": 2,
            "invt": 2,
            "fid": fid,
            "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
            "fields": "f12,f13,f14,f2,f3,f6,f8,f10,f62,f184,f100",
        },
    )
    diff = (j.get("data") or {}).get("diff") or []
    rows = []
    for d in diff:
        rows.append(
            {
                "code": d.get("f12"),
                "market": d.get("f13"),
                "secid": f"{d.get('f13')}.{d.get('f12')}",
                "name": d.get("f14"),
                "price": _fnum(d.get("f2")),
                "chg": _fnum(d.get("f3")),
                "amount": _fnum(d.get("f6")),
                "turnover": _fnum(d.get("f8")),
                "vol_ratio": _fnum(d.get("f10")),
                "main_net": _fnum(d.get("f62")),
                "main_pct": _fnum(d.get("f184")),
                "industry": d.get("f100") or "",
            }
        )
    return rows


def _sina_get_json(url, timeout=12):
    h = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)", "Referer": "https://finance.sina.com.cn/"}
    r = _SESSION.get(url, headers=h, timeout=timeout)
    r.raise_for_status()
    return r.json()


def fetch_stocks_sina():
    """东财 clist 接口不可用时的备用个股数据源（新浪：涨幅榜/成交额榜 + 个股资金流）。"""
    base = "https://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
    quotes = {}
    def _load_quotes(sort, num, page=1):
        j = _sina_get_json(base + f"Market_Center.getHQNodeData?page={page}&num={num}&sort={sort}&asc=0&node=hs_a&symbol=&_s_s_a=page")
        out = []
        for q in (j or []):
            sym = str(q.get("symbol") or "")
            if not sym.startswith(("sh", "sz")):
                continue
            code = str(q.get("code") or sym[2:])
            row = {
                "code": code,
                "market": 1 if sym.startswith("sh") else 0,
                "secid": f"{1 if sym.startswith('sh') else 0}.{code}",
                "name": q.get("name") or "",
                "price": _fnum(q.get("trade")),
                "chg": _fnum(q.get("changepercent")),
                "amount": _fnum(q.get("amount")),
                "turnover": _fnum(q.get("turnoverratio")),
                "vol_ratio": 0.0,
                "main_net": 0.0,
                "main_pct": 0.0,
                "industry": "",
            }
            quotes.setdefault(code, row)
            out.append(row)
        return out
    amount_raw = []
    for pg in range(1, 4):
        try:
            amount_raw.extend(_load_quotes("amount", 100, pg) or [])
        except Exception:
            break
    gainers_raw = []
    for pg in range(1, 4):
        try:
            gainers_raw.extend(_load_quotes("changepercent", 100, pg) or [])
        except Exception:
            break
    flows = {}
    try:
        jf = _sina_get_json(base + "MoneyFlow.ssl_bkzj_ssggzj?page=1&num=300&sort=netamount&asc=0")
        for f in (jf or []):
            sym = str(f.get("symbol") or "")
            if not sym.startswith(("sh", "sz")):
                continue
            code = str(sym[2:])
            q = quotes.get(code, {})
            amount = _fnum(q.get("amount")) or _fnum(f.get("amount"))
            main_net = _fnum(f.get("r0_net")) or _fnum(f.get("netamount"))
            ratio = _fnum(f.get("r0_ratio"))
            if ratio <= 0:
                ratio = _fnum(f.get("ratioamount"))
            row = {
                "code": code,
                "market": 1 if sym.startswith("sh") else 0,
                "secid": f"{1 if sym.startswith('sh') else 0}.{code}",
                "name": f.get("name") or q.get("name") or "",
                "price": _fnum(q.get("price")) or _fnum(f.get("trade")),
                "chg": _fnum(q.get("chg")) if q else 0.0,
                "amount": amount,
                "turnover": _fnum(q.get("turnover")),
                "vol_ratio": 0.0,
                "main_net": main_net,
                "main_pct": ratio * 100.0,
                "industry": "",
            }
            if not row["chg"]:
                row["chg"] = _fnum(f.get("changeratio")) * 100.0
            flows[code] = row
    except Exception as e:
        print(f"[warn] 新浪个股资金流获取失败: {e}", file=sys.stderr)
    inflow = sorted(flows.values(), key=lambda x: -x["main_net"])[:150]
    gainers = []
    seen_g = set()
    for row in gainers_raw:
        code = row.get("code")
        if not code or code in flows or code in seen_g:
            continue
        seen_g.add(code)
        gainers.append(dict(row))
    return inflow, gainers[:150]


def fetch_zt_pool(date_str=None):
    """涨停/跌停池家数（附带 qdate：该数据对应的交易日，可用于判断今天是否交易日）"""
    d = date_str or now_cn().strftime("%Y%m%d")
    out = {}
    for name, url, sort in (
        ("zt", "https://push2ex.eastmoney.com/getTopicZTPool", "fbt:asc"),
        ("dt", "https://push2ex.eastmoney.com/getTopicDTPool", "fund:asc"),
    ):
        try:
            j = _get_json(
                url,
                {
                    "ut": "7eea3edcaed734bea9cbfc24409ed989",
                    "dpt": "wz.ztzt",
                    "Pageindex": 0,
                    "pagesize": 1,
                    "sort": sort,
                    "date": d,
                },
                timeout=12,
            )
            data = j.get("data") or {}
            out[name] = int(data.get("tc") or 0) if data else 0
            if data.get("qdate"):
                out["qdate"] = str(data.get("qdate"))
        except Exception:
            out[name] = None
    return out


def fetch_market_flow(lmt=1):
    """大盘资金流：主力净流入（=超大单+大单）等，单位元。沪市 + 深市分别取再合并"""
    total = {"main": 0.0, "super": 0.0, "big": 0.0, "mid": 0.0, "small": 0.0, "ok": False}
    for secid in ("1.000001", "0.399001"):
        try:
            j = _get_json(
                "https://push2.eastmoney.com/api/qt/stock/fflow/kline/get",
                {
                    "lmt": lmt,
                    "klt": 101,
                    "secid": secid,
                    "fields1": "f1,f2,f3,f7",
                    "fields2": "f51,f52,f53,f54,f55,f56",
                },
            )
            kl = (j.get("data") or {}).get("klines") or []
            if not kl:
                continue
            p = kl[-1].split(",")
            # f51 日期, f52 主力净额, f53 小单, f54 中单, f55 大单, f56 超大单
            total["main"] += _fnum(p[1])
            total["small"] += _fnum(p[2])
            total["mid"] += _fnum(p[3])
            total["big"] += _fnum(p[4])
            total["super"] += _fnum(p[5])
            total["date"] = p[0]
            total["ok"] = True
        except Exception:
            continue
    return total


def _fetch_etf_page(po=1, pz=30):
    j = _get_json(
        "https://push2.eastmoney.com/api/qt/clist/get",
        {
            "pn": 1, "pz": pz, "po": po, "np": 1, "fltt": 2, "invt": 2,
            "fid": "f62", "fs": "b:MK0021",
            "fields": "f12,f14,f3,f62,f184,f6",
        },
        timeout=12, tries=6,
    )
    diff = (j.get("data") or {}).get("diff") or []
    out = []
    for d in diff:
        out.append({
            "code": str(d.get("f12") or ""),
            "name": str(d.get("f14") or ""),
            "chg": _fnum(d.get("f3")),
            "main_net": _fnum(d.get("f62")),
            "main_pct": _fnum(d.get("f184")),
            "amount": _fnum(d.get("f6")),
        })
    return out


def fetch_etf_flow():
    """ETF 主力资金流（沪深 ETF 资金榜前/后 30 只抽样），失败返回 ok=False 不阻塞主流程。"""
    try:
        top_rows = _fetch_etf_page(po=1, pz=30)
        try:
            bot_rows = _fetch_etf_page(po=0, pz=30)
        except Exception:
            bot_rows = []
        if not top_rows and not bot_rows:
            return {"ok": False}
        top_rows.sort(key=lambda x: -x["main_net"])
        bot_rows.sort(key=lambda x: x["main_net"])
        top10 = sum(x["main_net"] for x in top_rows[:10])
        bot10 = sum(x["main_net"] for x in bot_rows[:10])
        sample = sum(x["main_net"] for x in top_rows) + sum(x["main_net"] for x in bot_rows)
        return {
            "ok": True,
            "net_sample": sample,
            "net_top10": top10,
            "net_bottom10": bot10,
            "top": [{"name": x["name"], "main_net": x["main_net"], "chg": x["chg"]} for x in top_rows[:5]],
            "count": len(top_rows) + len(bot_rows),
        }
    except Exception as e:
        print(f"[warn] ETF资金流获取失败: {e}", file=sys.stderr)
        return {"ok": False}


def fetch_margin():
    """融资融券最新余额与融资净买入（东财数据中心），失败返回 ok=False。"""
    try:
        j = _get_json(
            "https://datacenter-web.eastmoney.com/api/data/v1/get",
            {
                "reportName": "RPTA_RZRQ_LSHJ",
                "columns": "ALL",
                "sortColumns": "dim_date",
                "sortTypes": -1,
                "pageSize": 3,
                "pageNumber": 1,
            },
            timeout=12, tries=3,
        )
        data = ((j.get("result") or {}).get("data") or [])
        if not data:
            return {"ok": False}
        row = data[0]
        prev = data[1] if len(data) > 1 else {}
        bal = _fnum(row.get("RZYE"))
        bal_prev = _fnum(prev.get("RZYE"))
        chg_pct = ((bal / bal_prev - 1) * 100) if bal_prev > 0 else 0.0
        return {
            "ok": True,
            "date": str(row.get("DIM_DATE") or "")[:10],
            "balance": bal,
            "balance_prev": bal_prev,
            "balance_chg_pct": chg_pct,
            "net_buy": _fnum(row.get("RZJME")),
            "buy": _fnum(row.get("RZMRE")),
        }
    except Exception as e:
        print(f"[warn] 融资融券数据获取失败: {e}", file=sys.stderr)
        return {"ok": False}


_KLINE_COOLDOWN_UNTIL = [0.0]


def _sina_kline_by_secid(secid, days=70):
    """新浪日K备用源：按东财 secid 市场号（1=沪 / 0=深）拼 symbol，个股与指数通用。"""
    mkt, _, code = str(secid).partition(".")
    symbol = ("sh" if mkt == "1" else "sz") + (code or mkt)
    r = _SESSION.get(
        "https://quotes.sina.cn/cn/api/json_v2.php/CN_MarketDataService.getKLineData",
        params={"symbol": symbol, "scale": 240, "ma": "no", "datalen": int(days)},
        headers={"User-Agent": UA["User-Agent"], "Referer": "https://finance.sina.com.cn/"},
        timeout=8,
    )
    r.raise_for_status()
    raw = r.json()
    if not isinstance(raw, list) or len(raw) < 5:
        raise RuntimeError(f"Sina K线不足({symbol})")
    rows = []
    for it in raw:
        try:
            close = _fnum(it.get("close"))
            vol = _fnum(it.get("volume"))
            rows.append({
                "date": str(it.get("day") or "")[:10],
                "open": _fnum(it.get("open")), "high": _fnum(it.get("high")),
                "low": _fnum(it.get("low")), "close": close,
                "vol": vol, "volume": vol, "amount": close * vol,
            })
        except Exception:
            continue
    if not rows:
        raise RuntimeError(f"Sina K线解析不足({symbol})")
    return rows


def fetch_kline(secid, lmt=60, tries=8):
    """日K：东财 push2his 失败或无数据时熔断 180 秒并降级新浪备用源，避免慢节点拖垮整轮巡检。"""
    if time.time() >= _KLINE_COOLDOWN_UNTIL[0]:
        try:
            j = _get_json(
                "https://push2his.eastmoney.com/api/qt/stock/kline/get",
                {
                    "secid": secid,
                    "klt": 101,
                    "fqt": 1,
                    "lmt": lmt,
                    "end": "20500101",
                    "fields1": "f1,f2,f3",
                    "fields2": "f51,f52,f53,f54,f55,f56,f57",
                },
                timeout=8, tries=min(tries, 3),
            )
            kl = (j.get("data") or {}).get("klines") or []
            rows = []
            for s in kl:
                p = s.split(",")
                if len(p) < 7:
                    continue
                rows.append(
                    {
                        "date": p[0],
                        "open": _fnum(p[1]),
                        "close": _fnum(p[2]),
                        "high": _fnum(p[3]),
                        "low": _fnum(p[4]),
                        "vol": _fnum(p[5]),
                        "amount": _fnum(p[6]),
                    }
                )
            if rows:
                return rows
        except Exception as e:
            print(f"[warn] 东财日K不可用，切新浪备用源: {e}", file=sys.stderr)
        _KLINE_COOLDOWN_UNTIL[0] = time.time() + 180
    return _sina_kline_by_secid(secid, days=max(int(lmt), 30))


# ----------------------------------------------------------------------------
# 指标 & 打分
# ----------------------------------------------------------------------------
def ema(vals, n):
    if not vals:
        return []
    k = 2 / (n + 1)
    out = [vals[0]]
    for v in vals[1:]:
        out.append(out[-1] + k * (v - out[-1]))
    return out


def rsi(vals, n=14):
    if len(vals) <= n:
        return 50.0
    gains, losses = [], []
    for i in range(1, len(vals)):
        d = vals[i] - vals[i - 1]
        gains.append(max(d, 0))
        losses.append(max(-d, 0))
    ag = sum(gains[-n:]) / n
    al = sum(losses[-n:]) / n
    if al == 0:
        return 100.0
    rs = ag / al
    return 100 - 100 / (1 + rs)


def limit_pct(code):
    """涨跌停幅度（近似）：创业板30/科创板68→20%，主板10%（ST 这里不区分，ST 会被过滤）"""
    c = str(code or "")
    if c.startswith("30") or c.startswith("68"):
        return 20.0
    if c.startswith("8") or c.startswith("4") or c.startswith("92"):
        return 30.0
    return 10.0


def _clip(x, lo, hi):
    return max(lo, min(hi, x))


def score_boards(boards):
    """强势板块打分（0~100）：涨幅 + 主力净流入 + 主力净占比 + 上涨家数占比"""
    if not boards:
        return []
    max_in = max((b["main_net"] for b in boards), default=1) or 1
    max_in = max(max_in, 1e8)
    out = []
    for b in boards:
        chg_pts = _clip((b["chg"] + 2) / 8.0, 0, 1) * 30
        inflow_pts = _clip(b["main_net"] / max_in, 0, 1) * 25 if b["main_net"] > 0 else 0
        ratio_pts = _clip(b["main_pct"] / 10.0, 0, 1) * 20 if b["main_pct"] > 0 else 0
        tot = b["up"] + b["down"]
        up_ratio = (b["up"] / tot) if tot else 0
        breadth_pts = up_ratio * 15
        # 换手适度加分（0.5%~8%区间内线性）
        to = b.get("turnover", 0)
        turn_pts = _clip((to - 0.3) / 5.0, 0, 1) * 10
        score = round(_clip(chg_pts + inflow_pts + ratio_pts + breadth_pts + turn_pts, 0, 100), 1)
        b2 = dict(b)
        b2.update(
            {
                "score": score,
                "up_ratio": round(up_ratio, 3),
                "reason": (f"涨{b['chg']:+.2f}%｜主力净流入{b['main_net']/1e8:+.1f}亿({b['main_pct']:+.1f}%)"
                           f"｜3日{_fmt_yi(b.get('main_net_3d', b['main_net']))}({b.get('flow_pos_days_3d', 0)}/{b.get('flow_days_3d', 1)}日流入)"
                           f"｜涨跌家数{b['up']}/{b['down']}"),
            }
        )
        out.append(b2)
    out.sort(key=lambda x: -x["score"])
    return out


def technicals_of_stock(secid, snapshot):
    """日线技术面：MA5/10/20、RSI14、20日新高、20日涨幅（含今日快照）+ ATR14/支撑/阻力"""
    try:
        kl = fetch_kline(secid, lmt=70)
    except Exception:
        kl = []
    closes = [r["close"] for r in kl]
    highs = [r["high"] for r in kl]
    lows = [r.get("low", r["close"]) for r in kl]
    # 用实时快照补齐今日（盘中 K 线可能未收盘，但东财日线通常已带当日）
    today = now_cn().strftime("%Y-%m-%d")
    px = snapshot.get("price") or 0
    if px > 0:
        if not closes or kl[-1]["date"] != today:
            closes.append(px)
            highs.append(max(px, snapshot.get("high") or px))
            lows.append(min(px, snapshot.get("low") or px))
        else:
            closes[-1] = px
            highs[-1] = max(highs[-1], px)
            lows[-1] = min(lows[-1], px)
    if not closes:
        return {"ok": False, "ma5": 0, "ma10": 0, "ma20": 0, "rsi": 50, "new_high": False, "chg20": 0, "klines": 0,
                "atr": 0, "support": 0, "resistance": 0}
    ma = lambda n: sum(closes[-n:]) / min(n, len(closes)) if closes else 0  # noqa: E731
    ma5, ma10, ma20 = ma(5), ma(10), ma(20)
    r = rsi(closes, 14)
    prev_highs = highs[:-1] if len(highs) > 1 else highs
    hh = max(prev_highs[-20:]) if prev_highs else 0
    new_high = bool(hh and px and px >= hh * 0.999)
    chg20 = ((closes[-1] / closes[-21] - 1) * 100) if len(closes) > 21 and closes[-21] else 0
    trs = []
    for i in range(1, len(closes)):
        hi, lo, pc = highs[i], lows[i], closes[i - 1]
        trs.append(max(hi - lo, abs(hi - pc), abs(lo - pc)))
    atr14 = sum(trs[-14:]) / max(len(trs[-14:]), 1) if trs else 0.0
    recent_lows = lows[-20:] if len(lows) >= 2 else lows
    recent_highs = highs[-20:] if len(highs) >= 2 else highs
    return {
        "ok": len(closes) >= 20,
        "ma5": round(ma5, 3),
        "ma10": round(ma10, 3),
        "ma20": round(ma20, 3),
        "rsi": round(r, 1),
        "new_high": new_high,
        "chg20": round(chg20, 2),
        "klines": len(closes),
        "atr": round(float(atr14), 4),
        "support": round(float(min(recent_lows)), 3) if recent_lows else 0,
        "resistance": round(float(max(recent_highs)), 3) if recent_highs else 0,
    }


def score_stocks(cands, strong_board_names, top_boards, topn=12, sentiment=None, factor_weights=None, p2=None):
    """对候选个股（主力净流入榜 + 涨幅榜合并）打分并返回 Top N；第二阶段按 5 因子加权并生成信号卡。"""
    p2 = p2 or cn_phase2_cfg({})
    fw = _normalize_cn_weights(factor_weights or p2.get("factor_weights"), CN_FACTOR_KEYS)
    ml_meta = load_cn_ml_meta()
    ml_active = bool(ml_meta.get("active"))
    ml_preds = ml_meta.get("predictions") or {}
    ml_blend = max(0.0, min(0.5, float(ml_meta.get("blend", 0.25))))
    import radar_alpha
    _rg = ml_meta.get("market_regime") if isinstance(ml_meta.get("market_regime"), dict) else {}
    regime_code = _rg.get("code") or "neutral"
    regime_label = _rg.get("label") or "震荡分化"
    regime_mult = float(_rg.get("position_mult", 0.65) or 0.65)
    regime_notes = _rg.get("notes") or []
    # 状态门控：risk_on 全权重用 ML；neutral 半权重；risk_off 忽略 ML 预测、只做防守观察
    eff_blend = ml_blend * (1.0 if regime_code == "risk_on" else (0.5 if regime_code == "neutral" else 0.0))
    prelim = []
    for s in cands:
        name = s.get("name", "")
        if not name or "ST" in name.upper() or "退" in name:
            continue
        if s["price"] <= 0 or s["price"] != s["price"]:
            continue
        lim = limit_pct(s["code"])
        chg = _clip(s["chg"], -lim, lim)
        # 第二阶段 5 因子（资金 / 动量 / 量能换手 / 主线板块 / 技术面），各自先归一到 0~100
        cap_pct = _clip(s["main_pct"] / 15.0, 0, 1) * 100 if s["main_pct"] > 0 else 0
        cap_net = _clip(s["main_net"] / 4e8, 0, 1) * 100 if s["main_net"] > 0 else 0
        cap_score = 0.6 * cap_pct + 0.4 * cap_net
        mom_score = _clip(chg / lim, 0, 1) * 100 if chg > 0 else 0
        vr = s.get("vol_ratio") or 0
        vr_score = _clip((vr - 0.8) / 2.2, 0, 1) * 100
        to = s.get("turnover") or 0
        to_score = 100 if 3 <= to <= 25 else (50 if to > 0 else 0)
        vol_score = 0.5 * vr_score + 0.5 * to_score
        ind = s.get("industry") or ""
        sec_score = 100 if ind in top_boards[:3] else (72 if ind in strong_board_names else 0)
        pre_keys = ("capital", "momentum", "volume", "sector")
        pre_w = _normalize_cn_weights({k: fw[k] for k in pre_keys}, pre_keys)
        pre_factors = {"capital": cap_score, "momentum": mom_score, "volume": vol_score, "sector": sec_score}
        pre = sum(pre_w[k] * pre_factors[k] / 100.0 for k in pre_keys)
        s2d = dict(s)
        s2d["pre_score"] = round(pre, 1)
        s2d["_pre_factors"] = pre_factors
        prelim.append(s2d)
    prelim.sort(key=lambda x: -x["pre_score"])
    # 只对前 14 名拉 K 线算技术面 + 公告舆情（控制请求数量，避免东财限频）
    top_pre = prelim[:14]
    news_map = {}
    try:
        with ThreadPoolExecutor(max_workers=5) as ex:
            news_map = dict(zip([s["code"] for s in top_pre], ex.map(lambda s: fetch_stock_news(s["code"]), top_pre)))
    except Exception:
        news_map = {}
    # 技术面并发拉取（5 线程）：此前逐只串行，东财日K慢时 14 只可拖到 8 分钟
    def _tech_one(s):
        try:
            return technicals_of_stock(s["secid"], s)
        except Exception:
            return None
    tech_map = {}
    try:
        with ThreadPoolExecutor(max_workers=5) as ex:
            tech_map = dict(zip([s["code"] for s in top_pre], ex.map(_tech_one, top_pre)))
    except Exception:
        tech_map = {}
    final = []
    for s in prelim[:14]:
        t = tech_map.get(s["code"]) or technicals_of_stock(s["secid"], s)
        news = news_map.get(s["code"]) or fetch_stock_news(s["code"])
        tech_pts, tags = 0.0, []
        px = s["price"]
        if t["ok"]:
            if px > t["ma20"]:
                tech_pts += 5
                tags.append("站上MA20")
            if t["ma5"] > t["ma10"] > t["ma20"]:
                tech_pts += 5
                tags.append("均线多头")
            if t["new_high"]:
                tech_pts += 5
                tags.append("20日新高")
            if 50 <= t["rsi"] <= 78:
                tech_pts += 5
                tags.append(f"RSI{t['rsi']:.0f}健康")
            elif t["rsi"] > 85:
                tech_pts -= 5
                tags.append(f"RSI{t['rsi']:.0f}超买")
        lim = limit_pct(s["code"])
        if s["chg"] >= lim - 0.3:
            tags.insert(0, "涨停")
        elif s["chg"] >= lim * 0.7:
            tags.insert(0, "大涨")
        if s["main_pct"] >= 10:
            tags.append("主力大幅流入")
        if s.get("industry") in top_boards[:3]:
            tags.append(f"主线:{s['industry']}")
        tech_score = _clip((tech_pts + 5) / 25.0, 0, 1) * 100
        news_score = float(news.get("score", 50.0))
        if news_score >= 62:
            tags.append("公告利好")
        elif news_score <= 38:
            tags.append("公告利空")
        factors = dict(s.get("_pre_factors") or {})
        factors["technical"] = round(tech_score, 1)
        factors["news"] = round(news_score, 1)
        factors = {k: round(float(v), 1) for k, v in factors.items()}
        raw_score = round(s["pre_score"] + tech_pts, 1)
        rule_score = round(_clip(sum(fw[k] * factors.get(k, 50.0) / 100.0 for k in fw), 0, 100), 1)
        score = rule_score
        ml = {"active": False}
        if ml_active and eff_blend > 0:
            rec = ml_preds.get(str(s["code"]))
            prob = rec.get("prob") if isinstance(rec, dict) else rec
            if prob is not None:
                prob = float(prob)
                score = round(_clip(rule_score * (1 - eff_blend) + prob * 100.0 * eff_blend, 0, 100), 1)
                ml = {
                    "active": True, "applied": True, "prob": round(prob, 4), "rule_score": rule_score,
                    "blend": round(eff_blend, 4), "win_prob": rec.get("win_prob") if isinstance(rec, dict) else None,
                    "expected_excess_pct": rec.get("expected_excess_pct") if isinstance(rec, dict) else None,
                    "model_family": rec.get("model_family") if isinstance(rec, dict) else None,
                    "regime": rec.get("regime") if isinstance(rec, dict) else None,
                    "ts": ml_meta.get("ts"),
                }
                if prob >= 0.65:
                    tags.append(f"ML强度{prob*100:.0f}%")
                elif prob <= 0.35:
                    tags.append(f"ML偏弱({prob*100:.0f}%)")
                if isinstance(rec, dict) and rec.get("expected_excess_pct") is not None:
                    exv = float(rec.get("expected_excess_pct") or 0)
                    if exv > 0:
                        tags.append(f"预期超额{exv:+.1f}%")
        elif ml_active:
            ml = {"active": True, "applied": False, "reason": f"市场状态 {regime_code}，暂不启用ML加权"}
        try:
            lhb_adj = radar_cn_funds.lhb_adjustment(s.get("code"))
        except Exception:
            lhb_adj = None
        if lhb_adj:
            score = round(_clip(score + float(lhb_adj.get("delta") or 0), 0, 100), 1)
            if lhb_adj.get("tag"):
                tags.append(lhb_adj["tag"])
        # 第一阶段：置信度 = 50% 分数强度 + 25% 板块/技术共振 + 25% 市场情绪契合度
        sent_score = float((sentiment or {}).get("score", 50))
        if sent_score >= 70:
            sent_fit = 100
        elif sent_score >= 55:
            sent_fit = 85
        elif sent_score >= 42:
            sent_fit = 60
        elif sent_score >= 30:
            sent_fit = 40
        else:
            sent_fit = 20
        align = 50.0
        if any(str(t).startswith("主线:") for t in tags):
            align += 25
        if "涨停" in tags:
            align += 10
        if "主力大幅流入" in tags:
            align += 10
        if "均线多头" in tags:
            align += 5
        align = _clip(align, 0, 100)
        strength = _clip(score, 0, 100)
        conf = round(_clip(0.50 * strength + 0.25 * align + 0.25 * sent_fit, 0, 100), 1)
        if ml.get("applied"):
            mp = float(ml.get("prob", 0.5))
            if mp >= 0.60:
                conf = round(_clip(conf + 2.0, 0, 100), 1)
            elif mp <= 0.40:
                conf = round(_clip(conf - 4.0, 0, 100), 1)
            wp = ml.get("win_prob")
            if wp is not None:
                try:
                    conf = round(_clip(conf + (float(wp) - 0.50) * 20.0, 0, 100), 1)
                except Exception:
                    pass
        # 市场状态对置信度的修正：risk_on 略加分，risk_off 明显降分并只做观察
        if regime_code == "risk_on":
            conf = round(_clip(conf + 2.0, 0, 100), 1)
        elif regime_code == "risk_off":
            conf = round(_clip(conf - 8.0, 0, 100), 1)
        lv = "P3"
        p1_min_score = float((p2 or {}).get("p1_min_score", 78))
        if conf >= 75 and score >= p1_min_score and sent_score >= 50 and regime_code == "risk_on":
            lv = "P1"
        elif conf >= 60 and regime_code != "risk_off":
            lv = "P2"
        px = float(s["price"])
        atr_val = float(t.get("atr") or 0.0) if t.get("ok") else 0.0
        if atr_val <= 0:
            atr_val = max(px * 0.025, 0.01)
        win_prob_est = None
        win_src = "规则置信度估算"
        if ml.get("applied") and ml.get("win_prob") is not None:
            try:
                win_prob_est = float(ml["win_prob"])
                win_src = "ML校准"
            except Exception:
                win_prob_est = None
        if win_prob_est is None:
            win_prob_est = radar_alpha.confidence_to_win_prob(conf)
        direction = 1 if lv in ("P1", "P2") else 0
        support_px = None
        if t.get("ok"):
            ma20v = float(t.get("ma20") or 0)
            if 0 < ma20v < px:
                support_px = ma20v
            elif t.get("support"):
                support_px = float(t["support"])
        plan = radar_alpha.build_strategy_card(
            "cn", px, atr_val, direction, confidence=conf, win_prob=win_prob_est,
            regime_mult=regime_mult, support=support_px,
            structure_note=regime_label, horizon="1~3个交易日（T+1）",
            score=score, prob=ml.get("prob") if ml.get("applied") else None,
            confidence_label=confidence_label(conf),
            extra_risks=[f"市场状态：{regime_label}（仓位系数{regime_mult:.2f}）"],
            symbol=str(s.get("code") or ""),
        )
        plan["regime"] = regime_label
        plan["regime_code"] = regime_code
        plan["regime_mult"] = regime_mult
        plan["win_prob_source"] = win_src
        plan["expected_win_prob"] = round(float(win_prob_est), 3)
        plan["position"] = f"{plan.get('position_pct', 0):.0f}%（状态系数{regime_mult:.2f}）" if direction else "0（观望）"
        plan["ml_expected_excess_pct"] = ml.get("expected_excess_pct") if ml.get("applied") else None
        plan["model_family"] = ml.get("model_family") if ml.get("applied") else None
        plan["regime_notes"] = regime_notes
        risks = []
        if t.get("ok") and t.get("rsi", 50) >= 85:
            risks.append(f"RSI {t['rsi']:.0f} 超买")
        if "涨停" in tags:
            risks.append("已涨停，次日可能分化，不追高")
        if sent_fit <= 40:
            risks.append(f"市场情绪偏弱（{sent_score:.0f} 分）")
        if news_score <= 38:
            risks.append("近期公告偏利空")
        if not risks:
            risks.append("暂无极端风险因子")
        reasons = []
        if "主线:" in "".join(tags):
            reasons.append("所属主线板块")
        if "主力大幅流入" in tags:
            reasons.append(f"主力净占比 {s['main_pct']:+.1f}%")
        if "均线多头" in tags:
            reasons.append("均线多头/站上MA20" if "站上MA20" in tags else "均线多头")
        if "20日新高" in tags:
            reasons.append("20日新高")
        if news_score >= 62 and news.get("items"):
            reasons.append("公告催化：" + str(news["items"][0].get("title") or "")[:26])
        if not reasons:
            reasons.append("资金+涨幅综合评分居前")
        if lhb_adj and lhb_adj.get("reason"):
            reasons.append(lhb_adj["reason"])
        if lhb_adj and lhb_adj.get("risk"):
            risks.insert(0, lhb_adj["risk"])
        if regime_code == "risk_on":
            tags.append("状态:风险偏好上行")
        elif regime_code == "risk_off":
            tags.append("状态:风险规避(防守)")
        else:
            tags.append("状态:震荡分化")
        if ml.get("applied") and ml.get("win_prob") is not None:
            tags.append(f"ML胜率{float(ml.get('win_prob') or 0)*100:.0f}%")
        s3d = dict(s)
        s3d.pop("_pre_factors", None)
        if not s3d.get("industry"):
            s3d["industry"] = s3d.get("sector") or s3d.get("board") or "未分类"
        s3d.update({"score": score, "rule_score": rule_score, "ml": ml, "factor_scores": factors, "factor_weights": fw,
                    "news": news, "tech": t, "tags": tags, "confidence": conf, "confidence_label": confidence_label(conf),
                    "level": lv, "level_label": level_label(lv), "plan": plan, "reasons": reasons[:3], "risks": risks[:2],
                    "invalidation": plan["invalidation"], "horizon": plan["horizon"],
                    "market_regime": {"code": regime_code, "label": regime_label, "position_mult": regime_mult,
                                      "score": _rg.get("score"), "notes": regime_notes},
                    "expected_excess_pct": ml.get("expected_excess_pct") if ml.get("applied") else None,
                    "model_win_prob": win_prob_est})
        final.append(s3d)
    final.sort(key=lambda x: -x["score"])
    return final[:topn]


def assess_sentiment(indices, boards, zt, dt, flow, etf=None, margin=None, weights=None):
    """第二阶段市场情绪分 0~100：在原有指数/资金/涨停/赚钱效应/成长上，纳入 ETF 资金流与融资余额因子。"""
    idx = {i["code"]: i for i in indices}
    sh = idx.get("000001", {"chg": 0})
    cyb = idx.get("399006", {"chg": 0})
    avg_chg = sum(i["chg"] for i in indices) / max(len(indices), 1)

    raw = {}
    raw["index"] = _clip((avg_chg + 1.5) / 3.0, 0, 1) * 100
    net_yi = flow["main"] / 1e8 if flow.get("ok") else 0.0
    raw["flow"] = _clip((net_yi + 300) / 600.0, 0, 1) * 100
    if zt is None or dt is None:
        raw["limit"] = 40.0
    else:
        denom = max(zt + dt, 1)
        raw["limit"] = (zt / denom) * 80.0 + _clip(zt / 80.0, 0, 1) * 20.0
    tot = sum(b["up"] + b["down"] for b in boards) or 1
    up_b = sum(b["up"] for b in boards) / tot
    raw["breadth"] = up_b * 100.0
    raw["growth"] = _clip(((cyb.get("chg", 0) - sh.get("chg", 0)) + 1) / 2.0, 0, 1) * 100.0

    etf_yi = None
    if etf and etf.get("ok"):
        etf_yi = etf.get("net_sample", 0.0) / 1e8
        raw["etf"] = _clip((etf_yi + 80.0) / 160.0, 0, 1) * 100.0
    margin_net_yi = None
    margin_chg_pct = None
    if margin and margin.get("ok"):
        margin_net_yi = margin.get("net_buy", 0.0) / 1e8
        margin_chg_pct = margin.get("balance_chg_pct", 0.0)
        raw["margin"] = _clip(50.0 + _clip(margin_net_yi / 80.0, -1, 1) * 30.0 + _clip(margin_chg_pct / 1.0, -1, 1) * 20.0, 0, 100)

    w_all = _normalize_cn_weights(weights or CN_P2_DEFAULTS["sentiment_weights"],
                                  ("index", "flow", "limit", "breadth", "growth", "etf", "margin"))
    used = [k for k in ("index", "flow", "limit", "breadth", "growth", "etf", "margin") if k in raw]
    w_used = _normalize_cn_weights({k: w_all[k] for k in used}, used)
    score = round(_clip(sum(w_used[k] * raw[k] / 100.0 for k in used), 0, 100), 1)

    if score >= 70:
        label, tone = "强势（偏多）", "多"
    elif score >= 55:
        label, tone = "震荡偏强", "偏多"
    elif score >= 42:
        label, tone = "震荡分化", "中性"
    elif score >= 30:
        label, tone = "震荡偏弱", "偏空"
    else:
        label, tone = "弱势（偏空）", "空"
    parts = {
        "指数表现": round(w_used.get("index", 0) * raw.get("index", 0) / 100.0, 1),
        "主力资金": round(w_used.get("flow", 0) * raw.get("flow", 0) / 100.0, 1),
        "涨停情绪": round(w_used.get("limit", 0) * raw.get("limit", 0) / 100.0, 1),
        "个股赚钱效应": round(w_used.get("breadth", 0) * raw.get("breadth", 0) / 100.0, 1),
        "成长相对强度": round(w_used.get("growth", 0) * raw.get("growth", 0) / 100.0, 1),
    }
    if "etf" in w_used:
        parts["ETF资金"] = round(w_used["etf"] * raw["etf"] / 100.0, 1)
    if "margin" in w_used:
        parts["融资余额"] = round(w_used["margin"] * raw["margin"] / 100.0, 1)
    return {
        "score": score,
        "label": label,
        "tone": tone,
        "parts": parts,
        "factors": {k: round(v, 1) for k, v in raw.items()},
        "weights": {k: round(v, 1) for k, v in w_used.items()},
        "net_yi": round(net_yi, 1),
        "etf_net_yi": round(etf_yi, 1) if etf_yi is not None else None,
        "margin_net_yi": round(margin_net_yi, 1) if margin_net_yi is not None else None,
        "margin_chg_pct": round(margin_chg_pct, 2) if margin_chg_pct is not None else None,
        "up_breadth": round(up_b, 3),
    }


# ----------------------------------------------------------------------------
# 组装快照
# ----------------------------------------------------------------------------
def collect_snapshot(cfg, with_stocks=True, stock_kline=True, board_pages=6):
    today_dt = now_cn()
    today_str = today_dt.strftime("%Y-%m-%d")
    indices = fetch_indices(cfg)
    if not indices:
        raise RuntimeError("指数行情获取失败")
    boards = fetch_all_boards(max_pages=board_pages)
    boards_cached = False
    boards_cache_ts = None
    if not boards:
        boards, boards_cache_ts = _load_boards_cache()
        if boards:
            boards_cached = True
            print(f"[warn] 板块实时接口不可用，回退到缓存板块数据（{boards_cache_ts}）", file=sys.stderr)
    if not boards:
        raise RuntimeError("板块资金数据获取失败（东财接口可能临时限频）")
    else:
        if not boards_cached:
            _save_boards_cache(boards)
    cache_is_today = bool(boards_cache_ts and str(boards_cache_ts)[:10] == today_str)
    update_board_history(boards, today_str, save=(not boards_cached) or cache_is_today)
    board_scored = score_boards(boards)
    zt = fetch_zt_pool()
    flow = fetch_market_flow()
    concept = []
    try:
        crows, _ = fetch_boards("concept", po=1, fid="f62", pz=15, pn=1)
        concept = sorted(crows, key=lambda x: -x["main_net"])[:8]
    except Exception:
        pass
    p2 = cn_phase2_cfg(cfg)
    active_fw, factor_meta = active_cn_factor_weights(cfg)
    etf = fetch_etf_flow() if p2.get("enabled", True) else {"ok": False}
    margin = fetch_margin() if p2.get("enabled", True) else {"ok": False}
    strong_boards = board_scored[: cfg["site_top_boards"]]
    strong_names = {b["name"] for b in board_scored[:12]}
    top3 = [b["name"] for b in board_scored[:3]]
    ladder = {"ok": False}
    try:
        ladder = radar_cn_funds.limit_promotion()
    except Exception as e:
        print(f"[warn] 涨停晋级率获取失败: {e}", file=sys.stderr)
    sentiment = assess_sentiment(indices, boards, zt.get("zt"), zt.get("dt"), flow, etf=etf, margin=margin,
                                 weights=p2.get("sentiment_weights"))
    if ladder.get("ok"):
        # 晋级率反映赚钱效应连续性；仅做 ±4 分微调，避免单一指标主导。
        pr = float(ladder.get("promotion_rate") or 0)
        adj = _clip((pr - 25.0) / 25.0, -1, 1) * 4.0
        sentiment["score"] = round(_clip(float(sentiment.get("score") or 50) + adj, 0, 100), 1)
        sentiment["limit_promotion"] = ladder
        sentiment.setdefault("factors", {})["limit_promotion"] = pr

    snapshot = {
        "ts": today_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "date": today_str,
        "indices": indices,
        "boards": board_scored,
        "boards_cached": boards_cached,
        "boards_cache_ts": boards_cache_ts,
        "strong_boards": strong_boards,
        "concept": concept,
        "zt": zt,
        "flow": flow,
        "etf": etf,
        "margin": margin,
        "limit_ladder": ladder,
        "phase2": p2,
        "factor_model": factor_meta,
        "sentiment": sentiment,
        "strong_stocks": [],
    }
    if with_stocks:
        inflow, gainers = [], []
        stocks_source = "eastmoney"
        try:
            for pn in (1, 2):
                inflow.extend(fetch_stock_rank("f62", 100, pn))
        except Exception as e:
            if pn == 1:
                print(f"[warn] 主力净流入榜获取失败: {e}", file=sys.stderr)
        try:
            for pn in (1, 2):
                gainers.extend(fetch_stock_rank("f3", 100, pn))
        except Exception as e:
            if pn == 1:
                print(f"[warn] 涨幅榜获取失败: {e}", file=sys.stderr)
        if not inflow and not gainers:
            try:
                inflow, gainers = fetch_stocks_sina()
                stocks_source = "sina"
                print(f"[warn] 东财个股榜不可用，改用新浪备用源（资金流{len(inflow)}只/涨幅{len(gainers)}只）", file=sys.stderr)
            except Exception as e:
                print(f"[warn] 新浪备用源也失败: {e}", file=sys.stderr)
        snapshot["stocks_source"] = stocks_source
        ranks = {}
        try:
            ranks = fetch_universe_ranks()
        except Exception as e:
            print(f"[warn] 活跃股池分位获取失败: {e}", file=sys.stderr)
        snapshot["universe_pool"] = next(iter(ranks.values()))["pool"] if ranks else 0
        merged = {}
        for s in inflow + gainers:
            s = dict(s)
            ur = ranks.get(str(s.get("code")))
            if ur:
                s["universe_rank"] = ur
            merged[s["code"]] = s
        cands = list(merged.values())
        snapshot["all_inflow_top"] = [merged.get(x["code"], x) for x in inflow[:20]]
        snapshot["all_gainers_top"] = [merged.get(x["code"], x) for x in gainers[:20]]
        snapshot["strong_stocks"] = score_stocks(
            cands, strong_names, top3, topn=cfg.get("site_total_stocks", 10) + 4,
            sentiment=snapshot["sentiment"], factor_weights=active_fw, p2=p2,
        )
        # P0-③ 组合风控：总仓位 / 单票上限 / 同板块集中度 / 回撤连亏熔断（原地缩放 plan 并写 portfolio_state.json）
        try:
            import radar_risk
            guard = radar_risk.apply_portfolio_limits("cn", snapshot["strong_stocks"], cfg)
            snapshot["portfolio_guard"] = guard
        except Exception as e:
            print(f"[warn] A股组合风控计算失败(不影响主流程): {e}", file=sys.stderr)
        # P1-⑤ 数据治理：每日记录股票池快照（含 ST/停牌/行情源），同时供健康看板
        try:
            import radar_governance
            snapshot["governance"] = radar_governance.record_cn_universe(ranks, stocks_source, boards_cached)
        except Exception as e:
            print(f"[warn] A股股票池快照记录失败: {e}", file=sys.stderr)
        # 阶段1/5：信号归因日志、前瞻结果更新、冠军-挑战者对比与漂移/回退展示
        try:
            import radar_attrib
            price_map = {}
            for s in cands:
                try:
                    if s.get("price"):
                        price_map[str(s["code"]).zfill(6)] = float(s["price"])
                except Exception:
                    pass
            for s in snapshot["strong_stocks"]:
                try:
                    price_map[str(s["code"]).zfill(6)] = float(s["price"])
                except Exception:
                    pass
            radar_attrib.update_outcomes("cn", price_map)
            snapshot["closed_alerts"] = radar_attrib.pop_closed_alerts("cn", mark=False)
            log_recs = []
            for s in snapshot["strong_stocks"]:
                plan_s = s.get("plan") or {}
                dir_txt = str(plan_s.get("direction") or "")
                if not any(k in dir_txt for k in ("低吸", "持有")):
                    continue
                ml_s = s.get("ml") or {}
                log_recs.append({
                    "symbol": str(s["code"]).zfill(6), "name": s.get("name", ""), "price": s["price"],
                    "direction": 1, "date": today_str, "entry": plan_s.get("entry"), "stop": plan_s.get("stop"),
                    "tp1": plan_s.get("tp1"), "tp2": plan_s.get("tp2"), "score": s.get("score"),
                    "rule_score": s.get("rule_score"), "confidence": s.get("confidence"),
                    "ml_prob": ml_s.get("prob") if ml_s.get("applied") else None,
                    "meta_prob": ml_s.get("win_prob") if ml_s.get("applied") else None,
                    "level": s.get("level"), "regime": (s.get("market_regime") or {}).get("label", ""),
                    "sector": s.get("industry", ""), "tags": s.get("tags", []), "cost_pct": 0.22,
                    "max_hold_days": 3, "horizon": plan_s.get("horizon", "1~3个交易日（T+1）"),
                    "model_version": "cn_model_v3" if ml_s.get("applied") else "rule",
                    "is_candidate": True,
                })
            if log_recs:
                radar_attrib.log_records("cn", log_recs, meta={"source": "cnradar.collect_snapshot"})
            att_rep = radar_attrib.build_report("cn")
            try:
                (radar_attrib.report_path("cn")).write_text(radar_attrib.render_md(att_rep, "cn"), encoding="utf-8")
            except Exception:
                pass
            snapshot["attribution"] = {
                "total": att_rep.get("total", 0), "closed": att_rep.get("closed", 0),
                "overall": att_rep.get("overall"), "by_level": att_rep.get("by_level"),
                "by_regime": att_rep.get("by_regime"), "champion_challenger": att_rep.get("champion_challenger"),
                "rollback": att_rep.get("rollback"), "drift": att_rep.get("drift"),
                "updated_at": att_rep.get("updated_at"),
            }
        except Exception as e:
            print(f"[warn] A股归因记录/报告更新失败: {e}", file=sys.stderr)
        # 模型/状态摘要（供看板与钉钉展示）
        try:
            mlm = load_cn_ml_meta()
            snapshot["ml"] = {
                "active": bool(mlm.get("active")), "reason": mlm.get("reason"), "ts": mlm.get("ts"),
                "model_type": mlm.get("model_type"), "blend": mlm.get("blend"),
                "metrics": mlm.get("metrics"), "selected_metrics": mlm.get("selected_metrics"),
                "state_filter": mlm.get("state_filter"),
                "market_regime": mlm.get("market_regime"),
                "drift": mlm.get("drift"), "rollback": mlm.get("rollback"),
                "regime_selected": mlm.get("regime_selected"),
                "folds": mlm.get("folds"), "universe": mlm.get("universe"),
                "predictions_count": len(mlm.get("predictions") or {}),
            }
            snapshot["market_regime"] = mlm.get("market_regime") or radar_alpha.classify_cn_regime({})
        except Exception as e:
            print(f"[warn] A股模型摘要写入快照失败: {e}", file=sys.stderr)
        # 记录因子面板，供每日滚动 IC 估算
        try:
            record_factor_panel(snapshot)
        except Exception as e:
            print(f"[warn] 因子面板记录失败: {e}", file=sys.stderr)
    try:
        import radar_health
        deg_parts = []
        if snapshot.get("boards_cached"):
            deg_parts.append("板块使用缓存")
        if snapshot.get("stocks_source") == "sina":
            deg_parts.append("个股榜使用新浪备用源")
        if not (snapshot.get("flow") or {}).get("ok"):
            deg_parts.append("大盘资金流缺失")
        radar_health.record_health(
            "cn", status="ok" if not deg_parts else "degraded", failures=0,
            count=len(snapshot.get("strong_stocks") or []), degraded=bool(deg_parts),
            note="；".join(deg_parts),
            extra={"sources": ["东方财富指数/板块", snapshot.get("stocks_source", "-"),
                               "ETF" if (snapshot.get("etf") or {}).get("ok") else "ETF降级",
                               "融资" if (snapshot.get("margin") or {}).get("ok") else "融资降级"],
                   "board_cache_ts": snapshot.get("boards_cache_ts"),
                   "guard_total_pct": (snapshot.get("portfolio_guard") or {}).get("total_position_pct")},
        )
    except Exception as e:
        print(f"[warn] 健康状态记录失败: {e}", file=sys.stderr)
    return snapshot


def is_trade_day(cfg):
    """判断今天是否 A 股交易日：优先看上证日线最后一根日期；拿不到时用涨停池的 qdate；再不行按工作日兜底"""
    today = now_cn().strftime("%Y-%m-%d")
    try:
        kl = fetch_kline("1.000001", lmt=5)
        if kl and kl[-1]["date"] == today:
            return True
    except Exception:
        pass
    try:
        d = now_cn().strftime("%Y%m%d")
        j = _get_json(
            "https://push2ex.eastmoney.com/getTopicZTPool",
            {"ut": "7eea3edcaed734bea9cbfc24409ed989", "dpt": "wz.ztzt", "Pageindex": 0, "pagesize": 1, "sort": "fbt:asc", "date": d},
            timeout=12,
        )
        data = j.get("data") or {}
        qd = str(data.get("qdate") or "")
        if qd:
            return qd == d
    except Exception:
        pass
    return now_cn().weekday() < 5


def in_trading_hours(now=None):
    now = now or now_cn()
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return (9 * 60 + 30 <= hm <= 11 * 60 + 30) or (13 * 60 <= hm <= 15 * 60)


# ----------------------------------------------------------------------------
# 推送
# ----------------------------------------------------------------------------
def push_dingtalk(cfg, title, markdown, dry=False):
    """复用 radar.send_dingtalk"""
    return send_dingtalk(cfg, title, markdown, dry=dry)


def _fmt_yi(x):
    return f"{x/1e8:+.2f}亿"


def _cn_price_map(snap):
    m = {}
    for s in (snap.get("strong_stocks") or []) + (snap.get("all_inflow_top") or []) + (snap.get("all_gainers_top") or []):
        code = s.get("code")
        px = s.get("price")
        if code and px:
            m[str(code)] = float(px)
    return m


def _enrich_cn_prices(hist, price_map, limit=6):
    """给不在当日快照里的到期/待评估信号补最新价，控制请求数量避免东财限频。"""
    pending = []
    for s in hist.get("signals", []):
        if s.get("market") != "cn" or not s.get("secid"):
            continue
        if s.get("symbol") in price_map:
            continue
        checks = s.get("checks") or {}
        if any(not cp.get("done") for cp in checks.values()):
            pending.append(s)
    for s in pending[:limit]:
        try:
            kl = fetch_kline(s["secid"], lmt=5)
            if kl and kl[-1].get("close"):
                price_map[s["symbol"]] = float(kl[-1]["close"])
        except Exception:
            pass
    return price_map


def _cn_event(key, text, category, grade="P2", symbol=None, name=None, secid=None, price=None,
              score=50.0, confidence=55.0, direction=1, tags=None, trackable=True):
    return {
        "key": key,
        "text": text,
        "category": category,
        "grade": grade,
        "symbol": symbol,
        "name": name or symbol,
        "secid": secid,
        "price": price,
        "score": score,
        "confidence": confidence,
        "direction": direction,
        "tags": tags or [],
        "trackable": trackable and bool(symbol) and bool(price),
    }


def _board_leader(snap, name):
    for pool in (snap.get("strong_stocks") or [], snap.get("all_inflow_top") or [], snap.get("all_gainers_top") or []):
        for x in pool:
            if x.get("industry") == name and x.get("name"):
                return f"{x['name']}({x['code']})"
    return "—"


def _opp_ok(s, snap, min_score):
    """机会池基础门槛：上涨但未涨停/未追高、主力净流入为正、评分达标、站上MA20、有计划。"""
    if not isinstance(s, dict) or s.get("trade_blocked") or not s.get("plan"):
        return False
    lim = limit_pct(s["code"])
    if s.get("chg", 0) <= 0 or s.get("chg", 0) >= lim - 0.3 or s.get("chg", 0) >= 9.5:
        return False
    if float(s.get("main_net", 0) or 0) <= 0 or float(s.get("score", 0) or 0) < min_score:
        return False
    t = s.get("tech") or {}
    if t.get("ok") and float(s.get("price", 0) or 0) < float(t.get("ma20", 0) or 0):
        return False
    if not t.get("ok") and float((s.get("factor_scores") or {}).get("technical", 0) or 0) < 20:
        return False
    return True


def _opp_sort_key(s):
    ml = s.get("ml") or {}
    mlp = float(ml.get("prob", 0) or 0) if ml.get("active") else 0.0
    return (float(s.get("score", 0) or 0), float(s.get("confidence", 0) or 0), mlp)


def rank_opportunities(snap, topn=3):
    """严格机会：不追涨停/追高，要求资金为正、技术面在 MA20 上方且评分达标。"""
    min_score = 58.0 if snap.get("stocks_source") == "sina" else 65.0
    out = [s for s in (snap.get("strong_stocks") or []) if _opp_ok(s, snap, min_score)]
    out.sort(key=_opp_sort_key, reverse=True)
    return out[:topn]


def rank_cn_opportunities(snap, ncfg=None):
    """页面/资金雷达展示用机会池：严格机会优先；不足展示上限时，用备选观察前 N 只补位并标记。"""
    ncfg = ncfg or cn_notify_cfg({})
    limit = max(1, int(ncfg.get("digest_top_stocks", 10)))
    backup_max = max(0, int(ncfg.get("opportunity_backup_max", 2)))
    strict_min = 58.0 if snap.get("stocks_source") == "sina" else 65.0
    backup_min = float(ncfg.get("opportunity_backup_min_score", 58.0))
    # 备用源本身已把严格门槛降到 58，此时备选门槛再下探 6 分，保证备选池有意义
    if backup_min >= strict_min:
        backup_min = max(45.0, strict_min - 6.0)
    stocks = [s for s in (snap.get("strong_stocks") or []) if isinstance(s, dict)]
    strict = sorted([s for s in stocks if _opp_ok(s, snap, strict_min)], key=_opp_sort_key, reverse=True)
    picked = []
    picked_codes = set()
    for s in strict[:limit]:
        d = dict(s)
        d["is_backup"] = False
        d["opp_label"] = "严格机会"
        picked.append(d)
        picked_codes.add(s.get("code"))
    if len(picked) < limit and backup_max > 0:
        slots = min(backup_max, limit - len(picked))
        backup = sorted(
            [s for s in stocks if s.get("code") not in picked_codes and _opp_ok(s, snap, backup_min)],
            key=_opp_sort_key, reverse=True,
        )
        for s in backup[:slots]:
            d = dict(s)
            d["is_backup"] = True
            d["opp_label"] = "备选观察个股"
            picked.append(d)
            picked_codes.add(s.get("code"))
    return picked


def eligible_p1(s, snap, ncfg):
    """P1 机会卡硬门槛：资金、板块、技术、不追高多重共振。"""
    if not s or s.get("trade_blocked") or not s.get("plan"):
        return False
    fs = s.get("factor_scores") or {}
    t = s.get("tech") or {}
    lim = limit_pct(s["code"])
    top3 = [b["name"] for b in (snap.get("strong_boards") or [])[:3]]
    news = s.get("news") or {}
    if "ST" in str(s.get("name", "")).upper() or "退" in str(s.get("name", "")):
        return False
    if (s.get("market_regime") or {}).get("code") != "risk_on":
        return False
    if s.get("level") != "P1":
        return False
    if float(s.get("score", 0)) < float(ncfg.get("p1_min_score", 82)):
        return False
    if float(s.get("confidence", 0)) < float(ncfg.get("p1_min_confidence", 75)):
        return False
    if float(s.get("main_net", 0)) <= 0 or float(s.get("main_pct", 0)) < float(ncfg.get("p1_min_main_pct", 8)):
        return False
    if float(s.get("chg", 0)) >= min(float(ncfg.get("p1_max_chg", 7.0)), lim - 0.3):
        return False
    if s.get("industry") not in top3:
        return False
    if not t.get("ok") or float(s.get("price", 0)) < float(t.get("ma20", 0)):
        return False
    if not (50 <= float(t.get("rsi", 50)) <= 80):
        return False
    if float(news.get("score", 50)) <= 38:
        return False
    if fs.get("capital", 0) < 60:
        return False
    ml = s.get("ml") or {}
    if ml.get("active") and float(ml.get("prob", 0.5)) < float(ncfg.get("p1_min_ml_prob", 0.55)):
        return False
    return True


def build_p1_card(s, snap):
    plan = s.get("plan") or {}
    fs = s.get("factor_scores") or {}
    fs_txt = " / ".join(f"{CN_FACTOR_NAMES[k]} {fs.get(k, 0):.0f}" for k in CN_FACTOR_KEYS)
    t = s.get("tech") or {}
    news = s.get("news") or {}
    top_boards = [b["name"] for b in (snap.get("strong_boards") or [])[:5]]
    ind = s.get("industry") or "—"
    board_rank = f"主线Top{top_boards.index(ind)+1}" if ind in top_boards else "非主线"
    news_txt = f"{news.get('score', 50):.0f}（{news.get('label', '中性')}）"
    if news.get("items"):
        news_txt += f" · {news['items'][0].get('title', '')[:24]}"
    ml = s.get("ml") or {}
    ml_card = ""
    if ml.get("applied") and ml.get("win_prob") is not None:
        ml_card = f"｜ML校准胜率 {float(ml.get('win_prob', 0))*100:.0f}%｜预期超额 {float(ml.get('expected_excess_pct', 0) or 0):+.2f}%"
    lines = [
        f"### 【P1 强机会】{s['name']}（{s['code']}）{ml_card}",
        f"> 评分 {s.get('score')}｜置信度 {s.get('confidence')}｜{ind}（{board_rank}）｜现价 {float(s.get('price', 0)):.2f}｜{((s.get('market_regime') or {}).get('label', '-'))}",
        f"**资金**：主力净流入 {_fmt_yi(s.get('main_net', 0))}（占比 {s.get('main_pct', 0):+.1f}%）｜量比 {float(s.get('vol_ratio') or 0):.1f}｜换手 {float(s.get('turnover') or 0):.1f}%",
        f"**因子**：{fs_txt}" + (f"｜ML分位 {float(ml.get('prob', 0))*100:.0f}%" if ml.get("applied") else ""),
        f"**技术**：RSI {t.get('rsi', '-')}｜20日涨幅 {t.get('chg20', '-')}%｜ATR {t.get('atr', '-')}｜{'/'.join(s.get('tags', [])[:4]) or '—'}",
        f"**公告舆情**：{news_txt}" + (f"\n**公告AI摘要**：{news['ai_label']}｜{news['ai_summary']}" if news.get("ai_summary") else ""),
        f"**逻辑**：{'；'.join(s.get('reasons', [])[:3]) or '资金+板块+技术共振'}",
        f"**计划**：{plan.get('direction', '-')}｜入场 {plan.get('entry', '-')}｜ATR止损 {plan.get('stop', '-')}（-{float(plan.get('stop_distance_pct', 0) or 0):.1f}%）｜目标 {plan.get('tp1', '-')} / {plan.get('tp2', '-')}｜仓位 {plan.get('position', '-')}",
        f"**期望**：胜率 {float(plan.get('expected_win_prob', 0) or 0)*100:.0f}%（{plan.get('win_prob_source', '-')}）｜{float(plan.get('expected_value_r', 0) or 0):+.2f}R / 扣成本 {float(plan.get('expected_return_pct', 0) or 0):+.2f}%",
        f"**失效条件**：{s.get('invalidation', plan.get('invalidation', '-'))}",
        "仅模型信号，不构成投资建议",
    ]
    return "\n\n".join(lines)


def build_intraday_digest(snap, cfg):
    ncfg = cn_notify_cfg(cfg)
    s = snap["sentiment"]
    flow = snap.get("flow") or {}
    risk = cn_risk_assessment(snap)
    zt = snap.get("zt") or {}
    pb = int(ncfg.get("digest_top_boards", 3))
    ps = int(ncfg.get("digest_top_stocks", 10))
    head = f"### CryptoRadar·A股资金雷达 · {snap['ts'][5:16]}"
    if flow.get("ok"):
        flow_txt = (f"两市主力 **{flow['main']/1e8:+.1f}亿**（超大单 {flow['super']/1e8:+.1f}亿 / 大单 {flow['big']/1e8:+.1f}亿）")
    else:
        flow_txt = "两市主力：暂无（接口降级）"
    etf_yi = s.get("etf_net_yi")
    margin_yi = s.get("margin_net_yi")
    etf_txt = f"ETF样本 {etf_yi:+.1f}亿" if etf_yi is not None else "ETF：暂无"
    margin_txt = f"融资净买入 {margin_yi:+.1f}亿" if margin_yi is not None else "融资：暂无"
    if s.get("margin_chg_pct") is not None:
        margin_txt += f"（余额环比 {s['margin_chg_pct']:+.2f}%）"
    rg = snap.get("market_regime") or {}
    rg_txt = ""
    if rg:
        rg_txt = f"> 市场状态 **{rg.get('label', '震荡分化')}**（仓位系数 {rg.get('position_mult', 0.65)}）"
        if rg.get("notes"):
            rg_txt += "：" + str(rg["notes"][0])
    ml_snap = snap.get("ml") or {}
    ml_line = ""
    if ml_snap:
        mstate = "启用" if ml_snap.get("active") else "未启用(规则兜底)"
        ml_line = f"> 模型：{mstate}｜状态选模 {json.dumps(ml_snap.get('regime_selected') or {}, ensure_ascii=False)}"
        stm = ((ml_snap.get("state_filter") or {}).get("metrics") or {})
        if stm:
            ml_line += f"｜risk_on历史Top10超额 {float(stm.get('top10_excess', 0)):+.2f}%/次、胜率 {float(stm.get('top10_win', 0))*100:.0f}%"
    lines = [
        head,
        f"> 情绪 **{s['score']}**（{s['label']}）｜{flow_txt}",
        f"> {etf_txt}｜{margin_txt}｜风险 **{risk['level']}**｜建议仓位 {risk['max_position']}",
    ]
    if rg_txt:
        lines.append(rg_txt)
    if ml_line:
        lines.append(ml_line)
    lines += [
        "",
        f"**主线板块 Top{pb}（含3日资金延续性）**",
    ]
    for i, b in enumerate((snap.get("strong_boards") or [])[:pb], 1):
        ldr = _board_leader(snap, b["name"])
        days = int(b.get("flow_days_3d", 1) or 1)
        pos_days = int(b.get("flow_pos_days_3d", 1 if b.get("main_net", 0) > 0 else 0) or 0)
        net3 = b.get("main_net_3d", b.get("main_net", 0))
        lines.append(
            f"{i}. **{b['name']}**｜今日 {_fmt_yi(b['main_net'])}（占比 {b['main_pct']:+.1f}%）｜"
            f"近{days}日 {_fmt_yi(net3)}（{pos_days}/{days}日流入）｜龙头 {ldr}"
        )
    if not (snap.get("strong_boards") or []):
        lines.append("暂无板块数据")
    lines += ["", f"**个股机会 Top{ps}（严格机会优先，不足由备选观察补位，排除涨停/追高）**"]
    opps = rank_cn_opportunities(snap, ncfg)
    n_strict = sum(1 for x in opps if not x.get("is_backup"))
    n_backup = len(opps) - n_strict
    if opps:
        lines.append(f"> 严格机会 {n_strict} 只｜备选观察个股 {n_backup} 只" + ("（备选为放宽条件的补位标的，仅供参考）" if n_backup else ""))
    for i, x in enumerate(opps, 1):
        pl = x.get("plan") or {}
        fs = x.get("factor_scores") or {}
        fs_txt = "/".join(f"{CN_FACTOR_NAMES[k]}{fs.get(k, 0):.0f}" for k in CN_FACTOR_KEYS)
        ur = x.get("universe_rank") or {}
        ur_txt = ""
        if ur.get("amount_top_pct") is not None:
            ur_txt = f"｜活跃股成交额前 {ur['amount_top_pct']:.1f}%"
        if ur.get("chg_pct") is not None:
            ur_txt += f"｜涨幅超越 {ur['chg_pct']:.0f}% 活跃股"
        ml = x.get("ml") or {}
        ml_txt = ""
        if ml.get("active") and ml.get("applied"):
            ml_txt = f"｜ML分位 {float(ml.get('prob', 0))*100:.0f}%"
            if ml.get("win_prob") is not None:
                ml_txt += f" 校准胜率 {float(ml.get('win_prob', 0))*100:.0f}%"
            if ml.get("expected_excess_pct") is not None:
                ml_txt += f" 预期超额 {float(ml.get('expected_excess_pct', 0)):+.2f}%"
        elif ml.get("active"):
            ml_txt = "｜ML本轮未加权(状态防守)"
        news = x.get("news") or {}
        mark = "【备选观察个股】" if x.get("is_backup") else "【严格机会】"
        lines += [
            f"{i}. {mark}**{x['name']}（{x['code']}）**｜评分 {x.get('score')}｜置信度 {x.get('confidence')}｜{x.get('level_label', '-')}{ml_txt}",
            f"   因子：{fs_txt}{ur_txt}",
            f"   逻辑：{'；'.join(x.get('reasons', [])[:2]) or '资金+趋势综合居前'}｜风险：{'；'.join(x.get('risks', [])[:2]) or '—'}",
        ]
        if news.get("ai_summary"):
            lines.append(f"   公告AI：{news.get('ai_label', '中性')}｜{news['ai_summary']}")
        winp = float(pl.get("expected_win_prob", 0) or 0) * 100
        ev_r = float(pl.get("expected_value_r", 0) or 0)
        ev_pct = float(pl.get("expected_return_pct", 0) or 0)
        stop_pct = float(pl.get("stop_distance_pct", 0) or 0)
        src = pl.get("win_prob_source", "")
        lines += [
            f"   计划：{pl.get('direction', '-')}｜入场 {pl.get('entry', '-')}｜ATR止损 {pl.get('stop', '-')}（-{stop_pct:.1f}%）｜目标 {pl.get('tp1', '-')} / {pl.get('tp2', '-')}｜仓位 {pl.get('position', '-')}",
            f"   期望：胜率 {winp:.0f}%（{src}）｜{ev_r:+.2f}R / 扣成本预期 {ev_pct:+.2f}%｜失效：{x.get('invalidation', pl.get('invalidation', '-'))}",
        ]
    if not opps:
        lines.append("暂无符合“不追高”条件的严格机会，备选观察池也暂无合格标的，保持观察。")
    closed_alerts = snap.get("closed_alerts") or []
    if closed_alerts:
        lines += ["", "**持仓跟踪提醒（止盈/止损/到期）**"]
        for r in closed_alerts[:6]:
            rsn = {"stop": "止损离场", "tp1": "触及止盈1", "time": "到期平仓"}.get(str(r.get("exit_reason")), str(r.get("exit_reason") or "平仓"))
            net = float(r.get("outcome_net_pct") or 0)
            lines.append(
                f"- {rsn}：**{r.get('name') or r.get('symbol')}**｜入场 {r.get('entry')} → 退出 {r.get('exit_price')}"
                f"｜净收益 {net:+.2f}%｜平仓 {r.get('closed_at', '-')}"
            )
    deg = []
    if snap.get("boards_cached"):
        deg.append(f"板块使用缓存（{snap.get('boards_cache_ts') or '上次'}）")
    if snap.get("stocks_source") == "sina":
        deg.append("个股榜单使用新浪备用源")
    if not flow.get("ok"):
        deg.append("大盘资金流暂缺")
    if deg:
        lines.append("")
        lines.append("数据降级：" + "；".join(deg))
    lines += ["", "仅模型信号，不构成投资建议。策略：主线资金 + 个股共振，不追涨停。"]
    return "\n\n".join(lines)


def cmd_notify(cfg, args):
    now = now_cn()
    if not args.force and not in_trading_hours(now):
        print(f"[cn-notify] {now:%m-%d %H:%M} 非交易时段，跳过")
        return 0
    if not args.force and not is_trade_day(cfg):
        print(f"[cn-notify] {now:%m-%d %H:%M} 今日休市，跳过")
        return 0

    snap = collect_snapshot(cfg, board_pages=1)
    state_path = BASE / "reports" / "cn_state.json"
    state_path.parent.mkdir(exist_ok=True)
    prev = {}
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    same_day = prev.get("date") == snap["date"]
    p_idx = prev.get("indices", {}) if same_day else {}
    p_strong = set(prev.get("strong_boards", [])) if same_day else set()
    p_alerted = prev.get("alerted", {}) if same_day else {}
    p_score = prev.get("sentiment_score") if same_day else None
    p1 = phase1_cfg(cfg)
    cooldown = dict(prev.get("_cooldown") or {})
    hist_path = signal_history_file("cn")
    sig_hist = load_signal_history(hist_path)
    price_map = _cn_price_map(snap)
    _enrich_cn_prices(sig_hist, price_map)
    update_signal_history(sig_hist, "cn", price_map, now=now, max_records=p1["history_max"])

    rules = cfg["rules"]
    ncfg = cn_notify_cfg(cfg)
    sc = snap["sentiment"]["score"]
    risk = cn_risk_assessment(snap)
    cur_top = [b["name"] for b in snap["strong_boards"][: rules["strong_board_top"]]]
    inflow_top = snap.get("all_inflow_top", [])[: rules["stock_inflow_top"]]

    def _cooling(key, category="strong"):
        cd_min = float(ncfg.get("p1_cooldown_min", 120)) if category == "strong" else float(
            p1["cooldown_min"].get(category, p1["cooldown_min"].get("other", 30)))
        last = cooldown.get(key)
        if not last:
            return False
        try:
            last_dt = datetime.fromisoformat(last)
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=now.tzinfo)
            return (now - last_dt).total_seconds() / 60.0 < cd_min
        except Exception:
            return False

    # ---- 盘中资金雷达：每 30 分钟或资金/情绪/主线明显变化时发 1 条 ----
    last_digest = prev.get("last_digest_ts") if same_day else None
    digest_due = True
    if last_digest:
        try:
            last_dt = datetime.fromisoformat(last_digest)
            if last_dt.tzinfo is None:
                last_dt = last_dt.replace(tzinfo=now.tzinfo)
            digest_due = (now - last_dt).total_seconds() / 60.0 >= float(ncfg.get("digest_interval_min", 30))
        except Exception:
            digest_due = True
    if same_day and p_score is not None and abs(sc - p_score) >= rules["score_jump"]:
        digest_due = True
    if same_day and prev.get("risk_level") and prev.get("risk_level") != risk["level"]:
        digest_due = True
    if same_day and prev.get("top_boards") and prev.get("top_boards") != cur_top[:3]:
        digest_due = True
    if snap.get("closed_alerts"):
        digest_due = True

    # ---- P1 强机会卡：高门槛 + 冷却 + 每日上限 ----
    p1_daily = int(prev.get("p1_count") or 0) if same_day else 0
    p1_pick = None
    if p1_daily < int(ncfg.get("p1_daily_max", 4)):
        p1_pool = [
            s for s in (snap.get("strong_stocks") or [])
            if eligible_p1(s, snap, ncfg) and not _cooling(f"p1:{s['code']}", "strong")
        ]
        p1_pool.sort(key=lambda x: (float(x.get("score", 0)), float(x.get("confidence", 0))), reverse=True)
        if p1_pool:
            p1_pick = p1_pool[0]

    new_state = {
        "date": snap["date"],
        "ts": snap["ts"],
        "indices": {i["code"]: i["chg"] for i in snap["indices"]},
        "index_prices": {i["code"]: i.get("price", 0) for i in snap["indices"]},
        "sentiment_score": sc,
        "sentiment_label": snap["sentiment"]["label"],
        "etf_net_yi": snap["sentiment"].get("etf_net_yi"),
        "margin_net_yi": snap["sentiment"].get("margin_net_yi"),
        "strong_boards": cur_top,
        "top_boards": cur_top[:3],
        "risk_level": risk["level"],
        "inflow_top_codes": [s["code"] for s in inflow_top],
        "last_digest_ts": last_digest,
        "p1_count": p1_daily,
        "alerted": p_alerted,
        "_cooldown": cooldown,
    }

    # 第三阶段：对 P1 与观察池个股做公告标题 AI 摘要（当天缓存，失败不影响主流程）
    opp_pool = rank_cn_opportunities(snap, ncfg)
    ai_targets = ([p1_pick] if p1_pick else []) + opp_pool[:5]
    seen_ai = set()
    for s_ai in ai_targets:
        if not s_ai or s_ai.get("code") in seen_ai:
            continue
        seen_ai.add(s_ai.get("code"))
        try:
            ai_summarize_stock_news(s_ai, cfg)
        except Exception as e:
            print(f"[cn-notify] 公告AI摘要失败(不影响推送): {e}", file=sys.stderr)

    # 盘中巡检顺便刷新 A股看板，让手机上能看到最新资金面/机会卡/成绩单
    try:
        (BASE / "docs").mkdir(exist_ok=True)
        (BASE / "docs" / "ashare.html").write_text(build_site_html(dict(snap), None, None, cfg), encoding="utf-8")
    except Exception as e:
        print(f"[cn-notify] 看板刷新失败(不影响推送): {e}", file=sys.stderr)
    try:
        compute_and_save_stock_ic(cfg)
    except Exception as e:
        print(f"[cn-notify] 滚动IC计算失败(不影响推送): {e}", file=sys.stderr)

    digest_text = build_intraday_digest(snap, cfg)
    p1_text = build_p1_card(p1_pick, snap) if p1_pick else ""

    if not args.dry_run:
        try:
            import radar_decisions
            decision_rows = []
            if p1_pick:
                decision_rows.append({
                    "symbol": p1_pick.get("code"), "name": p1_pick.get("name"),
                    "decision": "进入推送队列", "reason": "P1强机会门槛、流动性、主线与冷却检查均通过",
                    "score": p1_pick.get("score"), "level": "P1", "pushed": True,
                })
            for s in (snap.get("strong_stocks") or [])[:30]:
                if s.get("trade_blocked"):
                    decision_rows.append({
                        "symbol": s.get("code"), "name": s.get("name"), "decision": "风控拦截",
                        "reason": "组合仓位/日内亏损/个股风控限制，不进入交易信号",
                        "score": s.get("score"), "level": s.get("level"), "pushed": False,
                    })
            if digest_due:
                decision_rows.append({
                    "symbol": "MARKET", "name": "盘中资金雷达", "decision": "进入推送队列",
                    "reason": f"资金摘要到期/触发，候选 {len(opp_pool or [])} 只", "score": sc,
                    "level": snap.get("sentiment", {}).get("label"), "pushed": True,
                })
            for s in (opp_pool or [])[:10]:
                decision_rows.append({
                    "symbol": s.get("code"), "name": s.get("name"),
                    "decision": "雷达候选" if digest_due else "摘要冷却",
                    "reason": "进入资金雷达机会池" + ("" if digest_due else "；未到摘要推送间隔或缺少触发变化"),
                    "score": s.get("score"), "level": s.get("level"), "pushed": False,
                })
            if not p1_pick and not digest_due:
                decision_rows.append({
                    "symbol": "MARKET", "name": "盘中资金雷达", "decision": "摘要冷却",
                    "reason": f"距上次资金摘要不足 {ncfg.get('digest_interval_min', 30)} 分钟，且无重大情绪/主线变化",
                    "score": sc, "level": snap.get("sentiment", {}).get("label"), "pushed": False,
                })
            radar_decisions.record_round("cn", decision_rows)
        except Exception:
            pass

    if args.dry_run:
        print("[dry-run] 将发送钉钉消息：\n" + "-" * 60)
        if p1_text:
            print(p1_text)
            print("-" * 60)
        if digest_due:
            print(digest_text)
            print("-" * 60)
        print(f"[cn-notify] dry-run 完成：P1={'yes' if p1_pick else 'no'} digest={'yes' if digest_due else 'no'}")
        return 0

    pushed_any = False
    push_ok = True
    if p1_pick:
        ok, msg = push_dingtalk(cfg, f"CryptoRadar A股P1强机会 {p1_pick['name']} {snap['ts'][5:16]}", p1_text)
        print(f"[cn-notify] P1强机会 {p1_pick['name']}({p1_pick['code']}) 推送{'成功' if ok else '失败'}: {msg}")
        if ok:
            pushed_any = True
            key = f"p1:{p1_pick['code']}"
            new_state["alerted"][key] = snap["ts"]
            new_state["_cooldown"][key] = now.isoformat()
            new_state["p1_count"] = p1_daily + 1
            record_signal(
                sig_hist, "cn", p1_pick["code"], p1_pick["name"], 1, p1_pick["price"], p1_pick["score"],
                "P1", p1_pick["confidence"], (p1_pick.get("tags") or []) + ["P1强机会"], ts=now, secid=p1_pick["secid"],
                max_records=p1["history_max"],
                extra={"category": "strong", "reasons": p1_pick.get("reasons", [])[:3]},
            )
            _log(f"{snap['ts']} P1强机会 {p1_pick['name']}({p1_pick['code']}) push=ok")
        else:
            push_ok = False
            _log(f"{snap['ts']} P1强机会 {p1_pick['name']}({p1_pick['code']}) push=fail {msg}")

    if digest_due:
        ok, msg = push_dingtalk(cfg, f"CryptoRadar A股资金雷达 {snap['ts'][5:16]}", digest_text)
        print(f"[cn-notify] 资金雷达推送{'成功' if ok else '失败'}: {msg}")
        if ok:
            pushed_any = True
            new_state["last_digest_ts"] = snap["ts"]
            for opp in rank_cn_opportunities(snap, ncfg):
                record_signal(
                    sig_hist, "cn", opp["code"], opp["name"], 1, opp["price"], opp["score"],
                    opp.get("level", "P2"), opp.get("confidence", 50.0),
                    (opp.get("tags") or [])[:6] + ["资金雷达观察池"] + (["备选观察个股"] if opp.get("is_backup") else []),
                    ts=now, secid=opp.get("secid"),
                    max_records=p1["history_max"],
                    extra={"category": "digest", "reasons": opp.get("reasons", [])[:3]},
                )
            _log(f"{snap['ts']} 资金雷达 digest push=ok boards={','.join(cur_top[:3])}")
            if snap.get("closed_alerts"):
                try:
                    import radar_attrib as _ra
                    _ra.pop_closed_alerts("cn", mark=True)
                except Exception:
                    pass
        else:
            push_ok = False
            _log(f"{snap['ts']} 资金雷达 digest push=fail {msg}")

    try:
        state_path.write_text(json.dumps(new_state, ensure_ascii=False, indent=2), encoding="utf-8")
        save_signal_history(hist_path, sig_hist)
    except Exception as e:
        print(f"[cn-notify] 保存状态失败: {e}", file=sys.stderr)

    if not pushed_any:
        if not digest_due and not p1_pick:
            wait_min = int(ncfg.get("digest_interval_min", 30))
            msg = f"[cn-notify] {snap['ts'][11:16]} 巡检完成，未到 {wait_min} 分钟雷达间隔且无P1强机会，本轮不推送"
            print(msg)
            _log(msg)
        return 0 if push_ok else 1
    return 0 if push_ok else 1

def _log(msg):
    p = BASE / "reports" / "cn_notify.log"
    try:
        p.parent.mkdir(exist_ok=True)
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"[{now_cn():%Y-%m-%d %H:%M:%S}] {msg}\n")
    except Exception:
        pass


# ----------------------------------------------------------------------------
# 收盘总结 + 下一交易日预判
# ----------------------------------------------------------------------------
def build_forecast(snap):
    """规则化生成下一交易日预判（情景概率 + 关键点位 + 关注方向）"""
    s = snap["sentiment"]
    sc = s["score"]
    idx = {i["code"]: i for i in snap["indices"]}
    sh = idx.get("000001")
    cyb = idx.get("399006")
    # 上证关键位：MA10 / MA20 / 20日高
    key_levels = {}
    if sh:
        try:
            kl = fetch_kline("1.000001", lmt=40)
            closes = [k["close"] for k in kl]
            highs = [k["high"] for k in kl]
            lows = [k["low"] for k in kl]
            ma10 = sum(closes[-10:]) / min(10, len(closes))
            ma20 = sum(closes[-20:]) / min(20, len(closes))
            key_levels = {
                "support1": round(min(ma10, sh["price"] * 0.995), 2),
                "support2": round(ma20, 2),
                "resistance1": round(max(highs[-20:]), 2),
                "resistance2": round(max(highs[-20:]) * 1.02, 2),
                "ma10": round(ma10, 2),
                "ma20": round(ma20, 2),
            }
        except Exception:
            key_levels = {}
    # 情景概率（按情绪分映射，并做平滑）
    if sc >= 70:
        probs = {"偏多": 60, "震荡": 28, "偏空": 12}
    elif sc >= 55:
        probs = {"偏多": 45, "震荡": 40, "偏空": 15}
    elif sc >= 42:
        probs = {"偏多": 30, "震荡": 45, "偏空": 25}
    elif sc >= 30:
        probs = {"偏多": 20, "震荡": 40, "偏空": 40}
    else:
        probs = {"偏多": 12, "震荡": 30, "偏空": 58}
    # 连续强势板块 -> 持续性判断
    strong = snap["strong_boards"][:5]
    top_names = "、".join(b["name"] for b in strong[:3]) or "暂无"
    cyb_txt = f"创业板指 {cyb['chg']:+.2f}%（相对上证 {cyb['chg'] - sh['chg']:+.2f}pct）" if cyb and sh else ""
    flow_txt = f"两市主力净流入 {s['net_yi']:+.1f} 亿"
    # 结论
    if s["tone"] == "多":
        concl = "资金与情绪共振偏强，下一交易日大概率延续强势，但注意高位股分歧。"
        plan = "轻指数重个股：沿强势板块主线（{}）低吸回踩不破 MA5 的趋势股，不追高位加速板。".format(top_names)
    elif s["tone"] == "偏多":
        concl = "情绪偏暖但资金尚未全面流入，下一交易日偏震荡上行，结构行情为主。"
        plan = "只做主线（{}）里的龙头或前排，回踩 MA10 不破可低吸；避免跟风杂毛。".format(top_names)
    elif s["tone"] == "中性":
        concl = "多空力量均衡、板块分化，下一交易日大概率延续震荡轮动。"
        plan = "控制仓位、不追高：等待强势板块（{}）分歧后的低吸机会，跌破关键支撑则防守。".format(top_names)
    elif s["tone"] == "偏空":
        concl = "资金流出、赚钱效应偏弱，下一交易日偏弱震荡，反弹力度有限。"
        plan = "以防守为主：降低仓位，不接飞刀；只关注强势板块（{}）的逆势龙头，其余观望。".format(top_names)
    else:
        concl = "情绪与资金明显转弱，下一交易日继续调整概率大，防补跌。"
        plan = "以空仓/轻仓防守为主：等待缩量企稳与主力回流信号，不轻易抄底。"
    return {"probs": probs, "concl": concl, "plan": plan, "key_levels": key_levels, "strong": strong,
            "cyb_txt": cyb_txt, "flow_txt": flow_txt}


def build_close_markdown(snap, fc, review=None):
    s = snap["sentiment"]
    L = []
    L.append(f"# CryptoRadar · A股收盘总结与次日预判 · {snap['date']}")
    L.append("")
    L.append(f"- 生成时间：{snap['ts']}（北京时间）")
    L.append(f"- 数据源：东方财富公开行情（指数 / 板块资金 / 个股主力净流入 / 涨跌停池）")
    L.append("")
    L.append("## 一、大盘与情绪总览")
    L.append("")
    L.append("| 指数 | 收盘 | 涨跌幅 |")
    L.append("|---|---|---|")
    for i in snap["indices"]:
        L.append(f"| {i['name']} | {i['price']:.2f} | {i['chg']:+.2f}% |")
    L.append("")
    zt, dt = snap["zt"].get("zt"), snap["zt"].get("dt")
    L.append(f"- **市场情绪分：{s['score']} / 100 —— {s['label']}**（{', '.join(f'{k}{v}' for k, v in s['parts'].items())}）")
    L.append(f"- 涨停 {zt if zt is not None else '—'} 家 / 跌停 {dt if dt is not None else '—'} 家；个股上涨占比约 {s['up_breadth']*100:.0f}%")
    if snap["flow"].get("ok"):
        f = snap["flow"]
        L.append(
            f"- 两市主力净流入 **{f['main']/1e8:+.1f} 亿**（超大单 {f['super']/1e8:+.1f} 亿 / 大单 {f['big']/1e8:+.1f} 亿 / 中单 {f['mid']/1e8:+.1f} 亿 / 小单 {f['small']/1e8:+.1f} 亿）"
        )
    L.append("")
    L.append("## 二、大资金动向")
    L.append("")
    L.append("### 2.1 行业板块主力净流入 / 净流出 Top5")
    L.append("")
    by_in = sorted(snap["boards"], key=lambda x: -x["main_net"])
    L.append("| 方向 | 板块 | 涨跌幅 | 主力净流入 | 主力净占比 | 涨/跌家数 |")
    L.append("|---|---|---|---|---|---|")
    for b in by_in[:5]:
        L.append(f"| 流入 | {b['name']} | {b['chg']:+.2f}% | {b['main_net']/1e8:+.2f}亿 | {b['main_pct']:+.1f}% | {b['up']}/{b['down']} |")
    for b in by_in[-5:][::-1]:
        L.append(f"| 流出 | {b['name']} | {b['chg']:+.2f}% | {b['main_net']/1e8:+.2f}亿 | {b['main_pct']:+.1f}% | {b['up']}/{b['down']} |")
    L.append("")
    if snap.get("concept"):
        L.append("### 2.2 概念题材主力净流入 Top5")
        L.append("")
        L.append("| 概念 | 涨跌幅 | 主力净流入 | 主力净占比 |")
        L.append("|---|---|---|---|")
        for b in snap["concept"][:5]:
            if b["main_net"] > 0:
                L.append(f"| {b['name']} | {b['chg']:+.2f}% | {b['main_net']/1e8:+.2f}亿 | {b['main_pct']:+.1f}% |")
        L.append("")
    L.append("### 2.3 个股主力净流入 Top12（全市场）")
    L.append("")
    L.append("| 代码 | 名称 | 现价 | 涨跌幅 | 主力净流入 | 净占比 | 换手 | 所属行业 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for x in snap.get("all_inflow_top", [])[:12]:
        L.append(
            f"| {x['code']} | {x['name']} | {x['price']:.2f} | {x['chg']:+.2f}% | {x['main_net']/1e8:+.2f}亿 | {x['main_pct']:+.1f}% | {x['turnover']:.1f}% | {x['industry']} |"
        )
    L.append("")
    L.append("## 三、强势板块评估 Top8")
    L.append("")
    L.append("| 排名 | 板块 | 评分 | 涨跌幅 | 主力净流入 | 3日资金 | 主力净占比 | 涨/跌家数 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for i, b in enumerate(snap["strong_boards"][:8], 1):
        L.append(
            f"| {i} | {b['name']} | {b['score']} | {b['chg']:+.2f}% | {b['main_net']/1e8:+.2f}亿 | "
            f"{b.get('main_net_3d', b['main_net'])/1e8:+.2f}亿({b.get('flow_pos_days_3d', 0)}/{b.get('flow_days_3d', 1)}日) | "
            f"{b['main_pct']:+.1f}% | {b['up']}/{b['down']} |"
        )
    L.append("")
    L.append("## 四、强势个股 Top10")
    L.append("")
    L.append("| 排名 | 代码 | 名称 | 评分 | 等级 | 置信度 | ML动量强度 | 现价 | 涨跌幅 | 主力净流入 | 净占比 | 量比 | 行业 | 标签 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for i, x in enumerate(snap["strong_stocks"][:10], 1):
        mlx = x.get("ml") or {}
        ml_txt = f"{float(mlx.get('prob', 0))*100:.0f}%" if mlx.get("active") else "-"
        L.append(
            f"| {i} | {x['code']} | {x['name']} | {x['score']} | {x.get('level_label', '-')} | {x.get('confidence', '-')}({x.get('confidence_label', '-')}) | {ml_txt} | "
            f"{x['price']:.2f} | {x['chg']:+.2f}% | {x['main_net']/1e8:+.2f}亿 | {x['main_pct']:+.1f}% | {x['vol_ratio']:.1f} | {x['industry']} | {'/'.join(x['tags'][:3])} |"
        )
    L.append("")
    L.append("### 4.1 强势个股信号卡（Top5）")
    L.append("")
    for i, x in enumerate(snap["strong_stocks"][:5], 1):
        pl = x.get("plan") or {}
        L.append(f"**{i}. {x['name']}({x['code']})**｜{x.get('level_label', '-')}｜置信度 {x.get('confidence', '-')}（{x.get('confidence_label', '-')}）｜评分 {x['score']}")
        L.append(f"- 理由：{'；'.join(x.get('reasons', [])[:3]) or '-'}；风险：{'；'.join(x.get('risks', [])[:2]) or '-'}")
        if pl:
            L.append(
                f"- 计划：{pl.get('direction', '-')}｜参考入场 {pl.get('entry', '-')}｜止损 {pl.get('stop', '-')}｜目标 {pl.get('tp1', '-')} / {pl.get('tp2', '-')}｜仓位 {pl.get('position', '-')}｜周期 {pl.get('horizon', '-')}"
            )
            L.append(f"- 失效条件：{pl.get('invalidation', '-')}")
        L.append("")
    fm = snap.get("factor_model") or {}
    fw = fm.get("active_weights") or {}
    if fw:
        L.append("### 4.2 因子模型（滚动 IC 自适应）")
        L.append("")
        L.append(f"- 权重来源：{'滚动 IC 自适应' if fm.get('source') == 'rolling_ic' else '基础配置'}"
                 + (f"（样本对 {fm.get('pairs')} 组 / 样本 {fm.get('samples')} 条）" if fm.get("pairs") is not None else ""))
        L.append("- 当前权重：" + " / ".join(f"{CN_FACTOR_NAMES[k]} {fw.get(k, 0):.0f}%" for k in CN_FACTOR_KEYS if k in fw))
        if fm.get("factor_ic"):
            L.append("- 因子 IC（近窗口）：" + " / ".join(
                f"{CN_FACTOR_NAMES.get(k, k)} {float(v):+.3f}" for k, v in fm["factor_ic"].items() if v is not None))
        L.append("")
    mlm = load_cn_ml_meta()
    if mlm:
        tm = mlm.get("tech_model") or {}
        mt = tm.get("metrics") or {}
        L.append("### 4.3 A股动量龙头模型（T+1可交易口径 · 滚动验证）")
        L.append("")
        L.append(f"- 状态：{'启用（与规则评分融合，权重 {:.0f}%）'.format(float(mlm.get('blend', 0))*100) if mlm.get('active') else '未启用（' + str(mlm.get('reason', '-')) + '）'}")
        if mt:
            tex = mt.get('top10_excess', mt.get('top10_mean_ret', 0))
            twin = mt.get('top10_win', mt.get('accuracy', 0)) or 0
            gf = sum(1 for f in (tm.get('folds') or []) if f.get('top10_excess', -1) > 0)
            L.append(
                f"- 样本外（{mt.get('oos_dates', '-')} 个交易日，{tm.get('stocks', '-')} 只股票）："
                f"Top10 两日超额 {float(tex):+.2f}%/次，胜率 {float(twin)*100:.0f}%，{gf}/{len(tm.get('folds') or [])} 折为正；"
                f"口径为次日开盘买入（剔除涨停/停牌）→隔日收盘卖出，扣除成本前"
            )
        fi = tm.get("feature_importance") or {}
        if fi:
            L.append("- 特征重要性 Top6：" + " / ".join(f"{k} {float(v):.2f}" for k, v in sorted(fi.items(), key=lambda kv: -float(kv[1]))[:6]))
        L.append("- ML分为截面动量强度百分位（0~1，越高越偏动量龙头），不是确定性上涨概率；样本外通过才启用，未通过自动退回规则模型。")
        L.append("")
    L.append("## 五、下一交易日预判")
    L.append("")
    L.append(f"- **情绪面结论**：{fc['concl']}")
    probs = fc["probs"]
    L.append(f"- **情景概率（规则模型，非保证）**：偏多 {probs['偏多']}% ｜ 震荡 {probs['震荡']}% ｜ 偏空 {probs['偏空']}%")
    if fc["key_levels"] and snap["indices"]:
        kl = fc["key_levels"]
        sh = next((i for i in snap["indices"] if i["code"] == "000001"), None)
        if sh:
            L.append(
                f"- **上证关键位**：支撑 {kl['support1']:.0f}（MA10 {kl['ma10']:.0f}）/ {kl['support2']:.0f}（MA20），压力 {kl['resistance1']:.0f}（20日高）/ {kl['resistance2']:.0f}"
            )
    if fc["cyb_txt"]:
        L.append(f"- **结构**：{fc['cyb_txt']}；{fc['flow_txt']}")
    L.append(f"- **重点方向**：{ '、'.join(b['name'] for b in fc['strong'][:5]) }")
    L.append(f"- **操作思路（量化模板）**：{fc['plan']}")
    L.append("")
    rv = review or load_cn_llm_review(snap.get("date"))
    L.append("## 六、AI 机构复盘")
    L.append("")
    if rv.get("text"):
        L.append(f"> 生成时间 {rv.get('ts', '-')} · 来源：{'大模型' if rv.get('source') == 'llm' else '规则降级'}（本段由大模型基于上方量化数据生成，仅作研究参考）")
        L.append("")
        L.append(rv["text"])
    else:
        L.append("- 暂无 AI 复盘（收盘任务运行后自动生成）")
    L.append("")
    L.append("## 七、信号成绩单")
    L.append("")
    try:
        hist = load_signal_history(signal_history_file("cn"))
        summary = summarize_signal_history(hist, "cn")
        L.append(render_signal_summary_md(summary, "A股提醒信号成绩单").replace("### A股提醒信号成绩单", "").strip())
    except Exception:
        L.append("- 暂无成绩单数据")
    L.append("")
    L.append("---")
    L.append("")
    L.append("> ⚠️ 以上全部内容由公开行情数据自动计算与规则模板生成，仅用于学习研究，**不构成任何投资建议**。股市有风险，决策需独立判断。")
    L.append("")
    return "\n".join(L)


def _close_push_text(snap, fc):
    s = snap["sentiment"]
    flow = snap.get("flow") or {}
    risk = cn_risk_assessment(snap)
    ncfg = cn_notify_cfg({})
    etf_yi = s.get("etf_net_yi")
    margin_yi = s.get("margin_net_yi")
    etf_txt = f"ETF样本 {etf_yi:+.1f}亿" if etf_yi is not None else "ETF：暂无"
    margin_txt = f"融资净买入 {margin_yi:+.1f}亿" if margin_yi is not None else "融资：暂无"
    if s.get("margin_chg_pct") is not None:
        margin_txt += f"（余额环比 {s['margin_chg_pct']:+.2f}%）"
    if flow.get("ok"):
        flow_txt = (f"两市主力 **{flow['main']/1e8:+.1f}亿**（超大单 {flow['super']/1e8:+.1f}亿 / "
                    f"大单 {flow['big']/1e8:+.1f}亿）")
    else:
        flow_txt = "两市主力：暂无（接口降级）"
    lines = [
        f"### CryptoRadar·A股收盘复盘 · {snap['date']}",
        f"> 情绪 **{s['score']}**（{s['label']}）｜风险 **{risk['level']}**｜建议仓位 {risk['max_position']}",
        f"> {flow_txt}",
        f"> {etf_txt}｜{margin_txt}",
        "",
        "**一、主线与轮动**",
    ]
    for i, b in enumerate((snap.get("strong_boards") or [])[:3], 1):
        days = int(b.get("flow_days_3d", 1) or 1)
        pos_days = int(b.get("flow_pos_days_3d", 1 if b.get("main_net", 0) > 0 else 0) or 0)
        net3 = b.get("main_net_3d", b.get("main_net", 0))
        state = "持续主线" if pos_days >= max(2, days) else ("转强" if b.get("main_net", 0) > 0 else "分歧")
        lines.append(f"{i}. **{b['name']}**（{state}）｜今日 {_fmt_yi(b['main_net'])}｜近{days}日 {_fmt_yi(net3)}（{pos_days}/{days}日流入）")
    outflow = sorted(snap.get("boards") or [], key=lambda x: x.get("main_net", 0))[:3]
    if outflow and outflow[0].get("main_net", 0) < 0:
        lines.append("资金流出靠前：" + "、".join(f"{b['name']}({_fmt_yi(b['main_net'])})" for b in outflow))
    lines += ["", "**二、明日观察池（排除涨停/追高）**"]
    opps = rank_opportunities(snap, 3)
    for i, x in enumerate(opps, 1):
        pl = x.get("plan") or {}
        lines.append(
            f"{i}. {x['name']}({x['code']})｜评分 {x.get('score')}｜{x.get('level_label', '-')}｜"
            f"入场 {pl.get('entry', '-')}｜止损 {pl.get('stop', '-')}｜目标 {pl.get('tp1', '-')}/{pl.get('tp2', '-')}｜仓位 {pl.get('position', '-')}"
        )
    if not opps:
        lines.append("暂无符合条件的机会，保持观察。")
    lines += ["", f"**三、风险提醒**：{'；'.join(risk.get('notes') or ['暂无极端风险'])}", "", "**四、信号成绩单**"]
    try:
        summary = summarize_signal_history(load_signal_history(signal_history_file("cn")), "cn")
        lines.append(f"累计记录 {summary.get('total', 0)} 条")
        for label, st in (summary.get("horizons") or {}).items():
            if st.get("n"):
                lines.append(f"- {label}：{st['n']}条，胜率 {st['winrate']:.0f}%，均值 {st['avg_ret']:+.2f}%")
            else:
                lines.append(f"- {label}：暂无到期样本")
    except Exception:
        lines.append("暂无成绩单数据")
    probs = fc["probs"]
    lines += [
        "",
        f"**明日预判**：{fc['concl']}",
        f"**情景概率**：偏多 {probs['偏多']}%｜震荡 {probs['震荡']}%｜偏空 {probs['偏空']}%",
    ]
    if fc.get("key_levels"):
        kl = fc["key_levels"]
        lines.append(f"**上证关键位**：支撑 {kl['support1']:.0f} / {kl['support2']:.0f}，压力 {kl['resistance1']:.0f} / {kl['resistance2']:.0f}")
    lines.append(f"**操作思路**：{fc['plan']}")
    rv = load_cn_llm_review(snap.get("date"))
    if rv.get("text"):
        lines.append(f"**AI 机构复盘**（{'大模型' if rv.get('source') == 'llm' else '规则降级'}）：{rv['text']}")
    deg = []
    if snap.get("boards_cached"):
        deg.append("板块使用缓存")
    if snap.get("stocks_source") == "sina":
        deg.append("个股榜单使用新浪备用源")
    if deg:
        lines.append("数据降级：" + "；".join(deg))
    lines.append("")
    lines.append("完整报告见仓库 reports/cn-close.md；仅模型信号，不构成投资建议")
    return "\n\n".join(lines)

def cn_ai_cfg(cfg):
    ai = dict({
        "enabled": True, "base_url": "https://wap.ruizhixiong.com/v1",
        "model": "deepseek-v4.1-flash-1214", "api_key_env": "CRYPTO_RADAR_KEY",
        "timeout_sec": 90, "review_max_tokens": 2400,
    })
    u = (cfg or {}).get("ai")
    if isinstance(u, dict):
        ai.update(u)
    return ai


def _cn_news_ai_file():
    return BASE / "reports" / "cn_news_ai.json"


def _cn_llm_review_file():
    return BASE / "reports" / "cn_llm_review.json"


def ai_summarize_stock_news(stock, cfg):
    """对个股公告标题做 LLM 摘要（带当日缓存）；失败保持规则舆情，不影响主流程。"""
    import radar_ai

    news = stock.get("news") or {}
    items = news.get("items") or []
    if not items:
        return news
    code = str(stock.get("code") or "")
    date = now_cn().strftime("%Y-%m-%d")
    cache = _load_json_file(_cn_news_ai_file(), {})
    key = f"{date}:{code}"
    if key in cache:
        news.update({k: cache[key].get(k) for k in ("ai_summary", "ai_label", "ai_source") if cache[key].get(k) is not None})
        return news
    titles = []
    for it in items[:6]:
        t = str(it.get("title") or "").strip()
        d = str(it.get("date") or "")[:10]
        if t:
            titles.append(f"- {d} {t}")
    if not titles:
        return news
    prompt = (
        f"股票：{stock.get('name','')}（{code}）。以下是近 30 天公告标题（仅有标题，未读正文）：\n"
        + "\n".join(titles)
        + "\n\n请判断这些公告对股价的短期影响，严格输出两行：\n"
        "第一行：情绪：偏利好 或 中性 或 偏利空\n"
        "第二行：摘要：不超过 80 字，只概括最关键的 1-2 条，不要编造标题里没有的信息。"
    )
    text = radar_ai.llm_chat(cn_ai_cfg(cfg), "你是严谨的 A 股公告解读助手，只依据标题判断，不编造事实。", prompt, max_tokens=260, temperature=0.2)
    rec = {"ai_source": "rule", "ai_label": news.get("label", "中性"), "ai_summary": "", "ts": now_cn().strftime("%Y-%m-%d %H:%M:%S")}
    if text:
        label = "中性"
        if "偏利好" in text or "利好" in text and "偏利空" not in text:
            label = "偏利好"
        elif "偏利空" in text or "利空" in text and "偏利好" not in text:
            label = "偏利空"
        summary = text
        if "摘要：" in text:
            summary = text.split("摘要：", 1)[1].strip()
        summary = " ".join(summary.split())
        if summary:
            rec.update({"ai_source": "llm", "ai_label": label, "ai_summary": summary[:180]})
    cache[key] = rec
    # 只保留最近 300 条
    if len(cache) > 300:
        for k in sorted(cache)[:-300]:
            cache.pop(k, None)
    try:
        _save_json_file(_cn_news_ai_file(), cache)
    except Exception:
        pass
    news.update({k: rec[k] for k in ("ai_summary", "ai_label", "ai_source") if rec.get(k)})
    return news


def load_cn_llm_review(date=None):
    p = _cn_llm_review_file()
    if not p.exists():
        return {}
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
        if date and j.get("date") != date:
            return {}
        return j
    except Exception:
        return {}


def ai_cn_daily_review(snap, fc, cfg, force=False):
    """第三阶段：A股每日 AI 机构复盘（当天缓存，LLM 失败降级为规则摘要）。"""
    import radar_ai

    date = snap.get("date") or now_cn().strftime("%Y-%m-%d")
    cached = load_cn_llm_review(date)
    try:
        cached_hour = int(str(cached.get("ts", ""))[11:13] or 0)
    except Exception:
        cached_hour = 0
    # 只复用“收盘后（15 点以后）生成的大模型版本”，避免盘中测试/预览缓存被收盘任务误用
    if cached.get("text") and cached.get("source") == "llm" and cached_hour >= 15 and not force:
        return cached
    s = snap["sentiment"]
    flow = snap.get("flow") or {}
    risk = cn_risk_assessment(snap)
    ml = load_cn_ml_meta()
    tf = (ml.get("tech_model") or {}).get("metrics") or {}
    lines = [
        f"日期：{date}",
        "指数：" + "；".join(f"{i['name']} {i['price']:.2f}({i['chg']:+.2f}%)" for i in snap.get("indices") or []),
        f"情绪：{s.get('score')}（{s.get('label')}）；风险等级：{risk.get('level')}，建议仓位：{risk.get('max_position')}",
    ]
    if flow.get("ok"):
        lines.append(f"两市主力净流入 {flow['main']/1e8:+.1f}亿（超大单 {flow['super']/1e8:+.1f}亿 / 大单 {flow['big']/1e8:+.1f}亿）")
    else:
        lines.append("两市主力资金：接口降级暂无")
    if s.get("etf_net_yi") is not None:
        lines.append(f"ETF样本净流入 {s['etf_net_yi']:+.1f}亿")
    if s.get("margin_net_yi") is not None:
        lines.append(f"融资净买入 {s['margin_net_yi']:+.1f}亿（余额环比 {s.get('margin_chg_pct','-')}）")
    lines.append("强势板块 Top5：")
    for b in (snap.get("strong_boards") or [])[:5]:
        lines.append(f"- {b['name']} 涨跌{b['chg']:+.2f}% 主力{b['main_net']/1e8:+.1f}亿 近3日{b.get('main_net_3d', b['main_net'])/1e8:+.1f}亿({b.get('flow_pos_days_3d',0)}/{b.get('flow_days_3d',1)}日流入)")
    lines.append("个股观察池（不追高）：")
    for x in rank_opportunities(snap, 5):
        pl = x.get("plan") or {}
        mlx = x.get("ml") or {}
        ml_txt = f" ML动量强度{mlx.get('prob',0)*100:.0f}%" if mlx.get("active") else ""
        lines.append(f"- {x['name']}({x['code']}) 评分{x.get('score')} 置信{x.get('confidence')} 行业{x.get('industry')}{ml_txt} 计划:{pl.get('direction','-')} 止损{pl.get('stop','-')} 目标{pl.get('tp1','-')}")
    if not rank_opportunities(snap, 1):
        lines.append("- 暂无符合不追高条件的机会")
    lines.append(f"A股动量龙头模型：{'启用' if ml.get('active') else '未启用'}；{ml.get('reason','')}；样本外 Top10两日超额 {tf.get('top10_excess','-')}% / 胜率 {float(tf.get('top10_win',0) or 0)*100:.0f}%（T+1可交易口径，扣成本前）")
    probs = fc.get("probs") or {}
    lines.append(f"规则预判：{fc.get('concl','-')}；情景 偏多{probs.get('偏多','-')}%/震荡{probs.get('震荡','-')}%/偏空{probs.get('偏空','-')}%；操作思路：{fc.get('plan','-')}")
    deg = []
    if snap.get("boards_cached"):
        deg.append("板块使用缓存")
    if snap.get("stocks_source") == "sina":
        deg.append("个股榜单使用新浪备用源")
    if deg:
        lines.append("数据降级：" + "；".join(deg))
    prompt = (
        "你是严谨的 A 股机构复盘助手。以下数据由系统自动计算（单位为人民币、公开行情）：\n\n"
        + "\n".join(lines)
        + "\n\n请写一段面向普通投资者的每日收盘复盘，分三部分（总字数 320~450 字）：\n"
        "1) 资金与盘面：今天大资金在做什么、情绪和风险处于什么状态；\n"
        "2) 主线与机会：哪 1-2 条主线最值得跟踪，观察池个股的共同逻辑与关键触发/失效条件（不得编造数据）；\n"
        "3) 明日情景与纪律：偏多/震荡/偏空各自对应什么应对，强调仓位与止损。\n"
        "要求：中文、具体、不说空话；结尾写“以上由模型基于公开数据生成，不构成投资建议”。"
    )
    text = radar_ai.llm_chat(cn_ai_cfg(cfg), "你是严谨的 A 股量化复盘助手，只依据提供的数据说话，不承诺收益、不编造数据。", prompt, max_tokens=int(cn_ai_cfg(cfg).get("review_max_tokens", 2400)), temperature=0.3)
    if text:
        source = "llm"
        body = text
    else:
        source = "rule"
        body = f"{fc.get('concl','')} 情景概率：偏多{probs.get('偏多','-')}% / 震荡{probs.get('震荡','-')}% / 偏空{probs.get('偏空','-')}%。操作思路：{fc.get('plan','-')}。大模型接口暂不可用，已降级为规则复盘；以上不构成投资建议。"
    doc = {
        "date": date, "ts": now_cn().strftime("%Y-%m-%d %H:%M:%S"), "source": source, "text": body,
        "ml_active": bool(ml.get("active")), "ml_reason": ml.get("reason", ""),
    }
    _save_json_file(_cn_llm_review_file(), doc)
    md_lines = [f"# CryptoRadar A股每日 AI 机构复盘 · {date}", "", f"- 生成时间：{doc['ts']}（北京时间）", f"- 来源：{'大模型' if source == 'llm' else '规则降级'}", "", body, ""]
    (BASE / "reports" / "cn-daily-review.md").write_text("\n".join(md_lines), encoding="utf-8")
    return doc


def cmd_close(cfg, args):
    now = now_cn()
    if not args.force and now.hour < 15:
        print(f"[cn-close] {now:%m-%d %H:%M} 尚未收盘，跳过收盘总结")
        return 0
    if not args.force and not is_trade_day(cfg):
        print(f"[cn-close] {now:%m-%d %H:%M} 今日休市，跳过收盘总结")
        return 0
    snap = collect_snapshot(cfg)
    if not snap.get("strong_stocks"):
        raise RuntimeError("个股资金数据获取失败（东财接口可能临时限频），保留上次看板不变")
    try:
        compute_and_save_stock_ic(cfg)
    except Exception as e:
        print(f"[cn] 滚动IC计算失败: {e}", file=sys.stderr)
    try:
        # 收盘后用最新日K重训 LightGBM，让下一交易日的 ML 概率保持最新；失败沿用旧模型
        pass  # A股模型训练移至 16:15 research 工作流（全市场约5000只，避免收盘job超时）
    except Exception as e:
        print(f"[cn] 收盘 ML 重训失败(沿用旧模型): {e}", file=sys.stderr)
    fc = build_forecast(snap)
    p1 = phase1_cfg(cfg)
    hist_path = signal_history_file("cn")
    sig_hist = load_signal_history(hist_path)
    price_map = _cn_price_map(snap)
    _enrich_cn_prices(sig_hist, price_map)
    if update_signal_history(sig_hist, "cn", price_map, max_records=p1["history_max"]) or not hist_path.exists():
        save_signal_history(hist_path, sig_hist)
    review = ai_cn_daily_review(snap, fc, cfg, force=bool(getattr(args, "ai_review", False) or getattr(args, "force_ai", False)))
    md = build_close_markdown(snap, fc, review)
    reports = BASE / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "cn-close.md").write_text(md, encoding="utf-8")
    (reports / "cn-latest.md").write_text(md, encoding="utf-8")
    (BASE / "docs").mkdir(exist_ok=True)
    (BASE / "docs" / "ashare.html").write_text(build_site_html(snap, fc, review, cfg), encoding="utf-8")
    print(f"[cn-close] 已生成 reports/cn-close.md 与 docs/ashare.html")
    title = f"CryptoRadar A股收盘总结 {snap['date']}"
    text = _close_push_text(snap, fc)
    if args.dry_run:
        print("[dry-run] 收盘推送预览：\n" + "-" * 60)
        print(text)
        print("-" * 60)
        return 0
    ok, msg = push_dingtalk(cfg, title, text)
    print(f"[cn-close] 钉钉推送{'成功' if ok else '失败'}: {msg}")
    _log(f"{snap['ts']} 收盘总结 push={'ok' if ok else 'fail '+msg}")
    return 0 if ok else 1


def cmd_site(cfg, args):
    snap = collect_snapshot(cfg)
    if not snap.get("strong_stocks"):
        raise RuntimeError("个股资金数据获取失败（东财接口可能临时限频），保留上次看板不变")
    try:
        compute_and_save_stock_ic(cfg)
    except Exception as e:
        print(f"[cn] 滚动IC计算失败: {e}", file=sys.stderr)
    fc = build_forecast(snap)
    p1 = phase1_cfg(cfg)
    hist_path = signal_history_file("cn")
    sig_hist = load_signal_history(hist_path)
    price_map = _cn_price_map(snap)
    _enrich_cn_prices(sig_hist, price_map)
    if update_signal_history(sig_hist, "cn", price_map, max_records=p1["history_max"]) or not hist_path.exists():
        save_signal_history(hist_path, sig_hist)
    (BASE / "reports").mkdir(exist_ok=True)
    (BASE / "docs").mkdir(exist_ok=True)
    (BASE / "reports" / "cn-latest.md").write_text(build_close_markdown(snap, fc), encoding="utf-8")
    (BASE / "docs" / "ashare.html").write_text(build_site_html(snap, fc, None, cfg), encoding="utf-8")
    print(f"[cn-site] 已生成 docs/ashare.html")
    return 0


# ----------------------------------------------------------------------------
# 手机看板 HTML
# ----------------------------------------------------------------------------
def cn_risk_assessment(snap):
    """第二阶段 A股风险面板：情绪/涨跌停/主力资金/ETF/融资综合给出风险等级与仓位上限。"""
    s = snap.get("sentiment") or {}
    score = float(s.get("score", 50))
    zt = snap.get("zt") or {}
    zt_n, dt_n = zt.get("zt"), zt.get("dt")
    flow = snap.get("flow") or {}
    flow_yi = (flow.get("main", 0.0) / 1e8) if flow.get("ok") else None
    etf_yi = s.get("etf_net_yi")
    margin_yi = s.get("margin_net_yi")
    margin_chg = s.get("margin_chg_pct")
    pts, notes = 0, []
    if score < 55:
        pts += 1
        notes.append("情绪低于55，赚钱效应一般")
    if score < 42:
        pts += 1
        notes.append("情绪进入偏弱区")
    if zt_n is not None and dt_n is not None and dt_n > zt_n:
        pts += 1
        notes.append("跌停家数多于涨停")
    if flow_yi is not None and flow_yi < -200:
        pts += 1
        notes.append("两市主力净流出超200亿")
    if etf_yi is not None and etf_yi < -30:
        pts += 1
        notes.append("ETF样本净流出超30亿")
    if margin_yi is not None and margin_yi < -30:
        pts += 1
        notes.append("融资净卖出超30亿")
    if not notes:
        notes.append("暂未触发明显风险因子")
    lv = "高" if pts >= 3 else ("中" if pts >= 1 else "低")
    pos = {"高": "≤20%（防守）", "中": "30%~50%（均衡）", "低": "60%~80%（进攻）"}.get(lv, "-")
    return {"level": lv, "points": pts, "max_position": pos, "notes": notes,
            "flow_yi": flow_yi, "etf_yi": etf_yi, "margin_yi": margin_yi, "margin_chg_pct": margin_chg,
            "zt": zt_n, "dt": dt_n}


def build_site_html(snap, fc=None, review=None, cfg=None):
    from html import escape

    ncfg = cn_notify_cfg(cfg or {})
    opp_topn = max(1, int(ncfg.get("digest_top_stocks", 10) or 10))
    s = snap["sentiment"]
    tone_c = {"多": "#16c784", "偏多": "#3ddc97", "中性": "#9aa4b2", "偏空": "#ff9f6b", "空": "#ea3943"}.get(s["tone"], "#9aa4b2")
    summary = summarize_signal_history(load_signal_history(signal_history_file("cn")), "cn")
    history_html = signal_summary_html(summary, "📋 A股信号成绩单")
    risk = cn_risk_assessment(snap)
    risk_c = {"高": "#ea3943", "中": "#f0883e", "低": "#16c784"}.get(risk["level"], "#8b949e")
    p2 = snap.get("phase2") or cn_phase2_cfg({})
    sw = _normalize_cn_weights(s.get("weights") or p2.get("sentiment_weights"),
                               tuple((s.get("weights") or p2.get("sentiment_weights")).keys()))
    fw = _normalize_cn_weights((snap.get("factor_model") or {}).get("active_weights") or p2.get("factor_weights"), CN_FACTOR_KEYS)
    fm = snap.get("factor_model") or {}
    ic_txt = ""
    if fm.get("factor_ic"):
        ic_txt = "｜滚动IC：" + " ".join(f"{CN_FACTOR_NAMES.get(k, k)}{float(v):+.3f}" for k, v in fm["factor_ic"].items() if v is not None)
    mlm = snap.get("ml") or load_cn_ml_meta()
    rgm = snap.get("market_regime") or mlm.get("market_regime") or {}
    rg_html = ""
    if rgm:
        rg_html = (
            f'<br>市场状态模型：<b>{escape(str(rgm.get("label", "震荡分化")))}</b>'
            f'（评分 {rgm.get("score", "-")}，仓位系数 {rgm.get("position_mult", "-")}）'
            + ("：" + escape("；".join(rgm.get("notes") or [])) if rgm.get("notes") else "")
        )
    ml_status_html = ""
    if mlm:
        stm = ((mlm.get("state_filter") or {}).get("metrics") or {})
        evm = mlm.get("selected_metrics") or {}
        if mlm.get("active") and (stm or evm):
            ml_status_html = (
                f'<br>A股模型 v3（回归预期超额+元标签+分状态专家）：<b>启用</b>（与规则融合 {float(mlm.get("blend", 0))*100:.0f}%）'
                f'｜risk_on状态样本外 Top10净超额 {float(stm.get("top10_excess", 0)):+.2f}%/次 · 胜率 {float(stm.get("top10_win", 0))*100:.0f}%'
                f'｜全天 Top10超额 {float(evm.get("top10_excess", 0)):+.2f}% · 胜率 {float(evm.get("top10_win", 0))*100:.0f}%'
                f'｜状态选模 {escape(json.dumps(mlm.get("regime_selected") or {}, ensure_ascii=False))}'
            )
        else:
            ml_status_html = f'<br>A股模型 v3：未启用（{escape(str(mlm.get("reason", "-")))}）'
        dr = mlm.get("drift") or {}
        rb = mlm.get("rollback") or {}
        ml_status_html += (
            f'<br>漂移监控：等级 {escape(str(dr.get("level", "-")))}（max PSI {dr.get("max_psi", "-")} / 均值 {dr.get("mean_psi", "-")}）'
            f'｜自动回退：{"已触发 — " + escape(str(rb.get("reason", ""))) if rb.get("triggered") else "未触发"}'
            f'｜冠军-挑战者观察期见 reports/attribution-cn.md'
        )
        att = snap.get("attribution") or {}
        if att:
            ao = att.get("overall") or {}
            if ao.get("n"):
                ml_status_html += (
                    f'<br>前瞻信号归因：已平仓 {ao.get("n")} 条｜均值 {float(ao.get("avg_net_pct") or 0):+.2f}%'
                    f'｜胜率 {float(ao.get("win_rate") or 0):.1f}%'
                )
            else:
                ml_status_html += f'<br>前瞻信号归因：累计记录 {att.get("total", 0)} 条，暂无到期平仓样本'
    etf_txt = ("ETF样本净流入 {:+.1f}亿".format(risk["etf_yi"]) if risk.get("etf_yi") is not None else "ETF资金：暂无")
    margin_txt = ("融资净买入 {:+.1f}亿".format(risk["margin_yi"]) if risk.get("margin_yi") is not None else "融资：暂无")
    if risk.get("margin_chg_pct") is not None:
        margin_txt += "（余额环比 {:+.2f}%）".format(risk["margin_chg_pct"])
    _lp = (snap.get("sentiment") or {}).get("limit_promotion") or snap.get("limit_ladder") or {}
    lp_html = ""
    if _lp.get("ok"):
        lp_html = (f'<span class="tg">涨停晋级率 {_lp.get("promotion_rate")}%'
                   f'（昨 {_lp.get("prev_zt")} → 今 {_lp.get("latest_zt")}，晋级 {_lp.get("promoted")} 只）</span>')
    risk_html = (
        '<div class="panel"><h2>🛡️ 风险面板（第二阶段）</h2>'
        '<div class="tgs">'
        f'<span class="tg" style="color:{risk_c};border:1px solid {risk_c}">风险等级 {risk["level"]}｜建议仓位 {escape(risk["max_position"])}</span>'
        f'<span class="tg">情绪 {s["score"]}（{escape(s["label"])}）</span>'
        f'<span class="tg">涨停 {risk["zt"] if risk["zt"] is not None else "—"} / 跌停 {risk["dt"] if risk["dt"] is not None else "—"}</span>'
        f'<span class="tg">{escape(etf_txt)}</span>'
        f'<span class="tg">{escape(margin_txt)}</span>'
        + lp_html
        + '</div>'
        '<div class="sm" style="margin-top:6px">情绪因子权重：' + escape(" / ".join(f"{k} {v:.0f}" for k, v in sw.items()))
        + '<br>个股因子权重（{}）：资金 {:.0f}% / 动量 {:.0f}% / 量能 {:.0f}% / 板块 {:.0f}% / 技术 {:.0f}% / 公告舆情 {:.0f}%'.format(
            "滚动IC自适应" if fm.get("source") == "rolling_ic" else "基础权重",
            fw["capital"], fw["momentum"], fw["volume"], fw["sector"], fw["technical"], fw["news"])
        + ('<br>因子模型：{}'.format(escape(ic_txt.lstrip("｜"))) if ic_txt else "")
        + rg_html
        + ml_status_html
        + '</div>'
        f'<div class="sm" style="color:#ff9f6b;margin-top:5px">风险提示：{escape("；".join(risk["notes"]))}</div>'
        + (('<div class="sm" style="color:#ff9f6b;margin-top:4px">数据降级：'
            + ("板块使用缓存（" + escape(str(snap.get("boards_cache_ts") or "上次")) + "）" if snap.get("boards_cached") else "")
            + ("；" if snap.get("boards_cached") and snap.get("stocks_source") == "sina" else "")
            + ("个股榜单使用新浪备用源" if snap.get("stocks_source") == "sina" else "")
            + '</div>') if (snap.get("boards_cached") or snap.get("stocks_source") == "sina") else "")
        + '</div>'
    )

    idx_cards = []
    for i in snap["indices"]:
        c = "#ea3943" if i["chg"] >= 0 else "#16c784"  # A股习惯：红涨绿跌
        idx_cards.append(
            f'<div class="idx"><div class="n">{escape(i["name"])}</div><div class="p">{i["price"]:.2f}</div><div class="c" style="color:{c}">{i["chg"]:+.2f}%</div></div>'
        )

    board_rows = []
    for i, b in enumerate(snap["strong_boards"][:8], 1):
        c = "#ea3943" if b["chg"] >= 0 else "#16c784"
        board_rows.append(
            f'<div class="row"><div class="rk">{i}</div><div class="mid"><div class="nm">{escape(b["name"])}</div>'
            f'<div class="sm">主力 {b["main_net"]/1e8:+.1f}亿 · 占比 {b["main_pct"]:+.1f}% · 3日 {b.get("main_net_3d", b["main_net"])/1e8:+.1f}亿({b.get("flow_pos_days_3d", 0)}/{b.get("flow_days_3d", 1)}日流入) · {b["up"]}/{b["down"]}家</div></div>'
            f'<div class="right"><div style="color:{c};font-weight:700">{b["chg"]:+.2f}%</div><div class="sc">{b["score"]}分</div></div></div>'
        )

    opps = rank_cn_opportunities(snap, ncfg)
    n_strict = sum(1 for x in opps if not x.get("is_backup"))
    n_backup = len(opps) - n_strict
    opp_rows = []
    for i, x in enumerate(opps, 1):
        c = "#ea3943" if float(x.get("chg", 0) or 0) >= 0 else "#16c784"
        conf = x.get("confidence", 50)
        conf_lbl = x.get("confidence_label", confidence_label(conf))
        if x.get("is_backup"):
            tags = '<span class="tg" style="color:#f0883e;border:1px solid #f0883e;font-weight:700">备选观察个股</span>'
        else:
            tags = '<span class="tg" style="color:#58a6ff;border:1px solid #58a6ff">严格机会</span>'
        tags += f'<span class="tg">置信度 {conf}（{escape(conf_lbl)}）</span>'
        mlx = x.get("ml") or {}
        if mlx.get("active") and mlx.get("applied"):
            tags += f'<span class="tg" style="color:#58a6ff;border:1px solid #58a6ff">ML分位 {float(mlx.get("prob", 0))*100:.0f}%</span>'
            if mlx.get("win_prob") is not None:
                tags += f'<span class="tg" style="color:#58a6ff;border:1px solid #58a6ff">校准胜率 {float(mlx.get("win_prob", 0))*100:.0f}%</span>'
            if mlx.get("expected_excess_pct") is not None:
                tags += f'<span class="tg" style="color:#58a6ff;border:1px solid #58a6ff">预期超额 {float(mlx.get("expected_excess_pct", 0)):+.2f}%</span>'
        elif mlx.get("active"):
            tags += '<span class="tg">ML本轮未加权(状态防守)</span>'
        tags += "".join(f'<span class="tg">{escape(t)}</span>' for t in (x.get("tags") or [])[:3])
        fs = x.get("factor_scores") or {}
        fs_txt = ""
        if fs:
            fs_txt = (
                f'<div class="sm" style="margin-top:5px">因子：资金 {fs.get("capital", 0):.0f}｜动量 {fs.get("momentum", 0):.0f}｜'
                f'量能 {fs.get("volume", 0):.0f}｜板块 {fs.get("sector", 0):.0f}｜技术 {fs.get("technical", 0):.0f}｜公告 {fs.get("news", 50):.0f}</div>'
            )
        reason_txt = "；".join(str(r) for r in (x.get("reasons") or [])[:2]) or "资金+趋势综合居前"
        reason_line = f'<div class="sm" style="margin-top:5px">逻辑：{escape(reason_txt)}</div>'
        backup_line = (
            '<div class="sm" style="color:#f0883e;margin-top:4px">备选观察个股（补位）：上涨、未涨停、主力净流入为正、评分≥58、站上MA20；仅补足展示位，优先级低于严格机会</div>'
            if x.get("is_backup") else ""
        )
        pl = x.get("plan") or {}
        plan_line = ""
        if pl:
            win_txt = ""
            if pl.get("expected_win_prob") is not None:
                win_txt = (
                    f'｜胜率 {float(pl.get("expected_win_prob", 0))*100:.0f}%（{escape(str(pl.get("win_prob_source", "-")))}）'
                    f'｜期望 {float(pl.get("expected_value_r", 0) or 0):+.2f}R / 扣成本 {float(pl.get("expected_return_pct", 0) or 0):+.2f}%'
                )
            plan_line = (
                f'<div class="sm" style="margin-top:5px">计划：{escape(str(pl.get("direction", "-")))}｜入场 {escape(str(pl.get("entry", "-")))}｜'
                f'ATR止损 {escape(str(pl.get("stop", "-")))}（-{float(pl.get("stop_distance_pct", 0) or 0):.1f}%）｜目标 {escape(str(pl.get("tp1", "-")))}/{escape(str(pl.get("tp2", "-")))}｜仓位 {escape(str(pl.get("position", "-")))}{win_txt}</div>'
                f'<div class="sm" style="color:#ff9f6b">失效：{escape(str(x.get("invalidation", pl.get("invalidation", "-"))))}</div>'
            )
        opp_rows.append(
            f'<div class="card2"><div class="top"><div><b>{i}. {escape(str(x.get("name", "")))}</b> <span class="code">{escape(str(x.get("code", "")))}</span>'
            f'<div class="sm">{escape(str(x.get("industry", "—")))}｜主力 {float(x.get("main_net", 0) or 0)/1e8:+.2f}亿｜量比 {float(x.get("vol_ratio", 0) or 0):.1f}｜换手 {float(x.get("turnover", 0) or 0):.1f}%</div></div>'
            f'<div class="right"><div style="color:{c};font-weight:700;font-size:15px">{float(x.get("chg", 0) or 0):+.2f}%</div>'
            f'<div class="sm">{float(x.get("price", 0) or 0):.2f} · {x.get("score", 0)}分</div></div></div>'
            f'<div class="tgs">{tags}</div>{backup_line}{fs_txt}{reason_line}{plan_line}</div>'
        )
    opp_summary = (
        f'<div class="sm" style="margin-bottom:6px">严格机会 {n_strict} 只｜备选观察个股 {n_backup} 只'
        + ('（备选仅补位展示，条件低于严格机会）' if n_backup else '')
        + '</div>'
    )
    opp_html = (
        f'<div class="panel"><h2>🎯 个股机会 Top{opp_topn}（严格优先）</h2>'
        + opp_summary
        + (''.join(opp_rows) or '<div class="sm">暂无符合条件的机会，保持观察</div>')
        + '</div>'
    )

    stock_rows = []
    for i, x in enumerate(snap["strong_stocks"][:10], 1):
        c = "#ea3943" if x["chg"] >= 0 else "#16c784"
        lv = x.get("level", "P3")
        lv_c = {"P1": "#f0883e", "P2": "#58a6ff", "P3": "#8b949e"}.get(lv, "#8b949e")
        conf = x.get("confidence", 50)
        conf_lbl = x.get("confidence_label", confidence_label(conf))
        tags = f'<span class="tg" style="color:{lv_c};border:1px solid {lv_c}">{escape(x.get("level_label", level_label(lv)))}</span>'
        tags += f'<span class="tg">置信度 {conf}（{escape(conf_lbl)}）</span>'
        mlx = x.get("ml") or {}
        if mlx.get("active") and mlx.get("applied"):
            tags += f'<span class="tg" style="color:#58a6ff;border:1px solid #58a6ff">ML分位 {float(mlx.get("prob", 0))*100:.0f}%</span>'
            if mlx.get("win_prob") is not None:
                tags += f'<span class="tg" style="color:#58a6ff;border:1px solid #58a6ff">校准胜率 {float(mlx.get("win_prob", 0))*100:.0f}%</span>'
            if mlx.get("expected_excess_pct") is not None:
                tags += f'<span class="tg" style="color:#58a6ff;border:1px solid #58a6ff">预期超额 {float(mlx.get("expected_excess_pct", 0)):+.2f}%</span>'
        tags += "".join(f'<span class="tg">{escape(t)}</span>' for t in x["tags"][:4])
        fs = x.get("factor_scores") or {}
        factor_line = ""
        if fs:
            ur = x.get("universe_rank") or {}
            ur_txt = ""
            if ur.get("amount_top_pct") is not None:
                ur_txt = f'｜活跃股成交额前 {ur["amount_top_pct"]:.1f}%'
            news = x.get("news") or {}
            news_txt = f'｜公告舆情 {fs.get("news", 50):.0f}（{news.get("label", "中性")}）' if news.get("ok") else f'｜公告舆情 {fs.get("news", 50):.0f}'
            factor_line = (
                f'<div class="sm" style="margin-top:5px">因子：资金 {fs.get("capital", 0):.0f}｜动量 {fs.get("momentum", 0):.0f}｜'
                f'量能 {fs.get("volume", 0):.0f}｜板块 {fs.get("sector", 0):.0f}｜技术 {fs.get("technical", 0):.0f}'
                f'{news_txt}{ur_txt}</div>'
            )
            if news.get("items"):
                factor_line += f'<div class="sm">公告：{escape(str(news["items"][0].get("title", ""))[:48])}</div>'
            if news.get("ai_summary"):
                factor_line += f'<div class="sm" style="color:#c9d1d9">公告AI（{escape(str(news.get("ai_label", "中性")))}）：{escape(str(news["ai_summary"]))}</div>'
        pl = x.get("plan") or {}
        plan_line = ""
        if pl:
            win_txt = ""
            if pl.get("expected_win_prob") is not None:
                win_txt = (
                    f'｜胜率 {float(pl.get("expected_win_prob", 0))*100:.0f}%（{escape(str(pl.get("win_prob_source", "-")))}）'
                    f'｜期望 {float(pl.get("expected_value_r", 0) or 0):+.2f}R / 扣成本 {float(pl.get("expected_return_pct", 0) or 0):+.2f}%'
                )
            plan_line = (
                f'<div class="sm" style="margin-top:5px">计划：{escape(str(pl.get("direction", "-")))}｜入场 {escape(str(pl.get("entry", "-")))}｜'
                f'ATR止损 {escape(str(pl.get("stop", "-")))}（-{float(pl.get("stop_distance_pct", 0) or 0):.1f}%）｜目标 {escape(str(pl.get("tp1", "-")))}/{escape(str(pl.get("tp2", "-")))}｜仓位 {escape(str(pl.get("position", "-")))}{win_txt}</div>'
                f'<div class="sm" style="color:#ff9f6b">失效：{escape(str(x.get("invalidation", pl.get("invalidation", "-"))))}</div>'
            )
        why_line = (
            f'<div class="sm" style="margin-top:4px">为什么推：{escape("；".join(x.get("reasons", [])[:3]) or "-")}</div>'
            f'<div class="sm" style="color:#ff9f6b">风险：{escape("；".join(x.get("risks", [])[:3]) or "-")}</div>'
        )
        stock_rows.append(
            f'<div class="card2"><div class="top"><div><b>{escape(x["name"])}</b> <span class="code">{escape(x["code"])}</span>'
            f'<div class="sm">{escape(x["industry"])}｜主力 {x["main_net"]/1e8:+.2f}亿｜量比 {x["vol_ratio"]:.1f}｜换手 {x["turnover"]:.1f}%</div></div>'
            f'<div class="right"><div style="color:{c};font-weight:700;font-size:15px">{x["chg"]:+.2f}%</div>'
            f'<div class="sm">{x["price"]:.2f} · {x["score"]}分</div></div></div><div class="tgs">{tags}</div>{factor_line}{why_line}{plan_line}</div>'
        )

    flow = snap.get("flow", {})
    flow_html = ""
    if flow.get("ok"):
        flow_html = (
            f'<div class="flowline">两市主力 <b style="color:{"#ea3943" if flow["main"]>=0 else "#16c784"}">{flow["main"]/1e8:+.1f}亿</b>'
            f'　超大单 {flow["super"]/1e8:+.1f}亿　大单 {flow["big"]/1e8:+.1f}亿</div>'
        )
    fc_html = ""
    if fc:
        p = fc["probs"]
        fc_html = f"""
<div class="panel"><h2>📈 下一交易日预判（规则模型）</h2>
<p class="txt">{escape(fc['concl'])}</p>
<div class="probs"><div class="pb up">偏多 {p['偏多']}%</div><div class="pb mid">震荡 {p['震荡']}%</div><div class="pb dn">偏空 {p['偏空']}%</div></div>
<p class="txt sm2">关键位：{escape('支撑 ' + str(fc['key_levels'].get('support1','-')) + ' / ' + str(fc['key_levels'].get('support2','-')) + '，压力 ' + str(fc['key_levels'].get('resistance1','-')) if fc.get('key_levels') else '—')}</p>
<p class="txt sm2">操作思路：{escape(fc['plan'])}</p></div>"""
    else:
        fc_html = f"""
<div class="panel"><h2>📈 盘面判断</h2><p class="txt">{escape(fc['concl']) if fc else ''}</p></div>"""
    rv = review or load_cn_llm_review(snap.get("date"))
    review_html = ""
    if rv.get("text"):
        review_html = (
            '<div class="panel"><h2>🤖 AI 机构复盘</h2>'
            f'<div class="sm" style="margin-bottom:6px">生成 {escape(str(rv.get("ts", "-")))} · 来源：{"大模型" if rv.get("source") == "llm" else "规则降级（LLM暂不可用）"} · 仅基于上方公开数据生成，不构成投资建议</div>'
            f'<p class="txt" style="white-space:pre-wrap">{escape(str(rv["text"]))}</p></div>'
        )

    extra_cn_panels = ""
    try:
        import radar_risk as _rr, radar_health as _rh, radar_registry as _rg, radar_attrib as _ra, radar_governance as _gov, radar_decisions as _rd
        extra_cn_panels = (_rr.risk_panel_html("cn") + _rh.health_panel_html("cn")
                           + _ra.tracking_panel_html("cn") + _ra.manual_positions_panel_html("cn")
                           + _ra.history_panel_html("cn") + _rd.panel_html("cn") + _gov.governance_panel_html()
                           + _rg.registry_panel_html("cn"))
    except Exception as _e:
        print(f"[warn] A股看板风控/健康面板生成失败: {_e}", file=sys.stderr)

    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta http-equiv="refresh" content="180">
<title>CryptoRadar · A股盯盘看板</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#0d1117;color:#e6edf3;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;padding:14px 12px 30px;max-width:720px;margin:0 auto}}
h1{{font-size:18px;margin:0 0 4px}} h2{{font-size:15px;margin:0 0 10px}} .sub{{font-size:12px;color:#8b949e;margin-bottom:12px}}
.panel{{background:#161b22;border:1px solid #21262d;border-radius:12px;padding:12px 13px;margin-top:10px}}
.sent{{display:flex;align-items:center;gap:14px}} .big{{font-size:38px;font-weight:800;line-height:1}} .lbl{{font-size:15px;font-weight:700}}
.idxgrid{{display:grid;grid-template-columns:repeat(2,1fr);gap:8px;margin-top:10px}}@media(min-width:600px){{.idxgrid{{grid-template-columns:repeat(4,1fr)}}}}
.idx{{background:#0d1117;border-radius:9px;padding:8px 10px}} .idx .n{{font-size:12px;color:#8b949e}} .idx .p{{font-size:16px;font-weight:700}} .idx .c{{font-size:12px}}
.flowline{{font-size:12.5px;color:#c9d1d9;margin-top:9px}} .txt{{font-size:13px;line-height:1.7;margin:6px 0}} .sm2{{font-size:12px;color:#8b949e}}
.row{{display:flex;align-items:center;gap:10px;padding:7px 0;border-bottom:1px solid #21262d}} .row:last-child{{border-bottom:0}}
.rk{{width:20px;color:#8b949e;font-size:12px;text-align:center}} .mid{{flex:1;min-width:0}} .nm{{font-size:14px;font-weight:600}}
.sm{{font-size:11px;color:#8b949e;margin-top:2px}} .right{{text-align:right}} .sc{{font-size:11px;color:#8b949e}}
.card2{{background:#0d1117;border-radius:9px;padding:9px 10px;margin-bottom:8px}} .top{{display:flex;justify-content:space-between;gap:8px}}
.code{{font-size:11px;color:#8b949e}} .tgs{{margin-top:6px;display:flex;flex-wrap:wrap;gap:4px}}
.tg{{font-size:10.5px;background:#21262d;color:#c9d1d9;padding:1px 6px;border-radius:5px}}
.probs{{display:flex;gap:6px;margin:8px 0}} .pb{{flex:1;text-align:center;font-size:12px;padding:7px 0;border-radius:8px;font-weight:600}}
.up{{background:#3a1d1d;color:#ff8a80}} .mid{{background:#21262d;color:#c9d1d9}} .dn{{background:#163326;color:#4ade80}}
.foot{{font-size:11px;color:#6e7681;margin-top:12px;border-top:1px solid #21262d;padding-top:10px}}
.btns{{display:flex;gap:8px;margin:10px 0 4px;flex-wrap:wrap}}
.btn{{flex:1;min-width:130px;display:inline-flex;align-items:center;justify-content:center;gap:6px;padding:10px 12px;border-radius:10px;font-size:13px;font-weight:600;text-decoration:none;border:1px solid #30363d;background:#21262d;color:#e6edf3;cursor:pointer}}
.btn.primary{{background:#238636;border-color:#2ea043;color:#fff}}
.btn:active{{opacity:.75}}
.hint{{font-size:11.5px;color:#8b949e;margin:4px 0 2px;min-height:15px}}
{RUN_UI_CSS}
</style></head><body>
<h1>🇨🇳 CryptoRadar · A股盯盘看板</h1>
<div class="sub">更新于 {snap['ts']}（北京时间）· 数据源 东方财富（个股榜单不可用时自动切新浪备用）· 交易时段云端每 2 分钟巡检</div>
{run_ui_html('ashare', snap['ts'], cfg)}
{extra_cn_panels}

<div class="panel">
  <div class="sent"><div class="big" style="color:{tone_c}">{s['score']}</div>
  <div><div class="lbl" style="color:{tone_c}">{escape(s['label'])}</div>
  <div class="sm">情绪分 0~100 · 涨停 {snap['zt'].get('zt') if snap['zt'].get('zt') is not None else '—'} / 跌停 {snap['zt'].get('dt') if snap['zt'].get('dt') is not None else '—'} · 个股上涨占比 {s['up_breadth']*100:.0f}%</div>
  <div class="sm">大盘状态：{escape(s['label'])}；情绪偏弱时自动下调个股置信度，P1 强信号 / P2 预警关注 / P3 仅观察</div></div></div>
  <div class="idxgrid">{''.join(idx_cards)}</div>
  {flow_html}
</div>

{risk_html}

<div class="panel"><h2>💰 强势板块 Top8</h2>
{''.join(board_rows) or '<div class="sm">暂无数据</div>'}
</div>

{opp_html}

<div class="panel"><h2>🔥 强势个股 Top10</h2>
{''.join(stock_rows) or '<div class="sm">暂无数据</div>'}
</div>
{fc_html}
{review_html}
{history_html}
<div class="foot">⚠️ 以上分数、交易计划、预判与 AI 复盘均由公开行情数据自动计算/生成，仅用于学习研究，不构成任何投资建议。股市有风险，决策需独立判断。<br>模型：情绪分 = 指数/主力资金/涨停情绪/赚钱效应/成长/ETF资金/融资余额加权；个股 = 资金/动量/量能换手/主线板块/技术面/公告舆情 6 因子（支持滚动 IC 调权）+ LightGBM 日K价量模型（滚动训练、样本外通过才启用）；板块含近 3 日资金延续性；风险面板综合情绪、涨跌停、主力资金、ETF 与融资变化给出仓位上限参考；公告与每日复盘支持大模型摘要（失败自动降级规则）。<br>个股机会：严格机会优先，最多展示 Top10；严格机会不足时用备选观察个股补位（最多补 2 只，条件为上涨、未涨停、主力净流入为正、评分≥58、站上 MA20），并明确标注「备选观察个股」。</div>
</body></html>
"""


def _rank_list(vals):
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = avg
        i = j + 1
    return ranks


def _pearson(x, y):
    n = len(x)
    if n < 3:
        return 0.0
    mx, my = sum(x) / n, sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = sum((a - mx) ** 2 for a in x) ** 0.5
    dy = sum((b - my) ** 2 for b in y) ** 0.5
    return num / (dx * dy) if dx > 0 and dy > 0 else 0.0


def _spearman(x, y):
    pairs = [(a, b) for a, b in zip(x, y) if a is not None and b is not None]
    n = len(pairs)
    if n < 30:
        return 0.0, n
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    return _pearson(_rank_list(xs), _rank_list(ys)), n


def cmd_backtest(cfg, args):
    """第二阶段：A股指数日线因子 IC + 简单趋势择时回测（仅依赖东财日K）。"""
    p2 = cn_phase2_cfg(cfg)
    horizon = 5
    all_factors = {"trend": [[], []], "momentum": [[], []], "rsi": [[], []], "volume": [[], []]}
    per_index = []
    all_trades = []
    for ic in cfg["indices"]:
        try:
            kl = fetch_kline(ic["secid"], lmt=360)
        except Exception as e:
            print(f"[cn-backtest] {ic['name']} 日K获取失败: {e}", file=sys.stderr)
            continue
        if len(kl) < 120:
            continue
        closes = [r["close"] for r in kl]
        amounts = [r["amount"] for r in kl]
        rsis = []
        for idx in range(len(closes)):
            rsis.append(rsi(closes[: idx + 1], 14) if idx >= 14 else 50.0)
        factors = []
        fwds = []
        ma20s = []
        for i in range(len(kl)):
            c = closes[i]
            ma20 = sum(closes[max(0, i - 19): i + 1]) / min(20, i + 1)
            ma50 = sum(closes[max(0, i - 49): i + 1]) / min(50, i + 1)
            prev_ma20 = sum(closes[max(0, i - 24): i - 4]) / max(1, min(20, i - 4)) if i >= 25 else ma20
            trend = (40.0 if c > ma20 else 0.0) + (35.0 if ma20 > ma50 else 0.0) + (25.0 if ma20 > prev_ma20 else 0.0)
            mom20 = ((c / closes[i - 20] - 1) * 100.0) if i >= 20 and closes[i - 20] else 0.0
            momentum = _clip((mom20 + 5.0) / 15.0, 0, 1) * 100.0
            r = rsis[i]
            if r >= 75:
                rscore = 40.0
            elif r >= 55:
                rscore = 100.0
            elif r >= 45:
                rscore = 60.0
            elif r >= 30:
                rscore = 26.0
            else:
                rscore = 60.0
            if i >= 20:
                a5 = sum(amounts[i - 4: i + 1]) / 5.0
                a20 = sum(amounts[i - 19: i + 1]) / 20.0
                vol_score = _clip((a5 / a20 - 0.7) / 0.8, 0, 1) * 100.0 if a20 > 0 else 50.0
            else:
                vol_score = 50.0
            factors.append({"trend": trend, "momentum": momentum, "rsi": rscore, "volume": vol_score, "ma20": ma20})
            fwds.append(((closes[i + horizon] / c - 1) * 100.0) if i + horizon < len(kl) and c else None)
            ma20s.append(ma20)
        for i in range(60, len(kl) - horizon):
            for k in all_factors:
                all_factors[k][0].append(factors[i][k])
                all_factors[k][1].append(fwds[i])
        # 简单指数择时：综合分>=55 且收盘>MA20 做多，收盘<MA20 或综合分<40 离场
        pos = False
        entry_px = None
        eq = 1.0
        peak = 1.0
        mdd = 0.0
        trades = []
        for i in range(61, len(kl)):
            c = closes[i]
            prev_c = closes[i - 1]
            if pos:
                eq *= c / prev_c
                peak = max(peak, eq)
                mdd = min(mdd, eq - peak)
            score = 0.40 * factors[i]["trend"] + 0.30 * factors[i]["momentum"] + 0.30 * factors[i]["rsi"]
            if not pos and score >= 55 and c > ma20s[i]:
                pos = True
                entry_px = c
            elif pos and (c < ma20s[i] or score < 40):
                pos = False
                if entry_px:
                    trades.append((c / entry_px - 1) * 100.0)
                entry_px = None
        if pos and entry_px:
            trades.append((closes[-1] / entry_px - 1) * 100.0)
        all_trades.extend(trades)
        start_px = closes[61]
        end_px = closes[-1]
        bh = (end_px / start_px - 1) * 100.0
        strat = (eq - 1) * 100.0
        wr = (sum(1 for t in trades if t > 0) / len(trades) * 100.0) if trades else 0.0
        per_index.append({"name": ic["name"], "strategy_pct": round(strat, 2), "buy_hold_pct": round(bh, 2),
                          "max_dd_pct": round(mdd * 100.0, 2), "trades": len(trades), "winrate": round(wr, 1)})

    ic_result = {}
    for k, (xs, ys) in all_factors.items():
        icv, n = _spearman(xs, ys)
        ic_result[k] = {"ic": round(icv, 4), "samples": n}
    bt = {
        "indices": per_index,
        "trades": len(all_trades),
        "winrate": round((sum(1 for t in all_trades if t > 0) / len(all_trades) * 100.0) if all_trades else 0.0, 1),
        "avg_win_pct": round((sum(all_trades) / len(all_trades)) if all_trades else 0.0, 2),
    }
    report = {"ts": now_cn().strftime("%Y-%m-%d %H:%M"), "market": "cn", "horizon_days": horizon,
              "factor_ic": ic_result, "backtest": bt}
    save_factor_ic("cn", report)
    lines = [f"# CryptoRadar A股指数回测与因子 IC · {report['ts']}（北京时间）", "",
             f"- 周期：日线，未来 {horizon} 日收益，Spearman IC；指数：" + "、".join(i["name"] for i in per_index), ""]
    for k, v in ic_result.items():
        lines.append(f"- 因子 {k}：IC {v['ic']:+.4f}（样本 {v['samples']}）")
    lines.append("")
    for x in per_index:
        lines.append(f"- **{x['name']}**：择时策略 {x['strategy_pct']:+.2f}%，买入持有 {x['buy_hold_pct']:+.2f}%，最大回撤 {x['max_dd_pct']:.2f}%，交易 {x['trades']} 次，胜率 {x['winrate']}%")
    lines += ["", "> 指数级简单择时回测，仅用于因子有效性评估，不代表个股或未来收益，不构成投资建议。"]
    reports = BASE / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "cn-backtest-latest.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"已写入 reports/cn_factor_ic.json 与 reports/cn-backtest-latest.md")
    return 0


def cmd_ml(cfg, args):
    rep = run_cn_ml(cfg, None)
    return 0 if rep is not None else 1


def cmd_watch(cfg, args):
    print(f"[cn-watch] 本地循环盯盘，每 {cfg['watch_interval_sec']} 秒一次，Ctrl+C 退出")
    args.force = True
    while True:
        try:
            cmd_notify(cfg, args)
        except KeyboardInterrupt:
            print("退出")
            return 0
        except Exception as e:
            print(f"[cn-watch] 出错: {e}", file=sys.stderr)
        time.sleep(max(5, int(cfg.get("watch_interval_sec", 15))))


def main():
    ap = argparse.ArgumentParser(description="CryptoRadar A股盯盘模块")
    ap.add_argument("--notify", action="store_true", help="盘中巡检，触发才推钉钉")
    ap.add_argument("--close", action="store_true", help="收盘总结 + 下一交易日预判")
    ap.add_argument("--site", action="store_true", help="生成看板 docs/ashare.html")
    ap.add_argument("--backtest", action="store_true", help="指数因子 IC 与择时回测")
    ap.add_argument("--ml", action="store_true", help="A股 LightGBM 因子组合滚动训练与样本外验证")
    ap.add_argument("--watch", action="store_true", help="本地循环盯盘")
    ap.add_argument("--dry-run", action="store_true", help="配合 --notify/--close：只打印不发送")
    ap.add_argument("--force", action="store_true", help="忽略交易时段/交易日检查")
    ap.add_argument("--ai-review", action="store_true", help="强制重新生成当日 AI 机构复盘")
    args = ap.parse_args()
    load_env_file()
    cfg = load_cn_cfg()
    if args.notify:
        return cmd_notify(cfg, args)
    if args.close:
        return cmd_close(cfg, args)
    if args.site:
        return cmd_site(cfg, args)
    if args.backtest:
        return cmd_backtest(cfg, args)
    if args.ml:
        return cmd_ml(cfg, args)
    if args.watch:
        return cmd_watch(cfg, args)
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
