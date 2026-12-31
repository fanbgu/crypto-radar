"""加密微观结构历史特征（P0）：把 reports/microstructure_samples.jsonl 的 30 分钟采样
聚合成逐小时特征，供加密模型训练与实时推理使用。

防泄漏：样本所属小时 H 的特征，只有在 H 结束（H+1h）后才可用于决策，
因此特征时间戳 = 小时桶起点 + 1h，再按 candle 开盘时间做 backward asof 对齐。

净化口径（2026-12-31）：
- 只有 3 个真实微观特征入模：micro_ob_imb / micro_taker_buy / micro_large_imb；
- micro_avail（是否有样本的可用性哑变量）降级为诊断列 DIAG_COLS，不再作为模型特征——
  它编码的是「哪段时期有微观数据」，会把样本区间差异当成信号；
- micro_spread 仅 Gate 实时采样有值、Binance 回填无真实 spread（历史恒 0），也降级为诊断列；
- 样本积累不足时（< MIN_COVERAGE_HOURS 或 < MIN_DAYS 天）训练不会把微观特征纳入模型；
  attach 仍会补齐中性默认值列。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ARCHIVE = BASE / "reports" / "microstructure_samples.jsonl"
BINANCE_DIR = BASE / "reports" / "micro_binance"
CN_TZ = timezone(timedelta(hours=8))

FEATURE_COLS = ["micro_ob_imb", "micro_taker_buy", "micro_large_imb"]
DIAG_COLS = ["micro_avail", "micro_spread"]
ALL_COLS = FEATURE_COLS + ["micro_avail", "micro_spread"]
DEFAULTS = {c: 0.0 for c in ALL_COLS}
MIN_COVERAGE_HOURS = 300
MIN_DAYS = 5

_CACHE = {"gate_mtime": None, "binance_sig": None, "df": None}


def _binance_signature():
    try:
        files = sorted(BINANCE_DIR.glob("*.csv"))
        if not files:
            return ("empty", 0)
        return (len(files), max(int(f.stat().st_mtime) for f in files),
                sum(f.stat().st_size for f in files))
    except Exception:
        return ("error", 0)


def _hourly_from_binance():
    """读取 backfill_crypto_micro.py 生成的 Binance 小时聚合 CSV。"""
    if not BINANCE_DIR.exists():
        return pd.DataFrame()
    frames = []
    for path in sorted(BINANCE_DIR.glob("*.csv")):
        try:
            df = pd.read_csv(path)
        except Exception:
            continue
        if df is None or len(df) == 0 or "hour_ms" not in df.columns:
            continue
        out = pd.DataFrame({
            "symbol": df.get("symbol", path.stem.replace("USDT", "/USDT")),
            "hour_ms": pd.to_numeric(df["hour_ms"], errors="coerce"),
            "ob_imb": pd.to_numeric(df.get("orderbook_imbalance"), errors="coerce"),
            "taker": pd.to_numeric(df.get("taker_buy_ratio"), errors="coerce"),
            "large_imb": pd.to_numeric(df.get("large_trade_imbalance"), errors="coerce"),
            "spread": np.nan,
            "depth_usd": pd.to_numeric(df.get("depth_usd"), errors="coerce"),
            "trade_count": pd.to_numeric(df.get("trade_count"), errors="coerce"),
            "source": "binance",
        })
        frames.append(out.dropna(subset=["hour_ms", "symbol"]))
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _hourly_from_archive():
    if not ARCHIVE.exists():
        return pd.DataFrame()
    try:
        mtime = ARCHIVE.stat().st_mtime
    except Exception:
        mtime = None
    if _CACHE["gate_mtime"] == mtime and _CACHE.get("gate_df") is not None:
        return _CACHE["gate_df"]
    rows = []
    try:
        with ARCHIVE.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                b = str(r.get("bucket") or "")
                try:
                    dt = datetime.strptime(b, "%Y-%m-%d %H:%M").replace(tzinfo=CN_TZ)
                except Exception:
                    continue
                rows.append({
                    "symbol": str(r.get("symbol") or ""),
                    "hour_ms": int(dt.timestamp() * 1000),
                    "ob_imb": r.get("orderbook_imbalance"),
                    "taker": r.get("taker_buy_ratio"),
                    "large_imb": r.get("large_trade_imbalance"),
                    "spread": r.get("spread_pct"),
                    "depth_usd": r.get("depth_usd"),
                    "trade_count": r.get("trade_count"),
                    "source": "gate",
                })
    except Exception:
        rows = []
    if not rows:
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(rows)
        df = df[df["symbol"] != ""]
        for c in ("ob_imb", "taker", "large_imb", "spread", "depth_usd", "trade_count"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
    _CACHE["gate_mtime"] = mtime
    _CACHE["gate_df"] = df
    return df


def _load_hourly():
    """合并线上 Gate 30 分钟采样与 Binance 历史小时回填。"""
    try:
        gate_mtime = ARCHIVE.stat().st_mtime if ARCHIVE.exists() else None
    except Exception:
        gate_mtime = None
    binance_sig = _binance_signature()
    if (_CACHE.get("all_df") is not None and _CACHE.get("gate_mtime") == gate_mtime
            and _CACHE.get("binance_sig") == binance_sig):
        return _CACHE["all_df"]
    gate = _hourly_from_archive()
    binance = _hourly_from_binance()
    parts = [x for x in (gate, binance) if x is not None and len(x)]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if len(df):
        df["hour_ms"] = pd.to_numeric(df["hour_ms"], errors="coerce")
        df = df.dropna(subset=["hour_ms", "symbol"])
        for c in ("ob_imb", "taker", "large_imb", "spread", "depth_usd", "trade_count"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
    _CACHE["gate_mtime"] = gate_mtime
    _CACHE["binance_sig"] = binance_sig
    _CACHE["all_df"] = df
    return df


def covered_symbols():
    """有微观小时样本的币种列表（同窗口消融只在这些币种上做）。"""
    df = _load_hourly()
    if df is None or len(df) == 0 or "symbol" not in df.columns:
        return []
    return sorted(str(x) for x in df["symbol"].dropna().unique().tolist())


def coverage():
    """统计样本覆盖度，供训练报告与是否启用微观特征的判断。"""
    df = _load_hourly()
    if df is None or len(df) == 0:
        return {"rows": 0, "days": 0, "symbols": 0, "enabled": False, "sources": {}}
    hrs = df.groupby(["symbol", "hour_ms"]).ngroups
    days = len({int(t) // 86400000 for t in df["hour_ms"].unique()})
    sources = df.groupby("source")["hour_ms"].nunique().to_dict() if "source" in df.columns else {}
    t0, t1 = int(df["hour_ms"].min()), int(df["hour_ms"].max())
    cov = {"rows": int(hrs), "days": int(days), "symbols": int(df["symbol"].nunique()),
           "enabled": bool(hrs >= MIN_COVERAGE_HOURS and days >= MIN_DAYS),
           "sources": {str(k): int(v) for k, v in sources.items()},
           "covered_symbols": covered_symbols(),
           "start_ms": t0, "end_ms": t1,
           "first": datetime.fromtimestamp(t0 / 1000.0, timezone.utc).strftime("%Y-%m-%d %H:%M"),
           "last": datetime.fromtimestamp(t1 / 1000.0, timezone.utc).strftime("%Y-%m-%d %H:%M")}
    return cov


def overlap_stats():
    """跨源一致性校验：Binance 回填与 Gate 线上采样在同一 (symbol, hour) 桶的重叠小时数与相关系数。
    目前两者的时间窗基本不重叠（overlap_hours≈0），无法做逐小时口径比对，报告里如实标注。"""
    df = _load_hourly()
    out = {"binance_hours": 0, "gate_hours": 0, "overlap_hours": 0, "corr": {},
           "status": "no_data", "note": ""}
    if df is None or len(df) == 0 or "source" not in df.columns:
        out["note"] = "无微观样本"
        return out
    d = df.copy()
    d["source"] = d["source"].astype(str)
    b = d[d["source"] == "binance"]
    g = d[d["source"] == "gate"]
    try:
        out["binance_hours"] = int(b.groupby(["symbol", "hour_ms"]).ngroups)
        out["gate_hours"] = int(g.groupby(["symbol", "hour_ms"]).ngroups)
    except Exception:
        pass
    if len(b) == 0 or len(g) == 0:
        out["status"] = "single_source"
        out["note"] = "仅单一数据源，无跨源比对样本"
        return out
    keys_b = set(zip(b["symbol"], b["hour_ms"].astype("int64")))
    keys_g = set(zip(g["symbol"], g["hour_ms"].astype("int64")))
    keys = keys_b & keys_g
    out["overlap_hours"] = int(len(keys))
    if len(keys) >= 5:
        bb = b.groupby(["symbol", "hour_ms"]).agg(ob_imb=("ob_imb", "mean"), taker=("taker", "mean"),
                                                  large_imb=("large_imb", "mean")).reset_index()
        gg = g.groupby(["symbol", "hour_ms"]).agg(ob_imb=("ob_imb", "mean"), taker=("taker", "mean"),
                                                  large_imb=("large_imb", "mean")).reset_index()
        m = bb.merge(gg, on=["symbol", "hour_ms"], suffixes=("_b", "_g"))
        if len(m) >= 5:
            for k in ("ob_imb", "taker", "large_imb"):
                try:
                    c = float(pd.Series(m[f"{k}_b"]).corr(pd.Series(m[f"{k}_g"])))
                    out["corr"][k] = round(c, 4) if np.isfinite(c) else None
                except Exception:
                    out["corr"][k] = None
            out["status"] = "compared"
            out["note"] = f"重叠 {len(m)} 个小时桶，已做相关系数校验"
        else:
            out["status"] = "no_pair"
            out["note"] = "重叠小时存在但缺少可配对特征"
    else:
        out["status"] = "no_overlap"
        out["note"] = ("Binance 回填与 Gate 实时采样的时间窗不重叠（overlap_hours=%d），"
                       "跨源口径一致性暂无法逐小时验证" % len(keys))
    return out


def attach(feats, ts_ms, symbol):
    """把微观小时特征对齐到 1h K 线特征表（backward asof，仅用已完成小时的数据）。
    FEATURE_COLS 为入模特征；micro_avail/micro_spread 仅作诊断列（不进入模型特征列表）。"""
    n = len(feats)
    for c in ALL_COLS:
        feats[c] = DEFAULTS[c]
    if not symbol or ts_ms is None or n == 0:
        return feats
    try:
        df = _load_hourly()
        if df is None or len(df) == 0:
            return feats
        sub = df[df["symbol"] == symbol]
        if len(sub) == 0:
            return feats
        g = sub.groupby("hour_ms").agg(
            ob_imb=("ob_imb", "mean"), taker=("taker", "mean"),
            large_imb=("large_imb", "mean"), spread=("spread", "mean"),
        ).reset_index().sort_values("hour_ms")
        # 小时桶结束后才可知：特征时间 = 桶起点 + 1h
        g["feat_ms"] = g["hour_ms"].astype("int64") + 3600 * 1000
        g = g[["feat_ms", "ob_imb", "taker", "large_imb", "spread"]]
        left = pd.DataFrame({"ts_ms": np.asarray(ts_ms, dtype="int64"),
                             "_pos": np.arange(n)}).sort_values("ts_ms")
        merged = pd.merge_asof(left, g, left_on="ts_ms", right_on="feat_ms", direction="backward")
        merged = merged.sort_values("_pos").reset_index(drop=True)
        valid = merged["feat_ms"].notna().to_numpy()
        feats["micro_avail"] = valid.astype(float)
        feats["micro_ob_imb"] = pd.to_numeric(merged["ob_imb"], errors="coerce").fillna(0.0).to_numpy()
        feats["micro_taker_buy"] = (pd.to_numeric(merged["taker"], errors="coerce") - 0.5).fillna(0.0).to_numpy()
        feats["micro_large_imb"] = pd.to_numeric(merged["large_imb"], errors="coerce").fillna(0.0).to_numpy()
        feats["micro_spread"] = pd.to_numeric(merged["spread"], errors="coerce").fillna(0.0).to_numpy()
    except Exception:
        pass
    return feats
