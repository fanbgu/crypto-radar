"""加密微观结构历史特征（P0）：把 reports/microstructure_samples.jsonl 的 30 分钟采样
聚合成逐小时特征，供加密模型训练与实时推理使用。

防泄漏：样本所属小时 H 的特征，只有在 H 结束（H+1h）后才可用于决策，
因此特征时间戳 = 小时桶起点 + 1h，再按 candle 开盘时间做 backward asof 对齐。

样本积累不足时（< MIN_COVERAGE_HOURS 或 < MIN_DAYS 天）训练不会把微观特征纳入模型，
避免常量/噪声特征干扰；attach 仍会补齐中性默认值列。
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
ARCHIVE = BASE / "reports" / "microstructure_samples.jsonl"
CN_TZ = timezone(timedelta(hours=8))

FEATURE_COLS = ["micro_ob_imb", "micro_taker_buy", "micro_large_imb", "micro_spread", "micro_avail"]
DEFAULTS = {c: 0.0 for c in FEATURE_COLS}
MIN_COVERAGE_HOURS = 300
MIN_DAYS = 5

_CACHE = {"mtime": None, "df": None, "hourly": None}


def _hourly_from_archive():
    if not ARCHIVE.exists():
        return pd.DataFrame()
    try:
        mtime = ARCHIVE.stat().st_mtime
    except Exception:
        mtime = None
    if _CACHE["mtime"] == mtime and _CACHE["df"] is not None:
        return _CACHE["df"]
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
                })
    except Exception:
        rows = []
    if not rows:
        df = pd.DataFrame()
    else:
        df = pd.DataFrame(rows)
        df = df[df["symbol"] != ""]
        for c in ("ob_imb", "taker", "large_imb", "spread"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    _CACHE["mtime"] = mtime
    _CACHE["df"] = df
    return df


def coverage():
    """统计样本覆盖度，供训练报告与是否启用微观特征的判断。"""
    df = _hourly_from_archive()
    if df is None or len(df) == 0:
        return {"rows": 0, "days": 0, "symbols": 0, "enabled": False}
    hrs = df.groupby(["symbol", "hour_ms"]).size().reset_index()
    days = len({int(t) // 86400000 for t in df["hour_ms"].unique()})
    cov = {"rows": int(len(hrs)), "days": int(days), "symbols": int(df["symbol"].nunique()),
           "enabled": bool(len(hrs) >= MIN_COVERAGE_HOURS and days >= MIN_DAYS)}
    return cov


def attach(feats, ts_ms, symbol):
    """把微观小时特征对齐到 1h K 线特征表（backward asof，仅用已完成小时的数据）。"""
    n = len(feats)
    for c in FEATURE_COLS:
        feats[c] = DEFAULTS[c]
    if not symbol or ts_ms is None or n == 0:
        return feats
    try:
        df = _hourly_from_archive()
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
