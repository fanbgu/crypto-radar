"""加密模型升级单因素拆分消融（2027-01-01）。

背景：bd63ff4a 把四项改动（9000 根长历史 / 12 训练币 / 6 个市场宽度特征 / 资金费成本标签）
打包上线后，research run 52947417678 新挑战者 OOS AUC 0.5264 被门槛拒绝、旧冠军恢复。
本脚本在同一数据快照上按变体分别评估，定位主要拖累项：

  V0 baseline   6 币 + 4000 根 + 无市场宽度特征 + 不计资金费（近似旧冠军口径）
  V1 history    6 币 + 9000 根 + 无市场宽度 + 不计资金费（仅扩历史）
  V2 universe  12 币 + 4000 根 + 无市场宽度 + 不计资金费（仅扩币种）
  V3 market     6 币 + 4000 根 + 市场宽度 6 特征 + 不计资金费（仅加市场特征）
  V4 funding    6 币 + 4000 根 + 无市场宽度 + 计资金费成本（仅改标签成本）
  V5 combined  12 币 + 9000 根 + 市场宽度 + 资金费（复现全量挑战者，池化口径）

只训练池化模型（reg+meta，多 seed bagging），不训练专家、不保存模型、不写 registry、
不修改 reports/crypto_ml.json；结果写 reports/crypto_upgrade_ablation.json/.md。

环境变量：ABLATE_BAG（默认3）、ABLATE_FOLDS（默认4）、ABLATE_ROUNDS（默认取 config）、
ABLATE_FAST=1 时缩小 bars/symbols/folds/bag 用于冒烟。
"""
from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

import radar
import crypto_model_v3 as cm

BASE = Path(__file__).resolve().parent
OUT_JSON = BASE / "reports" / "crypto_upgrade_ablation.json"
OUT_MD = BASE / "reports" / "crypto-upgrade-ablation.md"

HORIZONS = [24, 36, 48]

VARIANTS = [
    {"key": "V0_baseline", "symbols": 6, "bars": 4000, "market": False, "funding": False},
    {"key": "V1_history", "symbols": 6, "bars": 9000, "market": False, "funding": False},
    {"key": "V2_universe", "symbols": 12, "bars": 4000, "market": False, "funding": False},
    {"key": "V3_market", "symbols": 6, "bars": 4000, "market": True, "funding": False},
    {"key": "V4_funding", "symbols": 6, "bars": 4000, "market": False, "funding": True},
    {"key": "V5_combined", "symbols": 12, "bars": 9000, "market": True, "funding": True},
    {"key": "V6_data_expand", "symbols": 12, "bars": 9000, "market": False, "funding": False},
    {"key": "V7_feats_cost", "symbols": 6, "bars": 4000, "market": True, "funding": True},
]


def _fetch_all(md, symbols, bars):
    raw, deriv = {}, {}

    def _ohlcv(sym):
        if hasattr(md, "ohlcv_history"):
            return sym, md.ohlcv_history(sym, "1h", limit=bars)
        d, _ = md.ohlcv(sym, "1h", limit=min(bars, 1000))
        return sym, d

    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_ohlcv, s) for s in symbols]
        for fut in as_completed(futs):
            try:
                sym, df = fut.result()
                raw[sym] = radar.add_indicators(df).reset_index(drop=True)
            except Exception as e:
                print(f"[upg-ablate] 行情失败: {e}", file=sys.stderr)

    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(cm.fetch_deriv_history, s): s for s in raw}
        for fut in as_completed(futs):
            sym = futs[fut]
            try:
                deriv[sym] = fut.result()
            except Exception:
                deriv[sym] = pd.DataFrame()
    return raw, deriv


def _build_panels(raw, deriv, universe, bars, use_market, funding_on, horizons, cost_pct):
    """按变体参数构造各 horizon 面板。raw 为全量（9000 根）已加指标数据。"""
    syms = [s for s in universe if s in raw]
    feats_cache, meta_cache, sliced_raw = {}, {}, {}
    for sym in syms:
        df = raw[sym]
        if bars and len(df) > bars:
            df = df.tail(int(bars)).reset_index(drop=True)
        sliced_raw[sym] = df
        dh = deriv.get(sym)
        if dh is None or len(dh) == 0:
            dh = pd.DataFrame()
        df = cm._align_deriv(df, dh)
        fdf = radar._crypto_ml_feature_frame(df, symbol=sym)
        fdf = cm._add_regime(fdf)
        feats_cache[sym] = fdf
        meta_cache[sym] = {"ts": cm._to_ms(df["ts"]), "close": pd.to_numeric(df["close"], errors="coerce").astype(float),
                           "open": pd.to_numeric(df["open"], errors="coerce").astype(float) if "open" in df.columns else None,
                           "funding": fdf["funding_pct"] if "funding_pct" in fdf.columns else None}
    if use_market:
        try:
            cm._attach_market_features(feats_cache, sliced_raw)
        except Exception as e:
            print(f"[upg-ablate] 市场特征失败: {e}", file=sys.stderr)

    mkt_cols = list(radar.CRYPTO_MKT_FEATURES)
    feats = list(radar.CRYPTO_ML_FEATURES) if use_market else [
        c for c in radar.CRYPTO_ML_FEATURES if c not in mkt_cols]

    panels = {h: [] for h in horizons}
    for sym in syms:
        fdf = feats_cache[sym]
        m = meta_cache[sym]
        ts_ms, close, open_ = m["ts"], m["close"], m["open"]
        for h in horizons:
            nxt_open = open_.shift(-1) if open_ is not None else close.shift(-1)
            exit_close = close.shift(-int(h))
            r_net = ((exit_close / nxt_open - 1.0) * 100.0 - cost_pct).to_numpy(dtype=float)
            if funding_on and m["funding"] is not None:
                try:
                    r_net = r_net - np.asarray(cm._funding_cost_pct(m["funding"], h), dtype=float)
                except Exception:
                    pass
            part = fdf.copy()
            part["date"] = np.asarray(ts_ms)
            part["symbol"] = sym
            part["r_net"] = r_net
            part["y_meta"] = (part["r_net"] > 0).astype(float)
            part.loc[~np.isfinite(part["r_net"]), "y_meta"] = np.nan
            part["y_reg"] = pd.Series(part["r_net"]).clip(-30, 30).to_numpy(dtype=float)
            part = part.dropna(subset=feats + ["r_net", "y_meta", "y_reg"])
            panels[h].append(part)
    out = {}
    for h in horizons:
        out[h] = pd.concat(panels[h], ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True) if panels[h] else pd.DataFrame()
    return feats, out


def _eval_h(panel, feats, h, folds, min_train_frac, bag, rounds, meta_rounds, param_reg, param_meta,
            eval_hours=0):
    if panel is None or len(panel) == 0:
        return {"error": "无数据"}
    dates = np.array(sorted(panel["date"].unique()))
    if eval_hours and eval_hours > 0:
        # 锚定同一最近评估窗：长历史只增加 fold 之前的训练样本，不扩大 OOS 区间
        cutoff = int(dates[-1]) - int(eval_hours) * 3600 * 1000
        remain = dates[dates >= cutoff].tolist()
    else:
        init = int(len(dates) * min_train_frac)
        remain = dates[init:].tolist()
    oof, fold_aucs = [], []
    if len(remain) < folds * 5:
        folds = max(1, len(remain) // 5)
    if folds < 1:
        return {"error": "无法切折"}
    step = max(1, len(remain) // folds)
    for k in range(folds):
        vd = remain[k * step:(k + 1) * step] if k < folds - 1 else remain[k * step:]
        if not vd:
            continue
        vstart = int(vd[0])
        purge = int(h) * 3600 * 1000
        tr = panel[panel["date"] < (vstart - purge)]
        va = panel[panel["date"].isin(vd)].copy()
        if len(tr) < 500 or len(va) < 100:
            continue
        pack = cm._fit_pair(tr, feats, param_reg, param_meta, rounds, meta_rounds, bag)
        va["pred_reg_pool"] = pack["reg"].predict(va[feats])
        va["pred_meta_pool"] = pack["meta"].predict(va[feats])
        va = cm._score_blend(va, "pred_reg_pool", "pred_meta_pool", "score_pool")
        m = cm._metrics(va, "score_pool", prob_col="pred_meta_pool", stride_ms=int(h) * 3600 * 1000)
        if m.get("auc") is not None:
            fold_aucs.append(m["auc"])
        va["fold"] = k + 1
        oof.append(va)
    if not oof:
        return {"error": "无可用折"}
    oos = pd.concat(oof, ignore_index=True)
    m = cm._metrics(oos, "score_pool", prob_col="pred_meta_pool", stride_ms=int(h) * 3600 * 1000)
    m["fold_aucs"] = [round(x, 4) for x in fold_aucs]
    m["good_folds"] = int(sum(1 for x in fold_aucs if x > 0.5))
    m["eval_start_ms"] = int(oos["date"].min())
    m["eval_end_ms"] = int(oos["date"].max())
    return m


def main():
    t0 = time.time()
    cfg = radar.load_cfg()
    mlcfg = cfg.get("ml", {})
    all6 = ["BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "DOGE/USDT"]
    all12 = list(dict.fromkeys(all6 + [
        "LINK/USDT", "ADA/USDT", "AVAX/USDT", "LTC/USDT", "DOT/USDT", "BCH/USDT"]))
    fast = os.environ.get("ABLATE_FAST") == "1"
    max_bars = 800 if fast else 9000
    symbols = all6 if fast else all12
    folds = 1 if fast else int(os.environ.get("ABLATE_FOLDS") or mlcfg.get("folds", 4))
    bag = 1 if fast else int(os.environ.get("ABLATE_BAG") or mlcfg.get("bag_seeds", 3))
    rounds = 12 if fast else int(os.environ.get("ABLATE_ROUNDS") or mlcfg.get("rounds", 120))
    meta_rounds = 10 if fast else int(mlcfg.get("meta_rounds", 100))
    min_train_frac = float(mlcfg.get("min_train_frac", 0.35))
    cost_pct = float(mlcfg.get("cost_pct", 0.2))
    eval_hours = 300 if fast else int(os.environ.get("ABLATE_EVAL_HOURS") or 2400)

    print(f"[upg-ablate] fetch {len(symbols)} symbols x {max_bars} bars ...", file=sys.stderr)
    md = radar.MarketData(cfg)
    raw, deriv = _fetch_all(md, symbols, max_bars)
    print(f"[upg-ablate] data ready: { {s: len(d) for s, d in raw.items()} }", file=sys.stderr)

    param_reg = {"objective": "regression", "learning_rate": 0.04, "num_leaves": 15, "max_depth": 5,
                 "min_data_in_leaf": 80, "bagging_fraction": 0.8, "bagging_freq": 1,
                 "feature_fraction": 0.75, "lambda_l2": 15.0, "seed": 42, "num_threads": 4, "verbose": -1}
    param_meta = dict(param_reg)
    param_meta.update({"objective": "binary", "learning_rate": 0.05})

    results = {}
    for v in VARIANTS:
        if fast:
            v = dict(v); v["bars"] = 600
        vt = time.time()
        universe = all12 if v["symbols"] >= 12 else all6
        if fast:
            universe = symbols
        feats, panels = _build_panels(raw, deriv, universe, v["bars"], v["market"], v["funding"],
                                      HORIZONS, cost_pct)
        hs = {}
        for h in HORIZONS:
            hs[str(h)] = _eval_h(panels[h], feats, h, folds, min_train_frac, bag, rounds, meta_rounds,
                                param_reg, param_meta, eval_hours=eval_hours)
        aucs = [hs[str(h)].get("auc") for h in HORIZONS if hs[str(h)].get("auc") is not None]
        nets = [hs[str(h)].get("top_mean_net") for h in HORIZONS if hs[str(h)].get("top_mean_net") is not None]
        results[v["key"]] = {
            "spec": v, "n_features": len(feats),
            "rows": {str(h): int(len(panels[h])) for h in HORIZONS},
            "mean_auc": round(float(np.mean(aucs)), 4) if aucs else None,
            "mean_top_net": round(float(np.mean(nets)), 4) if nets else None,
            "horizons": hs, "seconds": round(time.time() - vt, 1),
        }
        print(f"[upg-ablate] {v['key']} done {results[v['key']]['seconds']}s "
              f"mean_auc={results[v['key']]['mean_auc']} net={results[v['key']]['mean_top_net']}", file=sys.stderr)

    order = [v["key"] for v in VARIANTS]
    base = results.get("V0_baseline", {})
    delta = {}
    for k in order:
        if k == "V0_baseline":
            continue
        cur, bm = results.get(k, {}), base
        delta[k] = {
            "mean_auc": (round(cur["mean_auc"] - bm["mean_auc"], 4)
                         if cur.get("mean_auc") is not None and bm.get("mean_auc") is not None else None),
            "mean_top_net": (round(cur["mean_top_net"] - bm["mean_top_net"], 4)
                             if cur.get("mean_top_net") is not None and bm.get("mean_top_net") is not None else None),
        }

    out = {
        "ts": radar.now_cn().strftime("%Y-%m-%d %H:%M:%S"),
        "note": "池化模型单因素拆分；不训练专家、不写模型/registry；同数据快照、同折、同种子 bag=%d folds=%d；所有变体锚定最近 %d 小时 OOS。" % (bag, folds, eval_hours),
        "config": {"max_bars": max_bars, "symbols": symbols, "bag": bag, "folds": folds,
                   "rounds": rounds, "meta_rounds": meta_rounds, "cost_pct": cost_pct,
                   "eval_hours": eval_hours, "horizons": HORIZONS},
        "results": results, "delta_vs_baseline": delta,
        "total_seconds": round(time.time() - t0, 1),
    }
    OUT_JSON.parent.mkdir(exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# 加密升级单因素拆分消融 · {out['ts']}（北京时间）", "",
        f"- 配置：{len(symbols)} 币 / 最长 {max_bars} 根 / bag={bag} / folds={folds} / rounds={rounds}；仅池化模型，不晋级、不写冠军。",
        f"- 所有变体 OOS 锚定最近 {eval_hours} 小时（约 {eval_hours/24:.0f} 天），长历史只增加折前训练样本。",
        "- Δ 均相对 V0_baseline（6币·4000根·无市场特征·无资金费成本）。", "",
        "| 变体 | 特征数 | 样本行(24/36/48) | 平均AUC | ΔAUC | 平均头部净收益% | Δ净收益 | 24h AUC | 36h AUC | 48h AUC | 24h头部净收益 | 24h回撤% | 耗时s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for k in order:
        r = results[k]
        h24, h36, h48 = (r["horizons"].get(str(h), {}) for h in HORIZONS)
        d = delta.get(k, {})
        rows = r.get("rows", {})
        lines.append(
            f"| {k} | {r['n_features']} | {rows.get('24')}/{rows.get('36')}/{rows.get('48')} | "
            f"{r.get('mean_auc')} | {d.get('mean_auc', '-')} | {r.get('mean_top_net')} | {d.get('mean_top_net', '-')} | "
            f"{h24.get('auc')} | {h36.get('auc')} | {h48.get('auc')} | "
            f"{h24.get('top_mean_net')} | {h24.get('max_dd')} | {r.get('seconds')} |")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("SUMMARY_JSON " + json.dumps(
        {k: {"mean_auc": v.get("mean_auc"), "net": v.get("mean_top_net"),
             "h": {h: (v["horizons"].get(str(h)) or {}).get("auc") for h in HORIZONS}}
         for k, v in results.items()}, ensure_ascii=False))
    print(f"[upg-ablate] done in {out['total_seconds']}s -> {OUT_JSON}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
