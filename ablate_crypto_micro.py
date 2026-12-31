"""加密微观因子消融实验：在完全相同的数据窗口、滚动折、标签与随机种子下，
对比「含微观结构特征（Binance 60 天历史 + Gate 实时采样）」与「不含微观结构特征」两套特征集的样本外表现。

- 只训练池化模型（pooled 回归 + 元标签，多 seed bagging），不训练分状态专家；
- 不写线上模型/校准/冠军文件，不修改 reports/crypto_ml.json 与 model_registry.json；
- 结果写入 reports/crypto_micro_ablation.json 与 reports/crypto-micro-ablation.md。

用法：python ablate_crypto_micro.py
环境变量：ABLATE_SYMBOLS（逗号分隔）、ABLATE_BARS、ABLATE_FOLDS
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
import radar_alpha
import radar_ml
import radar_micro_features
import crypto_model_v3 as cm

BASE = Path(__file__).resolve().parent
OUT_JSON = BASE / "reports" / "crypto_micro_ablation.json"
OUT_MD = BASE / "reports" / "crypto-micro-ablation.md"


def _build_panels(md, cfg, symbols, bars, horizons, label_mode, cost_pct, up_atr, dn_atr, feats_all):
    deriv_map = {}
    try:
        with ThreadPoolExecutor(max_workers=min(6, max(2, len(symbols)))) as ex:
            futs = {ex.submit(cm.fetch_deriv_history, sym, 1000): sym for sym in symbols}
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    deriv_map[sym] = fut.result()
                except Exception:
                    deriv_map[sym] = pd.DataFrame()
    except Exception:
        deriv_map = {}
    panels = {h: [] for h in horizons}
    for sym in symbols:
        t0 = time.time()
        try:
            if hasattr(md, "ohlcv_history"):
                df = md.ohlcv_history(sym, "1h", limit=bars)
            else:
                df, _ = md.ohlcv(sym, "1h", limit=min(bars, 1000))
            df = radar.add_indicators(df).reset_index(drop=True)
        except Exception as e:
            print(f"[ablate] {sym} 行情失败: {e}", file=sys.stderr)
            continue
        try:
            dh = deriv_map.get(sym)
            if dh is None or len(dh) == 0:
                dh = cm.fetch_deriv_history(sym, limit=1000)
            df = cm._align_deriv(df, dh)
        except Exception as e:
            print(f"[ablate] {sym} 衍生品对齐失败: {e}", file=sys.stderr)
        try:
            feats_df = radar._crypto_ml_feature_frame(df, symbol=sym)
            feats_df = cm._add_regime(feats_df)
        except Exception as e:
            print(f"[ablate] {sym} 特征失败: {e}", file=sys.stderr)
            continue
        ts_ms = cm._to_ms(df["ts"])
        close = pd.to_numeric(df["close"], errors="coerce").astype(float)
        tb_by_h = {}
        if label_mode in ("triple_barrier", "tb"):
            try:
                for h in horizons:
                    tb_by_h[h] = radar_alpha.triple_barrier_outcomes(
                        df, h, up_mult=up_atr, dn_mult=dn_atr, cost_pct=cost_pct)
            except Exception:
                tb_by_h = {}
        for h in horizons:
            tb = tb_by_h.get(h)
            if tb is not None and len(tb) == len(df):
                tb = tb.reset_index(drop=True)
                r_net = pd.to_numeric(tb["tb_ret"], errors="coerce").astype(float)
            else:
                nxt_open = (pd.to_numeric(df["open"], errors="coerce").astype(float).shift(-1)
                            if "open" in df.columns else close.shift(-1))
                exit_close = close.shift(-int(h))
                r_net = (exit_close / nxt_open - 1.0) * 100.0 - cost_pct
            part = feats_df.copy()
            part["date"] = ts_ms
            part["symbol"] = sym
            part["r_net"] = r_net.astype(float)
            part["y_meta"] = (part["r_net"] > 0).astype(float)
            part.loc[part["r_net"].isna(), "y_meta"] = np.nan
            part["y_reg"] = part["r_net"].clip(-30, 30)
            part = part.dropna(subset=feats_all + ["r_net", "y_meta", "y_reg"])
            panels[h].append(part)
        print(f"[ablate] {sym} bars={len(df)} cost={round(time.time() - t0, 1)}s", file=sys.stderr)
    out = {}
    for h, parts in panels.items():
        if parts:
            out[h] = pd.concat(parts, ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
        else:
            out[h] = pd.DataFrame()
    return out


def _run_variant(panels, feats, horizons, folds, min_train_frac, min_train_rows, min_val_rows,
                 rounds, meta_rounds, bag_seeds, param_reg, param_meta, micro_cols):
    res = {"horizons": {}}
    t0 = time.time()
    oof_meta = {}
    for h in horizons:
        panel = panels.get(h)
        if panel is None or len(panel) == 0:
            res["horizons"][str(h)] = {"error": "无数据"}
            continue
        dates = sorted(panel["date"].unique())
        init = int(len(dates) * min_train_frac)
        remain = dates[init:]
        oof_parts, folds_rep, gains = [], [], []
        if len(remain) >= folds * 5:
            step = max(1, len(remain) // folds)
            for k in range(folds):
                vd = remain[k * step:(k + 1) * step] if k < folds - 1 else remain[k * step:]
                if len(vd) == 0:
                    continue
                vstart = int(vd[0])
                purge_ms = int(h) * 3600 * 1000
                tr = panel[panel["date"] < (vstart - purge_ms)]
                va = panel[panel["date"].isin(vd)].copy()
                if len(tr) < min_train_rows or len(va) < min_val_rows:
                    folds_rep.append({"fold": k + 1, "skipped": "样本不足"})
                    continue
                pack = cm._fit_pair(tr, feats, param_reg, param_meta, rounds, meta_rounds, bag_seeds)
                va["pred_reg_pool"] = pack["reg"].predict(va[feats])
                va["pred_meta_pool"] = pack["meta"].predict(va[feats])
                va = cm._score_blend(va, "pred_reg_pool", "pred_meta_pool", "score_pool")
                m = cm._metrics(va, "score_pool", prob_col="pred_meta_pool", stride_ms=int(h) * 3600 * 1000)
                folds_rep.append({"fold": k + 1, "val_rows": int(len(va)),
                                  "auc": m.get("auc"), "rank_ic": m.get("rank_ic"),
                                  "top_lift": m.get("top_lift"), "top_mean_net": m.get("top_mean_net")})
                try:
                    imp = np.asarray(pack["reg"].feature_importance("gain"), dtype=float)
                    if imp.size == len(feats) and imp.sum() > 0:
                        gains.append(imp / imp.sum())
                except Exception:
                    pass
                va["fold"] = k + 1
                oof_parts.append(va)
        if not oof_parts:
            res["horizons"][str(h)] = {"error": "无可用折", "folds": folds_rep}
            continue
        oos = pd.concat(oof_parts, ignore_index=True)
        m = cm._metrics(oos, "score_pool", prob_col="pred_meta_pool", stride_ms=int(h) * 3600 * 1000)
        hres = {"metrics": m, "folds": folds_rep}
        if gains:
            gmean = np.mean(np.vstack(gains), axis=0)
            imp_map = {c: round(float(v), 4) for c, v in zip(feats, gmean)}
            hres["importance_top"] = dict(sorted(imp_map.items(), key=lambda kv: -kv[1])[:12])
            hres["micro_gain_share"] = round(float(sum(imp_map.get(c, 0.0) for c in micro_cols)), 4)
        res["horizons"][str(h)] = hres
        oof_meta[h] = oos[["date", "symbol", "y_meta", "r_net", "pred_meta_pool"]].rename(
            columns={"pred_meta_pool": f"pm_{h}", "r_net": f"rn_{h}"})

    # 多周期元标签概率融合（与训练报告同口径：均值 + 等渗校准）
    common = None
    for h, o in oof_meta.items():
        common = o if common is None else common.merge(o, on=["date", "symbol", "y_meta"], how="inner")
    if common is not None and len(common) > 50:
        pcols = [f"pm_{h}" for h in horizons if f"pm_{h}" in common.columns]
        raw = common[pcols].mean(axis=1).to_numpy()
        y = common["y_meta"].to_numpy()
        knots = radar_ml.fit_isotonic(raw, y)
        cal = radar_ml.apply_isotonic(raw, knots)
        auc = radar_ml._auc(y, cal)
        q90 = float(np.quantile(cal, 0.9)) if len(cal) else 0.0
        top = cal >= q90
        rn_col = f"rn_{horizons[0]}" if f"rn_{horizons[0]}" in common.columns else None
        ens = {
            "rows": int(len(common)),
            "auc": round(float(auc), 4) if auc is not None else None,
            "top10_precision": round(float(common.loc[top, "y_meta"].mean()), 4) if top.any() else 0.0,
            "base_precision": round(float(common["y_meta"].mean()), 4),
            "ece": radar_ml.prob_ece(y, cal),
        }
        if rn_col:
            ens["top_mean_net"] = round(float(common.loc[top, rn_col].mean()), 4)
            ens["base_mean_net"] = round(float(common[rn_col].mean()), 4)
        res["ensemble"] = ens
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    cfg = radar.load_cfg()
    mlcfg = cfg.get("ml", {}) if isinstance(cfg.get("ml"), dict) else {}
    symbols = [s.strip().upper() for s in os.environ.get("ABLATE_SYMBOLS", "").split(",") if s.strip()] or list(cfg.get("symbols") or [])
    bars = int(os.environ.get("ABLATE_BARS") or mlcfg.get("bars", 4000))
    folds = int(os.environ.get("ABLATE_FOLDS") or mlcfg.get("folds", 4))
    horizons = [int(x) for x in (mlcfg.get("horizons") or [24, 36, 48])]
    primary_h = int(mlcfg.get("horizon_bars", horizons[0]))
    if primary_h not in horizons:
        horizons = [primary_h] + horizons
    min_train_frac = float(mlcfg.get("min_train_frac", 0.35))
    min_train_rows = int(mlcfg.get("min_train_rows", 1000))
    min_val_rows = int(mlcfg.get("min_val_rows", 400))
    rounds = int(mlcfg.get("rounds", 120))
    meta_rounds = int(mlcfg.get("meta_rounds", 100))
    bag_seeds = max(1, int(os.environ.get("ABLATE_BAG") or mlcfg.get("bag_seeds", 3)))
    label_mode = str(mlcfg.get("label_mode", "ret")).lower()
    cost_pct = float(mlcfg.get("cost_pct", 0.20))
    up_atr = float(mlcfg.get("up_atr", 1.2))
    dn_atr = float(mlcfg.get("dn_atr", 1.0))

    feats_base = list(radar.CRYPTO_ML_FEATURES)
    micro_cols = list(radar_micro_features.FEATURE_COLS)
    feats_all = feats_base + micro_cols
    cov = radar_micro_features.coverage()
    ts = radar.now_cn().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[ablate] start symbols={symbols} bars={bars} folds={folds} micro={cov}", file=sys.stderr)

    md = radar.MarketData(cfg)
    panels = _build_panels(md, cfg, symbols, bars, horizons, label_mode, cost_pct, up_atr, dn_atr, feats_all)
    if not any(len(v) for v in panels.values()):
        print("[ablate] 无可用数据", file=sys.stderr)
        return 1

    param_reg = {
        "objective": "regression", "learning_rate": 0.04, "num_leaves": 15, "max_depth": 5,
        "min_data_in_leaf": 80, "bagging_fraction": 0.8, "bagging_freq": 1,
        "feature_fraction": 0.75, "lambda_l2": 15.0, "seed": 42, "num_threads": 4, "verbose": -1,
    }
    param_meta = dict(param_reg)
    param_meta.update({"objective": "binary", "learning_rate": 0.05})

    variants = {}
    for name, feats, mcols in (
        ("without_micro", feats_base, []),
        ("with_micro", feats_base + micro_cols, micro_cols),
    ):
        print(f"[ablate] variant={name} n_feats={len(feats)}", file=sys.stderr)
        variants[name] = _run_variant(panels, feats, horizons, folds, min_train_frac, min_train_rows,
                                      min_val_rows, rounds, meta_rounds, bag_seeds, param_reg,
                                      param_meta, mcols)

    delta = {"horizons": {}}
    for h in horizons:
        a = (variants["with_micro"]["horizons"].get(str(h)) or {}).get("metrics") or {}
        b = (variants["without_micro"]["horizons"].get(str(h)) or {}).get("metrics") or {}
        if not a or not b:
            continue
        delta["horizons"][str(h)] = {
            k: round(float(a.get(k, 0) or 0) - float(b.get(k, 0) or 0), 4)
            for k in ("auc", "rank_ic", "top_lift", "top_mean_net", "max_dd")
        }
    ea = variants["with_micro"].get("ensemble") or {}
    eb = variants["without_micro"].get("ensemble") or {}
    if ea and eb:
        delta["ensemble"] = {
            k: round(float(ea.get(k, 0) or 0) - float(eb.get(k, 0) or 0), 4)
            for k in ("auc", "top10_precision", "top_mean_net", "ece")
        }
    # 结论判定：优先看多周期融合 AUC 与各周期 AUC 均值
    auc_deltas = [v["auc"] for v in delta["horizons"].values() if "auc" in v]
    mean_auc_delta = float(np.mean(auc_deltas)) if auc_deltas else 0.0
    ens_delta = float((delta.get("ensemble") or {}).get("auc", 0.0) or 0.0)
    if mean_auc_delta >= 0.005 and ens_delta >= 0.005:
        verdict = "micro_helps"
    elif mean_auc_delta <= -0.005 and ens_delta <= -0.005:
        verdict = "micro_hurts"
    else:
        verdict = "inconclusive"

    out = {
        "ts": ts, "symbols": symbols, "bars": bars, "folds": folds, "horizons": horizons,
        "label_mode": label_mode, "cost_pct": cost_pct, "bag_seeds": bag_seeds,
        "micro_coverage": cov, "micro_cols": micro_cols,
        "note": "仅池化模型（pooled 回归+元标签）；不改变线上模型与冠军登记。",
        "variants": variants, "delta": delta,
        "mean_horizon_auc_delta": round(mean_auc_delta, 4),
        "verdict": verdict,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        f"# 加密微观因子消融实验 · {ts}（北京时间）", "",
        f"- 口径：同一数据窗口（{bars} 根 1h K 线）、同滚动 {folds} 折、同标签（{label_mode}）、同随机种子 ×{bag_seeds}；仅池化模型。",
        f"- 微观覆盖：{cov}",
        f"- 结论：**{ {'micro_helps': '微观特征有增益', 'micro_hurts': '微观特征拖累', 'inconclusive': '差异不显著/不确定'}.get(verdict, verdict) }**"
        f"（各周期 AUC 差值均值 {mean_auc_delta:+.4f}，融合 AUC 差值 {ens_delta:+.4f}）", "",
        "| 周期 | 不含微观 AUC | 含微观 AUC | ΔAUC | ΔIC | ΔTopLift | Δ头部净收益% |",
        "|---|---|---|---|---|---|---|",
    ]
    for h in horizons:
        a = (variants["with_micro"]["horizons"].get(str(h)) or {}).get("metrics") or {}
        b = (variants["without_micro"]["horizons"].get(str(h)) or {}).get("metrics") or {}
        d = delta["horizons"].get(str(h)) or {}
        lines.append(f"| h={h} | {b.get('auc', '-')} | {a.get('auc', '-')} | {d.get('auc', '-')} | "
                     f"{d.get('rank_ic', '-')} | {d.get('top_lift', '-')} | {d.get('top_mean_net', '-')} |")
    if ea and eb:
        lines += ["", "| 融合 | 不含微观 | 含微观 | Δ |", "|---|---|---|---|",
                  f"| AUC | {eb.get('auc', '-')} | {ea.get('auc', '-')} | {delta.get('ensemble', {}).get('auc', '-')} |",
                  f"| Top10命中 | {eb.get('top10_precision', '-')} | {ea.get('top10_precision', '-')} | {delta.get('ensemble', {}).get('top10_precision', '-')} |"]
    lines += ["", "## 含微观特征版本的特征重要性（gain 占比 Top12）", ""]
    top_imp = ((variants["with_micro"]["horizons"].get(str(primary_h)) or {}).get("importance_top") or {})
    for k, v in top_imp.items():
        lines.append(f"- {k}: {v:.3f}")
    share = (variants["with_micro"]["horizons"].get(str(primary_h)) or {}).get("micro_gain_share")
    lines.append(f"- 微观 5 个特征合计 gain 占比（h={primary_h}）：{share}")
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[ablate] verdict={verdict} mean_auc_delta={mean_auc_delta:+.4f} ens_auc_delta={ens_delta:+.4f}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
