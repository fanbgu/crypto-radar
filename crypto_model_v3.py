"""CryptoRadar 加密模型 v3：多周期方向收益/元标签 + 成本模型 + 衍生品特征
+ 回归预期净收益 + 元标签 + 趋势/波动状态模型 + 分状态专家 + 漂移/回退。

由 radar.py 的 cmd_ml() 委托调用；模型文件与 crypto_ml.json 对齐。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent


def fetch_deriv_history(symbol, limit=1000):
    """Gate 合约统计历史（4h，最多 1000 条≈166 天）→ 与 1h K 线对齐的衍生品特征表。"""
    import requests
    import radar
    contract = symbol.replace("/", "_").upper()
    try:
        r = requests.get(
            "https://api.gateio.ws/api/v4/futures/usdt/contract_stats",
            params={"contract": contract, "interval": "4h", "limit": int(limit)},
            timeout=40, verify=radar._ssl_verify(),
        )
        r.raise_for_status()
        rows = r.json()
        if not isinstance(rows, list) or not rows:
            return pd.DataFrame()
        d = pd.DataFrame(rows)
        t = pd.to_numeric(d.get("time"), errors="coerce")
        if t.isna().all():
            return pd.DataFrame()
        # Gate 时间戳有秒/毫秒两种口径，统一成毫秒
        t_ms = np.where(t > 1e11, t, t * 1000.0)
        d["ts_ms"] = t_ms.astype("int64")
        d = d.sort_values("ts_ms").drop_duplicates("ts_ms").reset_index(drop=True)
        out = pd.DataFrame({"ts_ms": d["ts_ms"]})
        fr = pd.to_numeric(d.get("last_funding_rate"), errors="coerce")
        out["funding_pct"] = fr * 100.0
        oi = pd.to_numeric(d.get("open_interest_usd"), errors="coerce")
        out["oi_change_24h"] = (oi / oi.shift(6) - 1.0) * 100.0
        out["lsr_account"] = pd.to_numeric(d.get("lsr_account"), errors="coerce")
        out["top_lsr_account"] = pd.to_numeric(d.get("top_lsr_account"), errors="coerce")
        lq = pd.to_numeric(d.get("long_liq_usd"), errors="coerce").fillna(0.0)
        sq = pd.to_numeric(d.get("short_liq_usd"), errors="coerce").fillna(0.0)
        denom = (lq + sq).replace(0, np.nan)
        out["liq_imbalance"] = ((lq - sq) / denom).fillna(0.0)
        out["mark_price"] = pd.to_numeric(d.get("mark_price"), errors="coerce")
        for c in ("funding_pct", "oi_change_24h", "lsr_account", "top_lsr_account", "liq_imbalance"):
            out[c] = out[c].ffill().fillna(radar._crypto_ml_deriv_defaults().get(c, 0.0))
        return out[["ts_ms", "funding_pct", "oi_change_24h", "lsr_account", "top_lsr_account",
                    "liq_imbalance", "mark_price"]]
    except Exception as e:
        print(f"[crypto-v3] {symbol} 衍生品历史获取失败: {e}", file=sys.stderr)
        return pd.DataFrame()


def _to_ms(series):
    """把 Gate 行情时间（ms/s/ns/字符串）统一成毫秒 int64 数组。"""
    if pd.api.types.is_datetime64_any_dtype(series):
        return (series.astype("int64") // 10**6).to_numpy(dtype="int64")
    if pd.api.types.is_numeric_dtype(series):
        v = series.astype("int64").to_numpy()
        return np.where(v > 1e14, v // 10**6, np.where(v > 1e11, v, v * 1000)).astype("int64")
    dt = pd.to_datetime(series, utc=True)
    return (dt.astype("int64") // 10**6).to_numpy(dtype="int64")


def _align_deriv(df, deriv_hist):
    """把 4h 衍生品统计按时间 asof 对齐到 1h 行情，并计算基差。"""
    import radar
    defaults = radar._crypto_ml_deriv_defaults()
    if deriv_hist is None or len(deriv_hist) == 0:
        for k, v in defaults.items():
            df[k] = v
        return df
    d = deriv_hist.sort_values("ts_ms").copy()
    ts_ms = _to_ms(df["ts"])
    left = pd.DataFrame({"ts_ms": ts_ms, "close": df["close"].to_numpy()}).sort_values("ts_ms")
    right = d[["ts_ms", "funding_pct", "oi_change_24h", "lsr_account", "top_lsr_account",
               "liq_imbalance", "mark_price"]].sort_values("ts_ms").copy()
    # Gate contract_stats 的 time 为 4h 区间起点，统计值要到区间结束才完全可知；
    # 右移 4h 再用 backward asof，严格避免用未来 4h 的 OI/资金费率/标记价泄漏到早期 1h K 线。
    right["ts_ms"] = right["ts_ms"] + 4 * 3600 * 1000
    merged = pd.merge_asof(left, right, on="ts_ms", direction="backward")
    merged = merged.sort_index()
    for k, v in defaults.items():
        if k == "basis_pct":
            merged[k] = ((merged["mark_price"] / merged["close"] - 1.0) * 100.0).fillna(0.0)
        elif k in merged.columns:
            merged[k] = merged[k].replace([np.inf, -np.inf], np.nan).fillna(v)
        else:
            merged[k] = v
    for k, v in defaults.items():
        df[k] = merged[k].to_numpy()
    return df


def _add_regime(df):
    """向量化计算趋势/波动状态（与 radar._crypto_regime_from_features 同口径）。"""
    ret24 = pd.to_numeric(df.get("ret24"), errors="coerce").fillna(0.0)
    ema_slope = pd.to_numeric(df.get("ema_slope"), errors="coerce").fillna(0.0)
    ema20_dist = pd.to_numeric(df.get("ema20_dist"), errors="coerce").fillna(0.0)
    vol20 = pd.to_numeric(df.get("vol20"), errors="coerce").fillna(2.0)
    sc = 50.0 + (ret24 * 3.0).clip(-20.0, 20.0) + (ema_slope * 20.0).clip(-15.0, 15.0) \
        + (ema20_dist * 3.0).clip(-10.0, 10.0) - ((vol20 - 2.0) * 5.0).clip(0.0, 18.0)
    sc = sc.clip(0.0, 100.0)
    is_on = (sc >= 60) & (ema20_dist > 0.2) & (vol20 < 4.5)
    is_off = (sc <= 40) | ((ret24 < -2.0) & (ema_slope < 0))
    code = np.where(is_on, 2, np.where(is_off, 0, 1)).astype(int)
    labels = np.where(code == 2, "趋势偏多", np.where(code == 0, "趋势偏空", "震荡分化"))
    df["regime_code"] = code
    df["regime_label"] = labels
    df["regime_score"] = sc.round(1)
    return df


def _metrics(oos, score_col, top_frac=0.1, prob_col=None, stride_ms=None):
    from radar_ml import _auc, prob_ece
    if len(oos) == 0:
        return {"oos_rows": 0, "auc": None, "rank_ic": 0.0, "top_decile_precision": 0.0,
                "base_precision": 0.0, "top_lift": 0.0, "top_mean_net": 0.0, "base_mean_net": 0.0,
                "accuracy": 0.0, "brier": 0.0, "ece": 0.0, "max_dd": 0.0, "top_win_rate": 0.0,
                "oos_dates": 0}
    y = oos["y_meta"].astype(float).to_numpy()
    pred = oos[score_col].astype(float).to_numpy()
    y_reg = oos["y_reg"].astype(float).to_numpy()
    auc = _auc(oos["y_meta"], oos[score_col])
    try:
        ic = float(pd.Series(pred).corr(pd.Series(y_reg), method="spearman"))
    except Exception:
        ic = 0.0
    if not np.isfinite(ic):
        ic = 0.0
    n_top = max(1, int(len(oos) * top_frac))
    idx = np.argsort(-pred)[:n_top]
    top_prec = float(y[idx].mean())
    base_prec = float(y.mean())
    top_net = float(oos["r_net"].iloc[idx].mean())
    base_net = float(oos["r_net"].mean())
    top_win = float((oos["r_net"].to_numpy()[idx] > 0).mean())
    # 概率型分数需要校准后的概率来算 Brier/acc/ECE；回归排序分只用于排序
    p_src = oos[prob_col].astype(float).to_numpy() if prob_col and prob_col in oos.columns else pred
    p = np.clip(p_src, 0, 1)
    brier = float(np.mean((p - y) ** 2))
    acc = float(((p >= 0.5).astype(int) == y.astype(int)).mean())
    ece = float(prob_ece(y, p))
    # 头部十分位策略的等权逐日净值最大回撤（%）：每个入场日取当日打分前10%的标的平均净收益
    max_dd = 0.0
    try:
        if "date" in oos.columns and len(oos) > 10:
            tmp = oos[["date", score_col, "r_net"]].dropna().copy()
            # 稳健化：单笔收益先按 ±30% 截尾，避免个别异常行情/插针放大回撤
            tmp["r_net"] = pd.to_numeric(tmp["r_net"], errors="coerce").clip(-30.0, 30.0)
            daily = []
            dates_sorted = []
            for dt_key, g in tmp.groupby("date", sort=True):
                nt = max(1, int(round(len(g) * top_frac)))
                sel = g.sort_values(score_col, ascending=False).head(nt)
                daily.append(float(sel["r_net"].mean()))
                dates_sorted.append(dt_key)
            if daily and stride_ms:
                # 非重叠采样：按周期步长 stride_ms（如 24h）抽样，避免重叠持仓被连续复利重复计算
                try:
                    gaps = np.diff(np.asarray(dates_sorted, dtype=float))
                    gap = float(np.median(gaps)) if len(gaps) else 0.0
                    k = max(1, int(round(float(stride_ms) / gap))) if gap > 0 else 1
                    daily = daily[::k]
                except Exception:
                    pass
            if daily:
                eq = np.cumprod(1.0 + np.asarray(daily, dtype=float) / 100.0)
                peak = np.maximum.accumulate(eq)
                max_dd = float(np.max(np.maximum(0.0, 1.0 - eq / np.maximum(peak, 1e-12))) * 100.0)
    except Exception:
        max_dd = 0.0
    return {
        "oos_rows": int(len(oos)), "oos_dates": int(oos["date"].nunique()),
        "auc": round(float(auc), 4) if auc is not None else None,
        "rank_ic": round(float(ic), 4),
        "top_decile_precision": round(top_prec, 4), "base_precision": round(base_prec, 4),
        "top_lift": round(top_prec - base_prec, 4),
        "top_mean_net": round(top_net, 4), "base_mean_net": round(base_net, 4),
        "top_win_rate": round(top_win, 4), "max_dd": round(max_dd, 3),
        "top10_precision": round(top_prec, 4),
        "top10_mean_ret": round(top_net, 4), "all_mean_ret": round(base_net, 4),
        "accuracy": round(acc, 4), "brier": round(brier, 4), "ece": round(ece, 4),
    }


def _fit_pair(tr, feats, reg_params, meta_params, rounds, meta_rounds, n_bag=1):
    import lightgbm as lgb
    from radar_ml import BagModel
    n_bag = max(1, int(n_bag or 1))
    regs, metas = [], []
    for i in range(n_bag):
        s = 42 + i * 101
        rp = dict(reg_params)
        rp.update({"seed": s, "bagging_seed": s + 1, "feature_fraction_seed": s + 2})
        mp = dict(meta_params)
        mp.update({"seed": s + 7, "bagging_seed": s + 8, "feature_fraction_seed": s + 9})
        regs.append(lgb.train(rp, lgb.Dataset(tr[feats], label=tr["y_reg"].astype(float)),
                              num_boost_round=rounds))
        metas.append(lgb.train(mp, lgb.Dataset(tr[feats], label=tr["y_meta"].astype(int)),
                               num_boost_round=meta_rounds))
    reg = regs[0] if len(regs) == 1 else BagModel(regs)
    meta = metas[0] if len(metas) == 1 else BagModel(metas)
    return {"reg": reg, "meta": meta}


def _predict_pack(df, feats, pack, regime_selected):
    reg = np.full(len(df), np.nan, dtype=float)
    meta = np.full(len(df), np.nan, dtype=float)
    rcs = df["regime_code"].to_numpy() if "regime_code" in df.columns else np.ones(len(df), dtype=int)
    for rc in (0, 1, 2):
        mask = rcs == rc
        if not mask.any():
            continue
        fam = (regime_selected or {}).get(str(rc), "pool")
        pp = pack.get(f"expert_{rc}") if fam == "expert" else None
        if pp is None:
            pp = pack.get("pool")
        if pp is None:
            continue
        reg[mask] = pp["reg"].predict(df.loc[mask, feats])
        meta[mask] = pp["meta"].predict(df.loc[mask, feats])
    return reg, meta


def _score_blend(df, reg_col, meta_col, out_col):
    r = df[reg_col].rank(pct=True, method="average")
    m = df[meta_col].rank(pct=True, method="average")
    df[out_col] = 0.6 * r + 0.4 * m
    return df


def run_crypto_ml(md, cfg, symbols):
    import radar
    import radar_ml
    import radar_alpha
    import radar_attrib
    import radar_registry

    # 训练前备份当前冠军；挑战者未通过时自动恢复旧模型文件与报告
    try:
        radar_registry.backup_champion("crypto")
    except Exception:
        pass
    mlcfg = cfg.get("ml", {}) if isinstance(cfg.get("ml"), dict) else {}
    horizons = mlcfg.get("horizons") or [24, 36, 48]
    horizons = [int(x) for x in horizons if int(x) > 0] or [24]
    primary_h = int(mlcfg.get("horizon_bars", horizons[0]))
    if primary_h not in horizons:
        horizons = [primary_h] + horizons
    bars = int(os.environ.get("CRYPTO_ML_BARS") or mlcfg.get("bars", 4000))
    folds = int(os.environ.get("CRYPTO_ML_FOLDS") or mlcfg.get("folds", 4))
    min_train_frac = float(mlcfg.get("min_train_frac", 0.35))
    min_train_rows = int(os.environ.get("CRYPTO_ML_MIN_TRAIN") or mlcfg.get("min_train_rows", 1000))
    min_val_rows = int(os.environ.get("CRYPTO_ML_MIN_VAL") or mlcfg.get("min_val_rows", 400))
    rounds = int(os.environ.get("CRYPTO_ML_ROUNDS") or mlcfg.get("rounds", 120))
    meta_rounds = int(os.environ.get("CRYPTO_ML_META_ROUNDS") or mlcfg.get("meta_rounds", 100))
    expert_rounds = int(os.environ.get("CRYPTO_ML_EXPERT_ROUNDS") or mlcfg.get("expert_rounds", 100))
    min_expert_rows = int(mlcfg.get("min_expert_rows", 800))
    cost_pct = float(mlcfg.get("cost_pct", 0.20))
    up_atr = float(mlcfg.get("up_atr", 1.2))
    dn_atr = float(mlcfg.get("dn_atr", 1.0))
    min_auc = float(mlcfg.get("min_auc", 0.55))
    min_ic = float(mlcfg.get("min_ic", 0.02))
    min_top_lift = float(mlcfg.get("min_top_lift", 0.03))
    min_good_folds = int(mlcfg.get("min_good_folds", 3))
    drift_warn = float(mlcfg.get("drift_warn", 0.25))
    drift_high = float(mlcfg.get("drift_high", 0.35))
    auto_rollback_cfg = bool(mlcfg.get("auto_rollback", True))
    # P1 上线门槛：头部净收益必须为正、头部策略最大回撤不超过上限；P2 多模型混合成员数
    min_top_net = float(mlcfg.get("min_top_net", 0.0))
    max_top_dd = float(mlcfg.get("max_top_dd", 65.0))
    bag_seeds = max(1, int(os.environ.get("CRYPTO_ML_BAG") or mlcfg.get("bag_seeds", 3)))
    # 标签口径：triple_barrier（P1 新增：ATR 三重障碍）或 ret（原前瞻净收益）；实测 1h ATR 障碍对加密过紧会掉样本外区分度，
    # 因此保留两种口径，由 config ml.label_mode 决定，实验对比后再定默认。
    label_mode = str(mlcfg.get("label_mode", "triple_barrier")).lower()
    feats = list(radar.CRYPTO_ML_FEATURES)
    micro_cov = {"rows": 0, "days": 0, "symbols": 0, "enabled": False, "sources": {}}
    try:
        import radar_micro_features as _micro
        micro_cov = _micro.coverage()
        if micro_cov.get("enabled"):
            feats = feats + list(_micro.FEATURE_COLS)
    except Exception:
        pass
    micro_phrase = (
        f"微观结构已入模({micro_cov.get('days')}天/{micro_cov.get('rows')}小时)"
        if micro_cov.get("enabled") else "微观样本未达覆盖门槛暂未入模"
    )
    ts = radar.now_cn().strftime("%Y-%m-%d %H:%M:%S")

    raw, latest_features = {}, {}
    feats_cache = {}
    deriv_map = {}
    try:
        with ThreadPoolExecutor(max_workers=min(6, max(2, len(symbols)))) as ex:
            futs = {ex.submit(fetch_deriv_history, sym, 1000): sym for sym in symbols}
            for fut in as_completed(futs):
                sym = futs[fut]
                try:
                    deriv_map[sym] = fut.result()
                except Exception:
                    deriv_map[sym] = pd.DataFrame()
    except Exception:
        deriv_map = {}
    for sym in symbols:
        try:
            if hasattr(md, "ohlcv_history"):
                df = md.ohlcv_history(sym, "1h", limit=bars)
            else:
                df, _ = md.ohlcv(sym, "1h", limit=min(bars, 1000))
            df = radar.add_indicators(df).reset_index(drop=True)
            deriv_hist = deriv_map.get(sym)
            if deriv_hist is None or len(deriv_hist) == 0:
                deriv_hist = fetch_deriv_history(sym, limit=1000)
            df = _align_deriv(df, deriv_hist)
            raw[sym] = df
            feats_df = radar._crypto_ml_feature_frame(df, symbol=sym)
            feats_df = _add_regime(feats_df)
            feats_cache[sym] = feats_df.copy()
            # 保存最新特征（带时间）
            ts_ms = _to_ms(df["ts"])
            feats_df["ts_ms"] = ts_ms
            feats_df["symbol"] = sym
            latest_features[sym] = feats_df.iloc[[-1]].copy()
        except Exception as e:
            print(f"[crypto-v3] {sym} 行情失败: {e}", file=sys.stderr)
    report = {
        "ts": ts, "active": False, "reason": "无数据", "blend": float(mlcfg.get("blend", 0.25)),
        "model_type": "crypto_tb_meta_regime_expert_v3",
        "horizon_bars": primary_h, "horizons": horizons, "feature_cols": feats,
        "micro_features": micro_cov, "bag_seeds": bag_seeds,
        "thresholds": {"min_auc": min_auc, "min_ic": min_ic, "min_top_lift": min_top_lift,
                       "min_top_net": min_top_net, "max_dd": max_top_dd, "min_good_folds": min_good_folds},
        "model_file": f"crypto_reg_h{primary_h}.txt",
        "label": ((f"三重障碍标签：1h K线，下一根开盘入场，上障碍 +{up_atr}×ATR / 下障碍 -{dn_atr}×ATR / "
                   f"时间退出第h根收盘（h=24/36/48小时），净收益已扣双边成本{cost_pct:.2f}%；净收益>0为元标签；"
                   f"回归目标为净收益%") if label_mode in ("triple_barrier", "tb") else
                  (f"前瞻净收益标签：1h K线，下一根开盘入场、第h根收盘退出（h=24/36/48小时），"
                   f"净收益已扣双边成本{cost_pct:.2f}%后>0为元标签；回归目标为净收益%")),
        "label_mode": label_mode,
        "cost_model": {"roundtrip_pct": cost_pct, "note": "现货/合约手续费+滑点估算，双边约0.20%/次"},
        "universe": {"symbols": list(raw.keys()), "bars": bars, "features": len(feats),
                     "deriv_features": ["funding_pct", "oi_change_24h", "lsr_account", "top_lsr_account", "liq_imbalance", "basis_pct"],
                     "regime_features": ["ret24", "ema_slope", "ema20_dist", "vol20"]},
        "predictions": {}, "latest_pred": {},
    }
    if len(raw) < 2:
        report["reason"] = "有效标的历史不足"
        radar._crypto_ml_meta_file().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    # 为每个 horizon 构造未来 h 小时净收益/方向标签面板
    # P1：改用三重障碍标签（上障碍 +up_atr×ATR、下障碍 -dn_atr×ATR、时间退出第 h 根收盘，均扣双边成本）
    panels_by_h = {h: [] for h in horizons}
    for sym, df in raw.items():
        feats_df = feats_cache[sym].copy()
        ts_ms = _to_ms(df["ts"])
        close = pd.to_numeric(df["close"], errors="coerce").astype(float)
        tb_by_h = {}
        if label_mode in ("triple_barrier", "tb"):
            try:
                for h in horizons:
                    tb_by_h[h] = radar_alpha.triple_barrier_outcomes(
                        df, h, up_mult=up_atr, dn_mult=dn_atr, cost_pct=cost_pct)
            except Exception as e:
                print(f"[crypto-v3] {sym} 三重障碍标签失败，回退到期收益标签: {e}", file=sys.stderr)
                tb_by_h = {}
        for h in horizons:
            tb = tb_by_h.get(h)
            if tb is not None and len(tb) == len(df):
                tb = tb.reset_index(drop=True)
                r_net = pd.to_numeric(tb["tb_ret"], errors="coerce").astype(float)
                hit = pd.to_numeric(tb["tb_hit"], errors="coerce").fillna(0.0)
                bars = pd.to_numeric(tb["tb_bars"], errors="coerce")
            else:
                nxt_open = close.shift(-1)  # 若行情无 open 字段，则以下一根收盘开盘近似（1h 级别差异很小）
                if "open" in df.columns:
                    nxt_open = pd.to_numeric(df["open"], errors="coerce").astype(float).shift(-1)
                exit_close = close.shift(-int(h))
                r_net = (exit_close / nxt_open - 1.0) * 100.0 - cost_pct
                hit = np.sign(r_net).fillna(0.0)
                bars = pd.Series(float(h), index=df.index)
            part = feats_df.copy()
            part["date"] = ts_ms
            part["symbol"] = sym
            part["r_net"] = r_net.astype(float)
            part["y_meta"] = (part["r_net"] > 0).astype(float)
            part.loc[part["r_net"].isna(), "y_meta"] = np.nan
            part["tb_hit"] = hit.to_numpy()
            part["tb_bars"] = bars.to_numpy()
            part["y_reg"] = part["r_net"].clip(-30, 30)
            part = part.dropna(subset=feats + ["r_net", "y_meta", "y_reg"])
            panels_by_h[h].append(part)

    report["regime_selected_by_h"] = {}
    report["by_horizon"] = []
    report["folds"] = []
    report["feature_importance"] = {}
    oos_meta_for_cal = {}
    oos_y_for_cal = {}
    models_by_horizon = {}
    model_files = []
    h_reports = {}
    param_reg = {
        "objective": "regression", "learning_rate": 0.04, "num_leaves": 15, "max_depth": 5,
        "min_data_in_leaf": 80, "bagging_fraction": 0.8, "bagging_freq": 1,
        "feature_fraction": 0.75, "lambda_l2": 15.0, "seed": 42, "num_threads": 4, "verbose": -1,
    }
    param_meta = dict(param_reg)
    param_meta.update({"objective": "binary", "learning_rate": 0.05})
    param_exp = dict(param_reg)
    param_exp.update({"min_data_in_leaf": 50, "learning_rate": 0.05})

    for h in horizons:
        if not panels_by_h[h]:
            h_reports[h] = {"horizon": h, "active": False, "reason": "无数据", "metrics": {}, "folds": []}
            report["by_horizon"].append(h_reports[h])
            continue
        panel = pd.concat(panels_by_h[h], ignore_index=True).sort_values(["date", "symbol"]).reset_index(drop=True)
        dates = sorted(panel["date"].unique())
        init = int(len(dates) * min_train_frac)
        remain = dates[init:]
        oof_parts, folds_rep = [], []
        pack_list = {}
        if len(remain) >= folds * 5:
            step = max(1, len(remain) // folds)
            for k in range(folds):
                vd = remain[k * step:(k + 1) * step] if k < folds - 1 else remain[k * step:]
                if not vd:
                    continue
                vstart = int(vd[0])
                purge_ms = int(h) * 3600 * 1000
                tr = panel[panel["date"] < (vstart - purge_ms)]
                va = panel[panel["date"].isin(vd)].copy()
                if len(tr) < min_train_rows or len(va) < min_val_rows:
                    folds_rep.append({"fold": k + 1, "val_range": [int(vd[0]), int(vd[-1])],
                                      "train_rows": int(len(tr)), "val_rows": int(len(va)), "skipped": "样本不足"})
                    continue
                pack = {"pool": _fit_pair(tr, feats, param_reg, param_meta, rounds, meta_rounds, bag_seeds)}
                for rc in (0, 1, 2):
                    sub = tr[tr["regime_code"] == rc]
                    if len(sub) >= min_expert_rows and sub["y_meta"].nunique() > 1:
                        try:
                            pack[f"expert_{rc}"] = _fit_pair(sub, feats, param_exp, param_meta, expert_rounds,
                                                              max(40, meta_rounds - 20), bag_seeds)
                        except Exception:
                            pass
                pr_pool = pack["pool"]["reg"].predict(va[feats])
                pm_pool = pack["pool"]["meta"].predict(va[feats])
                va["pred_reg_pool"] = pr_pool
                va["pred_meta_pool"] = pm_pool
                pe_r, pe_m = pr_pool.copy(), pm_pool.copy()
                rcs = va["regime_code"].to_numpy()
                for rc in (0, 1, 2):
                    mask = rcs == rc
                    if mask.any() and f"expert_{rc}" in pack:
                        pe_r[mask] = pack[f"expert_{rc}"]["reg"].predict(va.loc[mask, feats])
                        pe_m[mask] = pack[f"expert_{rc}"]["meta"].predict(va.loc[mask, feats])
                va["pred_reg_exp"] = pe_r
                va["pred_meta_exp"] = pe_m
                va = _score_blend(va, "pred_reg_pool", "pred_meta_pool", "score_pool")
                va = _score_blend(va, "pred_reg_exp", "pred_meta_exp", "score_exp")
                evp = _metrics(va, "score_pool", prob_col="pred_meta_pool", stride_ms=int(h) * 3600 * 1000)
                eve = _metrics(va, "score_exp", prob_col="pred_meta_exp", stride_ms=int(h) * 3600 * 1000)
                folds_rep.append({
                    "fold": k + 1, "val_range": [int(vd[0]), int(vd[-1])],
                    "train_rows": int(len(tr)), "val_rows": int(len(va)),
                    "pooled_auc": evp["auc"], "pooled_ic": evp["rank_ic"], "pooled_top_lift": evp["top_lift"],
                    "expert_auc": eve["auc"], "expert_ic": eve["rank_ic"], "expert_top_lift": eve["top_lift"],
                    "experts_trained": sorted([int(x.split("_")[1]) for x in pack if x.startswith("expert_")]),
                })
                va["fold"] = k + 1
                oof_parts.append(va)
        if not oof_parts:
            h_reports[h] = {"horizon": h, "active": False, "reason": "滚动验证无可用折", "metrics": {},
                            "folds": folds_rep}
            report["by_horizon"].append(h_reports[h])
            continue
        oos = pd.concat(oof_parts, ignore_index=True)
        regime_selected = {}
        by_regime = {}
        for rc, rn in ((0, "trend_down"), (1, "range"), (2, "trend_up")):
            sub = oos[oos["regime_code"] == rc]
            if len(sub) == 0:
                regime_selected[str(rc)] = "pool"
                continue
            mp = _metrics(sub, "score_pool", prob_col="pred_meta_pool", stride_ms=int(h) * 3600 * 1000)
            me = _metrics(sub, "score_exp", prob_col="pred_meta_exp", stride_ms=int(h) * 3600 * 1000)
            sel = "expert" if (me["top_lift"] > mp["top_lift"] + 0.02 and len(sub) >= 300) else "pool"
            regime_selected[str(rc)] = sel
            by_regime[rn] = {"rows": int(len(sub)), "pooled": mp, "expert": me, "selected": sel,
                             "selected_metrics": me if sel == "expert" else mp}
        oos["pred_reg_sel"] = oos["pred_reg_pool"]
        oos["pred_meta_sel"] = oos["pred_meta_pool"]
        for rc in (0, 1, 2):
            if regime_selected.get(str(rc)) == "expert":
                mask = oos["regime_code"] == rc
                oos.loc[mask, "pred_reg_sel"] = oos.loc[mask, "pred_reg_exp"]
                oos.loc[mask, "pred_meta_sel"] = oos.loc[mask, "pred_meta_exp"]
        oos = _score_blend(oos, "pred_reg_sel", "pred_meta_sel", "score_selected")
        ev = {"pooled": _metrics(oos, "score_pool", prob_col="pred_meta_pool", stride_ms=int(h) * 3600 * 1000),
              "expert": _metrics(oos, "score_exp", prob_col="pred_meta_exp", stride_ms=int(h) * 3600 * 1000),
              "selected": _metrics(oos, "score_selected", prob_col="pred_meta_sel", stride_ms=int(h) * 3600 * 1000)}
        # 每折检查（样本外整体选模后按折计算 AUC 与 top_lift）
        good = 0
        for f in folds_rep:
            if f.get("skipped"):
                continue
            sub = oos[oos["fold"] == f["fold"]]
            em_f = _metrics(sub, "score_selected", prob_col="pred_meta_sel", stride_ms=int(h) * 3600 * 1000) if len(sub) else {}
            f["selected_auc"] = em_f.get("auc")
            f["selected_ic"] = em_f.get("rank_ic")
            f["selected_top_lift"] = em_f.get("top_lift")
            f["selected_top_net"] = em_f.get("top_mean_net")
            if em_f.get("auc") is not None and float(em_f["auc"]) > 0.5 and float(em_f.get("top_lift", 0)) > 0:
                good += 1
        # 保存该周期最终全量模型（剔除最后 h 根标签尾部已自动 dropna）；P2：多 seed 混合（BagModel）
        pack_final = {"pool": _fit_pair(panel, feats, param_reg, param_meta, rounds, meta_rounds, bag_seeds)}
        for rc, rn in ((0, "off"), (1, "mid"), (2, "on")):
            sub = panel[panel["regime_code"] == rc]
            if len(sub) >= min_expert_rows and sub["y_meta"].nunique() > 1:
                try:
                    pack_final[f"expert_{rc}"] = _fit_pair(sub, feats, param_exp, param_meta, expert_rounds,
                                                           max(40, meta_rounds - 20), bag_seeds)
                except Exception:
                    pass
        entry = {"pool": {"reg": f"crypto_reg_h{h}.txt", "meta": f"crypto_meta_h{h}.txt"}}
        for obj, pack_obj in (("reg", "reg"), ("meta", "meta")):
            if radar_ml.save_model(pack_final["pool"][pack_obj], radar.BASE / "reports" / entry["pool"][obj]):
                model_files.append(entry["pool"][obj])
        for rc, rn in ((0, "off"), (1, "mid"), (2, "on")):
            if f"expert_{rc}" in pack_final:
                fr = f"crypto_reg_{rn}_h{h}.txt"
                fm = f"crypto_meta_{rn}_h{h}.txt"
                ok_r = radar_ml.save_model(pack_final[f"expert_{rc}"]["reg"], radar.BASE / "reports" / fr)
                ok_m = radar_ml.save_model(pack_final[f"expert_{rc}"]["meta"], radar.BASE / "reports" / fm)
                if ok_r:
                    model_files.append(fr)
                if ok_m:
                    model_files.append(fm)
                entry[f"expert_{rc}"] = {"reg": fr, "meta": fm}
        models_by_horizon[str(h)] = entry
        # 概率校准用样本外 meta 概率（选模后）
        oos_meta_for_cal[h] = oos[["date", "symbol", "pred_meta_sel", "y_meta", "r_net"]].copy()
        ev_sel = ev["selected"]
        h_active = bool(
            good >= min_good_folds and ev_sel.get("auc") is not None
            and float(ev_sel["auc"]) >= min_auc
            and float(ev_sel["rank_ic"]) >= min_ic
            and float(ev_sel["top_lift"]) >= min_top_lift
            and float(ev_sel.get("top_mean_net", 0.0)) >= min_top_net
            and float(ev_sel.get("max_dd", 0.0)) <= max_top_dd
        )
        h_rep = {
            "horizon": h, "active": h_active,
            "reason": "样本外达标" if h_active else (
                f"未达标(AUC {ev_sel['auc']}/{min_auc}, IC {ev_sel['rank_ic']}/{min_ic}, "
                f"TopLift {ev_sel['top_lift']}/{min_top_lift}, 头部净收益 {ev_sel.get('top_mean_net')}/{min_top_net}, "
                f"头部回撤 {ev_sel.get('max_dd')}/{max_top_dd}, 正折 {good}/{len(folds_rep)})"),
            "metrics": ev_sel, "pooled_metrics": ev["pooled"], "expert_metrics": ev["expert"],
            "folds": folds_rep, "regime_selected": regime_selected, "by_regime": by_regime,
            "feature_importance": {k: round(float(v), 4) for k, v in sorted(
                zip(feats, (pack_final.get("expert_2") or pack_final["pool"])["reg"].feature_importance("gain")),
                key=lambda kv: -kv[1])},
        }
        h_reports[h] = h_rep
        report["regime_selected_by_h"][str(h)] = regime_selected
        report["by_horizon"].append({k: v for k, v in h_rep.items() if k not in ("by_regime", "folds")})
        if h == primary_h:
            report["folds"] = folds_rep
            report["feature_importance"] = h_rep["feature_importance"]
            report["regime_selected"] = regime_selected
        print(f"[crypto-v3] h={h} active={h_active} auc={ev_sel.get('auc')} ic={ev_sel.get('rank_ic')} "
              f"top_lift={ev_sel.get('top_lift')} net={ev_sel.get('top_mean_net')} dd={ev_sel.get('max_dd')} "
              f"good={good}/{len(folds_rep)} sel={regime_selected}", file=sys.stderr)

    if not models_by_horizon:
        report["reason"] = "各周期训练均失败"
        radar._crypto_ml_meta_file().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    # 多周期元标签概率融合 + 等渗校准
    common = None
    for h in horizons:
        if h not in oos_meta_for_cal:
            continue
        o = oos_meta_for_cal[h][["date", "symbol", "pred_meta_sel", "y_meta", "r_net"]].rename(
            columns={"pred_meta_sel": f"pm_{h}", "r_net": f"rn_{h}"})
        common = o if common is None else common.merge(o, on=["date", "symbol", "y_meta"], how="inner")
    if common is not None and len(common) > 50:
        pcols = [f"pm_{h}" for h in horizons if f"pm_{h}" in common.columns]
        raw_ens = common[pcols].mean(axis=1).to_numpy()
        knots = radar_ml.fit_isotonic(raw_ens, common["y_meta"].to_numpy())
        calibrated = radar_ml.apply_isotonic(raw_ens, knots)
        from radar_ml import _auc
        ens_auc = _auc(common["y_meta"], calibrated)
        ens_ic = float(pd.Series(calibrated).corr(pd.Series(common["y_meta"]), method="spearman")) if len(common) > 3 else 0.0
        q90 = float(np.quantile(calibrated, 0.9)) if len(calibrated) else 0.0
        top_mask = calibrated >= q90
        ens_metrics = {
            "oos_rows": int(len(common)), "auc": round(float(ens_auc), 4) if ens_auc is not None else None,
            "rank_ic": round(float(ens_ic), 4) if np.isfinite(ens_ic) else 0.0,
            "top10_precision": round(float(common.loc[top_mask, "y_meta"].mean()), 4) if top_mask.any() else 0.0,
            "base_precision": round(float(common["y_meta"].mean()), 4),
            "brier_raw": round(float(np.mean((raw_ens - common["y_meta"]) ** 2)), 4),
            "brier_cal": round(float(np.mean((calibrated - common["y_meta"]) ** 2)), 4),
            "ece_raw": radar_ml.prob_ece(common["y_meta"].to_numpy(), raw_ens),
            "ece_cal": radar_ml.prob_ece(common["y_meta"].to_numpy(), calibrated),
        }
        ens_metrics["top_lift"] = round(ens_metrics["top10_precision"] - ens_metrics["base_precision"], 4)
        # P1：多周期融合概率的头部净收益与头部策略最大回撤（用主周期 h 的三重障碍净收益）
        rnet_col = f"rn_{primary_h}" if f"rn_{primary_h}" in common.columns else next(
            (c for c in common.columns if c.startswith("rn_")), None)
        if rnet_col:
            try:
                rn = pd.to_numeric(common[rnet_col], errors="coerce").clip(-30.0, 30.0).to_numpy(dtype=float)
                ens_metrics["top_mean_net"] = round(float(np.nanmean(rn[top_mask])), 4)
                ens_metrics["base_mean_net"] = round(float(np.nanmean(rn)), 4)
                tmp = pd.DataFrame({"date": common["date"].to_numpy(), "r_net": rn, "score": calibrated}).dropna()
                daily, dates_sorted = [], []
                for dt_key, g in tmp.groupby("date", sort=True):
                    nt = max(1, int(round(len(g) * 0.1)))
                    daily.append(float(g.sort_values("score", ascending=False).head(nt)["r_net"].mean()))
                    dates_sorted.append(dt_key)
                if daily and len(dates_sorted) > 1:
                    gaps = np.diff(np.asarray(dates_sorted, dtype=float))
                    gap = float(np.median(gaps)) if len(gaps) else 0.0
                    k = max(1, int(round(float(primary_h) * 3600 * 1000 / gap))) if gap > 0 else 1
                    daily = daily[::k]
                if daily:
                    eq = np.cumprod(1.0 + np.asarray(daily, dtype=float) / 100.0)
                    peak = np.maximum.accumulate(eq)
                    ens_metrics["max_dd"] = round(float(np.max(np.maximum(0.0, 1.0 - eq / np.maximum(peak, 1e-12))) * 100.0), 3)
            except Exception:
                pass
        report["calibration"] = knots
        report["metrics"] = ens_metrics
        report["active_horizons"] = [int(h) for h, x in h_reports.items() if x.get("active")]
    else:
        report["calibration"] = []
        report["metrics"] = (h_reports.get(primary_h) or {}).get("metrics") or {}
        report["active_horizons"] = []

    # 漂移与归因回退
    all_ref = pd.concat([panels_by_h[primary_h][i] for i in range(len(panels_by_h[primary_h]))], ignore_index=True) \
        if panels_by_h.get(primary_h) else pd.DataFrame()
    drift = {"level": "low", "max_psi": 0.0, "mean_psi": 0.0, "features": {}}
    if len(all_ref):
        dates_p = sorted(all_ref["date"].unique())
        ref_dates = set(dates_p[:max(10, int(len(dates_p) * 0.75))])
        ref = all_ref[all_ref["date"].isin(ref_dates)]
        recent = all_ref[~all_ref["date"].isin(ref_dates)]
        drift_feats = [c for c in feats if c not in ("funding_pct", "oi_change_24h", "lsr_account",
                                                     "top_lsr_account", "liq_imbalance", "basis_pct")]
        drift = radar_alpha.feature_drift(ref, recent, drift_feats, warn=drift_warn, high=drift_high)
    attr_records = []
    try:
        jp = radar_attrib.journal_path("crypto")
        if jp.exists():
            jj = json.loads(jp.read_text(encoding="utf-8"))
            attr_records = jj.get("records") if isinstance(jj, dict) else []
    except Exception:
        attr_records = []
    attr_rb = radar_attrib.rollback_decision(attr_records or [])
    rollback = {"attribution": attr_rb, "drift_level": drift.get("level"),
                "max_psi": drift.get("max_psi"), "triggered": False, "reason": ""}
    if auto_rollback_cfg and attr_rb.get("triggered"):
        rollback["triggered"] = True
        rollback["reason"] = "归因表现恶化：" + str(attr_rb.get("reason"))
    if auto_rollback_cfg and drift.get("level") == "high":
        rollback["triggered"] = True
        rollback["reason"] = (rollback["reason"] + "；" if rollback["reason"] else "") + \
            f"特征漂移严重（max PSI {drift.get('max_psi')}，均值 {drift.get('mean_psi')}）"
    report["drift"] = drift
    report["rollback"] = rollback
    report["auto_rollback"] = bool(rollback.get("triggered"))

    active_h = sum(1 for x in h_reports.values() if x.get("active"))
    em = report.get("metrics") or {}
    passed = (
        active_h >= max(1, len(horizons) - 1)
        and em.get("auc") is not None and float(em["auc"]) >= min_auc
        and float(em.get("top_lift", 0)) >= min_top_lift
        and not report["auto_rollback"]
    )
    report["active"] = bool(passed and len(models_by_horizon) == len(horizons))
    if report["auto_rollback"]:
        report["reason"] = "自动回退（降级为规则模型）：" + str(rollback.get("reason"))
    elif report["active"]:
        report["reason"] = (f"样本外验证通过（{len(horizons)}周期集成·{label_mode}标签/成本模型·衍生品特征·{micro_phrase}·状态专家·"
                            f"{bag_seeds}种子混合·已校准）")
    else:
        report["reason"] = (
            f"样本外未达标(AUC {em.get('auc')}/{min_auc}, TopLift {em.get('top_lift')}/{min_top_lift}, "
            f"达标周期 {active_h}/{len(horizons)} [单周期需 AUC≥{min_auc}、IC≥{min_ic}、TopLift≥{min_top_lift}、"
            f"头部净收益≥{min_top_net}%、头部回撤≤{max_top_dd}%], 回退={report['auto_rollback']})"
        )
    report["model_files"] = model_files
    report["models_by_horizon"] = models_by_horizon
    report["fill_values"] = radar._crypto_ml_deriv_defaults()

    # 最新推理（用最新特征 + 默认/最新衍生品历史特征；实时预测再覆盖实时 deriv）
    if report["active"]:
        models = {}
        for h in horizons:
            ent = models_by_horizon.get(str(h))
            if not ent:
                continue
            pack = {}
            for key, files in ent.items():
                pack[key] = {"reg": radar_ml.load_model(radar.BASE / "reports" / files["reg"]),
                             "meta": radar_ml.load_model(radar.BASE / "reports" / files["meta"])}
            models[h] = pack
        latest_pred = {}
        for sym, row in latest_features.items():
            try:
                rlast = row.iloc[0]
                rc = int(rlast.get("regime_code", 1))
                ps = []
                for h in horizons:
                    pack = models.get(h)
                    if not pack:
                        continue
                    regsel = (h_reports.get(h) or {}).get("regime_selected") or {}
                    fam = regsel.get(str(rc), "pool")
                    pp = pack.get(f"expert_{rc}") if fam == "expert" else None
                    if pp is None:
                        pp = pack.get("pool")
                    ps.append(float(radar_ml.predict_prob(pp["meta"], row[feats])[0]))
                if ps:
                    rawp = float(np.mean(ps))
                    calp = float(radar_ml.apply_isotonic([rawp], report.get("calibration") or [])[0])
                    latest_pred[sym] = round(calp, 4)
            except Exception:
                continue
        report["latest_pred"] = latest_pred

    report["calibration_updated_at"] = ts
    report["known_limitations"] = [
        "衍生品历史仅约166天且为4h采样前向对齐；微观结构由 Binance 历史 aggTrades/bookDepth 小时聚合与 Gate 实时采样共同提供，仅使用小时结束后数据，覆盖达标(≥5天且≥300小时)后进入训练；Binance 与 Gate 口径差异需通过重叠期相关性和样本外消融监控",
        "状态模型为单币种趋势/波动代理，非全市场宽度模型",
        "回测按下一根开盘入场、三重障碍/第h根收盘退出估算成本，未完全模拟极端插针滑点与强平",
    ]
    reports = radar.BASE / "reports"
    reports.mkdir(exist_ok=True)
    candidate_info = dict(report)
    restored = None
    if not report["active"]:
        try:
            restored = radar_registry.restore_champion("crypto")
            if restored:
                radar_registry.record("crypto", candidate_info, "kept_champion",
                                      note=f"挑战者未通过：{report.get('reason', '')[:180]}")
        except Exception:
            restored = None
    if restored:
        radar._CRYPTO_ML_CACHE.update(ts=None, meta=None, models=None)
        print("[crypto-v3] 挑战者未通过，已恢复旧冠军模型文件与报告", file=sys.stderr)
        return restored
    radar._crypto_ml_meta_file().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        radar_registry.record("crypto", report, "promoted" if report["active"] else "rejected")
    except Exception:
        pass
    radar._CRYPTO_ML_CACHE.update(ts=None, meta=None, models=None)
    # Markdown 报告
    lines = [
        f"# CryptoRadar 加密模型 v3 训练报告 · {ts}（北京时间）", "",
        f"- 状态：{'启用' if report['active'] else '未启用（规则兜底）'} — {report['reason']}",
        f"- 标的：{', '.join(raw.keys())}；1h K 线，多周期集成 {horizons} 小时",
        f"- 特征：{len(feats)} 个（基础量价/趋势/波动 + 6 个衍生品特征：资金费率、OI 24h变化、账户多空比、大户多空比、强平失衡、基差 + 微观结构 5 个：订单簿失衡/主动买入占比/大单失衡/价差/可用标记，当前覆盖率 enabled={micro_cov.get('enabled')} 行数={micro_cov.get('rows')} 天数={micro_cov.get('days')} 来源={micro_cov.get('sources')}）",
        f"- 标签：{report['label']}",
        f"- 成本模型：{report['cost_model']['note']}（双边 {cost_pct:.2f}%/次）",
        f"- 状态模型：趋势/波动状态（趋势偏多/震荡分化/趋势偏空），分状态训练专家模型并择优",
        f"- 多模型混合：池化/专家模型均为 {bag_seeds} 个不同随机种子的 LightGBM 平均（BagModel）",
        f"- 分状态选模（主周期）：{json.dumps(report.get('regime_selected') or {}, ensure_ascii=False)}",
        f"- 样本外融合：AUC {em.get('auc', '-')} / Rank IC {em.get('rank_ic', '-')} / Top10%命中 {em.get('top10_precision', '-')}（基准 {em.get('base_precision', '-')}）/ Brier {em.get('brier_raw', '-')}→{em.get('brier_cal', '-')} / ECE {em.get('ece_raw', '-')}→{em.get('ece_cal', '-')}",
        f"- 上线门槛：AUC≥{min_auc}、IC≥{min_ic}、TopLift≥{min_top_lift}、头部净收益≥{min_top_net}%、头部最大回撤≤{max_top_dd}%、正折≥{min_good_folds}",
        "", "## 各周期", "",
        "| 周期 | 状态 | AUC | Rank IC | Top10%命中 | 基准 | TopLift | 正折 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for h, hr in h_reports.items():
        mm = hr.get("metrics") or {}
        ngood = sum(1 for f in hr.get("folds") or [] if not f.get("skipped") and f.get("selected_auc") and float(f["selected_auc"]) > 0.5)
        lines.append(f"| {h}h | {'通过' if hr.get('active') else '未通过'} | {mm.get('auc', '-')} | {mm.get('rank_ic', '-')} | "
                     f"{mm.get('top10_precision', '-')} | {mm.get('base_precision', '-')} | {mm.get('top_lift', '-')} | {ngood}/{len(hr.get('folds') or [])} |")
    lines += ["", "## 主周期滚动折", "", "| 折 | 验证区间(ms) | 训练行 | 验证行 | 池化AUC | 专家AUC | 选模AUC | 选模TopLift |", "|---|---|---|---|---|---|---|---|"]
    for f in report.get("folds") or []:
        if f.get("skipped"):
            lines.append(f"| {f['fold']} | {f['val_range'][0]}~{f['val_range'][1]} | {f['train_rows']} | {f['val_rows']} | - | - | - | {f['skipped']} |")
        else:
            lines.append(f"| {f['fold']} | {f['val_range'][0]}~{f['val_range'][1]} | {f['train_rows']} | {f['val_rows']} | "
                         f"{f.get('pooled_auc')} | {f.get('expert_auc')} | {f.get('selected_auc')} | {f.get('selected_top_lift')} |")
    lines += ["", "## 特征漂移与自动回退", "",
              f"- 漂移等级：{drift.get('level')}｜max PSI {drift.get('max_psi')}｜均值 PSI {drift.get('mean_psi')}｜高漂移占比 {drift.get('share_high', '-')}",
              f"- 漂移 Top：{', '.join(f'{k}={v}' for k, v in (drift.get('top') or [])[:6]) or '-'}",
              f"- 归因回退检查：{attr_rb.get('reason', '-')}",
              f"- 自动回退：{'已触发 — ' + str(rollback.get('reason')) if rollback.get('triggered') else '未触发'}"]
    fi = report.get("feature_importance") or {}
    if fi:
        lines += ["", "## 特征重要性 Top15", ""] + [f"- {k}: {v:.3f}" for k, v in list(fi.items())[:15]]
    lines += ["", "## 风险与局限", "",
              "- 衍生品历史来自 Gate contract_stats 4h 采样（约166天），按时间前向对齐到1h；更早K线用中性值填充；实盘预测用实时快照覆盖最新一行。",
              "- 状态模型为单币种趋势/波动代理，并非全市场BTC/ETH宽度模型；样本外 alpha 取决于震荡/趋势行情的切换，回撤期会自动回退规则模型。",
              "- 回测按下一根开盘入场、第h根收盘退出、双边成本0.20%估算；策略卡另给ATR止损，未模拟极端插针滑点。"]
    (reports / "crypto-ml-latest.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[crypto-v3] active={report['active']} auc={em.get('auc')} ic={em.get('rank_ic')} "
          f"lift={em.get('top_lift')} drift={drift.get('level')} preds={report.get('latest_pred')}", file=sys.stderr)
    return report