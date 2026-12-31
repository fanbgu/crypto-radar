"""A股模型 v3：全市场历史时点 + 可交易三重障碍标签 + 成本模型
+ 元标签过滤 + 回归预期超额 + 市场状态模型 + 分状态专家模型 + 漂移/回退。

由 cnradar.py 的 run_cn_ml() 委托调用。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
MODEL_FEATURES = None  # 运行时填充（去掉候选标记常量列）


def _as_date_str(x):
    s = str(int(x)) if str(x).isdigit() else str(x)
    if len(s) == 8 and s.isdigit():
        return f"{s[:4]}-{s[4:6]}-{s[6:]}"
    return s


def _metrics_for_pred(oos, pred_col, topn=10):
    """按日选 TopN（excess/win/PF/RankIC）。"""
    if len(oos) == 0 or pred_col not in oos.columns:
        return {"top10_net": 0.0, "top10_excess": 0.0, "top10_win": 0.0, "profit_factor": None,
                "avg_win": 0.0, "avg_loss": 0.0, "auc": None, "rank_ic": 0.0, "oos_days": 0,
                "base_win": 0.0, "base_net": 0.0}
    by_day_net, by_day_ex, ics = [], [], []
    top_rets = []
    for _, g in oos.groupby("date"):
        if len(g) < 3:
            continue
        g = g.sort_values(pred_col, ascending=False)
        top = g.head(topn)
        tr = pd.to_numeric(top["r_net"], errors="coerce").dropna()
        top_rets.extend(tr.tolist())
        by_day_net.append(float(tr.mean()) if len(tr) else 0.0)
        tex = pd.to_numeric(top["r_ex"], errors="coerce").dropna()
        by_day_ex.append(float(tex.mean()) if len(tex) else 0.0)
        if len(g) >= 10:
            a = g[pred_col].rank().to_numpy(dtype=float)
            b = g["r_ex"].rank().to_numpy(dtype=float)
            if a.std() > 1e-12 and b.std() > 1e-12:
                ics.append(float(np.corrcoef(a, b)[0, 1]))
    arr = np.array(by_day_net, dtype=float)
    ex = np.array(by_day_ex, dtype=float)
    top_arr = np.array(top_rets, dtype=float)
    w = top_arr[top_arr > 0]
    l = top_arr[top_arr <= 0]
    pf = float(w.sum() / abs(l.sum())) if len(l) and abs(l.sum()) > 1e-9 else None
    max_dd = 0.0
    try:
        if len(arr):
            # 稳健化：单日组合收益按 ±20% 截尾后再算净值回撤
            eq = np.cumprod(1.0 + np.clip(np.asarray(by_day_net, dtype=float), -20.0, 20.0) / 100.0)
            peak = np.maximum.accumulate(eq)
            max_dd = float(np.max(np.maximum(0.0, 1.0 - eq / np.maximum(peak, 1e-12))) * 100.0)
    except Exception:
        max_dd = 0.0
    return {
        "top10_net": round(float(arr.mean()), 4) if len(arr) else 0.0,
        "top10_excess": round(float(ex.mean()), 4) if len(ex) else 0.0,
        "top10_win": round(float((top_arr > 0).mean()), 4) if len(top_arr) else 0.0,
        "max_dd": round(max_dd, 3),
        "profit_factor": round(pf, 2) if pf is not None else None,
        "avg_win": round(float(w.mean()), 3) if len(w) else 0.0,
        "avg_loss": round(float(l.mean()), 3) if len(l) else 0.0,
        "auc": None,
        "rank_ic": round(float(np.mean(ics)), 4) if ics else 0.0,
        "oos_days": int(len(arr)),
        "base_win": round(float((oos["r_net"] > 0).mean()), 4),
        "base_net": round(float(oos["r_net"].mean()), 4),
    }


def _gate_review(oos, state_metrics, ev, topn, thresholds, good_folds, folds_total, ts):
    """A股晋级门槛分层复核（仅诊断，不改变晋级判定）。

    拆解 risk_on 日 TopN 组合的收益/回撤来源，并对比不同选股数量、仓位缩放与
    回撤降仓规则下的样本外表现，回答“门槛拒绝是模型没 alpha，还是 Top10 集中持仓
    的满仓日频换手回撤天然超限”这一问题。
    """
    out = {"ts": ts, "topn": topn, "thresholds": thresholds, "gate_check": {},
           "regimes": {}, "topn_sweep": {}, "overlays": {}, "drawdown": {}}
    sm = state_metrics or {}
    checks = {
        "top10_excess": (float(sm.get("top10_excess", 0) or 0), ">=", float(thresholds.get("min_top_excess", 0.10))),
        "top10_net": (float(sm.get("top10_net", 0) or 0), ">", float(thresholds.get("min_top_net", 0.0))),
        "top10_win": (float(sm.get("top10_win", 0) or 0), ">=", float(thresholds.get("min_top_win", 0.45))),
        "max_dd": (float(sm.get("max_dd", 0) or 0), "<=", float(thresholds.get("max_top_dd", 12.0))),
        "good_folds": (int(good_folds), ">=", int(thresholds.get("min_good_folds", 2))),
    }
    for k, (actual, op, thr) in checks.items():
        ok = {"<=": actual <= thr, ">=": actual >= thr, ">": actual > thr}.get(op, False)
        out["gate_check"][k] = {"actual": actual, "op": op, "threshold": thr, "pass": bool(ok)}
    out["failed_criteria"] = [k for k, v in out["gate_check"].items() if not v["pass"]]

    def _daily(sub, n):
        rows = []
        for d, g in sub.groupby("date"):
            if len(g) < 3:
                continue
            g = g.sort_values("score_selected", ascending=False)
            top = g.head(n)
            tr = pd.to_numeric(top["r_net"], errors="coerce").dropna()
            if not len(tr):
                continue
            ex = pd.to_numeric(top["r_ex"], errors="coerce").dropna()
            score = pd.to_numeric(g["mkt_regime_score"], errors="coerce").mean() if "mkt_regime_score" in g.columns else np.nan
            rows.append({"date": int(d), "net": float(tr.mean()),
                         "excess": float(ex.mean()) if len(ex) else 0.0,
                         "score": float(score) if pd.notna(score) else 0.0})
        return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)

    def _dd_stats(rets, dates=None):
        r = np.asarray(rets, dtype=float)
        if not len(r):
            return {}
        eq = np.cumprod(1.0 + r / 100.0)
        peak = np.maximum.accumulate(eq)
        dd = 1.0 - eq / np.maximum(peak, 1e-12)
        i = int(np.argmax(dd))
        k = int(np.max(np.where(eq[:i + 1] >= peak[i] - 1e-9)[0])) if i > 0 else 0
        res = {"max_dd_pct": round(float(dd[i] * 100.0), 3), "peak_idx": k, "trough_idx": i,
               "episode_days": int(i - k + 1),
               "recovered": bool((eq[i:] >= peak[i] - 1e-9).any()),
               "total_return_pct": round(float((eq[-1] - 1.0) * 100.0), 3),
               "mean_net_pct": round(float(r.mean()), 4)}
        if dates is not None and len(dates):
            res["peak_date"] = int(dates[k])
            res["trough_date"] = int(dates[i])
        return res

    # 1) 分市场状态：TopN 表现
    for rc, name in ((2, "risk_on"), (1, "neutral"), (0, "risk_off")):
        sub = oos[oos["mkt_regime_code"] == rc]
        if len(sub) == 0:
            out["regimes"][name] = {"rows": 0}
            continue
        m = _metrics_for_pred(sub, "score_selected", topn)
        out["regimes"][name] = {"rows": int(len(sub)), "days": int(m.get("oos_days", 0)),
                                "top10_net": m.get("top10_net"), "top10_excess": m.get("top10_excess"),
                                "top10_win": m.get("top10_win"), "max_dd": m.get("max_dd"),
                                "rank_ic": m.get("rank_ic"), "base_net": m.get("base_net")}

    risk_on = oos[oos["mkt_regime_code"] == 2]
    if len(risk_on) == 0:
        return out

    # 2) TopN 数量敏感性（risk_on 日）
    for n in (5, topn, 20):
        m = _metrics_for_pred(risk_on, "score_selected", n)
        out["topn_sweep"][f"top{n}"] = {"top10_net": m.get("top10_net"), "top10_excess": m.get("top10_excess"),
                                        "top10_win": m.get("top10_win"), "max_dd": m.get("max_dd"),
                                        "rank_ic": m.get("rank_ic"), "days": m.get("oos_days")}

    # 3) risk_on 日 TopN 的日度收益与回撤拆解
    daily = _daily(risk_on, topn)
    if len(daily) == 0:
        return out
    rets = daily["net"].to_numpy(dtype=float)
    dates = daily["date"].to_numpy()
    dd = _dd_stats(rets, dates)
    worst = daily.nsmallest(5, "net")[["date", "net", "score"]].to_dict("records")
    best = daily.nlargest(5, "net")[["date", "net", "score"]].to_dict("records")
    ep = None
    if dd.get("peak_idx") is not None:
        seg = daily.iloc[dd["peak_idx"]:dd["trough_idx"] + 1]
        ep = {"start": int(seg["date"].iloc[0]), "end": int(seg["date"].iloc[-1]),
              "days": int(len(seg)), "cum_net_pct": round(float((np.prod(1.0 + seg["net"].to_numpy() / 100.0) - 1.0) * 100.0), 3),
              "worst_day_net": round(float(seg["net"].min()), 3),
              "mean_score": round(float(seg["score"].mean()), 1)}
    out["drawdown"] = {"risk_on_dd": dd, "episode": ep, "worst_days": worst, "best_days": best,
                       "daily_stats": {"days": int(len(daily)), "mean_net": round(float(rets.mean()), 4),
                                       "std_net": round(float(rets.std(ddof=1)), 4) if len(rets) > 1 else 0.0,
                                       "win_days": round(float((rets > 0).mean()), 4),
                                       "down_days_ge_3pct": int((rets <= -3.0).sum())}}

    # 4) 仓位缩放与回撤降仓规则（只作用于 risk_on 日的 TopN 组合，其余日子空仓）
    def _overlay(rule):
        eq, peak, applied = 1.0, 1.0, []
        for r in rets:
            exp = float(rule((1.0 - eq / max(peak, 1e-12)) * 100.0))
            rr = exp * float(r)
            eq *= 1.0 + rr / 100.0
            peak = max(peak, eq)
            applied.append(rr)
        arr = np.asarray(applied, dtype=float)
        eqc = np.cumprod(1.0 + arr / 100.0)
        pk = np.maximum.accumulate(eqc)
        mdd = float(np.max(1.0 - eqc / np.maximum(pk, 1e-12)) * 100.0) if len(eqc) else 0.0
        return {"mean_net_pct": round(float(arr.mean()), 4), "max_dd_pct": round(mdd, 3),
                "total_return_pct": round(float((eqc[-1] - 1.0) * 100.0), 3) if len(eqc) else 0.0}

    out["overlays"] = {
        "risk_on_full": _overlay(lambda dd: 1.0),
        "risk_on_half": _overlay(lambda dd: 0.5),
        "dd_guard_3pct_half": _overlay(lambda dd: 0.5 if dd >= 3.0 else 1.0),
        "dd_guard_3pct_half_6pct_quarter": _overlay(lambda dd: 0.25 if dd >= 6.0 else (0.5 if dd >= 3.0 else 1.0)),
    }
    out["all_days_selected"] = {k: (ev.get("selected") or {}).get(k) for k in
                                ("top10_net", "top10_excess", "top10_win", "max_dd", "rank_ic", "oos_days")}
    return out


def _fit_pair(tr, feats, params, meta_params, rounds, meta_rounds, n_bag=1):
    import lightgbm as lgb
    from radar_ml import BagModel
    n_bag = max(1, int(n_bag or 1))
    regs, metas = [], []
    for i in range(n_bag):
        s = 42 + i * 101
        p = dict(params)
        p.update({"seed": s, "bagging_seed": s + 1, "feature_fraction_seed": s + 2})
        mp = dict(meta_params)
        mp.update({"seed": s + 7, "bagging_seed": s + 8, "feature_fraction_seed": s + 9})
        regs.append(lgb.train(p, lgb.Dataset(tr[feats], label=tr["r_ex_clip"].astype(float)),
                              num_boost_round=rounds))
        metas.append(lgb.train(mp, lgb.Dataset(tr[feats], label=tr["y_ex"].astype(int)),
                               num_boost_round=meta_rounds))
    reg = regs[0] if len(regs) == 1 else BagModel(regs)
    meta = metas[0] if len(metas) == 1 else BagModel(metas)
    return {"reg": reg, "meta": meta}


def _predict_selected(df, feats, models, regime_selected):
    """按每行市场状态选择 pooled 或该状态专家模型，返回 reg_pred/meta_prob。"""
    reg_pred = np.full(len(df), np.nan, dtype=float)
    meta_prob = np.full(len(df), np.nan, dtype=float)
    rcs = df["mkt_regime_code"].to_numpy() if "mkt_regime_code" in df.columns else np.ones(len(df), dtype=int)
    for rc in (0, 1, 2):
        mask = rcs == rc
        if not mask.any():
            continue
        fam = (regime_selected or {}).get(str(rc), "pool")
        pack = models.get(f"expert_{rc}") if fam == "expert" else None
        if pack is None:
            pack = models.get("pool")
        if pack is None:
            continue
        reg_pred[mask] = pack["reg"].predict(df.loc[mask, feats])
        meta_prob[mask] = pack["meta"].predict(df.loc[mask, feats])
    return reg_pred, meta_prob


def _blend_score(df, reg_col, meta_col, out_col):
    r = df.groupby("date")[reg_col].rank(pct=True)
    m = df.groupby("date")[meta_col].rank(pct=True)
    df[out_col] = r * 0.7 + m * 0.3
    return df


def run_cn_ml(cfg, snapshot=None):
    import cnradar as c
    import radar_ml
    import radar_alpha
    import radar_attrib
    import radar_registry

    mlcfg = cfg.get("ml") if isinstance(cfg.get("ml"), dict) else {}
    ts = c.now_cn().strftime("%Y-%m-%d %H:%M:%S")
    neutralize_size = bool(mlcfg.get("neutralize_size", True))
    # 训练前备份当前线上冠军；挑战者失败时自动恢复旧冠军
    try:
        radar_registry.backup_champion("cn")
    except Exception:
        pass
    blend = float(mlcfg.get("blend", 0.25))
    import os
    full_universe = bool(mlcfg.get("full_universe", True))
    universe_pages = int(os.environ.get("CN_ML_PAGES") or (int(mlcfg.get("universe_pages", 60)) if full_universe else int(mlcfg.get("universe_pages_small", 10))))
    universe_cap = int(os.environ.get("CN_ML_CAP") or int(mlcfg.get("universe_size", 0) or 0))
    days = int(os.environ.get("CN_ML_DAYS") or mlcfg.get("days", 700))
    workers = int(os.environ.get("CN_ML_WORKERS") or mlcfg.get("workers", 24))
    n_folds = int(os.environ.get("CN_ML_FOLDS") or mlcfg.get("folds", 4))
    if os.environ.get("CN_ML_ROUNDS"):
        rounds = int(os.environ["CN_ML_ROUNDS"])
        meta_rounds = max(30, rounds - 20)
        expert_rounds = max(30, rounds - 20)
    min_train_frac = float(mlcfg.get("min_train_frac", 0.4))
    min_train_rows = int(os.environ.get("CN_ML_MIN_TRAIN") or mlcfg.get("min_train_rows", 30000))
    min_val_rows = int(os.environ.get("CN_ML_MIN_VAL") or mlcfg.get("min_val_rows", 1500))
    purge_days = int(mlcfg.get("purge_days", 3))
    topn = int(mlcfg.get("topn", 10))
    rounds = int(mlcfg.get("rounds", 100))
    meta_rounds = int(mlcfg.get("meta_rounds", 80))
    expert_rounds = int(mlcfg.get("expert_rounds", 80))
    min_expert_rows = int(mlcfg.get("min_expert_rows", 3000))
    horizon = int(mlcfg.get("horizon", 3))
    up_atr = float(mlcfg.get("up_atr", 1.2))
    dn_atr = float(mlcfg.get("dn_atr", 1.0))
    cost_pct = float(mlcfg.get("cost_pct", 0.22))
    min_top_excess = float(mlcfg.get("min_top_excess", 0.10))
    min_top_win = float(mlcfg.get("min_top_win", 0.45))
    min_top_net = float(mlcfg.get("min_top_net", 0.0))
    max_top_dd = float(mlcfg.get("max_top_dd", 12.0))
    min_good_folds = int(mlcfg.get("min_good_folds", 2))
    drift_warn = float(mlcfg.get("drift_warn", 0.25))
    drift_high = float(mlcfg.get("drift_high", 0.35))
    auto_rollback_cfg = bool(mlcfg.get("auto_rollback", True))
    bag_seeds = max(1, int(os.environ.get("CN_ML_BAG") or mlcfg.get("bag_seeds", 3)))
    # P0 防泄漏：训练集与验证集之间至少隔离 标签horizon+1 个交易日（三重障碍 T+1 入场、第 horizon 日退出）
    purge_days = max(int(mlcfg.get("purge_days", 3)), horizon + 1)
    max_train_rows = int(mlcfg.get("max_train_rows", 180000) or 0)
    feats = [f for f in c.CN_ML_FEATURES if f != "is_candidate"]

    report = {
        "ts": ts, "active": False, "reason": "无训练数据", "blend": blend,
        "model_type": "meta_excess_regime_expert_v3",
        "model_file": "cn_lgbm.txt", "feature_cols": feats,
        "horizon": f"信号日收盘出分→次日开盘买入(T+1)→第{horizon}日收盘/障碍退出（可执行）",
        "label": (f"两阶段元标签：候选池=当日流动性前30%；{'标签=相对同日同流动性分位的规模中性超额（剔除市值/成交额风格）' if neutralize_size else '标签=相对同日可交易池等权超额'}；"
                  f"标签1=三重障碍{up_atr:.1f}×ATR/-{dn_atr:.1f}×ATR(T+1第2日起判定，第{horizon}日时间退出)是否盈利；标签2=扣双边成本{cost_pct:.2f}%后净收益为正"),
        "neutralize_size": neutralize_size,
        "known_limitations": [
            "A股历史成分股/行业分类尚无严格 point-in-time 数据库，当前按每日实时股票池快照逐步积累，历史回测存在成分/行业前视偏差",
            "尚未接入历史公告事件与财报发布时点，事件特征仅在实时打分阶段参考新闻/公告",
            "复权因子依赖免费行情接口，历史除权处理可能不完全精确",
            "回测未模拟涨跌停无法卖出、停牌与冲击成本，仅以成本与可交易过滤近似",
        ],
        "cost_model": {"roundtrip_pct": cost_pct, "note": "佣金/印花税/滑点合计约0.22%/次；买入按次日开盘，剔除信号日涨停与次日开盘涨停/停牌；卖出按三重障碍/第3日收盘"},
        "universe": {"pages": universe_pages, "size_cap": universe_cap, "days": days, "full_universe": full_universe,
                     "candidate_pool": "当日成交额70%分位以上（流动性前30%）"},
        "predictions": {},
        "factor_model": {"active": False, "reason": "v3 已由回归预期超额+元标签+分状态专家模型替代旧因子面板模型"},
        "bag_seeds": bag_seeds, "purge_days": purge_days,
        "thresholds": {"min_top_excess": min_top_excess, "min_top_win": min_top_win,
                       "min_top_net": min_top_net, "max_dd": max_top_dd, "min_good_folds": min_good_folds},
    }
    # ---- 获取股票池 ----
    codes, names = [], {}
    try:
        ranks = c.fetch_universe_ranks(max_pages=universe_pages)
        items = list(ranks.items())
        if universe_cap > 0:
            items = items[:universe_cap]
        for code, r in items:
            code = str(code)
            nm = str(r.get("name", ""))
            if "ST" in nm.upper() or "退" in nm:
                continue
            codes.append(code)
            names[code] = nm
        report["universe"]["pool_total"] = len(ranks)
        report["universe"]["filtered"] = len(codes)
    except Exception as e:
        report["reason"] = f"股票池获取失败: {e}"
        print(f"[cn-ml] {report['reason']}", file=sys.stderr)
    if len(codes) < 30:
        report["reason"] = report.get("reason") or f"股票池不足({len(codes)})"
        c._cn_ml_meta_path().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    def _fetch_one(code):
        try:
            rows = None
            # 新浪日K批量最快（实测单只约0.3s），优先使用；失败再走东财
            try:
                rows = c.fetch_stock_kline_sina(code, days=days)
                for r in rows:
                    r["vol"] = r.get("volume", 0)
                    r["amount"] = float(r.get("close") or 0) * float(r.get("volume") or 0)
            except Exception:
                rows = None
            if not rows or len(rows) < 150:
                secid = ("1." if code.startswith(("6", "5", "9")) else "0.") + code
                try:
                    rows = c.fetch_kline(secid, lmt=days, tries=1)
                except Exception:
                    rows = None
            if not rows or len(rows) < 150:
                return code, None, None
            df = pd.DataFrame(rows).sort_values("date").drop_duplicates("date").reset_index(drop=True)
            vol_col = df["vol"] if "vol" in df.columns else df["volume"]
            df["volume"] = pd.to_numeric(vol_col, errors="coerce")
            for col in ("open", "high", "low", "close", "amount"):
                df[col] = pd.to_numeric(df.get(col), errors="coerce")
            if df["amount"].isna().all():
                df["amount"] = df["close"] * df["volume"]
            else:
                df["amount"] = df["amount"].fillna(df["close"] * df["volume"])
            feats_df = c._cn_ml_feature_frame(df)
            if "atr" in feats_df.columns:
                df["atr"] = feats_df["atr"].to_numpy()
            tb = radar_alpha.triple_barrier_outcomes(
                df, horizon=horizon, up_mult=up_atr, dn_mult=dn_atr, cost_pct=cost_pct,
                start_k=2, next_open=True, atr_col="atr",
            )
            prev_close = df["close"].shift(1)
            lim = c.limit_pct(code)
            pct = (df["close"] / prev_close - 1.0) * 100.0
            is_limit_up = (pct >= lim - 0.3)
            open_next = df["open"].shift(-1)
            tradable = (
                (~is_limit_up)
                & open_next.notna() & (open_next > 0)
                & (open_next < df["close"] * (1.0 + (lim - 0.2) / 100.0))
                & tb["tb_success"].notna()
            )
            date_int = df["date"].astype(str).str.replace("-", "", regex=False).astype("int32")
            base = pd.DataFrame({
                "date": date_int.to_numpy(),
                "code": np.full(len(df), int(code), dtype="int32"),
                "is_limit_up": is_limit_up.astype("float32").to_numpy(),
                "tradable": tradable.astype("float32").to_numpy(),
                "r_net": pd.to_numeric(tb["tb_ret"], errors="coerce").astype("float32").to_numpy(),
                "tb_success": pd.to_numeric(tb["tb_success"], errors="coerce").astype("float32").to_numpy(),
                "tb_hit": pd.to_numeric(tb["tb_hit"], errors="coerce").astype("float32").to_numpy(),
                # 历史每日成交额（此前只在 latest 行写入，导致训练时截面成交额排名恒为 0.5 / 候选池退化为全市场）
                "log_amount": np.log1p(np.clip(pd.to_numeric(df["amount"], errors="coerce").fillna(0).to_numpy(dtype=float), 0, None)).astype("float32"),
            })
            for col in c.CN_ML_BASE_FEATURES:
                if col in feats_df.columns:
                    base[col] = feats_df[col].to_numpy(dtype="float32")
            latest = base.iloc[[-1]].copy()
            latest["price"] = float(df["close"].iloc[-1])
            latest["log_amount"] = float(np.log1p(max(df["amount"].iloc[-1], 0)))
            latest["amount"] = float(df["amount"].iloc[-1])
            return code, base, latest
        except Exception:
            return code, None, None

    parts, latest_rows = [], {}
    ok_codes = 0
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for code, part, latest in ex.map(_fetch_one, codes):
                if part is not None:
                    parts.append(part)
                    ok_codes += 1
                    if latest is not None:
                        latest_rows[code] = latest
    except Exception as e:
        print(f"[cn-ml] 历史K线抓取异常: {e}", file=sys.stderr)
    if len(parts) < 30:
        report["reason"] = f"有效历史K线股票不足({len(parts)})"
        c._cn_ml_meta_path().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    print(f"[cn-ml] 抓取完成：{ok_codes} 只股票，开始特征/截面计算", file=sys.stderr)

    panel = c._cn_ml_add_cross_section(pd.concat(parts, ignore_index=True))
    tradable_pool = panel[panel["tradable"] > 0.5]
    if len(tradable_pool):
        day_mean = tradable_pool.groupby("date")["r_net"].mean()
        if neutralize_size and "log_amount" in panel.columns:
            # 规模/流动性中性：减去同日同成交额分位（5组）的等权平均，消除小盘/大盘风格暴露
            tmp = panel[["date", "r_net", "log_amount"]].copy()
            try:
                tmp["_sz_bucket"] = tmp.groupby("date")["log_amount"].transform(
                    lambda s: pd.qcut(s.rank(method="first"), 5, labels=False, duplicates="drop") if s.notna().any() else 0
                )
            except Exception:
                tmp["_sz_bucket"] = 0
            bucket_mean = tmp.groupby(["date", "_sz_bucket"])["r_net"].transform("mean")
            panel["r_ex"] = panel["r_net"] - bucket_mean.to_numpy()
            report["neutralization"] = "size/liquidity quintile neutral (5 buckets per day)"
        else:
            panel["r_ex"] = panel["r_net"] - panel["date"].map(day_mean)
            report["neutralization"] = "market equal-weight neutral"
    else:
        panel["r_ex"] = np.nan
    tradable = panel[(panel["tradable"] > 0.5) & panel["r_net"].notna()].copy()
    cand = tradable[tradable["is_candidate"] > 0.5].dropna(subset=feats + ["r_ex", "tb_success"]).copy()
    cand["y_ex"] = (cand["r_ex"] > 0).astype(float)
    cand["r_ex_clip"] = cand["r_ex"].clip(-12, 12)
    cand = cand.sort_values(["date", "code"]).reset_index(drop=True)
    dates = sorted(cand["date"].unique())
    report["universe"].update({
        "stocks": int(ok_codes), "rows": int(len(tradable)), "candidate_rows": int(len(cand)),
        "dates": int(len(dates)),
        "start_date": _as_date_str(dates[0]) if dates else "",
        "end_date": _as_date_str(dates[-1]) if dates else "",
    })
    if len(cand) < max(5000, min_train_rows):
        report["reason"] = f"可交易候选样本不足({len(cand)})"
        c._cn_ml_meta_path().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report

    tb_dist = {}
    for lab, mask in (("上障成功", cand["tb_hit"] >= 1), ("下障止损", cand["tb_hit"] <= -1),
                      ("时间退出", cand["tb_hit"] == 0), ("净收益为正", cand["tb_success"] > 0.5),
                      ("相对超额为正", cand["y_ex"] > 0.5)):
        tb_dist[lab] = round(float(mask.mean()), 4) if len(cand) else 0.0
    report["triple_barrier_dist"] = tb_dist
    reg_counts = {}
    for rc, cnt in cand["mkt_regime_code"].value_counts().items():
        reg_counts[{0: "risk_off", 1: "neutral", 2: "risk_on"}.get(int(rc), str(rc))] = int(cnt)
    report["regime_distribution"] = reg_counts
    latest_regime = None
    if len(cand):
        last_row = cand.iloc[-1].to_dict()
        latest_regime = radar_alpha.classify_cn_regime(last_row)
        latest_regime["label"] = str(last_row.get("mkt_regime_label") or latest_regime.get("label"))

    params = {
        "objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "max_depth": 5,
        "min_data_in_leaf": 500, "bagging_fraction": 0.8, "bagging_freq": 1,
        "feature_fraction": 0.7, "lambda_l2": 20.0, "seed": 42, "num_threads": 4, "verbose": -1,
    }
    meta_params = dict(params)
    meta_params.update({"objective": "binary", "learning_rate": 0.04, "num_leaves": 15})
    expert_params = dict(params)
    expert_params.update({"num_leaves": 15, "min_data_in_leaf": 300, "learning_rate": 0.04})

    init = int(len(dates) * min_train_frac)
    remain = dates[init:]
    folds_report, oof_parts = [], []
    if len(remain) >= n_folds * 5:
        step = max(1, len(remain) // n_folds)
        for k in range(n_folds):
            vd = remain[k * step:(k + 1) * step] if k < n_folds - 1 else remain[k * step:]
            if not vd:
                continue
            vi = dates.index(vd[0])
            tr_dates = dates[:max(0, vi - purge_days)]
            tr = cand[cand["date"].isin(tr_dates)]
            va = cand[cand["date"].isin(vd)].copy()
            if len(tr) < min_train_rows or len(va) < min_val_rows:
                folds_report.append({"fold": k + 1, "date_range": [_as_date_str(vd[0]), _as_date_str(vd[-1])],
                                     "train_rows": int(len(tr)), "val_rows": int(len(va)), "skipped": "样本不足"})
                continue
            tr_fit = tr.sample(n=max_train_rows, random_state=42 + k) if (max_train_rows and len(tr) > max_train_rows) else tr
            pack = {"pool": _fit_pair(tr_fit, feats, params, meta_params, rounds, meta_rounds, bag_seeds)}
            for rc in (0, 1, 2):
                sub = tr[tr["mkt_regime_code"] == rc]
                if len(sub) >= min_expert_rows and sub["y_ex"].nunique() > 1:
                    try:
                        sub_fit = sub.sample(n=min(max_train_rows, len(sub)), random_state=42 + k) if max_train_rows else sub
                        pack[f"expert_{rc}"] = _fit_pair(sub_fit, feats, expert_params, meta_params, expert_rounds,
                                                          max(40, meta_rounds - 20), bag_seeds)
                    except Exception:
                        pass
            # pooled predictions
            pr = pack["pool"]["reg"].predict(va[feats])
            pm = pack["pool"]["meta"].predict(va[feats])
            va["pred_reg_pool"] = pr
            va["pred_meta_pool"] = pm
            # expert predictions（按行状态，缺失回退 pooled）
            pe_r = pr.copy()
            pe_m = pm.copy()
            rcs = va["mkt_regime_code"].to_numpy()
            for rc in (0, 1, 2):
                mask = rcs == rc
                if mask.any() and f"expert_{rc}" in pack:
                    pe_r[mask] = pack[f"expert_{rc}"]["reg"].predict(va.loc[mask, feats])
                    pe_m[mask] = pack[f"expert_{rc}"]["meta"].predict(va.loc[mask, feats])
            va["pred_reg_exp"] = pe_r
            va["pred_meta_exp"] = pe_m
            va["rule_score"] = va["mom_comp"]
            va = _blend_score(va, "pred_reg_pool", "pred_meta_pool", "score_pool")
            va = _blend_score(va, "pred_reg_exp", "pred_meta_exp", "score_exp")
            evp = _metrics_for_pred(va, "score_pool", topn)
            eve = _metrics_for_pred(va, "score_exp", topn)
            evr = _metrics_for_pred(va, "rule_score", topn)
            folds_report.append({
                "fold": k + 1, "date_range": [_as_date_str(vd[0]), _as_date_str(vd[-1])],
                "train_range": [_as_date_str(tr_dates[0]), _as_date_str(tr_dates[-1])] if tr_dates else [],
                "train_rows": int(len(tr)), "val_rows": int(len(va)),
                "pooled_excess": evp["top10_excess"], "pooled_win": evp["top10_win"],
                "expert_excess": eve["top10_excess"], "expert_win": eve["top10_win"],
                "rule_excess": evr["top10_excess"],
                "experts_trained": sorted([int(x.split("_")[1]) for x in pack if x.startswith("expert_")]),
            })
            va["fold"] = k + 1
            oof_parts.append(va)
            print(f"[cn-ml] 折{k+1} {folds_report[-1]['date_range']} rows={len(tr)}/{len(va)} "
                  f"pool_ex={evp['top10_excess']:+.2f}% exp_ex={eve['top10_excess']:+.2f}% rule_ex={evr['top10_excess']:+.2f}%", file=sys.stderr)

    if not oof_parts:
        report["reason"] = "滚动验证没有可用折（样本不足）"
        c._cn_ml_meta_path().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        return report
    oos = pd.concat(oof_parts, ignore_index=True)
    # ---- 每个市场状态选择 pooled / 专家（按样本外 Top10 超额）----
    regime_selected = {}
    by_regime = {}
    for rc_val, rc_name in ((0, "risk_off"), (1, "neutral"), (2, "risk_on")):
        sub = oos[oos["mkt_regime_code"] == rc_val]
        if len(sub) == 0:
            regime_selected[str(rc_val)] = "pool"
            continue
        mp = _metrics_for_pred(sub, "score_pool", topn)
        me = _metrics_for_pred(sub, "score_exp", topn)
        sel = "expert" if (me["top10_excess"] > mp["top10_excess"] + 0.02 and len(sub) >= 3000) else "pool"
        regime_selected[str(rc_val)] = sel
        by_regime[rc_name] = {"rows": int(len(sub)), "pooled": mp, "expert": me, "selected": sel,
                              "selected_metrics": me if sel == "expert" else mp}
    # 生成按状态选模型后的 OOS 预测与综合分
    oos["pred_reg_sel"] = oos["pred_reg_pool"]
    oos["pred_meta_sel"] = oos["pred_meta_pool"]
    for rc_val in (0, 1, 2):
        if regime_selected.get(str(rc_val)) == "expert":
            mask = oos["mkt_regime_code"] == rc_val
            oos.loc[mask, "pred_reg_sel"] = oos.loc[mask, "pred_reg_exp"]
            oos.loc[mask, "pred_meta_sel"] = oos.loc[mask, "pred_meta_exp"]
    oos = _blend_score(oos, "pred_reg_sel", "pred_meta_sel", "score_selected")
    ev = {
        "rule": _metrics_for_pred(oos, "rule_score", topn),
        "pooled": _metrics_for_pred(oos, "score_pool", topn),
        "expert": _metrics_for_pred(oos, "score_exp", topn),
        "selected": _metrics_for_pred(oos, "score_selected", topn),
    }
    risk_on_rows = oos[oos["mkt_regime_code"] == 2]
    state_metrics = _metrics_for_pred(risk_on_rows, "score_selected", topn) if len(risk_on_rows) else ev["selected"]
    state_pooled_metrics = _metrics_for_pred(risk_on_rows, "score_pool", topn) if len(risk_on_rows) else {}
    state_rule_metrics = _metrics_for_pred(risk_on_rows, "rule_score", topn) if len(risk_on_rows) else {}
    # 每折检查（优先用 risk_on 日；不足 5 天则用全部验证日）
    good_folds = 0
    for k in range(1, n_folds + 1):
        sub = oos[oos["fold"] == k]
        if len(sub) == 0:
            continue
        on = sub[sub["mkt_regime_code"] == 2]
        use = on if on["date"].nunique() >= 5 else sub
        efold = _metrics_for_pred(use, "score_selected", topn)
        for f in folds_report:
            if f.get("fold") == k:
                f["selected_excess"] = efold["top10_excess"]
                f["selected_win"] = efold["top10_win"]
                f["selected_days"] = efold["oos_days"]
                f["selected_scope"] = "risk_on" if use is on else "all"
        if efold["top10_excess"] > 0:
            good_folds += 1
    # ---- 晋级门槛分层复核（诊断用，不改变门槛与晋级判定） ----
    try:
        gate_review = _gate_review(
            oos, state_metrics, ev, topn,
            {"min_top_excess": min_top_excess, "min_top_win": min_top_win, "min_top_net": min_top_net,
             "max_top_dd": max_top_dd, "min_good_folds": min_good_folds},
            good_folds, len(folds_report), ts)
        (BASE / "reports" / "cn_gate_review.json").write_text(
            json.dumps(gate_review, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[cn-ml] 门槛复核：未过项 {gate_review.get('failed_criteria')} "
              f"risk_on满仓回撤 {((gate_review.get('overlays') or {}).get('risk_on_full') or {}).get('max_dd_pct')}% "
              f"半仓 {((gate_review.get('overlays') or {}).get('risk_on_half') or {}).get('max_dd_pct')}%", file=sys.stderr)
    except Exception as e:
        print(f"[cn-ml] 门槛分层复核失败: {e}", file=sys.stderr)
    # 概率校准（元标签输出）+ P1 校准评估：Brier / ECE（校准前后）
    knots = radar_ml.fit_isotonic(oos["pred_meta_sel"].to_numpy(), oos["y_ex"].to_numpy())
    oos["prob_cal"] = radar_ml.apply_isotonic(oos["pred_meta_sel"].to_numpy(), knots)
    cal_win = float(((oos["prob_cal"] >= 0.5).astype(int) == oos["y_ex"].astype(int)).mean()) if len(oos) else 0.0
    y_cal = oos["y_ex"].astype(float).to_numpy()
    p_raw = np.clip(pd.to_numeric(oos["pred_meta_sel"], errors="coerce").fillna(0.5).to_numpy(dtype=float), 0.0, 1.0)
    p_cal = np.clip(pd.to_numeric(oos["prob_cal"], errors="coerce").fillna(0.5).to_numpy(dtype=float), 0.0, 1.0)
    cal_metrics = {
        "base_rate": round(float(y_cal.mean()), 4) if len(y_cal) else 0.0,
        "brier_raw": round(float(np.mean((p_raw - y_cal) ** 2)), 4) if len(y_cal) else 0.0,
        "brier_cal": round(float(np.mean((p_cal - y_cal) ** 2)), 4) if len(y_cal) else 0.0,
        "ece_raw": radar_ml.prob_ece(y_cal, p_raw) if len(y_cal) else 0.0,
        "ece_cal": radar_ml.prob_ece(y_cal, p_cal) if len(y_cal) else 0.0,
        "cal_accuracy": round(cal_win, 4),
    }

    # ---- 漂移监控 ----
    ref_dates = dates[:max(10, int(len(dates) * 0.75))]
    ref = cand[cand["date"].isin(ref_dates)]
    recent = cand[cand["date"] > ref_dates[-1]]
    if len(ref) > 150000:
        ref = ref.sample(n=150000, random_state=42)
    drift_feats = [f for f in feats if not f.startswith("mkt_")]
    drift = radar_alpha.feature_drift(ref, recent, drift_feats, warn=drift_warn, high=drift_high)
    attr_records = []
    try:
        jp = radar_attrib.journal_path("cn")
        if jp.exists():
            jj = json.loads(jp.read_text(encoding="utf-8"))
            attr_records = jj.get("records") if isinstance(jj, dict) else []
    except Exception:
        attr_records = []
    attr_rb = radar_attrib.rollback_decision(attr_records or [])
    rollback = {"attribution": attr_rb, "drift_level": drift.get("level"), "max_psi": drift.get("max_psi"),
                "triggered": False, "reason": ""}
    if auto_rollback_cfg and attr_rb.get("triggered"):
        rollback["triggered"] = True
        rollback["reason"] = "归因表现恶化：" + str(attr_rb.get("reason"))
    if auto_rollback_cfg and drift.get("level") == "high":
        rollback["triggered"] = True
        rollback["reason"] = (rollback.get("reason") + "；" if rollback.get("reason") else "") + f"特征漂移严重（max PSI {drift.get('max_psi')}，均值 {drift.get('mean_psi')}）"

    # ---- 最终全量模型（全部有标签候选，最新几天用于实时预测不参与训练标签） ----
    final_drop = horizon + 1
    full = cand[cand["date"].isin(dates[:-final_drop])] if len(dates) > final_drop else cand
    full_fit = full.sample(n=max_train_rows, random_state=7) if (max_train_rows and len(full) > max_train_rows) else full
    final_pack = {"pool": _fit_pair(full_fit, feats, params, meta_params, rounds, meta_rounds, bag_seeds)}
    for rc, rc_name in ((0, "off"), (1, "mid"), (2, "on")):
        sub = full[full["mkt_regime_code"] == rc]
        if len(sub) >= min_expert_rows and sub["y_ex"].nunique() > 1:
            try:
                sub_fit = sub.sample(n=min(max_train_rows, len(sub)), random_state=7) if max_train_rows else sub
                final_pack[f"expert_{rc}"] = _fit_pair(sub_fit, feats, expert_params, meta_params, expert_rounds,
                                                       max(40, meta_rounds - 20), bag_seeds)
            except Exception:
                pass
    model_files = []
    if radar_ml.save_model(final_pack["pool"]["reg"], BASE / "reports" / "cn_lgbm.txt"):
        model_files.append("cn_lgbm.txt")
    if radar_ml.save_model(final_pack["pool"]["meta"], BASE / "reports" / "cn_meta.txt"):
        model_files.append("cn_meta.txt")
    for rc, rc_name in ((0, "off"), (1, "mid"), (2, "on")):
        if f"expert_{rc}" in final_pack:
            fn_r = f"cn_lgbm_reg_{rc_name}.txt"
            fn_m = f"cn_meta_reg_{rc_name}.txt"
            if radar_ml.save_model(final_pack[f"expert_{rc}"]["reg"], BASE / "reports" / fn_r):
                model_files.append(fn_r)
            if radar_ml.save_model(final_pack[f"expert_{rc}"]["meta"], BASE / "reports" / fn_m):
                model_files.append(fn_m)
    report["model_files"] = model_files
    report["regime_selected"] = regime_selected

    # ---- 最新截面预测 ----
    latest_date = int(panel["date"].max()) if len(panel) else 0
    latest_parts = []
    for code, row in latest_rows.items():
        try:
            if int(row["date"].iloc[0]) != latest_date:
                continue
            if float(row.get("amount", 0).iloc[0] if hasattr(row, "get") else 0) > 0:
                r2 = row.copy()
                r2["code"] = int(code)
                r2["date"] = latest_date
                latest_parts.append(r2)
        except Exception:
            continue
    preds = {}
    latest_regime_live = latest_regime
    if latest_parts:
        latest = c._cn_ml_add_cross_section(pd.concat(latest_parts, ignore_index=True))
        elig = latest[latest["is_limit_up"] < 0.5].dropna(subset=feats).copy()
        cand_elig = elig[elig["is_candidate"] > 0.5].copy()
        if len(cand_elig) > 0:
            reg_pred, meta_prob = _predict_selected(cand_elig, feats, final_pack, regime_selected)
            cal = radar_ml.apply_isotonic(meta_prob, knots)
            cand_elig["reg_pred"] = reg_pred
            cand_elig["win_prob"] = cal
            rk_reg = cand_elig["reg_pred"].rank(pct=True, method="average")
            rk_meta = pd.Series(meta_prob, index=cand_elig.index).rank(pct=True, method="average")
            combined = rk_reg * 0.7 + rk_meta * 0.3
            for idx, row in cand_elig.iterrows():
                code = str(int(row["code"])).zfill(6)
                rc = int(row.get("mkt_regime_code", 1))
                preds[code] = {
                    "prob": round(float(combined.loc[idx]), 4),
                    "win_prob": round(float(row.get("win_prob", 0.5)), 4),
                    "expected_excess_pct": round(float(np.clip(row.get("reg_pred", 0.0), -12, 12)), 2),
                    "raw_score": round(float(row.get("reg_pred", 0.0)), 4),
                    "meta_candidate": True,
                    "regime": str(row.get("mkt_regime_label", "")),
                    "regime_code": rc,
                    "model_family": regime_selected.get(str(rc), "pool"),
                    "momentum_rank": round(float(row.get("cs_rank_ret10", 0.5)), 4),
                    "mom_comp": round(float(row.get("mom_comp", 0.0)), 4),
                    "name": names.get(code, ""),
                }
            r0 = cand_elig.iloc[0].to_dict()
            latest_regime_live = radar_alpha.classify_cn_regime(r0)
            latest_regime_live["label"] = str(r0.get("mkt_regime_label") or latest_regime_live.get("label"))
            latest_regime_live["position_mult"] = float(r0.get("mkt_regime_mult", 1.0))
            latest_regime_live["score"] = float(r0.get("mkt_regime_score", 50.0))
    report["predictions"] = preds
    report["market_regime"] = latest_regime_live
    report["latest_date"] = _as_date_str(latest_date) if latest_date else ""
    report["rule_metrics"] = ev["rule"]
    report["pooled_metrics"] = ev["pooled"]
    report["expert_metrics"] = ev["expert"]
    report["selected_metrics"] = ev["selected"]
    report["metrics_all"] = ev["selected"]
    report["metrics"] = state_metrics
    report["metrics"]["cal_accuracy"] = round(cal_win, 4)
    report["calibration_metrics"] = cal_metrics
    report["state_filter"] = {"scope": "risk_on(风险偏好上行)", "metrics": state_metrics,
                              "pooled_metrics": state_pooled_metrics, "rule_metrics": state_rule_metrics}
    report["by_regime"] = by_regime
    report["folds"] = folds_report
    report["good_folds"] = int(good_folds)
    report["drift"] = drift
    report["rollback"] = rollback
    report["auto_rollback"] = bool(rollback.get("triggered"))
    report["calibration"] = knots
    report["cost_pct"] = cost_pct
    report["horizon_bars"] = horizon
    try:
        # 选择的风险偏好主模型特征重要性（若专家on存在，展示on专家）
        imp_pack = final_pack.get("expert_2") or final_pack.get("pool")
        imp = imp_pack["reg"].feature_importance("gain")
        report["feature_importance"] = {k: round(float(v), 4) for k, v in sorted(zip(feats, imp), key=lambda kv: -kv[1])}
    except Exception:
        report["feature_importance"] = {}
    ok = bool(preds) and bool(state_metrics) and good_folds >= min_good_folds \
        and float(state_metrics.get("top10_excess", 0)) >= min_top_excess \
        and float(state_metrics.get("top10_win", 0)) >= min_top_win \
        and float(state_metrics.get("top10_net", 0)) > min_top_net \
        and float(state_metrics.get("max_dd", 0)) <= max_top_dd \
        and not report["auto_rollback"]
    report["active"] = bool(ok)
    if report["auto_rollback"]:
        report["reason"] = "自动回退（降级为规则模型）：" + str(rollback.get("reason"))
    elif ok:
        report["reason"] = (
            f"样本外验证通过（{ok_codes}只·流动性前30%候选·三重障碍/回归+元标签·状态过滤risk_on："
            f"Top{topn}净超额{state_metrics.get('top10_excess', 0):+.2f}%/次、净收益{state_metrics.get('top10_net', 0):+.2f}%、"
            f"胜率{state_metrics.get('top10_win', 0)*100:.0f}%、最大回撤{state_metrics.get('max_dd', 0):.1f}%、"
            f"{good_folds}/{len(folds_report)}折为正；全天样本超额{ev['selected'].get('top10_excess', 0):+.2f}%）"
        )
    else:
        report["reason"] = (
            f"未通过样本外门槛（risk_on状态 Top{topn}超额{state_metrics.get('top10_excess', 0):+.2f}%/次、"
            f"净收益{state_metrics.get('top10_net', 0):+.2f}%、胜率{state_metrics.get('top10_win', 0)*100:.0f}%、"
            f"最大回撤{state_metrics.get('max_dd', 0):.1f}%/上限{max_top_dd}%、正折{good_folds}/{len(folds_report)}；"
            f"全天超额{ev['selected'].get('top10_excess', 0):+.2f}%）"
        )

    report["calibration_updated_at"] = ts
    candidate_info = dict(report)
    restored = None
    if not ok:
        try:
            restored = radar_registry.restore_champion("cn")
            if restored:
                radar_registry.record("cn", candidate_info, "kept_champion",
                                      note=f"挑战者未通过：{report.get('reason', '')[:180]}")
        except Exception:
            restored = None
    if restored:
        print("[cn-ml] 挑战者未通过，已恢复旧冠军模型文件与报告", file=sys.stderr)
        return restored
    p = c._cn_ml_meta_path()
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        radar_registry.record("cn", report, "promoted" if ok else "rejected")
    except Exception:
        pass
    # ---- Markdown ----
    md = [
        f"# CryptoRadar A股模型训练报告 v3 · {ts}（北京时间）", "",
        f"- 状态：{'启用' if ok else '未启用（规则模型兜底）'} — {report['reason']}",
        f"- 模型：两阶段元标签（回归预期超额 + 成功概率）+ 市场状态模型 + 分状态专家（LightGBM，{len(feats)} 特征）",
        f"- 股票池：全市场接口 {report['universe'].get('pool_total', 0)} 只，过滤ST/退后 {report['universe'].get('filtered', 0)} 只，有效K线 {ok_codes} 只",
        f"- 候选池：{report['universe']['candidate_pool']}；可交易样本 {report['universe'].get('rows', 0)} 条，候选样本 {len(cand)} 条",
        f"- 训练区间：{days} 日历史 · {len(dates)} 个交易日（{_as_date_str(dates[0])} ~ {_as_date_str(dates[-1])}）",
        f"- 标签：{report['label']}",
        f"- 成本模型：{report['cost_model']['note']}，双边成本 {cost_pct:.2f}%/次",
        f"- 融合方式：与规则评分按 {blend*100:.0f}% 权重融合；prob=综合分截面分位（0~1）；win_prob=校准成功概率；expected_excess_pct=回归预期相对超额",
        f"- 市场状态：当前 {(latest_regime_live or {}).get('label', '-')}（仓位系数 {(latest_regime_live or {}).get('position_mult', '-')}）；分状态选模 {json.dumps(regime_selected, ensure_ascii=False)}",
        f"- 多模型混合：池化/专家模型均为 {bag_seeds} 个不同随机种子的 LightGBM 平均（BagModel）；训练/验证隔离 purge_days={purge_days}",
        f"- 门槛：risk_on Top{topn}净超额≥{min_top_excess}%、胜率≥{min_top_win:.0%}、净收益>{min_top_net}%、最大回撤≤{max_top_dd}%、正折≥{min_good_folds}",
        f"- 概率校准：Brier {cal_metrics.get('brier_raw')}→{cal_metrics.get('brier_cal')}｜ECE {cal_metrics.get('ece_raw')}→{cal_metrics.get('ece_cal')}｜校准准确率 {cal_metrics.get('cal_accuracy')}",
        "",
        "## 样本外对比（walk-forward · 净收益已扣成本）", "",
        "| 策略 | Top10 净超额/次 | Top10 净收益/次 | 胜率 | 盈亏比 | Rank IC | 评估天数 |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, lab in (("rule", "规则冠军（动量复合）"), ("pooled", "池化回归+元标签"), ("expert", "分状态专家"), ("selected", "状态选模（综合）")):
        m = ev[key]
        md.append(f"| {lab} | {m['top10_excess']:+.2f}% | {m['top10_net']:+.2f}% | {m['top10_win']*100:.1f}% | "
                  f"{m.get('profit_factor', '-')} | {m.get('rank_ic', '-')} | {m.get('oos_days', 0)} |")
    md += [
        "",
        "### 市场状态过滤（实盘策略仅 risk_on 状态启用 ML 新多；neutral 减仓观察；risk_off 防守）", "",
        f"- 风险偏好上行日（risk_on）：Top{topn} 净超额 **{state_metrics.get('top10_excess', 0):+.2f}%/次**，净收益 **{state_metrics.get('top10_net', 0):+.2f}%**，胜率 **{state_metrics.get('top10_win', 0)*100:.1f}%**，{state_metrics.get('oos_days', 0)} 天",
        f"- 同区间对照：池化 {state_pooled_metrics.get('top10_excess', 0):+.2f}% / 规则 {state_rule_metrics.get('top10_excess', 0):+.2f}%",
        f"- 三重障碍分布：上障 {tb_dist.get('上障成功', 0)*100:.1f}% / 下障 {tb_dist.get('下障止损', 0)*100:.1f}% / 时间退出 {tb_dist.get('时间退出', 0)*100:.1f}% / 扣成本净正 {tb_dist.get('净收益为正', 0)*100:.1f}% / 相对超额为正 {tb_dist.get('相对超额为正', 0)*100:.1f}%",
        f"- 状态样本分布：{json.dumps(reg_counts, ensure_ascii=False)}",
        "",
        "### 滚动折", "",
        "| 折 | 验证区间 | 训练行 | 验证行 | 池化超额 | 专家超额 | 规则超额 | 选模超额 | 检查范围 | 专家模型 |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for f in folds_report:
        if f.get("skipped"):
            md.append(f"| {f['fold']} | {f['date_range'][0]}~{f['date_range'][1]} | {f['train_rows']} | {f['val_rows']} | - | - | - | - | - | {f['skipped']} |")
        else:
            md.append(f"| {f['fold']} | {f['date_range'][0]}~{f['date_range'][1]} | {f['train_rows']} | {f['val_rows']} | "
                      f"{f['pooled_excess']:+.2f}% | {f['expert_excess']:+.2f}% | {f['rule_excess']:+.2f}% | {f.get('selected_excess', 0):+.2f}% | {f.get('selected_scope', '-')} | {','.join(map(str, f.get('experts_trained', []))) or '-'} |")
    md += ["", "### 分状态表现（样本外）", "", "| 状态 | 样本 | 选模 | 选中净超额 | 选中胜率 | 池化净超额 | 专家净超额 |", "|---|---|---|---|---|---|---|"]
    for rn, rv in by_regime.items():
        sm = rv.get("selected_metrics") or {}
        md.append(f"| {rn} | {rv['rows']} | {rv.get('selected', '-')} | {sm.get('top10_excess', 0):+.2f}% | {sm.get('top10_win', 0)*100:.0f}% | "
                  f"{rv['pooled']['top10_excess']:+.2f}% | {rv['expert']['top10_excess']:+.2f}% |")
    md += ["", "### 特征漂移与自动回退", "",
           f"- 漂移等级：{drift.get('level')}｜最大 PSI {drift.get('max_psi')}｜均值 PSI {drift.get('mean_psi')}｜高漂移特征占比 {drift.get('share_high', '-')}",
           f"- 漂移 Top：{', '.join(f'{k}={v}' for k, v in (drift.get('top') or [])[:6]) or '-'}",
           f"- 归因回退检查：{attr_rb.get('reason', '-')}",
           f"- 自动回退：{'已触发 — ' + str(rollback.get('reason')) if rollback.get('triggered') else '未触发'}；阶段5冠军-挑战者与前瞻归因见 reports/attribution-cn.md",
           "", "### 特征重要性 Top15（风险偏好专家/池化回归）", ""]
    for k, v in list((report.get("feature_importance") or {}).items())[:15]:
        md.append(f"- {k}: {v:.3f}")
    if preds:
        md += ["", "### 最新模型打分 Top10（流动性候选，校准成功概率/预期超额）", ""]
        for code, rec in sorted(preds.items(), key=lambda kv: -float(kv[1].get("prob", 0)))[:10]:
            md.append(f"- {rec.get('name', '')}({code})：分位 {rec.get('prob', 0)*100:.0f}% / 校准成功概率 {rec.get('win_prob', 0)*100:.0f}% / 预期超额 {rec.get('expected_excess_pct', 0):+.2f}% / {rec.get('regime', '-')}")
    md += [
        "", "## 风险与局限（必读）", "",
        "- 股票池来自当前上市名单（新浪沪深A股），虽扩展至全市场但存在退市/新股幸存者偏差；历史停牌/涨跌停已按可交易口径过滤。",
        "- 三重障碍按日线高低点判断先后，同一 K 线同时触及上下障按保守“先止损”处理；T+1 从买入次日开始判定卖出障碍。",
        "- 回测已扣双边 0.22% 成本（佣金+印花税+滑点估算），未模拟大额冲击成本与极端跌停无法成交。",
        "- 样本外 alpha 主要来自 risk_on 状态；实盘策略指南在 neutral/risk_off 自动降低仓位并提高信号门槛，未通过门槛/漂移严重/归因恶化时退回规则模型。",
        "- 市场情绪特征：涨停晋级率来自本地逐日涨停池快照（cn_limit_pool_history.json，历史越累积越准），单日实时截面用最新一次晋级率兜底；龙虎榜净买入历史快照不足，目前仅作为规则打分修正因子，未进入模型训练。",
    ]
    (BASE / "reports" / "cn-ml-latest.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[cn-ml] active={ok} stocks={ok_codes} dates={len(dates)} selected={regime_selected} "
          f"all_ex={ev['selected']['top10_excess']:+.2f}% state_ex={state_metrics.get('top10_excess', 0):+.2f}% "
          f"state_win={state_metrics.get('top10_win', 0)*100:.0f}% good_folds={good_folds}/{len(folds_report)} "
          f"drift={drift.get('level')}/{drift.get('max_psi')} preds={len(preds)} rollback={rollback.get('triggered')}",
          file=sys.stderr)
    return report