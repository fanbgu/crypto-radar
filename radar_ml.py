"""共享的 LightGBM 滚动训练 / 样本外验证 / 推理工具（可选依赖，缺失时自动降级）。

设计原则：
- 严格按时间切分（walk-forward），验证集永远在训练集之后，避免未来函数；
- 小样本 / 无 LightGBM 时返回 active=False，不影响原有规则模型；
- 同时给出 AUC、方向准确率、分组 Rank IC 和特征重要性，便于看板解释。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from pathlib import Path

try:  # LightGBM 为可选依赖，未安装时自动降级
    import lightgbm as lgb
except Exception:  # pragma: no cover
    lgb = None

DEFAULT_PARAMS = {
    "objective": "binary",
    "learning_rate": 0.05,
    "num_leaves": 15,
    "max_depth": 5,
    "min_data_in_leaf": 30,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.8,
    "lambda_l2": 1.0,
    "seed": 42,
    "num_threads": 2,
    "verbose": -1,
}


def _fit_lgb(X, y, params, n_estimators):
    """用 LightGBM 原生 API 训练（不依赖 scikit-learn）。"""
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    n_rounds = int(p.pop("n_estimators", n_estimators))
    dtrain = lgb.Dataset(X, label=y.astype(int), free_raw_data=True)
    return lgb.train(p, dtrain, num_boost_round=n_rounds)


def fit_isotonic(prob, y):
    """PAVA 保序回归校准，返回 [[raw_p, calibrated_p], ...] 节点；样本不足返回 []。"""
    p = np.asarray(prob, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(p) & np.isfinite(y)
    p, y = p[mask], y[mask]
    if len(p) < 30:
        return []
    order = np.argsort(p)
    p, y = p[order], y[order]
    # 分箱降噪后做单调回归，避免逐点过拟合
    n_bins = min(20, max(5, len(p) // 200))
    edges = np.linspace(0, len(p), n_bins + 1, dtype=int)
    xs, ys, ws = [], [], []
    for i in range(n_bins):
        sl = slice(edges[i], edges[i + 1])
        if edges[i] >= edges[i + 1]:
            continue
        xs.append(float(np.mean(p[sl])))
        ys.append(float(np.mean(y[sl])))
        ws.append(float(edges[i + 1] - edges[i]))
    # PAVA
    vals = list(ys)
    weights = list(ws)
    i = 0
    while i < len(vals) - 1:
        if vals[i] <= vals[i + 1]:
            i += 1
            continue
        w = weights[i] + weights[i + 1]
        v = (vals[i] * weights[i] + vals[i + 1] * weights[i + 1]) / w
        vals[i:i + 2] = [v]
        weights[i:i + 2] = [w]
        xs[i:i + 2] = [(xs[i] + xs[i + 1]) / 2.0]
        if i > 0:
            i -= 1
    return [[round(float(a), 5), round(float(min(0.95, max(0.05, b))), 5)] for a, b in zip(xs, vals)]


def apply_isotonic(prob, knots):
    """把原始模型概率按保序校准节点映射为校准概率；无节点时原样返回。"""
    if not knots:
        return np.clip(np.asarray(prob, dtype=float), 0.0, 1.0)
    xs = np.array([k[0] for k in knots], dtype=float)
    ys = np.array([k[1] for k in knots], dtype=float)
    p = np.asarray(prob, dtype=float)
    out = np.interp(p, xs, ys)
    return np.clip(out, 0.0, 1.0)


def available():
    return lgb is not None


def prob_ece(y, p, bins=10):
    """概率校准误差 ECE（|预测均值-实际命中率|按样本占比加权）。"""
    y = np.asarray(y, dtype=float)
    p = np.clip(np.asarray(p, dtype=float), 0.0, 1.0)
    m = np.isfinite(y) & np.isfinite(p)
    y, p = y[m], p[m]
    if len(y) < 10:
        return 0.0
    edges = np.linspace(0.0, 1.0, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, bins - 1)
    ece = 0.0
    for b in range(bins):
        mask = idx == b
        if mask.any():
            ece += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return round(float(ece), 4)


class BagModel:
    """多模型平均包装器：与 lgb.Booster 常用接口兼容（predict/feature_name/feature_importance）。
    用于 P2 多模型混合：同算法不同种子/抽样参数的 LightGBM 成员做平均，降低单模型方差。"""

    def __init__(self, models):
        self.models = [m for m in (models or []) if m is not None]

    def feature_name(self):
        return self.models[0].feature_name() if self.models else []

    def predict(self, X):
        preds = [np.asarray(m.predict(X), dtype=float) for m in self.models]
        return np.mean(preds, axis=0) if preds else np.array([])

    def feature_importance(self, importance_type="split"):
        imps = [np.asarray(m.feature_importance(importance_type), dtype=float) for m in self.models]
        return np.mean(imps, axis=0) if imps else np.array([])

    def num_trees(self):
        return int(sum(int(m.num_trees()) for m in self.models))


def _auc(y_true, prob):
    y_true = np.asarray(y_true).astype(int)
    prob = np.asarray(prob, dtype=float)
    pos = y_true == 1
    n1 = int(pos.sum())
    n0 = int((~pos).sum())
    if n1 == 0 or n0 == 0:
        return None
    ranks = pd.Series(prob).rank(method="average").to_numpy()
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def _rank_ic(df, pred_col, ret_col, date_col):
    ics = []
    for _, g in df.groupby(date_col):
        if len(g) < 4:
            continue
        p = g[pred_col].rank().to_numpy()
        r = g[ret_col].rank().to_numpy()
        if np.std(p) < 1e-12 or np.std(r) < 1e-12:
            continue
        ics.append(float(np.corrcoef(p, r)[0, 1]))
    if ics:
        return float(np.mean(ics)), len(ics)
    if len(df) >= 6:
        p = df[pred_col].rank().to_numpy()
        r = df[ret_col].rank().to_numpy()
        if np.std(p) > 1e-12 and np.std(r) > 1e-12:
            return float(np.corrcoef(p, r)[0, 1]), 1
    return 0.0, 0


def train_walk_forward(
    df,
    feature_cols,
    label_col="y",
    ret_col="ret",
    date_col="date",
    n_folds=3,
    min_train_frac=0.45,
    min_train_rows=200,
    min_val_rows=60,
    min_auc=0.53,
    min_ic=0.01,
    min_top_lift=0.0,
    min_good_folds=1,
    purge_ms=0,
    params=None,
    return_oos=False,
):
    """按时间滚动训练并做样本外验证，返回 (model, report)。"""
    def _ret(model, rep, oos_df=None):
        return (model, rep, oos_df) if return_oos else (model, rep)

    report = {
        "available": lgb is not None,
        "active": False,
        "reason": "",
        "feature_cols": list(feature_cols),
        "folds": [],
        "metrics": {},
        "feature_importance": {},
    }
    if lgb is None:
        report["reason"] = "未安装 lightgbm"
        return _ret(None, report, None)
    if df is None or len(df) == 0:
        report["reason"] = "无训练数据"
        return _ret(None, report, None)
    cols = [c for c in feature_cols if c in df.columns]
    if len(cols) < 2:
        report["reason"] = "可用特征不足"
        return _ret(None, report, None)
    d = df.copy()
    for c in cols + [label_col, ret_col]:
        d[c] = pd.to_numeric(d[c], errors="coerce")
    d = d.replace([np.inf, -np.inf], np.nan)
    d = d.dropna(subset=cols + [label_col, ret_col])
    if len(d) < min_train_rows + min_val_rows:
        report["reason"] = f"样本不足({len(d)}<{min_train_rows + min_val_rows})"
        return _ret(None, report, None)
    dates = sorted(d[date_col].dropna().unique().tolist())
    if len(dates) < 6:
        report["reason"] = f"交易日/时间片不足({len(dates)})"
        return _ret(None, report, None)
    init_n = max(3, int(len(dates) * float(min_train_frac)))
    remain = dates[init_n:]
    if len(remain) < n_folds * 2:
        n_folds = max(1, len(remain) // 2)
    if n_folds < 1 or len(remain) < 2:
        report["reason"] = "无法切分验证集"
        return _ret(None, report, None)
    step = max(1, len(remain) // n_folds)
    p = dict(DEFAULT_PARAMS)
    p.update(params or {})
    oos_parts = []
    imps = []
    for k in range(n_folds):
        val_dates = remain[k * step:(k + 1) * step] if k < n_folds - 1 else remain[k * step:]
        if not val_dates:
            continue
        val_start = val_dates[0]
        # 标签是未来 N 根收益：训练样本若落在验证起点前 N 根内，其标签会跨进验证区间，必须 embargo 剔除
        if purge_ms and pd.api.types.is_numeric_dtype(d[date_col]):
            train_dates = [x for x in dates if x <= val_start - purge_ms]
        else:
            train_dates = [x for x in dates if x < val_start]
        tr = d[d[date_col].isin(train_dates)]
        va = d[d[date_col].isin(val_dates)]
        if len(tr) < min_train_rows or len(va) < 10:
            continue
        if tr[label_col].nunique() < 2:
            continue
        booster = _fit_lgb(tr[cols], tr[label_col], p, 160)
        prob = np.asarray(booster.predict(va[cols]), dtype=float).reshape(-1)
        va = va.copy()
        va["_prob"] = prob
        auc = _auc(va[label_col], prob)
        acc = float(((prob >= 0.5).astype(int) == va[label_col].astype(int)).mean())
        ic, n_ic_dates = _rank_ic(va, "_prob", ret_col, date_col)
        fold = {
            "fold": k + 1,
            "train_rows": int(len(tr)),
            "val_rows": int(len(va)),
            "train_dates": int(len(train_dates)),
            "val_dates": int(len(val_dates)),
            "val_range": [str(val_dates[0]), str(val_dates[-1])],
            "auc": round(auc, 4) if auc is not None else None,
            "accuracy": round(acc, 4),
            "rank_ic": round(ic, 4),
            "ic_dates": int(n_ic_dates),
        }
        report["folds"].append(fold)
        oos_parts.append(va)
        try:
            imps.append(booster.feature_importance(importance_type="gain").astype(float))
        except Exception:
            pass
    if not oos_parts:
        report["reason"] = "滚动验证没有可用折"
        return _ret(None, report, None)
    oos = pd.concat(oos_parts, ignore_index=True)
    auc_all = _auc(oos[label_col], oos["_prob"])
    acc_all = float(((oos["_prob"] >= 0.5).astype(int) == oos[label_col].astype(int)).mean())
    ic_all, ic_dates = _rank_ic(oos, "_prob", ret_col, date_col)
    n_top = max(1, len(oos) // 10)
    top_df = oos.sort_values("_prob", ascending=False).head(n_top)
    top10_mean_ret = float(top_df[ret_col].mean())
    all_mean_ret = float(oos[ret_col].mean())
    top10_precision = float((top_df[label_col] > 0).mean())
    base_precision = float((oos[label_col] > 0).mean())
    top_lift = top10_precision - base_precision
    good_folds = sum(1 for f in report["folds"] if f.get("auc") is not None and float(f["auc"]) >= 0.52)
    report["metrics"] = {
        "oos_rows": int(len(oos)),
        "oos_dates": int(oos[date_col].nunique()),
        "auc": round(auc_all, 4) if auc_all is not None else None,
        "accuracy": round(acc_all, 4),
        "rank_ic": round(ic_all, 4),
        "ic_dates": int(ic_dates),
        "top10_mean_ret": round(top10_mean_ret, 4),
        "all_mean_ret": round(all_mean_ret, 4),
        "top10_precision": round(top10_precision, 4),
        "base_precision": round(base_precision, 4),
        "top_lift": round(top_lift, 4),
        "good_folds": int(good_folds),
        "total_folds": int(len(report["folds"])),
    }
    if imps:
        avg = np.mean([x / max(x.sum(), 1e-12) for x in imps], axis=0)
        report["feature_importance"] = {
            c: round(float(v), 4) for c, v in sorted(zip(cols, avg), key=lambda x: -x[1])[:12]
        }
    top_spread = top10_mean_ret - all_mean_ret
    enough = len(oos) >= min_val_rows and len(report["folds"]) >= 1
    passed = (
        enough
        and auc_all is not None
        and auc_all >= float(min_auc)
        and ic_all >= float(min_ic)
        and top_spread > 0
        and top_lift >= float(min_top_lift)
        and good_folds >= int(min_good_folds)
    )
    report["active"] = bool(passed)
    if not enough:
        report["reason"] = f"验证样本不足({len(oos)}<{min_val_rows})"
    elif auc_all is None:
        report["reason"] = "验证集类别单一"
    elif not passed:
        report["reason"] = (
            f"样本外未达标(AUC {auc_all:.3f}/{min_auc}, IC {ic_all:+.3f}/{min_ic}, "
            f"Top10命中 {top10_precision:.1%} 基准 {base_precision:.1%}, 达标折 {good_folds}/{len(report['folds'])}/{min_good_folds})"
        )
    else:
        report["reason"] = "样本外验证通过"
    # 最终模型：用全部可用历史训练，供下一交易日/下一周期推理
    final_model = _fit_lgb(d[cols], d[label_col], p, 160)
    report["trained_rows"] = int(len(d))
    report["trained_dates"] = int(len(dates))
    report["last_date"] = str(dates[-1])
    return _ret(final_model, report, oos)


def save_model(model, path):
    if model is None or lgb is None:
        return False
    try:
        p = Path(path)
        if isinstance(model, BagModel):
            # 多模型混合：主文件保留为占位（第一成员），其余成员存为 .m1/.m2...，并写 .bag 清单
            p.parent.mkdir(parents=True, exist_ok=True)
            for old in p.parent.glob(p.name + ".m*"):
                try:
                    old.unlink()
                except Exception:
                    pass
            names = []
            for i, m in enumerate(model.models):
                mp = Path(str(p) + f".m{i}")
                m.save_model(str(mp))
                names.append(mp.name)
            # 主文件写第一成员，保证不识别 .bag 的旧读取逻辑也能加载到模型
            model.models[0].save_model(str(p))
            Path(str(p) + ".bag").write_text("\n".join(names) + "\n", encoding="utf-8")
            return True
        model.save_model(str(path))
        return True
    except Exception:
        return False


def load_model(path):
    if lgb is None or not path:
        return None
    try:
        p = Path(path)
        marker = Path(str(p) + ".bag")
        if marker.exists():
            members = []
            for name in marker.read_text(encoding="utf-8").split():
                mp = p.parent / name
                if mp.exists():
                    members.append(lgb.Booster(model_file=str(mp)))
            if members:
                return BagModel(members)
        if not p.exists():
            return None
        return lgb.Booster(model_file=str(p))
    except Exception:
        return None


def predict_prob(model, X):
    if model is None:
        return np.array([])
    try:
        if isinstance(X, pd.DataFrame):
            X = X[[c for c in model.feature_name() if c in X.columns]]
            # 保证列顺序与模型训练时一致
            X = X.reindex(columns=model.feature_name())
        out = model.predict(X)
        return np.clip(np.asarray(out, dtype=float).reshape(-1), 0.0, 1.0)
    except Exception:
        return np.array([])