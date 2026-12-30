"""盘面分析与策略指导共享工具（五阶段升级）。

包含：
1) 三重障碍标签（T+1 可交易口径 / 加密 24~48h）
2) 特征漂移 PSI 监控
3) A股市场状态分类（风险偏好 / 震荡 / 风险规避）
4) 自适应策略指导卡（ATR 止损、置信度×波动率×状态仓位、期望收益/盈亏比、失效条件）

只依赖 numpy / pandas，缺失数据时安全降级。
"""
from __future__ import annotations

import math
import numpy as np
import pandas as pd


def _num_arr(s):
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=float)


def triple_barrier_outcomes(
    df,
    horizon,
    up_mult=1.2,
    dn_mult=1.0,
    cost_pct=0.15,
    entry_col="open",
    high_col="high",
    low_col="low",
    close_col="close",
    atr_col="atr",
    start_k=1,
    next_open=True,
    use_atr_pct=True,
):
    """向量化三重障碍标签。

    - 信号在 i 收盘产生，默认 i+1 开盘入场（next_open=True）。
    - 障碍价格 = 入场价 ± mult × 信号 bar 的 ATR（或 ATR%）。
    - k 从 start_k 到 horizon 逐 bar 顺序判断先触及上/下障碍；同一根 bar 同时触及
      上/下障碍时保守按“先打止损”处理。
    - 未触及障碍则按第 horizon 根收盘价时间退出。
    - 返回 DataFrame：tb_hit(+1 上/-1 下/0 时间退出)、tb_ret(扣成本 %)、tb_success(0/1)、
      tb_bars(耗时)、tb_entry、tb_exit。
    """
    import numpy as np

    n = len(df)
    if n == 0:
        return pd.DataFrame(columns=["tb_hit", "tb_ret", "tb_success", "tb_bars", "tb_entry", "tb_exit"])
    o = _num_arr(df[entry_col]) if entry_col in df.columns else _num_arr(df[close_col])
    h = _num_arr(df[high_col])
    l = _num_arr(df[low_col])
    c = _num_arr(df[close_col])
    if atr_col in df.columns:
        atr = _num_arr(df[atr_col])
    else:
        # 简易 ATR14 近似
        prev = np.roll(c, 1)
        prev[0] = c[0]
        tr = np.nanmax(np.vstack([h - l, np.abs(h - prev), np.abs(l - prev)]), axis=0)
        atr = pd.Series(tr).rolling(14, min_periods=3).mean().bfill().to_numpy()
    atr_pct = atr / np.maximum(c, 1e-12) * 100.0
    if not use_atr_pct:
        atr_pct = np.abs(atr)

    H = int(horizon)
    entry = np.full(n, np.nan, dtype=float)
    if next_open:
        if H + 1 <= n:
            entry[:-1] = o[1:]
        else:
            entry[:-1] = o[1:]
    else:
        entry[:] = c

    up_px = entry * (1.0 + up_mult * atr_pct / 100.0)
    dn_px = entry * (1.0 - dn_mult * atr_pct / 100.0)
    hit = np.zeros(n, dtype=float)
    bars = np.zeros(n, dtype=float)
    exit_px = np.full(n, np.nan, dtype=float)
    last_k = min(H, n - 1)
    for k in range(max(1, int(start_k)), last_k + 1):
        active = (hit == 0) & np.isfinite(entry) & np.isfinite(up_px) & np.isfinite(dn_px)
        if not active.any():
            continue
        idx = np.arange(0, n - k)
        hk = h[idx + k]
        lk = l[idx + k]
        act = active[idx]
        hit_dn = act & (lk <= dn_px[idx])
        hit_up = act & (~hit_dn) & (hk >= up_px[idx])
        if hit_dn.any():
            hit[idx[hit_dn]] = -1.0
            bars[idx[hit_dn]] = k
            exit_px[idx[hit_dn]] = dn_px[idx[hit_dn]]
        if hit_up.any():
            hit[idx[hit_up]] = 1.0
            bars[idx[hit_up]] = k
            exit_px[idx[hit_up]] = up_px[idx[hit_up]]
    # 时间退出：第 H 根收盘（不足则无标签）
    if H < n:
        t_idx = np.arange(0, n - H - (1 if next_open else 0))
        valid_time = (hit[t_idx] == 0) & np.isfinite(entry[t_idx])
        exit_px[t_idx[valid_time]] = c[t_idx[valid_time] + H]
        bars[t_idx[valid_time]] = H
    ret = np.where(
        np.isfinite(entry) & np.isfinite(exit_px) & (entry > 0),
        (exit_px / entry - 1.0) * 100.0 - float(cost_pct),
        np.nan,
    )
    success = np.where(np.isfinite(ret), (ret > 0).astype(float), np.nan)
    # 无完整未来窗口的样本不产生标签
    if next_open:
        ret[max(0, n - H):] = np.nan
        success[max(0, n - H):] = np.nan
    else:
        ret[max(0, n - H):] = np.nan
        success[max(0, n - H):] = np.nan
    return pd.DataFrame({
        "tb_hit": hit,
        "tb_ret": ret,
        "tb_success": success,
        "tb_bars": bars,
        "tb_entry": entry,
        "tb_exit": exit_px,
    }, index=df.index)


def psi(reference, current, bins=10):
    """Population Stability Index；返回 0~∞，>0.25 视为明显漂移，>0.35 严重漂移。"""
    a = pd.to_numeric(pd.Series(reference), errors="coerce").to_numpy(dtype=float)
    b = pd.to_numeric(pd.Series(current), errors="coerce").to_numpy(dtype=float)
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 20 or len(b) < 20:
        return 0.0
    qs = np.unique(np.quantile(a, np.linspace(0, 1, bins + 1)))
    if len(qs) < 3:
        return 0.0
    qs[0], qs[-1] = -np.inf, np.inf
    pa, _ = np.histogram(a, bins=qs)
    pb, _ = np.histogram(b, bins=qs)
    pa = np.maximum(pa / max(pa.sum(), 1), 1e-6)
    pb = np.maximum(pb / max(pb.sum(), 1), 1e-6)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def feature_drift(ref_df, cur_df, cols, bins=10, warn=0.25, high=0.35):
    out = {"features": {}, "max_psi": 0.0, "mean_psi": 0.0, "share_high": 0.0, "level": "low"}
    vals = []
    for c in cols:
        if c not in ref_df.columns or c not in cur_df.columns:
            continue
        v = psi(ref_df[c], cur_df[c], bins=bins)
        out["features"][c] = round(float(v), 4)
        vals.append(v)
    if vals:
        out["max_psi"] = round(float(max(vals)), 4)
        out["mean_psi"] = round(float(np.mean(vals)), 4)
        out["share_high"] = round(float(np.mean([v >= high for v in vals])), 4)
        out["top"] = sorted(out["features"].items(), key=lambda kv: -kv[1])[:6]
        # 单一市场级特征漂移不直接判严重；看整体均值或高漂移特征占比
        if out["mean_psi"] >= high or out["share_high"] >= 0.25:
            out["level"] = "high"
        elif out["mean_psi"] >= warn / 2 or out["max_psi"] >= warn:
            out["level"] = "medium"
    return out


def classify_cn_regime(row):
    """A股市场状态模型（可解释规则版）：risk_on / neutral / risk_off。

    输入 row 至少含 mkt_ret20(%)、mkt_breadth(0~1)、mkt_above_ma20(0~1)、mkt_vol20(%)。
    返回 code/label/score/position_mult/notes。
    """
    if row is None:
        return {"code": "neutral", "label": "震荡分化", "score": 50, "position_mult": 0.8, "notes": ["数据不足"]}
    try:
        r20 = float(row.get("mkt_ret20", 0.0) if not hasattr(row, "get") else row.get("mkt_ret20", 0.0))
        breadth = float(row.get("mkt_breadth", 0.5) if not hasattr(row, "get") else row.get("mkt_breadth", 0.5))
        above = float(row.get("mkt_above_ma20", 0.5) if not hasattr(row, "get") else row.get("mkt_above_ma20", 0.5))
        vol = float(row.get("mkt_vol20", 1.5) if not hasattr(row, "get") else row.get("mkt_vol20", 1.5))
    except Exception:
        return {"code": "neutral", "label": "震荡分化", "score": 50, "position_mult": 0.8, "notes": ["状态解析失败"]}
    if not np.isfinite(r20):
        r20 = 0.0
    if not np.isfinite(breadth):
        breadth = 0.5
    if not np.isfinite(above):
        above = 0.5
    if not np.isfinite(vol):
        vol = 1.5
    score = 50.0
    score += np.clip(r20 * 2.2, -18, 18)
    score += np.clip((breadth - 0.5) * 50, -14, 14)
    score += np.clip((above - 0.5) * 36, -12, 12)
    score -= np.clip((vol - 2.2) * 8, -4, 12)
    score = float(np.clip(score, 0, 100))
    notes = []
    if score >= 62 and above >= 0.52 and r20 > -0.5:
        code, label, mult = "risk_on", "风险偏好上行", 1.0
        notes = ["趋势与广度同向偏强，可执行进攻策略", "仓位系数 1.0，优先主线龙头"]
    elif score <= 38 or (r20 < -2.0 and above < 0.42):
        code, label, mult = "risk_off", "风险规避", 0.35
        notes = ["趋势走弱/广度收缩，控制回撤优先", "仓位系数 0.35，仅保留最强 P1 或观望"]
    else:
        code, label, mult = "neutral", "震荡分化", 0.65
        notes = ["方向不明，降低仓位并提高信号门槛", "仓位系数 0.65，避免追高"]
    return {
        "code": code, "label": label, "score": round(score, 1),
        "position_mult": mult, "notes": notes,
        "inputs": {"mkt_ret20": round(r20, 2), "mkt_breadth": round(breadth, 3),
                   "mkt_above_ma20": round(above, 3), "mkt_vol20": round(vol, 2)},
    }


def confidence_to_win_prob(confidence, base=0.42, span=0.35):
    """规则置信度 → 粗略胜率估计（仅在模型无校准概率时兜底，明确偏保守）。"""
    c = float(confidence or 50)
    return float(np.clip(base + (c / 100.0) * span, 0.25, 0.85))


def build_strategy_card(
    market,
    price,
    atr,
    direction,
    confidence=50.0,
    win_prob=None,
    regime_mult=1.0,
    cost_pct=None,
    support=None,
    resistance=None,
    risk=None,
    structure_note="",
    horizon="",
    score=None,
    prob=None,
    confidence_label="",
    extra_risks=None,
    symbol="",
):
    """策略指导卡：ATR 动态止损 + 波动率/置信度/市场状态仓位 + 期望收益 + 失效条件。

    direction: +1 做多 / -1 做空 / 0 观望。
    risk: dict(account_usdt 或 account_cny, risk_per_trade_pct, max_position_pct,
               atr_stop_mult, tp1_r, tp2_r, max_atr_pct)
    """
    price = float(price or 0)
    atr = float(atr or 0)
    risk = dict(risk or {})
    is_cn = market == "cn"
    if cost_pct is None:
        cost_pct = float(risk.get("cost_pct", 0.22 if is_cn else 0.15))
    acct = float(risk.get("account_usdt" if not is_cn else "account_cny", 10000 if not is_cn else 100000))
    risk_pct = float(risk.get("risk_per_trade_pct", 1.0 if not is_cn else 0.8))
    max_pos = float(risk.get("max_position_pct", 30 if not is_cn else 30))
    stop_mult = float(risk.get("atr_stop_mult", 1.2 if not is_cn else 1.5))
    tp1_r = float(risk.get("tp1_r", 1.5))
    tp2_r = float(risk.get("tp2_r", 2.5 if not is_cn else 2.2))
    if atr <= 0:
        atr = max(price * 0.02, 1e-9)
    atr_pct = atr / max(price, 1e-9) * 100.0
    conf = float(confidence or 50)
    p_win = float(win_prob if win_prob is not None else confidence_to_win_prob(conf))
    p_win = float(np.clip(p_win, 0.05, 0.95))
    regime_mult = float(np.clip(regime_mult if regime_mult is not None else 1.0, 0.2, 1.2))

    if not direction:
        return {
            "direction": "观望",
            "entry": round(price, 4) if price < 100 else round(price, 2),
            "stop": None, "tp1": None, "tp2": None,
            "risk_reward": None, "position_pct": 0.0, "qty": 0.0, "notional": 0.0,
            "expected_win_prob": round(p_win, 3),
            "expected_value_r": None, "expected_return_pct": None,
            "stop_distance_pct": round(stop_mult * atr_pct, 2),
            "position_mult": round(regime_mult, 2),
            "strategy_note": "等待方向确认；不满足策略卡条件不进场",
            "invalidation": "", "horizon": horizon or ("1~3个交易日（T+1）" if is_cn else "24~72小时"),
            "cost_pct": cost_pct,
            "market_state": regime_mult,
        }

    # T+1 不能当日卖出，A股止损距离至少 2×ATR~1.5×ATR 之间；加密可更紧
    stop_dist = max(stop_mult * atr, price * (0.012 if is_cn else 0.003))
    if is_cn:
        # 止损参考 MA10/结构，但避免过窄
        if support is not None and 0 < price - float(support) < 3.2 * atr:
            stop_dist = max(stop_dist, min(price - float(support), 2.2 * atr))
        if stop_dist > 3.0 * atr:
            stop_dist = 2.2 * atr
    else:
        if direction > 0 and support is not None and 0 < price - float(support) < 2.5 * atr:
            stop_dist = max(stop_dist, min(price - float(support), 2.0 * atr))
        if direction < 0 and resistance is not None and 0 < float(resistance) - price < 2.5 * atr:
            stop_dist = max(stop_dist, min(float(resistance) - price, 2.0 * atr))
        if stop_dist > 2.8 * atr:
            stop_dist = 2.3 * atr
    stop_dist = max(stop_dist, price * 0.003)
    stop = price - stop_dist if direction > 0 else price + stop_dist
    if direction > 0:
        tp1 = price + tp1_r * stop_dist
        tp2 = price + tp2_r * stop_dist
    else:
        tp1 = price - tp1_r * stop_dist
        tp2 = price - tp2_r * stop_dist

    # 仓位：单笔风险预算 × (置信度/波动率/状态)；
    # 波动越高、置信度越低、状态越差，仓位越小
    conf_mult = float(np.clip((conf - 45.0) / 35.0 + 0.45, 0.35, 1.15))
    vol_mult = float(np.clip(1.8 / max(atr_pct, 0.5), 0.4, 1.25))
    if is_cn:
        vol_mult = float(np.clip(2.6 / max(atr_pct, 1.0), 0.45, 1.15))
    pos_mult = conf_mult * vol_mult * regime_mult
    risk_amt = acct * risk_pct / 100.0 * pos_mult
    qty_risk = risk_amt / max(stop_dist, 1e-9)
    max_notional = acct * max_pos / 100.0 * float(np.clip(regime_mult, 0.3, 1.0))
    qty_cap = max_notional / max(price, 1e-9)
    qty = min(qty_risk, qty_cap)
    notional = qty * price
    position_pct = notional / max(acct, 1e-9) * 100.0
    if is_cn:
        # A股整手且按仓位百分比表达
        position_pct = float(np.clip(position_pct, 0.0, max_pos * max(regime_mult, 0.25)))

    stop_pct = stop_dist / price * 100.0
    reward_pct = tp1_r * stop_pct
    ev_r = p_win * tp1_r - (1.0 - p_win) * 1.0
    ev_pct = p_win * reward_pct - (1.0 - p_win) * stop_pct - float(cost_pct)
    fmt = (lambda x: round(float(x), 2)) if (is_cn or price >= 1) else (lambda x: round(float(x), 6))

    if is_cn:
        if direction > 0:
            dir_txt = "低吸/持有（T+1）" if conf >= 60 else "仅观察（不追高）"
            inval = f"收盘跌破止损 {fmt(stop)}，或放量跌破 MA5/MA10 结构；次日低开跌破止损直接离场"
        else:
            dir_txt = "观望"
            inval = "A股仅做多，不执行做空"
        strat_note = (
            f"ATR({atr_pct:.1f}%)×{stop_mult:.1f} 动态止损 {stop_pct:.1f}%；"
            f"仓位=单笔风险{risk_pct}%×置信{conf_mult:.2f}×波动{vol_mult:.2f}×状态{regime_mult:.2f}→{position_pct:.0f}%；"
            f"盈亏比 {tp1_r:.1f}R/目标2 {tp2_r:.1f}R，期望 {ev_r:+.2f}R（扣成本 {cost_pct:.2f}%）"
        )
    else:
        if direction > 0:
            dir_txt = "做多" if conf < 78 else "做多(强信号)"
            inval = f"1h 收盘跌破止损 {fmt(stop)} 或跌破 EMA20 且量能放大；失效即减仓/离场"
        else:
            dir_txt = "做空(合约)" if conf < 78 else "做空(强信号·合约)"
            inval = f"1h 收盘突破止损 {fmt(stop)} 或收复 EMA20；失效即减仓/离场"
        strat_note = (
            f"ATR({atr_pct:.2f}%)×{stop_mult:.1f} 动态止损 {stop_pct:.2f}%；"
            f"单笔风险 {risk_pct}%×置信{conf_mult:.2f}×波动{vol_mult:.2f}×状态{regime_mult:.2f}，"
            f"仓位 {position_pct:.1f}% / 名义 {notional:.0f} USDT；期望 {ev_r:+.2f}R"
        )
    return {
        "direction": dir_txt,
        "entry": fmt(price),
        "stop": fmt(stop),
        "tp1": fmt(tp1),
        "tp2": fmt(tp2),
        "risk_per_unit": fmt(stop_dist),
        "qty": round(float(qty), 6 if not is_cn else 0),
        "notional": round(float(notional), 2),
        "position_pct": round(float(position_pct), 1),
        "rr": round(tp1_r, 2),
        "risk_reward": round(tp1_r, 2),
        "stop_distance_pct": round(stop_pct, 2),
        "atr_pct": round(atr_pct, 2),
        "expected_win_prob": round(p_win, 3),
        "expected_value_r": round(ev_r, 3),
        "expected_return_pct": round(ev_pct, 3),
        "position_mult": round(pos_mult, 2),
        "confidence_mult": round(conf_mult, 2),
        "volatility_mult": round(vol_mult, 2),
        "regime_mult": round(regime_mult, 2),
        "strategy_note": strat_note,
        "invalidation": inval,
        "horizon": horizon or ("1~3个交易日（T+1）" if is_cn else "24~72小时"),
        "cost_pct": cost_pct,
        "score": score,
        "prob": prob,
        "confidence": conf,
        "confidence_label": confidence_label,
    }