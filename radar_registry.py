"""模型冠军-挑战者登记与旧模型保护（P1-⑦）。

每次重训前备份当前线上（active=true）的模型与报告；如果新挑战者未通过门槛，
自动恢复旧冠军文件，避免一次失败的重训把线上可用模型覆盖掉。所有晋级/拒绝
结果写入 reports/model_registry.json，供看板与复盘查看。
"""
from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
REGISTRY = REPORTS / "model_registry.json"
CN_TZ = timezone(timedelta(hours=8))


def _now():
    return datetime.now(CN_TZ).strftime("%Y-%m-%d %H:%M:%S")


def _files_for(market):
    files = []
    if market == "crypto":
        files += [REPORTS / "crypto_ml.json", REPORTS / "crypto-ml-latest.md"]
        # 注意：必须包含无状态段的 pool 模型（crypto_reg_h24.txt / crypto_meta_h24.txt）及其 .bag/.m* 成员，
        # 旧写法 crypto_reg_*_h*.txt 匹配不到 pool 文件，会导致挑战者失败后旧冠军 pool 模型无法恢复。
        files += sorted(REPORTS.glob("crypto_reg_*.txt"))
        files += sorted(REPORTS.glob("crypto_meta_*.txt"))
        files += sorted(REPORTS.glob("crypto_reg_*.txt.*"))
        files += sorted(REPORTS.glob("crypto_meta_*.txt.*"))
    else:
        files += [REPORTS / "cn_ml.json", REPORTS / "cn-ml-latest.md"]
        files += [REPORTS / "cn_lgbm.txt", REPORTS / "cn_meta.txt"]
        files += sorted(REPORTS.glob("cn_lgbm_reg_*.txt"))
        files += sorted(REPORTS.glob("cn_meta_reg_*.txt"))
        files += sorted(REPORTS.glob("cn_lgbm.txt.*"))
        files += sorted(REPORTS.glob("cn_meta.txt.*"))
        files += sorted(REPORTS.glob("cn_lgbm_reg_*.txt.*"))
        files += sorted(REPORTS.glob("cn_meta_reg_*.txt.*"))
    return [f for f in files if f.exists()]


def _load(path, default):
    try:
        if Path(path).exists():
            return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _save(data):
    REPORTS.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _champion_dir(market):
    return REPORTS / f"champion_{market}"


def backup_champion(market):
    """训练前备份当前 active=true 的冠军文件；没有可用冠军时返回 False。"""
    rp = REPORTS / ("crypto_ml.json" if market == "crypto" else "cn_ml.json")
    report = _load(rp, {})
    if not report.get("active"):
        return False
    cdir = _champion_dir(market)
    if cdir.exists():
        shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir(parents=True, exist_ok=True)
    files = _files_for(market)
    copied = []
    for f in files:
        try:
            shutil.copy2(f, cdir / f.name)
            copied.append(f.name)
        except Exception:
            pass
    _save_manifest(market, {
        "backed_up_at": _now(), "files": copied,
        "metrics": report.get("metrics") or {}, "ts": report.get("ts") or report.get("updated_at") or "",
    })
    return bool(copied)


def _save_manifest(market, manifest):
    cdir = _champion_dir(market)
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


def _manifest(market):
    m = _champion_dir(market) / "manifest.json"
    if m.exists():
        try:
            return json.loads(m.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def restore_champion(market):
    """恢复最近一次备份的冠军；返回恢复后的报告 dict，失败返回 None。"""
    cdir = _champion_dir(market)
    man = _manifest(market)
    if not man or not cdir.exists():
        return None
    # 先清理挑战者留下的多模型成员/清单文件，避免恢复后仍加载挑战者模型（仅清理本市场文件！）
    pats = ("crypto_*.txt.bag", "crypto_*.txt.m*") if market == "crypto" else ("cn_*.txt.bag", "cn_*.txt.m*")
    for pat in pats:
        for f in REPORTS.glob(pat):
            try:
                f.unlink()
            except Exception:
                pass
    restored = []
    for name in man.get("files") or []:
        src = cdir / name
        if src.exists():
            try:
                shutil.copy2(src, REPORTS / name)
                restored.append(name)
            except Exception:
                pass
    rp = REPORTS / ("crypto_ml.json" if market == "crypto" else "cn_ml.json")
    rep = _load(rp, {})
    return rep if restored and rep.get("active") else None


def record(market, report, action, note=""):
    """记录冠军/挑战者决定。action: promoted / kept_champion / rejected。"""
    data = _load(REGISTRY, {})
    data.setdefault("champion", {})
    data.setdefault("history", [])
    now = _now()
    metrics = report.get("metrics") or {}
    action_label = {"promoted": "挑战者通过并晋级", "kept_champion": "旧冠军保留（挑战者被拒）", "rejected": "挑战者未通过（无旧冠军可保留）"}.get(action, action)
    rec = {
        "ts": now, "market": market, "action": action, "action_label": action_label,
        "active": bool(report.get("active")), "metrics": metrics,
        "note": note, "known_limitations": report.get("known_limitations") or report.get("limitations") or [],
    }
    if action == "promoted" or (action != "kept_champion" and report.get("active")):
        data["champion"][market] = rec
    data["history"].append(rec)
    data["history"] = data["history"][-60:]
    data["updated_at"] = now
    _save(data)
    return data


def registry_status(market):
    d = _load(REGISTRY, {})
    champ = (d.get("champion") or {}).get(market) or {}
    hist = [h for h in (d.get("history") or []) if h.get("market") == market][-5:]
    return {"champion": champ, "recent": hist}


def registry_panel_html(market):
    from html import escape
    st = registry_status(market)
    champ = st.get("champion") or {}
    recent = st.get("recent") or []
    if not champ and not recent:
        return ""
    lines = ['<div class="panel"><h2>🏆 模型冠军-挑战者</h2>']
    if champ:
        m = champ.get("metrics") or {}
        m_txt = "｜".join(f"{k}={v}" for k, v in list(m.items())[:5])
        lines.append(
            f'<div class="sm2">当前线上：<b>{escape(str(champ.get("action_label") or "-"))}</b>'
            f'｜时间 {escape(str(champ.get("ts") or "-"))}'
            + (f'｜指标 {escape(m_txt)}' if m_txt else '') + '</div>'
        )
    else:
        lines.append('<div class="sm2">当前线上无已启用的 ML 冠军，使用规则模型兜底。</div>')
    if recent:
        rows = []
        for h in reversed(recent):
            rows.append(f'{escape(str(h.get("ts", ""))[5:16])} {escape(str(h.get("action_label") or h.get("action") or ""))}')
        lines.append(f'<div class="sm2" style="margin-top:4px">近期重训：{escape(" ｜ ".join(rows))}</div>')
    if champ.get("known_limitations"):
        lines.append(f'<div class="sm2" style="color:#ff9f6b;margin-top:4px">已知局限：{escape("；".join(str(x) for x in champ["known_limitations"][:3]))}</div>')
    lines.append('<div class="sm2" style="margin-top:4px">规则：每日/定期重训；新模型未达门槛时自动恢复旧冠军文件；每周校准随重训滚动更新。</div></div>')
    return "".join(lines)