#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CryptoRadar —— 多因子加密盯盘助手
- 行情: ccxt (Gate.io 主源 / HTX 备用)
- 信号: 4h+1h+15m 三周期多因子打分 (趋势/MACD/RSI/布林/量能/资金费率) → 0~100 多空分
- 指导: 参考入场 / 止损 / 止盈 / 仓位建议
- 盯盘: --watch 循环巡检 + 异动预警
- 验证: --backtest 历史回测 (胜率、R 倍数、最大回撤)
- AI  : 调用 OpenAI 兼容模型给出文字点评 (失败自动跳过)

仅供学习研究，不构成投资建议。
"""
import argparse
import base64
import hashlib
import hmac
import json
import os
import sys
import time
import unicodedata
import urllib.parse
from datetime import datetime, timezone, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
except Exception:
    pass

BASE = Path(__file__).resolve().parent
cn = timezone(timedelta(hours=8))

# ---------- 手机看板：刷新 + 一键运行（带进度条）UI ----------
RUN_UI_CSS = """
.prog{margin:8px 0 2px;background:#161b22;border:1px solid #21262d;border-radius:10px;padding:9px 11px}
.ptop{display:flex;justify-content:space-between;font-size:12px;color:#c9d1d9;margin-bottom:6px;gap:8px}
.pbar{height:8px;border-radius:6px;background:#21262d;overflow:hidden}
.pfill{height:100%;width:0;background:#58a6ff;border-radius:6px;transition:width .4s ease}
"""

RUN_UI_JS = r"""
(function(){
  var WF='__WF__', TS='__TS__', REPO='fanbgu/crypto-radar';
  var WORKER='__WORKER__';
  var TOKEN_KEY='crypto_radar_gh_token';
  var API='https://api.github.com/repos/'+REPO;
  var hint=document.getElementById('hint');
  if(location.search.indexOf('t=')>=0){
    hint.textContent='\u2705 页面已刷新 '+new Date().toLocaleTimeString('zh-CN',{hour12:false})+' \u00b7 云端数据更新于 '+TS;
    hint.style.color='#3ddc97';
  }
  var tok='';
  function getToken(){ try{ return localStorage.getItem(TOKEN_KEY)||''; }catch(e){ return ''; } }
  function askToken(){
    var v=prompt('\u9996\u6b21\u4f7f\u7528\u9700\u586b\u4e00\u4e2a GitHub Token\uff08\u5efa\u8bae Fine-grained PAT\uff1a\u4ec5\u9009\u672c\u4ed3\u5e93\uff0c\u6743\u9650 Actions: Read and write\uff1b\u4e5f\u53ef\u7528\u73b0\u6709 classic PAT\uff09\u3002\u5b83\u53ea\u4fdd\u5b58\u5728\u4f60\u7684\u6d4f\u89c8\u5668\u672c\u5730\uff0c\u4e0d\u4f1a\u5199\u5165\u516c\u5f00\u7f51\u9875:', getToken()||'');
    if(v){ v=v.trim(); if(v){ try{ localStorage.setItem(TOKEN_KEY,v); }catch(e){} return v; } }
    return '';
  }
  function gh(path, opts){
    opts=opts||{};
    var h={'Accept':'application/vnd.github+json','Authorization':'Bearer '+tok};
    if(opts.body) h['Content-Type']='application/json';
    return fetch(API+path,{method:opts.method||'GET',headers:h,body:opts.body?JSON.stringify(opts.body):undefined,cache:'no-store'});
  }
  var btn=document.getElementById('runBtn'), prog=document.getElementById('prog'),
      pstep=document.getElementById('pstep'), ppct=document.getElementById('ppct'), pfill=document.getElementById('pfill');
  var busy=false, pollTimer=null;
  function show(pct,txt,color){
    prog.style.display='block';
    pfill.style.width=Math.max(0,Math.min(100,pct))+'%';
    if(color) pfill.style.background=color;
    ppct.textContent=Math.round(pct)+'%';
    pstep.textContent=txt;
  }
  function finish(ok,msg){
    if(pollTimer){ clearTimeout(pollTimer); pollTimer=null; }
    if(ok){
      busy=true; btn.disabled=true; btn.textContent='\u23f3 \u66f4\u65b0\u770b\u677f\u2026';
      show(100,'\u2705 '+msg,'#3ddc97');
      waitForPage(0);
    } else {
      busy=false; btn.disabled=false; btn.textContent='\u25b6 \u7acb\u5373\u8fd0\u884c\u4e00\u8f6e';
      show(0,'\u274c '+msg,'#f85149');
    }
  }
  function waitForPage(tries){
    if(tries>=30){
      busy=false; btn.disabled=false; btn.textContent='\u25b6 \u7acb\u5373\u8fd0\u884c\u4e00\u8f6e';
      show(96,'\u23f3 \u4e91\u7aef\u5df2\u6267\u884c\u5b8c\u6210\uff0c\u770b\u677f\u90e8\u7f72\u8f83\u6162\uff1b\u8bf7 1~2 \u5206\u949f\u540e\u518d\u70b9\u300c\u5237\u65b0\u9875\u9762\u300d','#d29922');
      return;
    }
    show(94,'\u23f3 \u4e91\u7aef\u5df2\u5b8c\u6210\uff0c\u7b49\u5f85 GitHub Pages \u90e8\u7f72\u65b0\u770b\u677f\u2026','#58a6ff');
    fetch(location.pathname+'?t='+Date.now(),{cache:'no-store'}).then(function(r){ return r.text(); }).then(function(t){
      var m=t.match(/\u66f4\u65b0\u4e8e\s*([0-9]{4}-[0-9]{2}-[0-9]{2} [0-9]{2}:[0-9]{2}(?::[0-9]{2})?)/);
      if(m && m[1]!==TS){
        show(100,'\u2705 \u770b\u677f\u5df2\u66f4\u65b0\uff0c\u6b63\u5728\u5237\u65b0\u2026','#3ddc97');
        setTimeout(function(){ location.replace(location.pathname+'?t='+Date.now()); },800);
        return;
      }
      setTimeout(function(){ waitForPage(tries+1); },4000);
    }).catch(function(){ setTimeout(function(){ waitForPage(tries+1); },4000); });
  }
  function poll(startedAt, runId, tries){
    var p = runId ? gh('/actions/runs/'+runId) : gh('/actions/workflows/'+WF+'.yml/runs?event=workflow_dispatch&per_page=5');
    p.then(function(r){
      if(r.status===401||r.status===403) throw new Error('Token 无效或无 Actions 权限（HTTP '+r.status+'）');
      return r.json();
    }).then(function(j){
      var run=null;
      if(runId){ run=j; }
      else { var arr=(j&&j.workflow_runs)||[]; run=arr.find(function(x){ return x.created_at && Date.parse(x.created_at) >= startedAt-6000; }) || null; }
      if(!run){
        if(tries>12){ finish(false,'已触发但未查到运行记录，请稍后点刷新'); return; }
        show(8,'已触发，等待 GitHub 创建运行…');
        pollTimer=setTimeout(function(){ poll(startedAt, null, tries+1); }, 2500); return;
      }
      runId=run.id;
      if(run.status==='completed'){
        if(run.conclusion==='success') finish(true,'本轮巡检完成，正在更新看板…');
        else finish(false,'本轮结束但失败（'+run.conclusion+'），可重试');
        return;
      }
      if(run.status==='in_progress'){
        gh('/actions/runs/'+runId+'/jobs').then(function(r2){ return r2.json(); }).then(function(j2){
          var steps=[], cur='';
          ((j2&&j2.jobs)||[]).forEach(function(jb){ (jb.steps||[]).forEach(function(s){ steps.push(s); if(s.status==='in_progress') cur=s.name||''; }); });
          var total=steps.length, done=steps.filter(function(s){ return s.status==='completed'; }).length;
          var pct=total?Math.round(10+85*done/total):15;
          var txt='运行中：'+(cur||'准备步骤…')+(total?(' ('+done+'/'+total+')'):'');
          show(pct,txt);
          pollTimer=setTimeout(function(){ poll(startedAt, runId, tries+1); }, 2500);
        }).catch(function(){ pollTimer=setTimeout(function(){ poll(startedAt, runId, tries+1); }, 3000); });
      } else {
        show(5,'排队等待 runner…');
        pollTimer=setTimeout(function(){ poll(startedAt, runId, tries+1); }, 2500);
      }
    }).catch(function(e){
      if(e && /Token/.test(e.message)){ finish(false,e.message); return; }
      if(tries>25){ finish(false,'查询进度失败：'+e.message); return; }
      pollTimer=setTimeout(function(){ poll(startedAt, runId, tries+1); }, 3000);
    });
  }
  function pollWorker(runId, tries){
    if(!WORKER){ legacyStart(); return; }
    var url=WORKER+'/status?wf='+WF+(runId?('&run_id='+runId):'');
    fetch(url,{cache:'no-store'}).then(function(r){ return r.json(); }).then(function(j){
      if(!j || !j.ok) throw new Error((j&&j.error)||'查询失败');
      if(j.status==='completed'){
        if(j.conclusion==='success') finish(true,'本轮巡检完成，正在更新看板…');
        else finish(false,'本轮结束但失败（'+j.conclusion+'），可重试');
        return;
      }
      if(j.status){
        var pct=Math.max(8,Math.min(99,Number(j.percent)||10));
        var txt=j.step||'运行中…';
        if(j.steps_total) txt+=' ('+j.steps_done+'/'+j.steps_total+')';
        show(pct,txt,'#58a6ff');
        pollTimer=setTimeout(function(){ pollWorker(runId,tries+1); },2500);
      } else {
        if(tries>10){ finish(false,'已触发但未查到运行记录，请稍后刷新'); return; }
        show(8,'已触发，等待 GitHub 创建运行…');
        pollTimer=setTimeout(function(){ pollWorker(null,tries+1); },2000);
      }
    }).catch(function(e){
      if(tries>25){ finish(false,'查询进度失败：'+(e.message||e)); return; }
      pollTimer=setTimeout(function(){ pollWorker(runId,tries+1); },3000);
    });
  }
  function legacyStart(){
    busy=true;
    tok=getToken(); if(!tok) tok=askToken();
    if(!tok){ finish(false,'云端代理不可用且未填写 Token'); return; }
    btn.disabled=true; btn.textContent='\u23f3 触发中…';
    show(3,'正在触发云端巡检（直连 GitHub）…','#58a6ff');
    var t0=Date.now();
    gh('/actions/workflows/'+WF+'.yml/dispatches',{method:'POST',body:{ref:'main'}}).then(function(r){
      if(r.status===204){ show(8,'已触发，等待 GitHub 创建运行…'); poll(t0,null,0); return; }
      var msg='触发失败 HTTP '+r.status;
      if(r.status===401||r.status===403) msg='Token 无效或无权限（需要 Actions 读写权限）';
      else if(r.status===404) msg='Token 无本仓库权限或工作流不存在';
      finish(false,msg);
    }).catch(function(e){ finish(false,'网络请求失败：'+e.message); });
  }
  btn.addEventListener('click', function(){
    if(busy) return;
    busy=true; btn.disabled=true; btn.textContent='\u23f3 触发中…';
    show(3,'正在通过云端代理触发巡检（无需 Token）…','#58a6ff');
    if(!WORKER){ legacyStart(); return; }
    fetch(WORKER+'/run?wf='+WF,{method:'POST',cache:'no-store'}).then(function(r){ return r.json().then(function(j){ return {s:r.status,j:j}; }); }).then(function(x){
      if(!x.j || !x.j.ok) throw new Error((x.j&&x.j.error)||('HTTP '+x.s));
      show(8,'已触发，等待 GitHub 创建运行…');
      pollWorker(x.j.run_id||null,0);
    }).catch(function(e){
      // 代理不可用时回退到浏览器 PAT 直连
      busy=false; btn.disabled=false;
      legacyStart();
    });
  });
})();
"""

DEFAULT_WORKER_BASE = "https://crypto-radar-run.han416881-d29.workers.dev"


def worker_base(cfg=None):
    try:
        wb = ((cfg or {}).get("site") or {}).get("worker_base")
    except Exception:
        wb = None
    return str(wb or os.environ.get("CRYPTO_RADAR_WORKER") or DEFAULT_WORKER_BASE).rstrip("/")


def run_ui_html(wf, ts, cfg=None):
    js = RUN_UI_JS.replace('__WF__', wf).replace('__TS__', ts).replace('__WORKER__', worker_base(cfg))
    return ('<div class="btns">\n'
            '  <a class="btn" href="?t=1" onclick="this.href=location.pathname+\'?t=\'+Date.now()">🔄 刷新页面</a>\n'
            '  <button class="btn primary" id="runBtn" type="button">▶ 立即运行一轮</button>\n'
            '</div>\n'
            '<div class="hint" id="hint">点「立即运行一轮」直接触发云端巡检（无需 Token），下方实时显示进度；刷新=重载最新数据</div>\n'
            '<div class="prog" id="prog" style="display:none">\n'
            '  <div class="ptop"><span id="pstep">准备触发…</span><span id="ppct">0%</span></div>\n'
            '  <div class="pbar"><div class="pfill" id="pfill"></div></div>\n'
            '</div>\n'
            '<script>' + js + '</script>\n')


def now_cn():
    return datetime.now(cn)


# ----------------------------------------------------------------------------
# 第一阶段：统一信号卡 / 市场状态 / 信号分级 / 冷却去重 / 信号成绩单
# ----------------------------------------------------------------------------
P1_DEFAULTS = {
    "enabled": True,
    "cooldown_min": {"strong": 120, "alert": 30, "high_winrate": 60, "other": 30},
    "p1_min_confidence": 72,
    "p2_min_confidence": 55,
    "max_push_events": 6,
    "history_max": 300,
}


def phase1_cfg(cfg):
    d = json.loads(json.dumps(P1_DEFAULTS))
    u = (cfg or {}).get("phase1") or {}
    if isinstance(u, dict):
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                d[k].update(v)
            else:
                d[k] = v
    return d


# ----------------------------------------------------------------------------
# 第二阶段：多因子权重重构 / 加密衍生品拥挤度 / 因子 IC / 风险面板
# ----------------------------------------------------------------------------
P2_DEFAULTS = {
    "enabled": True,
    "factor_weights": {"trend": 25, "macd": 15, "rsi": 15, "boll": 15, "volume": 15, "funding": 15},
    "auto_weight": True,
    "ic_blend": 0.35,
    "min_ic_samples": 200,
    "ic_horizon_bars": 4,
    "max_weight_mult": 1.8,
    "report_max_age_days": 30,
}
FACTOR_KEYS = ("trend", "macd", "rsi", "boll", "volume", "funding")
FACTOR_NAMES = {"趋势": "trend", "MACD": "macd", "RSI": "rsi", "布林": "boll", "量能": "volume", "资金费率": "funding"}


def phase2_cfg(cfg):
    d = json.loads(json.dumps(P2_DEFAULTS))
    u = (cfg or {}).get("phase2") or {}
    if isinstance(u, dict):
        for k, v in u.items():
            if isinstance(v, dict) and isinstance(d.get(k), dict):
                d[k].update(v)
            else:
                d[k] = v
    return d


def factor_ic_file(market):
    return BASE / "reports" / ("crypto_factor_ic.json" if market == "crypto" else "cn_factor_ic.json")


def load_factor_ic(market):
    p = factor_ic_file(market)
    if not p.exists():
        return {}
    try:
        j = json.loads(p.read_text(encoding="utf-8"))
        return j if isinstance(j, dict) else {}
    except Exception:
        return {}


def save_factor_ic(market, data):
    p = factor_ic_file(market)
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _normalize_factor_weights(w):
    clean = {k: max(0.0, float((w or {}).get(k, P2_DEFAULTS["factor_weights"].get(k, 0)))) for k in FACTOR_KEYS}
    total = sum(clean.values()) or 1.0
    return {k: clean[k] / total * 100.0 for k in FACTOR_KEYS}


def _blend_factor_weights(base, suggested, blend):
    base = _normalize_factor_weights(base)
    suggested = _normalize_factor_weights(suggested)
    b = max(0.0, min(1.0, float(blend)))
    return _normalize_factor_weights({k: base[k] * (1 - b) + suggested[k] * b for k in FACTOR_KEYS})


def _ic_suggested_weights(base, ic_map, max_mult=1.8, min_mult=0.5):
    """按因子 IC 提议权重：只把有 IC 的因子基础权重总额重新分配，并限制单因子在 [0.5x, max_mult x] 基础权重内，避免小样本 IC 造成巨幅漂移。"""
    base = _normalize_factor_weights(base)
    pos = {k: max(0.0, float(ic_map.get(k, 0.0))) for k in FACTOR_KEYS if k in ic_map}
    if not pos or sum(pos.values()) <= 1e-9:
        return dict(base)
    base_sum = sum(base[k] for k in pos)
    pos_sum = sum(pos.values())
    raw = {k: base[k] for k in FACTOR_KEYS}
    for k in pos:
        raw[k] = base_sum * pos[k] / pos_sum
    # 以基础权重的倍数表示，迭代裁剪并重新分配，保持有 IC 因子的总额不变
    ratios = {k: (raw[k] / base[k] if base[k] > 0 else 1.0) for k in pos}
    for _ in range(6):
        for k in pos:
            ratios[k] = min(max(ratios[k], min_mult), max_mult)
        tot = sum(base[k] * ratios[k] for k in pos)
        if tot <= 1e-9:
            return dict(base)
        scale = base_sum / tot
        for k in pos:
            ratios[k] *= scale
    out = dict(base)
    for k in pos:
        out[k] = base[k] * ratios[k]
    return _normalize_factor_weights(out)


def active_factor_weights(market, cfg):
    """返回 (weights, meta)。默认用配置权重；若已有因子IC报告且启用自动调权，用 IC 建议权重按比例融合。"""
    p2 = phase2_cfg(cfg)
    base = _normalize_factor_weights(p2.get("factor_weights"))
    meta = {"source": "base", "ic": {}}
    if not p2.get("enabled", True) or not p2.get("auto_weight", True):
        return base, meta
    rep = load_factor_ic(market)
    ic_map = {}
    for k, v in (rep.get("factor_ic") or {}).items():
        if not isinstance(v, dict) or k not in FACTOR_KEYS:
            continue
        if float(v.get("samples") or 0) < float(p2.get("min_ic_samples", 200)):
            continue
        try:
            ic_map[k] = float(v["ic"])
        except Exception:
            continue
    if not ic_map:
        return base, meta
    pos = {k: max(0.0, ic) for k, ic in ic_map.items()}
    if sum(pos.values()) <= 1e-9:
        return base, {"source": "base(IC<=0)", "ic": ic_map, "ic_ts": rep.get("ts")}
    target = _ic_suggested_weights(base, pos, p2.get("max_weight_mult", 1.8))
    blend = float(p2.get("ic_blend", 0.35))
    weights = _blend_factor_weights(base, target, blend)
    return weights, {"source": "base+IC", "ic": ic_map, "ic_ts": rep.get("ts"), "suggested": target, "blend": blend}


def _spearman_ic(x, y):
    """Spearman 秩相关（不依赖 scipy），返回 (ic, n)。"""
    xs = pd.Series(list(x), dtype="float64")
    ys = pd.Series(list(y), dtype="float64")
    m = xs.notna() & ys.notna()
    xs, ys = xs[m], ys[m]
    n = int(len(xs))
    if n < 30 or xs.nunique() < 3 or ys.nunique() < 3:
        return 0.0, n
    corr = xs.rank().corr(ys.rank())
    return (0.0 if pd.isna(corr) else float(corr)), n


def _max_drawdown_r(rs):
    eq = peak = mdd = 0.0
    for x in rs:
        eq += float(x)
        peak = max(peak, eq)
        mdd = min(mdd, eq - peak)
    return mdd


def _clip100(x, lo=0.0, hi=100.0):
    return max(lo, min(hi, float(x)))


def _confidence(strength_score, alignment, regime_fit):
    """置信度 0~100：50% 分数强度 + 25% 多周期共振 + 25% 市场状态契合度。
    alignment 为 0~1，regime_fit 为 0~100。
    说明：第一阶段是规则化置信度，后续第二阶段会用历史胜率校准。"""
    return round(_clip100(0.50 * strength_score + 0.25 * float(alignment) * 100 + 0.25 * float(regime_fit)), 1)


def confidence_label(c):
    if c >= 75:
        return "高"
    if c >= 55:
        return "中"
    return "低"


def level_label(lv):
    return {"P1": "P1 强信号", "P2": "P2 预警/关注", "P3": "P3 观察"}.get(lv, lv)


def crypto_regime(analyses):
    """用 BTC（或第一个标的）判断加密大盘状态：risk_on / range / risk_off"""
    if not analyses:
        return {"code": "range", "label": "震荡/分化", "vol": "中", "btc_score": 50.0, "fit_long": 60, "fit_short": 60}
    btc = next((a for a in analyses if str(a.get("symbol", "")).startswith("BTC")), analyses[0])
    s4 = btc["timeframes"]["trend"]["score"]
    s1 = btc["timeframes"]["main"]["score"]
    atr_pct = btc["atr"] / btc["price"] * 100 if btc.get("price") else 0.0
    vol = "高" if atr_pct >= 2.0 else ("低" if atr_pct <= 0.6 else "中")
    if s4 >= 60 and s1 >= 55:
        code, label, fit_long, fit_short = "risk_on", "风险偏好上行", 100, 20
    elif s4 <= 40 and s1 <= 45:
        code, label, fit_long, fit_short = "risk_off", "风险偏好下行", 20, 100
    else:
        code, label, fit_long, fit_short = "range", "震荡/分化", 60, 60
    return {
        "code": code,
        "label": label,
        "vol": vol,
        "btc_score": btc["score"],
        "fit_long": fit_long,
        "fit_short": fit_short,
    }


def apply_crypto_phase1(analyses, cfg):
    """给每个加密分析结果挂上：置信度、P1/P2/P3、市场状态、理由/风险、失效条件。"""
    if not analyses:
        return {}
    p1 = phase1_cfg(cfg)
    th = cfg["thresholds"]
    weights = cfg.get("weights", {"trend": 0.35, "main": 0.40, "entry": 0.25})
    regime = crypto_regime(analyses)
    for a in analyses:
        score = a["score"]
        label = a["label"]
        if score >= th["bull"]:
            direction = 1
        elif score <= th["bear"]:
            direction = -1
        else:
            direction = 0
        align = 0.0
        if direction:
            for k, w in weights.items():
                s = a["timeframes"][k]["score"]
                if (direction > 0 and s >= 50) or (direction < 0 and s <= 50):
                    align += float(w)
        else:
            align = 0.5
        strength = 50 + abs(score - 50) * 1.5 if direction else 50
        fit = regime["fit_long"] if direction > 0 else (regime["fit_short"] if direction < 0 else 50)
        conf = _confidence(strength, align, fit)
        cm = crowding_metrics(a.get("derivatives"), a.get("chg24h", 0.0))
        # 第二阶段：衍生品拥挤度修正置信度（拥挤方向追单降权，反向拥挤小幅加分）
        if direction > 0:
            if cm["score"] >= 68:
                conf = round(_clip100(conf - 5), 1)
            elif cm["score"] <= 32:
                conf = round(_clip100(conf + 3), 1)
        elif direction < 0:
            if cm["score"] <= 32:
                conf = round(_clip100(conf - 5), 1)
            elif cm["score"] >= 68:
                conf = round(_clip100(conf + 3), 1)
        a["crowding"] = cm
        # 微观结构修正（P1-⑥）：盘口失衡 + 主动买盘 + 大单流，最多 ±4 分置信度；跨所基差偏离仅提示风险
        micro = a.get("microstructure") or {}
        micro_bias = 0.0
        micro_text = ""
        if micro.get("available"):
            try:
                ob = float(micro.get("orderbook_imbalance", 0.0) or 0.0)
                tk = (float(micro.get("taker_buy_ratio", 0.5) or 0.5) - 0.5) * 2.0
                lg = float(micro.get("large_trade_imbalance", 0.0) or 0.0)
                micro_bias = max(-1.0, min(1.0, 0.5 * ob + 0.3 * tk + 0.2 * lg))
                micro_text = (f"微观结构：盘口失衡 {ob:+.2f}｜主动买盘 {float(micro.get('taker_buy_ratio', 0.5))*100:.0f}%"
                              f"｜大单流 {lg:+.2f}｜跨所基差 {float(micro.get('cross_basis_pct', 0.0)):+.3f}%")
                if direction > 0:
                    conf = round(_clip100(conf + micro_bias * 4.0), 1)
                elif direction < 0:
                    conf = round(_clip100(conf - micro_bias * 4.0), 1)
            except Exception:
                micro_bias = 0.0
        # 第三阶段：LightGBM 概率修正置信度（只做小幅调整，方向冲突时降权）
        ml = a.get("ml") or {}
        if ml.get("active") and ml.get("applied"):
            mp = float(ml.get("prob", 0.5))
            if direction > 0:
                conf = round(_clip100(conf + (mp - 0.5) * 24.0), 1)
                if mp < 0.45:
                    risks_ml = f"LightGBM 上涨概率仅 {mp*100:.0f}%（与规则方向冲突）"
                    conf = round(_clip100(conf - 4), 1)
                else:
                    risks_ml = ""
            elif direction < 0:
                conf = round(_clip100(conf + (0.5 - mp) * 24.0), 1)
                if mp > 0.55:
                    risks_ml = f"LightGBM 上涨概率 {mp*100:.0f}%（与做空方向冲突）"
                    conf = round(_clip100(conf - 4), 1)
                else:
                    risks_ml = ""
            else:
                risks_ml = ""
        else:
            risks_ml = ""
        tf = a["timeframes"]["main"]
        parts = tf["parts"]
        reasons = [f"{p['name']}：{p['note']}" for p in sorted(parts, key=lambda p: -(p["pts"] / max(p["max"], 1)))[:3]]
        if ml.get("active") and ml.get("applied"):
            reasons.insert(0, f"LightGBM 校准胜率 {float(ml.get('prob', 0.5))*100:.0f}% / 预期净收益 {float(ml.get('expected_return_pct', 0) or 0):+.2f}%")
        risks = []
        if micro_text:
            reasons.insert(0, micro_text)
            if direction > 0 and micro_bias < -0.35:
                risks.append(f"盘口/主动卖盘偏空（微观结构 {micro_bias:+.2f}），追多需谨慎")
            elif direction < 0 and micro_bias > 0.35:
                risks.append(f"盘口/主动买盘偏多（微观结构 {micro_bias:+.2f}），追空需谨慎")
            cb = float(micro.get("cross_basis_pct", 0.0) or 0.0)
            if abs(cb) >= 0.35:
                risks.append(f"跨所基差偏离 {cb:+.3f}%，留意套利/流动性与交易所价差")
        if risks_ml:
            risks.append(risks_ml)
        if direction > 0 and a["rsi"] >= 75:
            risks.append(f"RSI {a['rsi']:.0f} 超买")
        if direction < 0 and a["rsi"] <= 25:
            risks.append(f"RSI {a['rsi']:.0f} 超卖")
        if a.get("funding"):
            fr = a["funding"]["rate"]
            if direction > 0 and fr >= 0.0005:
                risks.append("资金费率偏高，多头拥挤")
            if direction < 0 and fr <= -0.0005:
                risks.append("资金费率深负，空头拥挤")
        if direction > 0 and cm["score"] >= 68:
            risks.append(f"{cm['label']}（拥挤度 {cm['score']:.0f}）：追多性价比低")
        if direction < 0 and cm["score"] <= 32:
            risks.append(f"{cm['label']}（拥挤度 {cm['score']:.0f}）：警惕逼空反弹")
        if direction and fit <= 30:
            risks.append(f"与大盘状态冲突（{regime['label']}）")
        if regime.get("vol") == "高":
            risks.append("波动率偏高")
        if not risks:
            risks.append("暂无极端风险因子")

        lv = "P3"
        if direction and conf >= p1["p1_min_confidence"] and label in ("强烈看多", "强烈看空") and fit >= 50:
            lv = "P1"
        elif direction and (conf >= p1["p2_min_confidence"] or label in ("强烈看多", "强烈看空")):
            lv = "P2"

        # P0-② ML 否决权：规则方向给出交易信号，但模型校准胜率明显低于阈值 → 降级观察并禁止推送
        ml_veto = None
        mcfg = cfg.get("ml") if isinstance(cfg.get("ml"), dict) else {}
        if direction != 0 and ml.get("active") and ml.get("applied") and bool(mcfg.get("veto_enabled", True)):
            try:
                p_up = float(ml.get("expected_win_prob", ml.get("prob", 0.5)))
                ml_win = p_up if direction > 0 else (1.0 - p_up)
                veto_thr = float(mcfg.get("veto_win_prob", 0.45))
                if ml_win < veto_thr:
                    ml_veto = {"win_prob": round(ml_win, 4), "threshold": veto_thr, "rule_direction": direction}
                    risks.insert(0, f"ML否决：模型胜率 {ml_win*100:.0f}% < 阈值 {veto_thr*100:.0f}%，规则{'做多' if direction > 0 else '做空'}降级为观察（不推送）")
                    lv = "P3"
                    direction = 0
            except Exception:
                ml_veto = None
        a["ml_veto"] = ml_veto

        # 阶段4：统一策略指导卡（ATR 动态止损、波动率×置信度×状态仓位、期望R/收益、失效条件）
        import radar_alpha
        rg_code = regime.get("code", "range")
        rg_mult = 1.0 if rg_code == "risk_on" else (0.75 if rg_code == "range" else 0.5)
        base_win = None
        win_src = "规则置信度估算"
        if ml.get("active") and ml.get("applied"):
            try:
                p_up = float(ml.get("expected_win_prob", ml.get("prob", 0.5)))
                base_win = p_up if direction >= 0 else (1.0 - p_up)
                win_src = "ML校准(可多空转换)"
            except Exception:
                base_win = None
        if base_win is None:
            base_win = radar_alpha.confidence_to_win_prob(conf)
        old_plan = a.get("plan") or {}
        new_plan = radar_alpha.build_strategy_card(
            "crypto", a["price"], a.get("atr", 0), direction,
            confidence=conf, win_prob=base_win, regime_mult=rg_mult,
            cost_pct=float((cfg.get("backtest") or {}).get("fee_pct", 0.1)) * 2.0,
            support=a.get("support"), resistance=a.get("resistance"),
            structure_note=str(regime.get("label", "")), horizon="4小时~2个交易日",
            score=score, prob=ml.get("prob") if ml.get("active") and ml.get("applied") else None,
            confidence_label=confidence_label(conf),
            extra_risks=[f"市场状态：{regime.get('label', '-')}（仓位系数{rg_mult:.2f}）"],
            symbol=a.get("symbol", ""),
            risk=cfg.get("risk"),
        )
        new_plan["regime"] = regime.get("label", "")
        new_plan["regime_code"] = rg_code
        new_plan["win_prob_source"] = win_src
        new_plan["ml_expected_return_pct"] = ml.get("expected_return_pct") if ml.get("active") and ml.get("applied") else None
        new_plan["model_family"] = ml.get("model_family") if ml.get("active") and ml.get("applied") else None
        new_plan["position"] = f"{float(new_plan.get('position_pct', 0)):.1f}%" if direction else "0（观望）"
        if direction == 0 and old_plan.get("note"):
            new_plan["note"] = old_plan.get("note", "")
        if direction != 0:
            ema20 = _finite(tf["df"].iloc[-1].get("ema20"), a["price"])
            if direction > 0:
                new_plan["invalidation"] = f"1h 收盘跌破止损 {fmt_price(new_plan['stop'])}，或跌破 EMA20（约 {fmt_price(ema20)}）"
            else:
                new_plan["invalidation"] = f"1h 收盘突破止损 {fmt_price(new_plan['stop'])}，或收复 EMA20（约 {fmt_price(ema20)}）"
        a["plan"] = new_plan
        a.update(
            {
                "direction_code": direction,
                "confidence": conf,
                "confidence_label": confidence_label(conf),
                "level": lv,
                "level_label": level_label(lv),
                "ml_veto": ml_veto,
                "regime": regime,
                "reasons": reasons,
                "risks": risks,
                "invalidation": new_plan.get("invalidation", ""),
                "horizon": "4小时~2个交易日",
                "expected_win_prob": base_win,
                "win_prob_source": win_src,
                "expected_return_pct": new_plan.get("expected_return_pct"),
            }
        )
    return regime


# ---------------------------- 信号成绩单 ----------------------------
HORIZONS = {
    "crypto": [("1h", 1), ("4h", 4), ("1d", 24)],
    "cn": [("1d", 24), ("3d", 72), ("5d", 120)],
}


def signal_history_file(market):
    return BASE / "reports" / ("crypto_signals.json" if market == "crypto" else "cn_signals.json")


def load_signal_history(path):
    p = Path(path)
    if p.exists():
        try:
            j = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(j, dict) and isinstance(j.get("signals"), list):
                return j
        except Exception:
            pass
    return {"signals": []}


def save_signal_history(path, hist):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(hist, ensure_ascii=False, indent=2), encoding="utf-8")


def record_signal(hist, market, symbol, name, direction, price, score, level, confidence, tags, ts=None, secid=None,
                  dedupe_min=10, max_records=300, extra=None):
    """记录一条提醒信号；同标的短时间重复只记一次，避免成绩单被刷屏污染。"""
    now_dt = ts or now_cn()
    try:
        entry = float(price)
    except Exception:
        return False
    if entry <= 0:
        return False
    for old in reversed(hist.get("signals", [])[-30:]):
        if old.get("market") == market and old.get("symbol") == symbol:
            try:
                ot = datetime.fromisoformat(old["ts"])
                if ot.tzinfo is None:
                    ot = ot.replace(tzinfo=cn)
                if abs((now_dt - ot).total_seconds()) < dedupe_min * 60:
                    return False
            except Exception:
                pass
    checks = {label: {"hours": hours, "ret": None, "done": False} for label, hours in HORIZONS.get(market, [])}
    rec = {
        "id": f"{market}-{now_dt.strftime('%Y%m%d%H%M%S')}-{symbol}",
        "market": market,
        "ts": now_dt.isoformat(),
        "symbol": symbol,
        "name": name or symbol,
        "secid": secid,
        "direction": int(direction),
        "direction_label": "做多/看多" if int(direction) >= 0 else "做空/看空",
        "price": round(entry, 8),
        "score": round(float(score), 1),
        "level": level,
        "confidence": round(float(confidence), 1),
        "tags": list(tags or []),
        "checks": checks,
    }
    if extra:
        rec.update(extra)
    hist.setdefault("signals", []).append(rec)
    if len(hist["signals"]) > max_records:
        hist["signals"] = hist["signals"][-max_records:]
    return True


def update_signal_history(hist, market, price_map, now=None, max_records=300):
    """用当前价格给已到期检查点评分：做多按涨幅、看空按跌幅，返回是否有更新。"""
    now_dt = now or now_cn()
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=cn)
    changed = False
    for s in hist.get("signals", []):
        if s.get("market") != market:
            continue
        px = (price_map or {}).get(s.get("symbol"))
        if not px or not s.get("price"):
            continue
        try:
            entry = float(s["price"])
            px = float(px)
        except Exception:
            continue
        if entry <= 0 or px <= 0:
            continue
        checks = s.get("checks") or {}
        for label, cp in checks.items():
            if cp.get("done"):
                continue
            try:
                ts = datetime.fromisoformat(s.get("ts", ""))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=cn)
            except Exception:
                continue
            if (now_dt - ts).total_seconds() / 3600.0 < float(cp.get("hours", 0) or 0):
                continue
            d = int(s.get("direction", 1))
            ret = (px / entry - 1) * 100 if d >= 0 else (entry / px - 1) * 100
            cp["ret"] = round(ret, 2)
            cp["done"] = True
            cp["evaluated_at"] = now_dt.isoformat()
            changed = True
    if len(hist.get("signals", [])) > max_records:
        hist["signals"] = hist["signals"][-max_records:]
        changed = True
    return changed


def summarize_signal_history(hist, market):
    sigs = [s for s in hist.get("signals", []) if s.get("market") == market]
    out = {"total": len(sigs), "horizons": {}, "levels": {}, "recent": list(reversed(sigs[-8:]))}
    labels = [label for label, _ in HORIZONS.get(market, [])]
    for label in labels:
        rets = []
        for s in sigs:
            cp = (s.get("checks") or {}).get(label) or {}
            if cp.get("done") and cp.get("ret") is not None:
                rets.append(float(cp["ret"]))
        wins = sum(1 for r in rets if r > 0)
        out["horizons"][label] = {
            "n": len(rets),
            "wins": wins,
            "winrate": round(wins / len(rets) * 100, 1) if rets else None,
            "avg_ret": round(sum(rets) / len(rets), 2) if rets else None,
        }
    for lv in ("P1", "P2", "P3"):
        cnt = sum(1 for s in sigs if s.get("level") == lv)
        if cnt:
            out["levels"][lv] = {"total": cnt}
    return out


def render_signal_summary_md(summary, title="信号成绩单"):
    lines = [f"### {title}", "", f"- 累计记录：{summary.get('total', 0)} 条"]
    for label, st in (summary.get("horizons") or {}).items():
        if st.get("n"):
            lines.append(f"- {label}：已评估 {st['n']} 条，胜率 {st['winrate']:.1f}%，平均方向收益 {st['avg_ret']:+.2f}%")
        else:
            lines.append(f"- {label}：暂无到期样本")
    if summary.get("total"):
        lines.append("- 说明：以信号记录时现价为基准；做多按涨幅、看空按跌幅计算方向收益；仅用于检验规则，不代表未来表现。")
    return "\n".join(lines)


def signal_summary_html(summary, title="📋 信号成绩单"):
    from html import escape

    rows = []
    for label, st in (summary.get("horizons") or {}).items():
        if st.get("n"):
            txt = f"{label} 胜率 {st['winrate']:.0f}% · {st['n']}条 · 均值 {st['avg_ret']:+.2f}%"
        else:
            txt = f"{label} 暂无到期样本"
        rows.append(f'<div class="sm2">{escape(txt)}</div>')
    return (
        f'<div class="panel"><h2>{escape(title)}</h2>'
        f'<div class="sm2">累计记录 {summary.get("total", 0)} 条（P1/P2 提醒自动追踪，后续会按到期时间更新）</div>'
        + "".join(rows)
        + "</div>"
    )


def cw(s):
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in str(s))


def pad(s, width, align="left"):
    s = str(s)
    space = width - cw(s)
    if space <= 0:
        return s
    if align == "right":
        return " " * space + s
    if align == "center":
        return " " * (space // 2) + s + " " * (space - space // 2)
    return s + " " * space


def load_env_file():
    """把项目目录 .env 里的 KEY=VALUE 读进环境变量（不覆盖已有值）"""
    p = BASE / ".env"
    if not p.exists():
        return
    for line in p.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def load_cfg(path=None):
    load_env_file()
    p = Path(path) if path else BASE / "config.json"
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


# ----------------------------------------------------------------------------
# 行情数据 (ccxt)
# ----------------------------------------------------------------------------
def _ssl_verify():
    """requests 用：显式指定 CA 证书（cron 最小环境里没有 REQUESTS_CA_BUNDLE，需自己兜底）"""
    ca = os.environ.get("CRYPTO_RADAR_CA", "").strip() or os.environ.get("REQUESTS_CA_BUNDLE", "").strip()
    if not ca and os.path.exists("/etc/ssl/certs/ca-certificates.crt"):
        ca = "/etc/ssl/certs/ca-certificates.crt"
    return ca or True


class MarketData:
    def __init__(self, cfg):
        import ccxt  # 延迟导入，避免没装依赖时连 --help 都报错

        self.cfg = cfg
        self.exchanges = []
        # 部分云主机走 HTTPS 出口代理（带自签 CA），ccxt 默认用自带证书会校验失败；优先用系统 CA
        ca = os.environ.get("CRYPTO_RADAR_CA", "").strip()
        if not ca and os.path.exists("/etc/ssl/certs/ca-certificates.crt"):
            ca = "/etc/ssl/certs/ca-certificates.crt"
        opts = {"enableRateLimit": True, "timeout": cfg.get("timeout_ms", 20000)}
        if ca:
            opts["verify"] = ca
        for exid in cfg.get("exchanges", ["gate", "htx"]):
            try:
                ex = getattr(ccxt, exid)(opts)
                self.exchanges.append([exid, ex])
            except Exception as e:  # pragma: no cover
                print(f"[warn] 交易所 {exid} 初始化失败: {e}", file=sys.stderr)

    def _rest_ohlcv(self, symbol, tf, limit=300):
        """Gate.io 公共 REST 直连（requests，自动沿用系统 CA；比 ccxt 首次冷启动快）"""
        import requests

        pair = symbol.replace("/", "_").upper()
        r = requests.get(
            "https://api.gateio.ws/api/v4/spot/candlesticks",
            params={"currency_pair": pair, "interval": tf, "limit": int(limit)},
            timeout=20,
            verify=_ssl_verify(),
        )
        r.raise_for_status()
        raw = r.json()
        if not isinstance(raw, list) or len(raw) < 60:
            raise RuntimeError(f"gate-rest 数据不足({len(raw) if isinstance(raw, list) else type(raw).__name__})")
        rows = []
        for it in raw:
            try:
                # [t(秒), quote_vol, close, high, low, open, base_vol, ...]
                rows.append((int(it[0]) * 1000, float(it[5]), float(it[3]), float(it[4]), float(it[2]), float(it[6])))
            except Exception:
                continue
        if len(rows) < 60:
            raise RuntimeError("gate-rest 解析后数据不足")
        df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
        df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert(cn)
        return df

    def _rest_funding(self, symbol):
        import requests

        contract = symbol.replace("/", "_").upper()
        r = requests.get(
            "https://api.gateio.ws/api/v4/futures/usdt/tickers",
            params={"contract": contract},
            timeout=15,
            verify=_ssl_verify(),
        )
        r.raise_for_status()
        j = r.json()
        if isinstance(j, list) and j:
            fr = j[0].get("funding_rate")
            if fr not in (None, ""):
                return {"rate": float(fr), "exchange": "gate-rest"}
        return None

    def derivatives(self, symbol):
        """Gate 永续衍生品数据：资金费率 / 标记价与基差 / 持仓量变化 / 多空账户比 / 强平。
        失败时降级为仅资金费率或 None，不影响主流程。"""
        import requests

        contract = symbol.replace("/", "_").upper()
        out = {"exchange": "gate-rest", "funding_rate": None, "mark_price": None, "index_price": None,
               "basis_rate": None, "open_interest_usd": None, "oi_change_pct": None,
               "long_short_ratio": None, "top_long_short_ratio": None,
               "long_liq_usd": None, "short_liq_usd": None}
        try:
            r = requests.get(
                "https://api.gateio.ws/api/v4/futures/usdt/tickers",
                params={"contract": contract}, timeout=15, verify=_ssl_verify(),
            )
            r.raise_for_status()
            j = r.json()
            row = j[0] if isinstance(j, list) and j else (j if isinstance(j, dict) else {})
            fr = row.get("funding_rate")
            if fr not in (None, ""):
                out["funding_rate"] = float(fr)
            mark = row.get("mark_price")
            index = row.get("index_price")
            if mark not in (None, ""):
                out["mark_price"] = float(mark)
            if index not in (None, "") and float(index) > 0:
                out["index_price"] = float(index)
                if out["mark_price"] is not None:
                    out["basis_rate"] = (out["mark_price"] - out["index_price"]) / out["index_price"] * 100.0
        except Exception:
            pass
        try:
            r = requests.get(
                "https://api.gateio.ws/api/v4/futures/usdt/contract_stats",
                params={"contract": contract, "interval": "1h", "limit": 25},
                timeout=15, verify=_ssl_verify(),
            )
            r.raise_for_status()
            rows = r.json()
            if isinstance(rows, list) and rows:
                rows = sorted(rows, key=lambda x: x.get("time", 0))
                last = rows[-1]
                first = rows[0]
                oi = last.get("open_interest_usd")
                oi0 = first.get("open_interest_usd")
                if oi not in (None, ""):
                    out["open_interest_usd"] = float(oi)
                    if oi0 not in (None, "") and float(oi0) > 0:
                        out["oi_change_pct"] = (float(oi) / float(oi0) - 1.0) * 100.0
                lsr = last.get("lsr_account")
                if lsr not in (None, ""):
                    out["long_short_ratio"] = float(lsr)
                tlsr = last.get("top_lsr_account")
                if tlsr not in (None, ""):
                    out["top_long_short_ratio"] = float(tlsr)
                lq, sq = last.get("long_liq_usd"), last.get("short_liq_usd")
                if lq not in (None, ""):
                    out["long_liq_usd"] = float(lq)
                if sq not in (None, ""):
                    out["short_liq_usd"] = float(sq)
        except Exception:
            pass
        if out["funding_rate"] is None and out["mark_price"] is None and out["open_interest_usd"] is None:
            fr = self.funding(symbol)
            if fr:
                out["funding_rate"] = float(fr.get("rate"))
                out["exchange"] = fr.get("exchange", "gate-rest")
            else:
                return None
        return out

    def ohlcv(self, symbol, tf, limit=300):
        """返回 (df, exchange_id)，按 exchanges 顺序自动容错，成功的源会被提到最前"""
        import ccxt  # noqa: F401

        last_err = None
        # 0) 配置了优先 REST 时先走 Gate.io REST（本地/云主机都一样快，且不受 ccxt 证书配置影响）
        if self.cfg.get("prefer_gate_rest", True):
            try:
                return self._rest_ohlcv(symbol, tf, limit), "gate-rest"
            except Exception as e:
                last_err = e
        for item in list(self.exchanges):
            exid, ex = item
            try:
                raw = ex.fetch_ohlcv(symbol, tf, limit=limit)
                if not raw or len(raw) < 60:
                    raise RuntimeError(f"数据不足({0 if not raw else len(raw)}根)")
                df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
                df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert(cn)
                for c in ("open", "high", "low", "close", "volume"):
                    df[c] = pd.to_numeric(df[c], errors="coerce")
                df = df.dropna(subset=["close"]).reset_index(drop=True)
                # 把可用源提到第一位，后续少踩坑
                if self.exchanges and self.exchanges[0][0] != exid:
                    self.exchanges.remove(item)
                    self.exchanges.insert(0, item)
                return df, exid
            except Exception as e:  # 换下一个源
                last_err = e
                continue
        # 1) 最后兜底：Gate REST
        try:
            return self._rest_ohlcv(symbol, tf, limit), "gate-rest"
        except Exception as e:
            last_err = e
        raise RuntimeError(f"{symbol} {tf} 行情获取失败: {last_err}")

    def ohlcv_history(self, symbol, tf="1h", limit=4000):
        """Gate REST 分页抓长历史（训练用，单页 1000 根）；失败降级为单页 ohlcv。"""
        import time
        import requests

        pair = symbol.replace("/", "_").upper()
        rows = {}
        to = None
        try:
            while len(rows) < int(limit):
                params = {"currency_pair": pair, "interval": tf, "limit": min(1000, int(limit))}
                if to is not None:
                    params["to"] = to
                r = requests.get(
                    "https://api.gateio.ws/api/v4/spot/candlesticks",
                    params=params,
                    timeout=25,
                    verify=_ssl_verify(),
                )
                r.raise_for_status()
                raw = r.json()
                if not isinstance(raw, list) or not raw:
                    break
                for it in raw:
                    try:
                        ts = int(it[0]) * 1000
                        rows[ts] = (ts, float(it[5]), float(it[3]), float(it[4]), float(it[2]), float(it[6]))
                    except Exception:
                        continue
                oldest = min(int(x[0]) for x in raw)
                if to is not None and oldest >= to:
                    break
                to = oldest - 1
                if len(raw) < 60:
                    break
                time.sleep(0.2)
            if len(rows) >= 60:
                df = pd.DataFrame(sorted(rows.values()), columns=["ts", "open", "high", "low", "close", "volume"])
                df = df.sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
                df["dt"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.tz_convert(cn)
                return df
        except Exception as e:
            print(f"[warn] {symbol} 长历史分页失败，降级单页: {e}", file=sys.stderr)
        df, _ = self.ohlcv(symbol, tf, min(int(limit), 1000))
        return df

    def funding(self, symbol):
        """取永续资金费率，失败返回 None"""
        if not self.cfg.get("use_funding", True):
            return None
        if self.cfg.get("prefer_gate_rest", True):
            try:
                fr = self._rest_funding(symbol)
                if fr:
                    return fr
            except Exception:
                pass
        for item in list(self.exchanges):
            exid, ex = item
            if exid not in ("gate", "gateeu", "binance", "bybit", "okx", "htx"):
                continue
            try:
                fr = ex.fetch_funding_rate(symbol + ":USDT")
                rate = fr.get("fundingRate")
                if rate is None:
                    continue
                return {"rate": float(rate), "exchange": exid}
            except Exception:
                try:
                    fr = ex.fetch_funding_rate(symbol)
                    rate = fr.get("fundingRate")
                    if rate is not None:
                        return {"rate": float(rate), "exchange": exid}
                except Exception:
                    continue
        try:
            return self._rest_funding(symbol)
        except Exception:
            return None


# ----------------------------------------------------------------------------
# 指标与打分
# ----------------------------------------------------------------------------
def add_indicators(df):
    df = df.copy()
    c, h, l, v = df["close"], df["high"], df["low"], df["volume"]
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_sig"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_sig"]
    df["macd_hist_prev"] = df["macd_hist"].shift(1)

    delta = c.diff()
    gain = delta.clip(lower=0)
    loss = (-delta).clip(lower=0)
    ag = gain.ewm(alpha=1 / 14, adjust=False).mean()
    al = loss.ewm(alpha=1 / 14, adjust=False).mean()
    rs = ag / al.replace(0, np.nan)
    df["rsi"] = (100 - 100 / (1 + rs)).fillna(50)

    pc = c.shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.ewm(alpha=1 / 14, adjust=False).mean()

    ma20 = c.rolling(20).mean()
    std20 = c.rolling(20).std()
    df["bb_up"] = ma20 + 2 * std20
    df["bb_lo"] = ma20 - 2 * std20
    df["bb_mid"] = ma20
    df["bb_pct"] = ((c - df["bb_lo"]) / (df["bb_up"] - df["bb_lo"]).replace(0, np.nan)).clip(-0.5, 1.5)

    df["vol_ma"] = v.rolling(20).mean()
    df["vol_ratio"] = (v / df["vol_ma"].replace(0, np.nan)).fillna(1.0)
    df["ema20_slope"] = (df["ema20"] - df["ema20"].shift(3)) / df["ema20"].shift(3) * 100
    df["prev_close"] = c.shift(1)
    return df


def _finite(x, default=0.0):
    try:
        x = float(x)
        if np.isnan(x) or np.isinf(x):
            return default
        return x
    except Exception:
        return default


def funding_pts(fr):
    """资金费率 → 多头分 (反向情绪: 费率过高=多头拥挤扣分, 为负=空头拥挤加分)"""
    if fr is None:
        return 10.0, "资金费率无数据，按中性计"
    if fr >= 0.0005:
        return 3.0, "资金费率偏高，多头拥挤"
    if fr >= 0.0002:
        return 7.0, "资金费率偏多"
    if fr > -0.0001:
        return 10.0, "资金费率中性"
    if fr > -0.0005:
        return 13.0, "资金费率为负，空头略拥挤"
    return 15.0, "资金费率深负，空头拥挤"


def crowding_metrics(deriv, chg24h=0.0):
    """衍生品拥挤度 0~100：越高=多头越拥挤，越低=空头越拥挤。
    综合资金费率、基差、多空账户比、持仓量变化×价格方向。"""
    if not deriv:
        return {"score": 50.0, "label": "中性", "note": "衍生品数据不足"}
    fr = _finite(deriv.get("funding_rate"), 0.0)
    basis = _finite(deriv.get("basis_rate"), 0.0)
    lsr = _finite(deriv.get("long_short_ratio"), 1.0)
    oi = _finite(deriv.get("oi_change_pct"), 0.0)
    score = 50.0
    score += _clip100(fr / 0.0005, -1.5, 1.5) * 22
    score += _clip100(basis / 0.10, -1.5, 1.5) * 16
    score += _clip100((lsr - 1.0) / 0.6, -1.5, 1.5) * 18
    score += _clip100(oi / 12.0, -1.5, 1.5) * 12 * (1 if chg24h >= 0 else -1)
    score = round(_clip100(score), 1)
    if score >= 68:
        label, note = "多头拥挤", "资金费率/基差/杠杆共振偏热，追多性价比下降"
    elif score <= 32:
        label, note = "空头拥挤", "空头/逆势仓位拥挤，警惕逼空反弹"
    else:
        label, note = "中性", "衍生品拥挤度正常"
    return {"score": score, "label": label, "note": note}


def score_row(r, funding=None, factor_weights=None, return_factors=False):
    """对单根 K 线所处状态打分 (0~100)。返回 score, parts(list of dict)。
    第二阶段：可传入 factor_weights（6 因子权重，合计归一化到 100）替代原固定满分权重；
    默认权重（25/15/15/15/15/15）与第一阶段完全等价。"""
    c = _finite(r.get("close"))
    prev_c = _finite(r.get("prev_close"), c)
    ema20 = _finite(r.get("ema20"), c)
    ema50 = _finite(r.get("ema50"), c)
    slope = _finite(r.get("ema20_slope"))
    hist = _finite(r.get("macd_hist"))
    hist_prev = _finite(r.get("macd_hist_prev"))
    rsi = _finite(r.get("rsi"), 50)
    pct = _finite(r.get("bb_pct"), 0.5)
    vr = _finite(r.get("vol_ratio"), 1.0)

    parts = []

    # 1. 趋势 (25)
    t1 = 8.0 if c > ema20 else 0.0
    t2 = 10.0 if ema20 > ema50 else 0.0
    t3 = 7.0 if slope > 0 else 0.0
    trend = t1 + t2 + t3
    if trend >= 20:
        tnote = "多头排列，EMA20 上行"
    elif trend >= 12:
        tnote = "趋势偏多"
    elif trend >= 6:
        tnote = "趋势走弱/震荡"
    else:
        tnote = "空头排列"
    parts.append({"name": "趋势", "pts": trend, "max": 25, "note": tnote})

    # 2. MACD (15)
    m1 = 8.0 if hist > 0 else 0.0
    m2 = 7.0 if hist > hist_prev else 0.0
    macd_pts = m1 + m2
    mnote = ("MACD 红柱" if hist > 0 else "MACD 绿柱/零轴下") + ("，动能增强" if hist > hist_prev else "，动能减弱")
    parts.append({"name": "MACD", "pts": macd_pts, "max": 15, "note": mnote})

    # 3. RSI (15)
    if rsi >= 75:
        rsi_pts, rnote = 6.0, f"RSI {rsi:.0f} 超买区，追多需谨慎"
    elif rsi >= 55:
        rsi_pts, rnote = 15.0, f"RSI {rsi:.0f} 强势区"
    elif rsi >= 45:
        rsi_pts, rnote = 9.0, f"RSI {rsi:.0f} 中性"
    elif rsi >= 30:
        rsi_pts, rnote = 4.0, f"RSI {rsi:.0f} 偏弱"
    else:
        rsi_pts, rnote = 8.0, f"RSI {rsi:.0f} 超卖，或有反弹"
    parts.append({"name": "RSI", "pts": rsi_pts, "max": 15, "note": rnote})

    # 4. 布林位置 (15)
    if pct > 0.8:
        boll_pts, bnote = 7.0, "贴近上轨，短线偏热"
    elif pct > 0.5:
        boll_pts, bnote = 15.0, "运行于中轨上方"
    elif pct > 0.3:
        boll_pts, bnote = 9.0, "中轨下方，偏弱"
    elif pct > 0.1:
        boll_pts, bnote = 5.0, "接近下轨，弱势"
    else:
        boll_pts, bnote = 8.0, "触及下轨，超卖区"
    parts.append({"name": "布林", "pts": boll_pts, "max": 15, "note": bnote})

    # 5. 量能 (15)
    up = c >= prev_c
    if up:
        if vr >= 1.5:
            vol_pts, vnote = 15.0, f"放量上涨(量比 {vr:.1f})"
        elif vr >= 1.0:
            vol_pts, vnote = 12.0, "温和放量上涨"
        else:
            vol_pts, vnote = 8.0, "缩量上涨"
    else:
        if vr >= 1.5:
            vol_pts, vnote = 2.0, f"放量下跌(量比 {vr:.1f})，小心"
        elif vr >= 1.0:
            vol_pts, vnote = 6.0, "下跌"
        else:
            vol_pts, vnote = 9.0, "缩量回调"
    parts.append({"name": "量能", "pts": vol_pts, "max": 15, "note": vnote})

    # 6. 资金费率 (15)
    fpts, fnote = funding_pts(funding)
    parts.append({"name": "资金费率", "pts": fpts, "max": 15, "note": fnote})

    factors = {FACTOR_NAMES[p["name"]]: round(p["pts"] / max(p["max"], 1) * 100, 1) for p in parts}
    if factor_weights:
        w = _normalize_factor_weights(factor_weights)
        score = sum(w[k] * factors[k] / 100.0 for k in FACTOR_KEYS)
    else:
        score = sum(p["pts"] for p in parts)
    if return_factors:
        return round(score, 1), parts, factors
    return round(score, 1), parts


def label_of(score, th):
    if score >= th["strong_bull"]:
        return "强烈看多"
    if score >= th["bull"]:
        return "看多"
    if score > th["bear"]:
        return "中性"
    if score > th["strong_bear"]:
        return "看空"
    return "强烈看空"


# ----------------------------------------------------------------------------
# 单品分析 + 交易计划
# ----------------------------------------------------------------------------
_MICRO_CACHE = {}


def fetch_crypto_microstructure(symbol, max_age_sec=25):
    """实时微观结构：Gate 合约盘口失衡、主动买卖盘、大单流，OKX/Gate 跨所基差。
    数据用于实时打分修正（P1-⑥），长历史训练暂不可得，失败时中性降级。"""
    import time as _time
    import requests
    ck = str(symbol)
    hit = _MICRO_CACHE.get(ck)
    if hit and (_time.time() - hit[0]) < max_age_sec:
        return hit[1]
    out = {
        "available": False, "orderbook_imbalance": 0.0, "taker_buy_ratio": 0.5,
        "large_trade_imbalance": 0.0, "cross_basis_pct": 0.0,
        "spread_pct": 0.0, "sources": [], "note": "",
    }
    base = str(symbol).split("/")[0]
    contract = f"{base}_USDT"
    hdr = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    errs = []
    try:
        r = requests.get("https://api.gateio.ws/api/v4/futures/usdt/order_book",
                         params={"contract": contract, "limit": 20}, headers=hdr, timeout=5)
        j = r.json()
        def _lvl(x):
            if isinstance(x, dict):
                return float(x.get("p") or x.get("price") or 0), float(x.get("s") or x.get("size") or x.get("amount") or 0)
            return float(x[0]), float(x[1])
        bid_raw = j.get("bids") or j.get("b") or []
        ask_raw = j.get("asks") or j.get("a") or []
        bids = [_lvl(x) for x in bid_raw if x]
        asks = [_lvl(x) for x in ask_raw if x]
        if bids and asks:
            bsz = sum(s for _, s in bids[:20])
            asz = sum(s for _, s in asks[:20])
            out["orderbook_imbalance"] = round((bsz - asz) / max(bsz + asz, 1e-9), 4)
            mid = (bids[0][0] + asks[0][0]) / 2.0
            if mid > 0:
                out["spread_pct"] = round((asks[0][0] - bids[0][0]) / mid * 100.0, 4)
            out["available"] = True
            out["sources"].append("gate-orderbook")
    except Exception as e:
        errs.append(f"book:{type(e).__name__}")
    try:
        r = requests.get("https://api.gateio.ws/api/v4/futures/usdt/trades",
                         params={"contract": contract, "limit": 100}, headers=hdr, timeout=5)
        arr = r.json()
        if isinstance(arr, list) and arr:
            buys, sells, rows = 0.0, 0.0, []
            for t in arr:
                try:
                    sz = abs(float(t.get("size", 0) or 0))
                except Exception:
                    sz = 0.0
                if sz <= 0:
                    continue
                side = str(t.get("side") or "").lower()
                if side in ("buy", "sell"):
                    is_buy = side == "buy"
                else:
                    try:
                        is_buy = float(t.get("size", 0)) > 0
                    except Exception:
                        is_buy = True
                rows.append((sz, is_buy))
                if is_buy:
                    buys += sz
                else:
                    sells += sz
            if rows:
                out["taker_buy_ratio"] = round(buys / max(buys + sells, 1e-9), 4)
                sizes = sorted(x[0] for x in rows)
                th = sizes[int(len(sizes) * 0.75)] if sizes else 0.0
                lb = sum(sz for sz, b in rows if b and sz >= th)
                ls = sum(sz for sz, b in rows if (not b) and sz >= th)
                out["large_trade_imbalance"] = round((lb - ls) / max(lb + ls, 1e-9), 4)
                out["available"] = True
                out["sources"].append("gate-trades")
    except Exception as e:
        errs.append(f"trades:{type(e).__name__}")
    try:
        r2 = requests.get("https://api.gateio.ws/api/v4/futures/usdt/tickers",
                          params={"contract": contract}, headers=hdr, timeout=5)
        j2 = r2.json()
        gate_last = float(((j2[0] if isinstance(j2, list) and j2 else {}) or {}).get("last") or 0)
        ref_last, ref_src = 0.0, ""
        try:
            r1 = requests.get("https://www.okx.com/api/v5/market/ticker",
                              params={"instId": f"{base}-USDT-SWAP"}, headers=hdr, timeout=4)
            j1 = r1.json()
            ref_last = float((((j1.get("data") or [{}])[0]).get("last") or 0))
            ref_src = "okx-cross-basis"
        except Exception:
            ref_last = 0.0
        if ref_last <= 0:
            try:
                # OKX 在国内网络可能不可达：退化为 Gate 现货 vs 合约基差
                r3 = requests.get("https://api.gateio.ws/api/v4/spot/tickers",
                                  params={"currency_pair": f"{base}_USDT"}, headers=hdr, timeout=5)
                j3 = r3.json()
                ref_last = float(((j3[0] if isinstance(j3, list) and j3 else {}) or {}).get("last") or 0)
                ref_src = "gate-spot-futures-basis"
            except Exception:
                ref_last = 0.0
        if ref_last > 0 and gate_last > 0:
            out["cross_basis_pct"] = round((gate_last / ref_last - 1.0) * 100.0, 4)
            out["available"] = True
            out["sources"].append(ref_src)
    except Exception as e:
        errs.append(f"basis:{type(e).__name__}")
    if not out["available"]:
        out["note"] = "微观结构数据源暂不可用，按中性处理" + (("（" + ",".join(errs) + "）") if errs else "")
    _MICRO_CACHE[ck] = (_time.time(), out)
    return out


def analyze_symbol(md, symbol, cfg):
    tfs = cfg["timeframes"]
    weights = cfg["weights"]
    n = int(cfg.get("candles", 300))
    th = cfg["thresholds"]

    p2 = phase2_cfg(cfg)
    deriv = md.derivatives(symbol) if hasattr(md, "derivatives") else None
    funding_info = None
    if deriv and deriv.get("funding_rate") is not None:
        funding_info = {"rate": float(deriv["funding_rate"]), "exchange": deriv.get("exchange", "gate-rest")}
    else:
        funding_info = md.funding(symbol)
    fr = funding_info["rate"] if funding_info else None
    factor_weights, factor_meta = active_factor_weights("crypto", cfg) if p2.get("enabled", True) else (None, {"source": "disabled"})

    res = {"symbol": symbol, "timeframes": {}, "exchanges": set(), "funding": funding_info,
           "derivatives": deriv, "factor_model": {"weights": factor_weights, "meta": factor_meta}}
    try:
        res["microstructure"] = fetch_crypto_microstructure(symbol)
    except Exception:
        res["microstructure"] = {"available": False, "orderbook_imbalance": 0.0, "taker_buy_ratio": 0.5,
                                 "large_trade_imbalance": 0.0, "cross_basis_pct": 0.0, "spread_pct": 0.0,
                                 "sources": [], "note": "微观结构拉取失败，按中性处理"}
    for key in ("trend", "main", "entry"):
        tf = tfs[key]
        df, exid = md.ohlcv(symbol, tf, n)
        df = add_indicators(df)
        res["exchanges"].add(exid)
        try:
            import radar_micro_archive
            radar_micro_archive.append_sample(symbol, res.get("microstructure"), float(df["close"].iloc[-1]))
        except Exception:
            pass
        last = df.iloc[-1]
        use_fr = fr if key == "main" else None
        if factor_weights:
            score, parts, factors = score_row(last, use_fr, factor_weights, True)
        else:
            score, parts = score_row(last, use_fr)
            factors = {FACTOR_NAMES[p["name"]]: round(p["pts"] / max(p["max"], 1) * 100, 1) for p in parts}
        res["timeframes"][key] = {
            "tf": tf,
            "df": df,
            "score": score,
            "parts": parts,
            "factors": factors,
            "exchange": exid,
            "close": float(last["close"]),
            "rsi": float(last["rsi"]),
            "macd_hist": float(last["macd_hist"]),
            "macd_hist_prev": float(last["macd_hist_prev"]),
            "atr": float(last["atr"]),
            "vol_ratio": float(last["vol_ratio"]),
        }

    combined = sum(weights[k] * res["timeframes"][k]["score"] for k in ("trend", "main", "entry"))
    combined = round(combined, 1)
    res["rule_score"] = combined
    # 第三阶段：LightGBM 因子组合（滚动训练，样本外通过才启用，按概率融合进综合分）
    try:
        mkt_ctx = crypto_market_context(md, cfg)
    except Exception:
        mkt_ctx = None
    ml_info = predict_crypto_ml(res["timeframes"]["main"]["df"], deriv=deriv, symbol=symbol, market=mkt_ctx)
    if ml_info.get("active"):
        b = max(0.0, min(0.6, float(ml_info.get("blend", 0.25))))
        combined = round(combined * (1.0 - b) + float(ml_info["prob"]) * 100.0 * b, 1)
        ml_info["applied"] = True
    res["ml"] = ml_info
    res["score"] = combined
    res["label"] = label_of(combined, th)

    main_df = res["timeframes"]["main"]["df"]
    price = res["timeframes"]["main"]["close"]
    atr = max(res["timeframes"]["main"]["atr"], price * 0.0005)
    res["price"] = price
    res["atr"] = atr
    res["rsi"] = res["timeframes"]["main"]["rsi"]
    if len(main_df) > 25:
        res["chg24h"] = (price / float(main_df["close"].iloc[-25]) - 1) * 100
    else:
        res["chg24h"] = 0.0

    # 关键位
    res["support"] = float(main_df["low"].tail(10).min())
    res["resistance"] = float(main_df["high"].tail(10).max())
    res["break_up_level"] = float(main_df["high"].iloc[-21:-1].max()) if len(main_df) > 21 else None
    res["break_down_level"] = float(main_df["low"].iloc[-21:-1].min()) if len(main_df) > 21 else None

    # 交易计划
    rk = cfg["risk"]
    acct = float(rk["account_usdt"])
    risk_pct = float(rk["risk_per_trade_pct"])
    max_pos_pct = float(rk["max_position_pct"])
    stop_mult = float(rk["atr_stop_mult"])

    plan = {"direction": "观望", "note": ""}
    if combined >= th["bull"]:
        stop = min(res["support"], price - stop_mult * atr)
        if price - stop < 0.4 * atr:
            stop = price - 0.8 * atr
        if price - stop > 3.0 * atr:
            stop = price - 2.5 * atr
        risk = max(price - stop, 1e-9)
        tp1 = price + rk["tp1_r"] * risk
        tp2 = price + rk["tp2_r"] * risk
        qty = acct * risk_pct / 100 / risk
        qty = min(qty, acct * max_pos_pct / 100 / price)
        plan = {
            "direction": "做多" if combined < th["strong_bull"] else "做多(强信号)",
            "entry": price,
            "stop": stop,
            "tp1": tp1,
            "tp2": tp2,
            "risk_per_unit": risk,
            "qty": qty,
            "notional": qty * price,
            "position_pct": qty * price / acct * 100,
            "rr": rk["tp1_r"],
            "note": "回踩不破止损可持有；跌破止损无条件离场（R乘数止盈止损）",
        }
    elif combined <= th["bear"]:
        stop = max(res["resistance"], price + stop_mult * atr)
        if stop - price < 0.4 * atr:
            stop = price + 0.8 * atr
        if stop - price > 3.0 * atr:
            stop = price + 2.5 * atr
        risk = max(stop - price, 1e-9)
        tp1 = price - rk["tp1_r"] * risk
        tp2 = price - rk["tp2_r"] * risk
        qty = acct * risk_pct / 100 / risk
        qty = min(qty, acct * max_pos_pct / 100 / price)
        plan = {
            "direction": "做空(合约)" if combined > th["strong_bear"] else "做空(强信号·合约)",
            "entry": price,
            "stop": stop,
            "tp1": tp1,
            "tp2": tp2,
            "risk_per_unit": risk,
            "qty": qty,
            "notional": qty * price,
            "position_pct": qty * price / acct * 100,
            "rr": rk["tp1_r"],
            "note": "现货用户不参与做空，转为观望或减仓；合约注意资金费率与强平风险",
        }
    else:
        plan = {
            "direction": "观望",
            "note": f"无明显方向。等待放量突破 {res['break_up_level']:.4g} 再考虑跟多，或跌破 {res['break_down_level']:.4g} 转弱。",
        }
    res["plan"] = plan
    return res


def fmt_price(x):
    x = float(x)
    if x >= 1000:
        return f"{x:,.1f}"
    if x >= 1:
        return f"{x:,.3f}"
    return f"{x:.5f}"


def make_ai_comment(cfg, analyses):
    """调用 OpenAI 兼容接口 (流式)，返回点评文本；失败返回 None"""
    ai = cfg.get("ai", {})
    if not ai.get("enabled", False):
        return None
    import requests

    key = os.environ.get(ai.get("api_key_env", "CRYPTO_RADAR_KEY"), "").strip()
    base_url = ai.get("base_url", "").rstrip("/")
    model = ai.get("model", "")
    if not key or not base_url or not model:
        # 尝试从 Pi 的 models.json 读取
        pj = Path(r"D:\安装\pi\agent\models.json")
        if pj.exists():
            try:
                j = json.loads(pj.read_text(encoding="utf-8"))
                prov = j.get("providers", {}).get("deepseek", {})
                key = key or prov.get("apiKey", "")
                base_url = base_url or prov.get("baseUrl", "").rstrip("/")
                if not model and prov.get("models"):
                    model = prov["models"][0]["id"]
            except Exception:
                pass
    if not key or not base_url or not model:
        return None

    lines = []
    for a in analyses:
        p = a["plan"]
        if p["direction"] == "观望":
            plan_txt = "观望"
        else:
            plan_txt = (
                f"{p['direction']} 入场{a['price']:.6g} 止损{p['stop']:.6g} "
                f"止盈1 {p['tp1']:.6g} 止盈2 {p['tp2']:.6g} 仓位{p['position_pct']:.1f}%"
            )
        fr = a["funding"]["rate"] * 100 if a.get("funding") else None
        lines.append(
            f"{a['symbol']}: 价格{a['price']:.6g} 24h{a['chg24h']:+.1f}% "
            f"综合分{a['score']} {a['label']} RSI{a['rsi']:.0f} "
            f"资金费率{('%.4f%%' % fr) if fr is not None else 'NA'} | {plan_txt}"
        )
    prompt = (
        "你是加密货币盯盘助手。以下是多因子模型刚刚算出的盯盘表（数据来自 Gate.io 实时行情）：\n"
        + "\n".join(lines)
        + "\n\n请输出：\n"
        "1) 逐币 1 句话点评（结合分数与 RSI，指出要等什么条件再动手，不要编造表外价格）；\n"
        "2) 最后一段「今日盯盘要点」：总体仓位建议、最值得关注的 1-2 个币、主要风险。\n"
        "要求：中文、口语化、不超过 320 字；不承诺收益；结尾写「以上仅为模型信号解读，不构成投资建议」。"
    )
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你是严谨的量化盯盘助手，只依据用户提供的数据说话。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
        "stream": True,
    }
    try:
        r = requests.post(
            base_url + "/chat/completions",
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            json=payload,
            stream=True,
            timeout=(15, ai.get("timeout_sec", 180)),
            verify=_ssl_verify(),
        )
        if r.status_code != 200:
            print(f"[warn] AI 接口返回 {r.status_code}: {r.text[:120]}", file=sys.stderr)
            return None
        out = []
        for raw in r.iter_lines():
            if not raw:
                continue
            if isinstance(raw, bytes):
                line = raw.decode("utf-8", errors="replace").strip()
            else:
                line = raw.strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                j = json.loads(data)
                ch = (j.get("choices") or [{}])[0].get("delta", {}).get("content")
                if ch:
                    out.append(ch)
            except Exception:
                continue
        text = "".join(out).strip()
        return text or None
    except Exception as e:
        print(f"[warn] AI 解读失败(已跳过): {type(e).__name__}: {str(e)[:100]}", file=sys.stderr)
        return None


def build_report(analyses, ai_text, cfg):
    ts = now_cn().strftime("%Y-%m-%d %H:%M")
    exs = sorted({e for a in analyses for e in a["exchanges"]})
    L = []
    L.append(f"# CryptoRadar 加密盯盘日报 · {ts} (北京时间)")
    L.append("")
    L.append(f"- 数据源：{', '.join(exs)})" if False else f"- 数据源：{', '.join(exs)} (ccxt)")
    L.append(f"- 标的：{', '.join(a['symbol'] for a in analyses)}")
    L.append("- 模型：4h/1h/15m 三周期多因子打分（趋势25 + MACD15 + RSI15 + 布林15 + 量能15 + 资金费率15）")
    L.append("")
    L.append("## 一、盯盘总览")
    L.append("")
    L.append("| 币种 | 现价 | 24h% | 综合分 | 信号 | 等级 | 置信度 | RSI(1h) | 策略 | 仓位建议 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for a in analyses:
        p = a["plan"]
        pos = "-" if p["direction"] == "观望" else f"{p['position_pct']:.1f}%"
        L.append(
            f"| {a['symbol']} | {fmt_price(a['price'])} | {a['chg24h']:+.2f}% | {a['score']} | {a['label']} | "
            f"{a.get('level_label', a.get('level', '-'))} | {a.get('confidence', '-')}({a.get('confidence_label', '-')}) | "
            f"{a['rsi']:.0f} | {p['direction']} | {pos} |"
        )
    L.append("")
    if analyses:
        reg = analyses[0].get("regime") or {}
        if reg:
            L.append(f"- 大盘状态：{reg.get('label')}（BTC 综合分 {reg.get('btc_score')}，波动率 {reg.get('vol')}）；信号等级：P1 强信号 / P2 预警关注 / P3 观察。")
            L.append("")
    if ai_text:
        L.append("## 二、AI 解读")
        L.append("")
        L.append(ai_text)
        L.append("")
    L.append("## 三、逐币信号与交易计划")
    L.append("")
    for a in analyses:
        p = a["plan"]
        tf = a["timeframes"]
        L.append(f"### {a['symbol']} —— {a['label']}（{a['score']} 分）")
        L.append("")
        L.append(f"- 信号等级：{a.get('level_label', '-')}｜置信度：{a.get('confidence', '-')}（{a.get('confidence_label', '-')}）｜建议持有周期：{a.get('horizon', '-')}")
        if a.get("reasons"):
            L.append("- 主要理由：" + "；".join(a["reasons"][:3]))
        if a.get("risks"):
            L.append("- 风险提示：" + "；".join(a["risks"][:3]))
        L.append(
            f"- 三周期得分：4h {tf['trend']['score']} / 1h {tf['main']['score']} / 15m {tf['entry']['score']}"
        )
        if a.get("funding"):
            L.append(f"- 资金费率：{a['funding']['rate']*100:.4f}%（{a['funding']['exchange']} 永续）")
        L.append(f"- RSI(1h)：{a['rsi']:.0f}；ATR(1h)：{a['atr']:.6g}；24h 涨跌：{a['chg24h']:+.2f}%")
        L.append(f"- 关键位：近 10 根 1h 支撑 {a['support']:.6g} / 压力 {a['resistance']:.6g}")
        if p["direction"] != "观望":
            L.append(
                f"- **计划：{p['direction']}** 参考入场 {p['entry']:.6g}｜止损 {p['stop']:.6g}｜止盈1 {p['tp1']:.6g}｜止盈2 {p['tp2']:.6g}"
            )
            L.append(
                f"- 仓位（账户 {cfg['risk']['account_usdt']} USDT，单笔风险 {cfg['risk']['risk_per_trade_pct']}%）：约 {p['qty']:.6g} 个，约 {p['notional']:.1f} USDT（{p['position_pct']:.1f}%）"
            )
            L.append(f"- 提示：{p.get('note') or p.get('strategy_note') or ''}")
            if p.get("invalidation"):
                L.append(f"- 失效条件：{p['invalidation']}")
        else:
            L.append(f"- **计划：观望** —— {p.get('note') or p.get('strategy_note') or ''}")
            if p.get("invalidation"):
                L.append(f"- 观察条件：{p['invalidation']}")
        L.append("- 因子明细：")
        for part in tf["main"]["parts"]:
            L.append(f"  - {part['name']} {part['pts']:g}/{part['max']:g}：{part['note']}")
        L.append("")
    L.append("---")
    L.append("")
    L.append("> ⚠️ 风险提示：以上分数、交易计划与 AI 点评均由公开行情数据自动计算生成，仅用于学习研究，**不构成任何投资建议**。加密货币波动剧烈，请自行控制仓位与风险。")
    L.append("")
    return "\n".join(L)


def print_scan(analyses, ai_text, cfg):
    ts = now_cn().strftime("%Y-%m-%d %H:%M")
    print("=" * 100)
    print(f" CryptoRadar 加密盯盘 | {ts} 北京时间 | 标的 {len(analyses)} 个 | 账户 {cfg['risk']['account_usdt']} USDT")
    print("=" * 100)
    header = (
        pad("币种", 12)
        + pad("现价", 12, "right")
        + pad("24h%", 9, "right")
        + pad("综合分", 9, "right")
        + pad("信号", 12)
        + pad("RSI", 6, "right")
        + pad("策略", 18)
        + pad("仓位", 8, "right")
    )
    print(header)
    print("-" * 100)
    for a in analyses:
        p = a["plan"]
        pos = "-" if p["direction"] == "观望" else f"{p['position_pct']:.1f}%"
        print(
            pad(a["symbol"], 12)
            + pad(fmt_price(a["price"]), 12, "right")
            + pad(f"{a['chg24h']:+.2f}%", 9, "right")
            + pad(a["score"], 9, "right")
            + pad(a["label"], 12)
            + pad(f"{a['rsi']:.0f}", 6, "right")
            + pad(p["direction"], 18)
            + pad(pos, 8, "right")
        )
    print("-" * 100)
    for a in analyses:
        p = a["plan"]
        if p["direction"] != "观望":
            print(
                f"  {pad(a['symbol'], 10)} {p['direction']}：入场 {fmt_price(p['entry'])}  止损 {fmt_price(p['stop'])}  "
                f"止盈1 {fmt_price(p['tp1'])}  止盈2 {fmt_price(p['tp2'])}"
            )
    if ai_text:
        print("\n" + "-" * 96)
        print(" AI 解读：")
        for line in ai_text.splitlines():
            print("  " + line)
    print("=" * 96)
    print(" ⚠️ 仅供学习研究，不构成投资建议")


def cmd_scan(md, cfg, args, symbols):
    analyses = []
    for sym in symbols:
        try:
            analyses.append(analyze_symbol(md, sym, cfg))
        except Exception as e:
            print(f"[error] {sym}: {e}", file=sys.stderr)
    if not analyses:
        print("没有拿到任何数据，请检查网络或配置。")
        return 1
    apply_crypto_phase1(analyses, cfg)
    ai_text = None
    if cfg.get("ai", {}).get("enabled", False) and not args.no_ai:
        ai_text = make_ai_comment(cfg, analyses)
    print_scan(analyses, ai_text, cfg)
    reports = BASE / "reports"
    reports.mkdir(exist_ok=True)
    md_text = build_report(analyses, ai_text, cfg)
    stamp = now_cn().strftime("%Y%m%d-%H%M")
    rp = reports / f"radar-{stamp}.md"
    rp.write_text(md_text, encoding="utf-8")
    (reports / "latest.md").write_text(md_text, encoding="utf-8")
    print(f"\n报告已保存: {rp}")
    print(f"最新副本: {reports / 'latest.md'}")
    return 0


# ----------------------------------------------------------------------------
# 钉钉推送（--notify / --notify-test）
# ----------------------------------------------------------------------------
def _dingtalk_url(cfg):
    dt = cfg.get("notify", {}).get("dingtalk", {})
    url = (dt.get("webhook") or os.environ.get(dt.get("webhook_env", "DINGTALK_WEBHOOK"), "")).strip()
    return url


def send_dingtalk(cfg, title, text, dry=False):
    """发送钉钉 markdown 消息。返回 (ok, msg)"""
    import requests

    dt = cfg.get("notify", {}).get("dingtalk", {})
    keyword = dt.get("keyword", "CryptoRadar")
    if keyword and keyword not in text and keyword not in title:
        text = f"【{keyword}】\n" + text
    if dry:
        print("[dry-run] 将发送钉钉消息：\n" + "-" * 60)
        print("标题: " + title)
        print(text)
        print("-" * 60)
        return True, "dry-run"
    url = _dingtalk_url(cfg)
    if not url:
        return False, "未配置钉钉 Webhook：请设置环境变量 DINGTALK_WEBHOOK 或 config.json 的 notify.dingtalk.webhook"
    secret = os.environ.get(dt.get("secret_env", "DINGTALK_SECRET"), "").strip()
    if secret:
        ts = str(round(time.time() * 1000))
        string_to_sign = f"{ts}\n{secret}"
        sign = base64.b64encode(
            hmac.new(secret.encode("utf-8"), string_to_sign.encode("utf-8"), digestmod=hashlib.sha256).digest()
        ).decode()
        url += ("&" if "?" in url else "?") + "timestamp=" + ts + "&sign=" + urllib.parse.quote_plus(sign)
    payload = {"msgtype": "markdown", "markdown": {"title": title, "text": text}}
    try:
        r = requests.post(url, json=payload, timeout=20, verify=_ssl_verify())
        j = r.json()
        if j.get("errcode") == 0:
            return True, "ok"
        return False, f"钉钉返回 errcode={j.get('errcode')} errmsg={j.get('errmsg')}"
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:160]}"


def _high_winrate_tags(a):
    """回测里被验证过、相对占优的形态（空头：分数≤30 且收盘<EMA50；多头：分数≥70 且站上 EMA50、RSI<70、量比>1）"""
    tf = a["timeframes"]["main"]
    df = tf["df"]
    last = df.iloc[-1]
    ema50 = _finite(last.get("ema50"), a["price"])
    vr = _finite(tf.get("vol_ratio"), 1.0)
    hits = []
    if a["score"] <= 30 and a["price"] < ema50:
        hits.append("回测占优·空头形态")
    if a["score"] >= 70 and a["price"] > ema50 and a["rsi"] < 70 and vr > 1.0:
        hits.append("回测占优·多头形态")
    return hits


def cmd_notify(md, cfg, args, symbols):
    """跑一轮巡检，只在触发「强烈信号 / 预警 / 回测占优形态」时推钉钉；无触发不打扰"""
    ncfg = cfg.get("notify", {})
    rules = ncfg.get("rules", {})
    reports = BASE / "reports"
    reports.mkdir(exist_ok=True)
    state_path = BASE / ncfg.get("state_file", "reports/notify_state.json")
    prev = {}
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    now = now_cn()
    ts = now.strftime("%Y-%m-%d %H:%M")
    log_path = reports / "notify.log"

    def log(line):
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(f"[{now.strftime('%Y-%m-%d %H:%M:%S')}] {line}\n")

    if args.notify_test:
        title = f"CryptoRadar 钉钉推送测试 {ts}"
        text = (
            f"### CryptoRadar 钉钉推送测试\n\n"
            f"- 时间：{ts}（北京时间）\n"
            f"- 状态：通道连接成功，之后每 30 分钟自动巡检一次\n"
            f"- 推送条件：强烈看多/看空信号、异动预警（突破/量比/分数突变/RSI 极端）、回测占优形态\n"
            f"- 没有触发时不会发消息，避免刷屏\n\n"
            f"仅模型信号，不构成投资建议"
        )
        ok, msg = send_dingtalk(cfg, title, text)
        print(f"[notify-test] {'发送成功' if ok else '发送失败'}: {msg}")
        log(f"notify-test: {'ok' if ok else 'fail'} {msg}")
        return 0 if ok else 1

    # 先拉齐所有标的，才能用 BTC 判断统一大盘状态
    import time as _time
    import radar_risk, radar_health
    t_start = _time.time()
    analyses = []
    fail = 0
    for sym in symbols:
        try:
            analyses.append(analyze_symbol(md, sym, cfg))
        except Exception as e:
            fail += 1
            print(f"[notify] {sym} 拉取失败: {e}", file=sys.stderr)
    if not analyses:
        print("[notify] 所有标的数据获取失败", file=sys.stderr)
        try:
            radar_health.record_health("crypto", status="failed", failures=max(1, len(symbols)), count=0,
                                       degraded=True, note="所有标的数据获取失败", latency_sec=_time.time() - t_start)
        except Exception:
            pass
        return 1
    regime = apply_crypto_phase1(analyses, cfg)
    guard = radar_risk.apply_portfolio_limits("crypto", analyses, cfg)
    try:
        radar_health.record_health(
            "crypto", status="ok" if fail == 0 else "degraded", failures=fail, count=len(analyses),
            degraded=(fail > 0), note=(f"{fail} 个标的拉取失败" if fail else ""),
            extra={"sources": sorted({e for a in analyses for e in a.get("exchanges", set())}) + ["Gate衍生品", "OKX基差"],
                   "guard_total_pct": guard.get("total_position_pct"), "paused": guard.get("paused")},
            latency_sec=_time.time() - t_start,
        )
    except Exception:
        pass
    if guard.get("paused"):
        log("组合风控暂停：" + "；".join((guard.get("account") or {}).get("reasons") or []))
    p1 = phase1_cfg(cfg)
    cooldown = dict(prev.get("_cooldown") or {})
    hist_path = signal_history_file("crypto")
    sig_hist = load_signal_history(hist_path)
    price_map = {a["symbol"]: a["price"] for a in analyses}
    hist_changed = update_signal_history(sig_hist, "crypto", price_map, now=now, max_records=p1["history_max"])
    # 阶段1/5：信号归因日志、前瞻结果更新、归因报告（冠军-挑战者/回退检查）
    closed_fresh = []
    try:
        import radar_attrib
        radar_attrib.update_outcomes("crypto", price_map, now_ts=now.strftime("%Y-%m-%d %H:%M:%S"))
        closed_fresh = radar_attrib.pop_closed_alerts("crypto", mark=False)
        log_recs = []
        for a in analyses:
            if a.get("level") not in ("P1", "P2") or int(a.get("direction_code", 0) or 0) == 0:
                continue
            p = a.get("plan") or {}
            mlx = a.get("ml") or {}
            log_recs.append({
                "symbol": a["symbol"], "name": a["symbol"], "price": a["price"],
                "direction": int(a.get("direction_code", 1)), "date": now.strftime("%Y-%m-%d"),
                "entry": p.get("entry"), "stop": p.get("stop"), "tp1": p.get("tp1"), "tp2": p.get("tp2"),
                "score": a.get("score"), "rule_score": a.get("rule_score"), "confidence": a.get("confidence"),
                "ml_prob": mlx.get("prob") if mlx.get("applied") else None,
                "meta_prob": mlx.get("expected_win_prob", mlx.get("prob")) if mlx.get("applied") else None,
                "level": a.get("level"), "regime": (a.get("regime") or {}).get("label", ""),
                "sector": "crypto", "tags": (a.get("reasons") or [])[:3], "cost_pct": 0.20,
                "max_hold_days": 2, "horizon": a.get("horizon", "4小时~2个交易日"),
                "model_version": "crypto_model_v3" if mlx.get("applied") else "rule",
                "is_candidate": True,
            })
        if log_recs:
            radar_attrib.log_records("crypto", log_recs, meta={"source": "radar.cmd_notify"})
        att_rep = radar_attrib.build_report("crypto")
        try:
            radar_attrib.report_path("crypto").write_text(radar_attrib.render_md(att_rep, "crypto"), encoding="utf-8")
        except Exception:
            pass
    except Exception as e:
        print(f"[notify] 归因记录/报告更新失败(不影响推送): {e}", file=sys.stderr)

    events_raw = []
    decision_rows = []
    new_state = {}
    for a in analyses:
        sym = a["symbol"]
        p = prev.get(sym) or {}
        tf = a["timeframes"]["main"]
        df = tf["df"]
        hist = float(df["high"].iloc[-21:-1].max()) if len(df) > 21 else None
        hist_l = float(df["low"].iloc[-21:-1].min()) if len(df) > 21 else None
        price = a["price"]
        rsi = a["rsi"]
        cur = {
            "score": a["score"],
            "label": a["label"],
            "price": price,
            "rsi": rsi,
            "breakout_up": bool(hist is not None and price > hist),
            "breakout_down": bool(hist_l is not None and price < hist_l),
            "ts": now.isoformat(),
        }
        new_state[sym] = cur
        # ML 否决 / 组合风控暂停的标的：只更新状态，不产生任何推送事件
        if a.get("ml_veto") or a.get("trade_blocked"):
            why = []
            if a.get("ml_veto"):
                why.append("ML胜率低于否决阈值")
            if a.get("trade_blocked"):
                why.append("组合风控/仓位限制")
            decision_rows.append({
                "symbol": sym, "name": sym, "decision": "ML否决" if a.get("ml_veto") else "风控拦截",
                "reason": "；".join(why), "score": a.get("score"), "level": a.get("level"), "pushed": False,
            })
            continue

        groups = []
        # ① 强烈信号
        if rules.get("strong_signals", True) and a["label"] in ("强烈看多", "强烈看空"):
            groups.append(("strong", f"强烈信号·{a['label']}"))
        # ② 高胜率（回测占优形态）
        if rules.get("high_winrate", True):
            for t in _high_winrate_tags(a):
                groups.append(("high_winrate", t))
        # ③ 预警（相对上一次巡检的变化）
        if rules.get("alerts", True):
            if p:
                if abs(a["score"] - p.get("score", a["score"])) >= rules.get("score_jump", 12):
                    groups.append(("alert", f"分数突变 {p.get('score')}→{a['score']}"))
                if cur["breakout_up"] and not p.get("breakout_up"):
                    groups.append(("alert", f"突破近20根1h高点 {hist:.5g}"))
                if cur["breakout_down"] and not p.get("breakout_down"):
                    groups.append(("alert", f"跌破近20根1h低点 {hist_l:.5g}"))
                rhi, rlo = rules.get("rsi_high", 75), rules.get("rsi_low", 25)
                if rsi >= rhi and p.get("rsi", 50) < rhi:
                    groups.append(("alert", f"RSI 进入超买区 {rsi:.0f}"))
                if rsi <= rlo and p.get("rsi", 50) > rlo:
                    groups.append(("alert", f"RSI 进入超卖区 {rsi:.0f}"))
            if _finite(tf.get("vol_ratio"), 1.0) >= rules.get("vol_spike", 3.0):
                groups.append(("alert", f"成交量异常 量比 {tf['vol_ratio']:.1f}"))
        if groups:
            events_raw.append((sym, a, groups))

    # 冷却去重 + 信号分级：默认只推 P1/P2；P3 及冷却中的事件不打扰
    events = []
    for sym, a, groups in events_raw:
        active = []
        for cat, tag in groups:
            key = f"{sym}:{cat}"
            cd_min = float(p1["cooldown_min"].get(cat, p1["cooldown_min"].get("other", 30)))
            cooling = False
            last = cooldown.get(key)
            if last:
                try:
                    last_dt = datetime.fromisoformat(last)
                    if last_dt.tzinfo is None:
                        last_dt = last_dt.replace(tzinfo=cn)
                    cooling = (now - last_dt).total_seconds() / 60.0 < cd_min
                except Exception:
                    cooling = False
            if not cooling:
                active.append((cat, tag))
        if not active:
            decision_rows.append({"symbol": sym, "name": sym, "decision": "冷却抑制",
                                  "reason": "同类信号仍在推送冷却窗口", "score": a.get("score"),
                                  "level": a.get("level"), "pushed": False})
            continue
        cats = {c for c, _ in active}
        dir_code = a.get("direction_code", 0)
        reg_fit = regime.get("fit_long" if dir_code >= 0 else "fit_short", 60)
        conf = a.get("confidence", 50)
        if "strong" in cats and conf >= p1["p1_min_confidence"] and reg_fit >= 50:
            grade = "P1"
        elif ("strong" in cats or "high_winrate" in cats) and conf >= p1["p2_min_confidence"]:
            grade = "P2"
        elif "alert" in cats and conf >= p1["p2_min_confidence"]:
            grade = "P2"
        else:
            grade = "P3"
        # 尊重阶段1/组合风控的最终定级：P3 不推送，P2 最多只能按 P2 推送
        a_lv = str(a.get("level") or "P3")
        if a_lv == "P3":
            decision_rows.append({"symbol": sym, "name": sym, "decision": "分级不足",
                                  "reason": "最终风险等级为 P3，按配置只观察不推送", "score": a.get("score"),
                                  "level": a_lv, "pushed": False})
            continue
        if a_lv == "P2" and grade == "P1":
            grade = "P2"
        if grade == "P3":
            decision_rows.append({"symbol": sym, "name": sym, "decision": "分级不足",
                                  "reason": "置信度/形态强度未达到 P2 推送门槛", "score": a.get("score"),
                                  "level": a_lv, "pushed": False})
            continue
        tags = [tag for _, tag in active]
        events.append((sym, a, tags, active, grade))

    # 单轮最多推 max_push_events 条：优先 P1、置信度高；其余记入冷却避免下一轮补推刷屏
    max_push = int(p1.get("max_push_events", 6))
    if len(events) > max_push:
        events.sort(key=lambda x: (0 if x[4] == "P1" else 1, -float(x[1].get("confidence", 0))))
        dropped = events[max_push:]
        events = events[:max_push]
        for sym, a, tags, active, grade in dropped:
            for cat, _ in active:
                cooldown[f"{sym}:{cat}"] = now.isoformat()
            decision_rows.append({"symbol": sym, "name": sym, "decision": "冷却抑制",
                                  "reason": f"单轮推送上限 {max_push} 条，排队信号转入冷却", "score": a.get("score"),
                                  "level": grade, "pushed": False})
        print(f"[notify] 触发过多，本轮只推前 {max_push} 条，其余 {len(dropped)} 条已抑制", file=sys.stderr)
    for sym, a, tags, active, grade in events:
        decision_rows.append({"symbol": sym, "name": sym, "decision": "进入推送队列",
                              "reason": f"{grade}｜" + "、".join(tags[:3]), "score": a.get("score"),
                              "level": grade, "pushed": True})
    try:
        if not args.dry_run and decision_rows:
            import radar_decisions
            radar_decisions.record_round("crypto", decision_rows)
    except Exception:
        pass

    closed_lines = []
    for r in (closed_fresh or [])[:6]:
        rsn = {"stop": "止损离场", "tp1": "触及止盈1", "time": "到期平仓"}.get(str(r.get("exit_reason")), str(r.get("exit_reason") or "平仓"))
        d_txt = "做多" if int(r.get("direction", 1) or 1) > 0 else "做空"
        closed_lines.append(
            f"**[持仓跟踪·{rsn}] {r.get('symbol') or r.get('name')}** {d_txt}｜入场 {fmt_price(float(r.get('entry') or r.get('price') or 0))}"
            f" → 退出 {fmt_price(float(r.get('exit_price') or 0))}｜净收益 {float(r.get('outcome_net_pct') or 0):+.2f}%"
            f"｜持有 {r.get('first_ts', '-')} ~ {r.get('closed_at', '-')}"
        )
    if not events:
        if closed_fresh and not args.dry_run:
            ctext = f"### CryptoRadar 持仓跟踪提醒 · {ts}\n\n" + "\n\n".join(closed_lines) + "\n\n仅模型信号，不构成投资建议"
            cok, cmsg = send_dingtalk(cfg, f"CryptoRadar 持仓跟踪 {ts}", ctext)
            print(f"[notify] {ts} 持仓平仓提醒 {len(closed_fresh)} 条，推送{'成功' if cok else '失败'}: {cmsg}")
            if cok:
                try:
                    import radar_attrib as _ra
                    _ra.pop_closed_alerts("crypto", mark=True)
                except Exception:
                    pass
        if not args.dry_run:
            try:
                new_state["_cooldown"] = cooldown
                state_path.write_text(json.dumps(new_state, ensure_ascii=False, indent=2), encoding="utf-8")
                if hist_changed or not hist_path.exists():
                    save_signal_history(hist_path, sig_hist)
            except Exception as e:
                print(f"[notify] 保存状态失败: {e}", file=sys.stderr)
        msg = f"巡检 {len(analyses)} 币种，无可推送的新信号（可能处于冷却/P3），不推送" + ("（dry-run 未写状态）" if args.dry_run else "")
        print(f"[notify] {ts} {msg}")
        log(msg)
        return 0

    lines = [f"### CryptoRadar 盯盘推送 · {ts}", f"> 大盘状态：{regime.get('label')}（BTC {regime.get('btc_score')} 分，波动率 {regime.get('vol')}）· 现价来自 Gate/HTX", ""]
    ml0 = next((a.get("ml") for a in analyses if isinstance(a.get("ml"), dict) and a.get("ml", {}).get("active")), None)
    if ml0:
        lines.insert(2, f"> 模型：v3（方向收益/元标签·成本·衍生品特征·状态专家）｜校准胜率 {float(ml0.get('prob', 0))*100:.0f}%｜预期净收益 {float(ml0.get('expected_return_pct', 0) or ml0.get('raw_prob', 0) or 0):+.2f}%｜分状态选模")
    for sym, a, tags, active, grade in events:
        p = a["plan"]
        lines.append(f"**【{level_label(grade)}｜置信度 {a.get('confidence')}】{sym}**  {'｜'.join(tags)}")
        lines.append(f"{a['score']}分 {a['label']}｜现价 {fmt_price(a['price'])}（24h {a['chg24h']:+.2f}%）｜RSI {a['rsi']:.0f}｜状态 {(a.get('regime') or {}).get('label', '-')}")
        if a.get("reasons"):
            lines.append(f"理由：{'；'.join(a['reasons'][:2])}")
        if a.get("risks"):
            lines.append(f"风险：{'；'.join(a['risks'][:2])}")
        if p["direction"] != "观望":
            lines.append(
                f"计划：{p['direction']}｜入场 {fmt_price(p['entry'])}｜ATR止损 {fmt_price(p['stop'])}｜止盈1 {fmt_price(p['tp1'])}｜止盈2 {fmt_price(p['tp2'])}｜仓位 {p['position_pct']:.1f}%"
            )
            win_txt = ""
            if p.get("expected_win_prob") is not None:
                win_txt = f"胜率 {float(p.get('expected_win_prob', 0))*100:.0f}%（{p.get('win_prob_source', '-')}）｜期望 {float(p.get('expected_value_r', 0) or 0):+.2f}R / 扣成本 {float(p.get('expected_return_pct', 0) or 0):+.2f}%"
            elif a.get("expected_win_prob") is not None:
                win_txt = f"胜率 {float(a.get('expected_win_prob', 0))*100:.0f}%（{a.get('win_prob_source', '-')}）"
            if win_txt:
                lines.append(f"期望：{win_txt}｜ATR波动 {float(p.get('atr_pct', 0) or 0):.2f}%")
            lines.append(f"失效条件：{a.get('invalidation', '-')}")
        else:
            lines.append(f"计划：观望（关键位 {fmt_price(a['support'])} ~ {fmt_price(a['resistance'])}）")
        lines.append("")
    if closed_lines:
        lines.append("---")
        lines.extend(closed_lines)
        lines.append("")
    lines.append("仅模型信号，不构成投资建议")
    text = "\n\n".join(lines)
    title = f"CryptoRadar 盯盘信号 {ts}"
    ok, msg = send_dingtalk(cfg, title, text, dry=args.dry_run)
    if args.dry_run:
        print(f"[notify] {ts} 触发 {len(events)} 条（dry-run 未实际发送）")
        return 0
    print(f"[notify] {ts} 触发 {len(events)} 条，推送{'成功' if ok else '失败'}: {msg}")
    if ok:
        try:
            for sym, a, tags, active, grade in events:
                for cat, _ in active:
                    cooldown[f"{sym}:{cat}"] = now.isoformat()
                d = a.get("direction_code", 0) or 1
                record_signal(
                    sig_hist, "crypto", sym, sym, d, a["price"], a["score"], grade, a.get("confidence", 50),
                    tags, ts=now, max_records=p1["history_max"],
                    extra={"horizon": a.get("horizon", "4小时~2个交易日"), "reasons": a.get("reasons", []), "risks": a.get("risks", [])},
                )
            new_state["_cooldown"] = cooldown
            state_path.write_text(json.dumps(new_state, ensure_ascii=False, indent=2), encoding="utf-8")
            save_signal_history(hist_path, sig_hist)
            if closed_lines:
                try:
                    import radar_attrib as _ra
                    _ra.pop_closed_alerts("crypto", mark=True)
                except Exception:
                    pass
        except Exception as e:
            print(f"[notify] 保存状态失败: {e}", file=sys.stderr)
    log(f"触发 {len(events)} 条: " + "; ".join(f"{s}({g}:{'/'.join(t)})" for s, _, t, _, g in events) + f" | push {'ok' if ok else 'fail ' + msg}")
    return 0 if ok else 1


# ----------------------------------------------------------------------------
# 盯盘循环
# ----------------------------------------------------------------------------
def cmd_watch(md, cfg, args, symbols):
    w = cfg.get("watch", {})
    th = cfg["thresholds"]
    reports = BASE / "reports"
    reports.mkdir(exist_ok=True)
    state_path = reports / "state.json"
    prev = {}
    if state_path.exists():
        try:
            prev = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            prev = {}
    log_path = reports / "alerts.log"
    interval = int(w.get("interval_sec", 60))

    def beep():
        if w.get("beep", True):
            try:
                import winsound

                winsound.Beep(880, 250)
            except Exception:
                pass

    print(f"[watch] 开始盯盘：{symbols}  每 {interval}s 巡检一次，Ctrl+C 退出")
    print(f"[watch] 预警规则：新出现强烈信号 / 分数跳变≥{w.get('score_jump')} / 突破20根高低点 / RSI极端 / 量比≥{w.get('vol_spike')}")
    print("[watch] 首次连接数据源可能需要 1~2 分钟预热，之后每次巡检只需几秒；新告警会写入 reports/alerts.log 并响铃")
    try:
        while True:
            now = now_cn()
            alerts = []
            for sym in symbols:
                try:
                    a = analyze_symbol(md, sym, cfg)
                except Exception as e:
                    print(f"[{now.strftime('%H:%M:%S')}] {sym} 拉取失败: {e}", file=sys.stderr)
                    continue
                p = prev.get(sym) or {}
                main = a["timeframes"]["main"]
                hist = main["df"]["high"].iloc[-21:-1].max() if len(main["df"]) > 21 else None
                hist_l = main["df"]["low"].iloc[-21:-1].min() if len(main["df"]) > 21 else None
                close = a["price"]
                cur = {
                    "score": a["score"],
                    "label": a["label"],
                    "price": close,
                    "rsi": a["rsi"],
                    "ts": now.isoformat(),
                    "breakout_up": bool(hist is not None and close > hist),
                    "breakout_down": bool(hist_l is not None and close < hist_l),
                }
                if p:
                    # 1) 新出现强烈信号
                    if a["label"] in ("强烈看多", "强烈看空") and p.get("label") != a["label"]:
                        alerts.append(f"{sym} 出现【{a['label']}】信号 (综合分 {a['score']}, 现价 {fmt_price(close)})")
                    # 2) 分数跳变
                    if abs(a["score"] - p.get("score", a["score"])) >= w.get("score_jump", 12):
                        alerts.append(
                            f"{sym} 分数突变: {p.get('score')} → {a['score']}（{a['label']}） 现价 {fmt_price(close)}"
                        )
                    # 3) 突破
                    if cur["breakout_up"] and not p.get("breakout_up"):
                        alerts.append(f"{sym} 突破近20根1h高点（{hist:.5g}），现价 {fmt_price(close)}")
                    if cur["breakout_down"] and not p.get("breakout_down"):
                        alerts.append(f"{sym} 跌破近20根1h低点（{hist_l:.5g}），现价 {fmt_price(close)}")
                    # 4) RSI 极端
                    rsi = a["rsi"]
                    prsi = p.get("rsi", 50)
                    if rsi >= w.get("rsi_high", 75) and prsi < w.get("rsi_high", 75):
                        alerts.append(f"{sym} RSI 进入超买区 {rsi:.0f}")
                    if rsi <= w.get("rsi_low", 25) and prsi > w.get("rsi_low", 25):
                        alerts.append(f"{sym} RSI 进入超卖区 {rsi:.0f}")
                # 5) 放量
                if main["vol_ratio"] >= w.get("vol_spike", 3.0):
                    alerts.append(f"{sym} 成交量异常放大 量比 {main['vol_ratio']:.1f}（{('上涨' if a['chg24h'] >= 0 else '波动')}），现价 {fmt_price(close)}")
                # 6) 交易计划提示
                plan = a["plan"]
                if plan["direction"] != "观望" and p:
                    if (p.get("score", 50) < th["bull"] <= a["score"]) or (p.get("score", 50) > th["bear"] >= a["score"]):
                        alerts.append(
                            f"{sym} 转为【{plan['direction']}】 入场 {fmt_price(plan['entry'])} 止损 {fmt_price(plan['stop'])} 止盈1 {fmt_price(plan['tp1'])}"
                        )
                prev[sym] = cur

            ts = now.strftime("%Y-%m-%d %H:%M:%S")
            line = f"[{ts}] 巡检完成: " + " ".join(
                f"{s}:{prev[s]['score']}({prev[s]['label']})" for s in prev if s in symbols
            )
            print(line)
            if alerts:
                for al in alerts:
                    msg = f"[{ts}] 🔔 {al}"
                    print(msg)
                    with open(log_path, "a", encoding="utf-8") as f:
                        f.write(msg + "\n")
                beep()
            state_path.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[watch] 已停止。")
        return 0


# ----------------------------------------------------------------------------
# 回测
# ----------------------------------------------------------------------------
def _crypto_df_factor_columns(df):
    """向量化复算 6 因子中的 5 个历史因子（资金费率无历史，不参与 IC），返回 0~100 序列。"""
    c, e20, e50 = df["close"], df["ema20"], df["ema50"]
    slope, hist, hist_p = df["ema20_slope"], df["macd_hist"], df["macd_hist_prev"]
    rsi, pct, vr = df["rsi"], df["bb_pct"], df["vol_ratio"]
    trend = (c > e20).astype(float) * 8 + (e20 > e50).astype(float) * 10 + (slope > 0).astype(float) * 7
    macd = (hist > 0).astype(float) * 8 + (hist > hist_p).astype(float) * 7
    rsi_pts = pd.Series(
        np.select([rsi >= 75, rsi >= 55, rsi >= 45, rsi >= 30], [6.0, 15.0, 9.0, 4.0], default=8.0),
        index=df.index,
    )
    boll_pts = pd.Series(
        np.select([pct > 0.8, pct > 0.5, pct > 0.3, pct > 0.1], [7.0, 15.0, 9.0, 5.0], default=8.0),
        index=df.index,
    )
    up = c >= df["prev_close"]
    vol_pts = pd.Series(
        np.where(up, np.select([vr >= 1.5, vr >= 1.0], [15.0, 12.0], default=8.0),
                 np.select([vr >= 1.5, vr >= 1.0], [2.0, 6.0], default=9.0)),
        index=df.index,
    )
    return {
        "trend": trend / 25.0 * 100.0,
        "macd": macd / 15.0 * 100.0,
        "rsi": rsi_pts / 15.0 * 100.0,
        "boll": boll_pts / 15.0 * 100.0,
        "volume": vol_pts / 15.0 * 100.0,
    }


# 全市场宽度 + BTC 上下文特征（2026-12-31 新增）：训练与实时推理同口径
#   btc_ret24 / btc_ema20_dist / btc_vol20：BTC/USDT 同时刻 24h 收益、EMA20 偏离、20h 波动率
#   mkt_breadth：全训练币种 24h 上涨占比；mkt_ret24 / mkt_vol20：横截面 24h 收益与波动率均值
CRYPTO_MKT_FEATURES = ["btc_ret24", "btc_ema20_dist", "btc_vol20", "mkt_breadth", "mkt_ret24", "mkt_vol20"]
CRYPTO_MKT_DEFAULTS = {"btc_ret24": 0.0, "btc_ema20_dist": 0.0, "btc_vol20": 2.0,
                       "mkt_breadth": 0.5, "mkt_ret24": 0.0, "mkt_vol20": 2.0}

CRYPTO_ML_FEATURES = [
    "ret1", "ret4", "ret24", "ema20_dist", "ema50_dist", "ema_slope",
    "macd_hist_bp", "macd_delta_bp", "rsi", "bb_pct", "vol_ratio",
    "f_trend", "f_macd", "f_rsi", "f_boll", "f_volume",
    "funding_pct", "oi_change_24h", "lsr_account", "top_lsr_account", "liq_imbalance", "basis_pct",
] + CRYPTO_MKT_FEATURES


def _crypto_ml_deriv_defaults():
    return {"funding_pct": 0.0, "oi_change_24h": 0.0, "lsr_account": 1.0,
            "top_lsr_account": 1.0, "liq_imbalance": 0.0, "basis_pct": 0.0}


def _crypto_deriv_features_from_dict(deriv):
    """实时衍生品快照 → 模型特征（缺失用中性值，不因接口失败丢特征）。"""
    out = _crypto_ml_deriv_defaults()
    if not isinstance(deriv, dict):
        return out
    try:
        if deriv.get("funding_rate") is not None:
            out["funding_pct"] = float(deriv["funding_rate"]) * 100.0
        if deriv.get("oi_change_pct") is not None:
            out["oi_change_24h"] = float(deriv["oi_change_pct"])
        if deriv.get("long_short_ratio") is not None:
            out["lsr_account"] = float(deriv["long_short_ratio"])
        if deriv.get("top_long_short_ratio") is not None:
            out["top_lsr_account"] = float(deriv["top_long_short_ratio"])
        lq, sq = deriv.get("long_liq_usd"), deriv.get("short_liq_usd")
        if lq is not None or sq is not None:
            lq = float(lq or 0.0)
            sq = float(sq or 0.0)
            if lq + sq > 0:
                out["liq_imbalance"] = (lq - sq) / (lq + sq)
        if deriv.get("basis_rate") is not None:
            out["basis_pct"] = float(deriv["basis_rate"])
    except Exception:
        pass
    return out


def _crypto_regime_from_features(row):
    """加密趋势/波动状态模型（单币种趋势状态代理）：risk_on / neutral / risk_off。"""
    try:
        ret24 = float(row.get("ret24", 0.0) or 0.0)
        ema_slope = float(row.get("ema_slope", 0.0) or 0.0)
        ema20_dist = float(row.get("ema20_dist", 0.0) or 0.0)
        vol20 = float(row.get("vol20", 2.0) or 2.0)
    except Exception:
        ret24, ema_slope, ema20_dist, vol20 = 0.0, 0.0, 0.0, 2.0
    score = 50.0 + max(-20.0, min(20.0, ret24 * 3.0)) + max(-15.0, min(15.0, ema_slope * 20.0)) \
        + max(-10.0, min(10.0, ema20_dist * 3.0)) - max(0.0, min(18.0, (vol20 - 2.0) * 5.0))
    score = float(max(0.0, min(100.0, score)))
    if score >= 60 and ema20_dist > 0.2 and vol20 < 4.5:
        code, label, mult = 2, "趋势偏多", 1.0
    elif score <= 40 or (ret24 < -2.0 and ema_slope < 0):
        code, label, mult = 0, "趋势偏空", 0.5
    else:
        code, label, mult = 1, "震荡分化", 0.75
    return {"code": code, "label": label, "score": round(score, 1), "position_mult": mult}


def _crypto_ml_meta_file():
    return BASE / "reports" / "crypto_ml.json"


def _crypto_ml_model_file():
    return BASE / "reports" / "crypto_lgbm.txt"


def _crypto_ml_feature_frame(df, deriv=None, symbol=None, market=None):
    """从带指标的 K 线构造与 LightGBM 对齐的特征矩阵（向量化，可用于历史与实时）。
    deriv: 实时衍生品快照 dict（可选）；若给出则用最新值覆盖最后一行衍生品特征。
    symbol: 标的（可选）；给出时附加从微观结构样本档对齐的历史微观特征列。
    market: 实时市场上下文 dict（crypto_market_context 输出，可选）；给出时覆盖最后一行市场宽度/BTC 特征。"""
    if "rsi" not in df.columns:
        df = add_indicators(df)
    c = df["close"]
    f = pd.DataFrame(index=df.index)
    f["ret1"] = c.pct_change() * 100
    f["ret4"] = c.pct_change(4) * 100
    f["ret24"] = c.pct_change(24) * 100
    f["ema20_dist"] = (c / df["ema20"] - 1.0) * 100
    f["ema50_dist"] = (c / df["ema50"] - 1.0) * 100
    f["ema_slope"] = df["ema20_slope"]
    f["macd_hist_bp"] = df["macd_hist"] / c * 10000
    f["macd_delta_bp"] = (df["macd_hist"] - df["macd_hist_prev"]) / c * 10000
    f["rsi"] = df["rsi"]
    f["bb_pct"] = df["bb_pct"]
    f["vol_ratio"] = df["vol_ratio"]
    f["atr_pct"] = df["atr"] / c * 100
    f["vol20"] = c.pct_change().rolling(20).std() * 100
    f["ret24_vol_adj"] = f["ret24"] / (f["vol20"] + 1e-6)
    f["mom_accel"] = f["ret4"] - f["ret24"] / 6.0
    f["trend_strength"] = f["ema20_dist"] - f["ema50_dist"]
    fac = _crypto_df_factor_columns(df)
    for k, v in fac.items():
        f["f_" + k] = v
    # 衍生品历史特征（训练时 df 已由 _align_deriv 合并；实时由 deriv 快照覆盖最后一行）
    d = _crypto_ml_deriv_defaults()
    for k, v in d.items():
        if k in df.columns:
            f[k] = pd.to_numeric(df[k], errors="coerce").fillna(v)
        else:
            f[k] = v
    if isinstance(deriv, dict) and len(f):
        dd = _crypto_deriv_features_from_dict(deriv)
        for k, v in dd.items():
            f.iloc[-1, f.columns.get_loc(k)] = v
    # 全市场宽度 + BTC 上下文：默认中性值（训练侧由 crypto_model_v3._attach_market_features 按时间戳横截面回填；
    # 实时推理侧由 crypto_market_context 提供最新值覆盖最后一行）
    for k, dv in CRYPTO_MKT_DEFAULTS.items():
        f[k] = dv
    if isinstance(market, dict) and len(f):
        for k in CRYPTO_MKT_FEATURES:
            try:
                v = float(market.get(k, CRYPTO_MKT_DEFAULTS[k]))
                if np.isfinite(v):
                    f.iloc[-1, f.columns.get_loc(k)] = v
            except Exception:
                pass
    # 微观结构历史特征（P0）：来自 microstructure_samples.jsonl 的小时聚合，无样本时中性默认值
    try:
        import radar_micro_features as _mf
        ts_ms = pd.to_numeric(df["ts"], errors="coerce").to_numpy(dtype="int64") if "ts" in df.columns else None
        f = _mf.attach(f, ts_ms, symbol)
    except Exception:
        pass
    return f.replace([np.inf, -np.inf], np.nan)


_CRYPTO_MKT_CTX = {"key": None, "ts": 0.0, "ctx": None}


def crypto_market_context(md, cfg, max_age_sec=600, force=False):
    """全市场宽度 + BTC 上下文实时快照（config.symbols 各币 1h K 线并行拉取，进程内缓存 10 分钟）。
    口径与训练 crypto_model_v3._attach_market_features 对齐：mkt_* 为横截面聚合，btc_* 取 BTC/USDT。"""
    import time
    from concurrent.futures import ThreadPoolExecutor

    syms = list(dict.fromkeys(list(cfg.get("symbols") or []) + ["BTC/USDT"]))
    key = tuple(syms)
    now_t = time.time()
    if not force and _CRYPTO_MKT_CTX.get("ctx") and _CRYPTO_MKT_CTX.get("key") == key \
            and now_t - float(_CRYPTO_MKT_CTX.get("ts") or 0.0) < max_age_sec:
        return dict(_CRYPTO_MKT_CTX["ctx"])

    def _one(sym):
        df = None
        try:
            if hasattr(md, "_rest_ohlcv"):
                df = md._rest_ohlcv(sym, "1h", 120)
        except Exception:
            df = None
        if df is None or len(df) < 30:
            try:
                df, _ = md.ohlcv(sym, "1h", 120)
            except Exception:
                return sym, None
        try:
            df = add_indicators(df)
            c = pd.to_numeric(df["close"], errors="coerce").astype(float)
            ret24 = (float(c.iloc[-1]) / float(c.iloc[-25]) - 1.0) * 100.0 if len(c) > 25 else 0.0
            ema20 = float(df["ema20"].iloc[-1]) if "ema20" in df.columns else float(c.iloc[-1])
            ema20_dist = (float(c.iloc[-1]) / ema20 - 1.0) * 100.0 if ema20 else 0.0
            v = float(c.pct_change().rolling(20).std().iloc[-1] * 100.0)
            return sym, {"ret24": ret24 if np.isfinite(ret24) else 0.0,
                         "ema20_dist": ema20_dist if np.isfinite(ema20_dist) else 0.0,
                         "vol20": v if np.isfinite(v) else 2.0}
        except Exception:
            return sym, None

    rows = {}
    try:
        with ThreadPoolExecutor(max_workers=min(6, max(2, len(syms)))) as ex:
            for sym, val in ex.map(_one, syms):
                if val is not None:
                    rows[sym] = val
    except Exception:
        rows = {}
    ctx = dict(CRYPTO_MKT_DEFAULTS)
    if rows:
        rets = [v["ret24"] for v in rows.values()]
        vols = [v["vol20"] for v in rows.values()]
        ctx["mkt_breadth"] = float(sum(1 for x in rets if x > 0)) / max(1, len(rets))
        ctx["mkt_ret24"] = float(np.mean(rets))
        ctx["mkt_vol20"] = float(np.mean(vols)) if vols else 2.0
        b = rows.get("BTC/USDT") or {}
        ctx["btc_ret24"] = float(b.get("ret24", ctx["mkt_ret24"]))
        ctx["btc_ema20_dist"] = float(b.get("ema20_dist", 0.0))
        ctx["btc_vol20"] = float(b.get("vol20", ctx["mkt_vol20"]))
        _CRYPTO_MKT_CTX.update(key=key, ts=now_t, ctx=dict(ctx))
    return ctx


_CRYPTO_ML_CACHE = {"ts": None, "meta": None, "models": None}


def load_crypto_ml(max_age_hours=168):
    """读取加密 v3 模型（回归+元标签+分状态专家，多周期）；过期/回退/未通过验证返回 None。"""
    p = _crypto_ml_meta_file()
    if not p.exists():
        return None
    try:
        meta = json.loads(p.read_text(encoding="utf-8"))
        if not meta.get("active") or meta.get("auto_rollback"):
            return None
        ts = datetime.strptime(meta.get("ts", ""), "%Y-%m-%d %H:%M:%S")
        age_h = (now_cn().replace(tzinfo=None) - ts).total_seconds() / 3600.0
        if age_h > max_age_hours:
            return None
        mbyh = meta.get("models_by_horizon") or {}
        if not mbyh:
            return None
        if _CRYPTO_ML_CACHE["ts"] != meta.get("ts") or not _CRYPTO_ML_CACHE["models"]:
            import radar_ml
            models = {}
            for h_str, ent in mbyh.items():
                pack = {}
                for key, files in (ent or {}).items():
                    try:
                        reg = radar_ml.load_model(BASE / "reports" / files["reg"])
                        meta_m = radar_ml.load_model(BASE / "reports" / files["meta"])
                        if reg is not None and meta_m is not None:
                            pack[key] = {"reg": reg, "meta": meta_m}
                    except Exception:
                        continue
                if pack:
                    models[int(h_str)] = pack
            if not models:
                return None
            _CRYPTO_ML_CACHE.update(ts=meta.get("ts"), meta=meta, models=models)
        return _CRYPTO_ML_CACHE["meta"], _CRYPTO_ML_CACHE["models"]
    except Exception:
        return None


def predict_crypto_ml(df, deriv=None, symbol=None, market=None):
    """加密 v3 实时推理：多周期回归预期净收益 + 校准成功概率 + 状态专家选择。"""
    loaded = load_crypto_ml()
    if not loaded:
        return {"active": False, "reason": "ML模型未训练/未通过样本外验证/已过期/已回退"}
    meta, models = loaded
    try:
        import radar_ml
        cols = meta.get("feature_cols") or CRYPTO_ML_FEATURES
        feats = _crypto_ml_feature_frame(df, deriv=deriv, symbol=symbol, market=market)
        if len(feats) == 0:
            return {"active": False, "reason": "实时特征为空"}
        if any(c not in feats.columns for c in cols):
            return {"active": False, "reason": "实时特征缺失"}
        row = feats.iloc[[-1]].copy()
        fills = meta.get("fill_values") or _crypto_ml_deriv_defaults()
        for c in cols:
            v = pd.to_numeric(row[c], errors="coerce").iloc[0]
            if not np.isfinite(v):
                row[c] = float(fills.get(c, 0.0))
        rlast = feats.iloc[-1]
        rg = _crypto_regime_from_features(rlast)
        rc = int(rg.get("code", 1))
        horizons = meta.get("horizons") or list(models.keys())
        sel_by_h = meta.get("regime_selected_by_h") or {}
        primary = int(meta.get("horizon_bars", 24))
        probs, regs, details = [], [], {}
        for h in horizons:
            pack = models.get(int(h))
            if not pack:
                continue
            regsel = sel_by_h.get(str(h))
            if not regsel and int(h) == primary:
                regsel = meta.get("regime_selected") or {}
            regsel = regsel or {}
            fam = regsel.get(str(rc), "pool")
            pp = pack.get(f"expert_{rc}") if fam == "expert" else None
            if pp is None:
                pp = pack.get("pool")
            if pp is None:
                continue
            reg_out = pp["reg"].predict(row[cols])
            meta_out = pp["meta"].predict(row[cols])
            reg_p = float(reg_out[0]) if len(reg_out) else 0.0
            meta_p = float(meta_out[0]) if len(meta_out) else 0.5
            probs.append(meta_p)
            regs.append(reg_p)
            details[str(h)] = {"meta_raw": round(meta_p, 4), "expected_return_pct": round(reg_p, 3), "family": fam}
        if not probs:
            return {"active": False, "reason": "ML推理失败"}
        raw_prob = float(np.mean(probs))
        cal = radar_ml.apply_isotonic([raw_prob], meta.get("calibration") or [])
        prob = float(cal[0]) if len(cal) else raw_prob
        exp_ret = float(np.mean(regs)) if regs else 0.0
        return {
            "active": True, "applied": False,
            "prob": round(prob, 4), "raw_prob": round(raw_prob, 4),
            "expected_win_prob": round(prob, 4),
            "expected_return_pct": round(float(np.clip(exp_ret, -30, 30)), 3),
            "blend": float(meta.get("blend", 0.25)),
            "horizon_bars": primary,
            "horizons": horizons,
            "regime": rg,
            "model_family": details.get(str(primary), {}).get("family"),
            "horizons_detail": details,
            "ts": meta.get("ts"),
            "metrics": meta.get("metrics") or {},
            "risk_overlay": meta.get("risk_overlay_detail"),
            "model_type": meta.get("model_type"),
        }
    except Exception as e:
        return {"active": False, "reason": f"ML推理失败: {type(e).__name__}"}


def cmd_ml(md, cfg, args, symbols):
    """加密模型 v3：多周期方向收益/元标签·成本/衍生品特征/状态专家/漂移回退（委托 crypto_model_v3）。"""
    import crypto_model_v3
    rep = crypto_model_v3.run_crypto_ml(md, cfg, symbols)
    return 0 if rep is not None else 1

def cmd_review(md, cfg, args, symbols):
    """第三阶段：加密每日 AI 复盘（大盘/信号/新闻标题摘要），每天生成一次并推送钉钉。"""
    import radar_ai

    reports = BASE / "reports"
    reports.mkdir(exist_ok=True)
    today = now_cn().strftime("%Y-%m-%d")
    cache_path = reports / "crypto_daily_review.json"
    cached = {}
    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cached = {}
    if not args.force and cached.get("date") == today and cached.get("text"):
        if cached.get("source") == "llm":
            print("[review] 今日加密 AI 复盘已生成，跳过重复调用")
            return 0
        # 规则降级结果不让它占满全天：距今不足 30 分钟则跳过，否则允许重试大模型
        try:
            ts = datetime.strptime(str(cached.get("ts", "")), "%Y-%m-%d %H:%M:%S")
            if (now_cn().replace(tzinfo=None) - ts).total_seconds() < 1800:
                print("[review] 今日复盘已降级生成，30 分钟后自动重试大模型")
                return 0
        except Exception:
            pass
    analyses = []
    for sym in symbols:
        try:
            analyses.append(analyze_symbol(md, sym, cfg))
        except Exception as e:
            print(f"[review] {sym} 拉取失败: {e}", file=sys.stderr)
    if not analyses:
        return 1
    apply_crypto_phase1(analyses, cfg)
    ai_cfg = cfg.get("ai", {})
    news = radar_ai.fetch_rss_headlines(
        ai_cfg.get("rss_urls") or [
            "https://www.coindesk.com/arc/outboundfeeds/rss/",
            "https://cointelegraph.com/rss",
        ],
        keywords=[s.split("/")[0] for s in symbols] + ["crypto", "bitcoin", "ethereum", "sec", "etf", "fed"],
        limit=int(ai_cfg.get("news_limit", 8)),
    )
    lines = []
    for a in analyses:
        p = a["plan"]
        ml = a.get("ml") or {}
        ml_txt = f" ML 24~48h偏涨概率{ml['prob']*100:.0f}%" if ml.get("active") else ""
        lines.append(
            f"{a['symbol']} 现价{a['price']:.6g} 24h{a['chg24h']:+.2f}% 综合分{a['score']}({a['label']}) "
            f"等级{a.get('level_label','-')} 置信度{a.get('confidence','-')} RSI{a['rsi']:.0f} 策略{p['direction']}{ml_txt}"
        )
    news_lines = "\n".join(f"- [{n['source']}] {n['title']}" for n in news) or "（RSS 暂无可用新闻，仅依据行情数据复盘）"
    prompt = (
        "你是加密市场量化复盘助手。以下是系统实时计算的多因子信号与最新抓取的新闻标题：\n\n"
        + "\n".join(lines)
        + "\n\n新闻标题（仅标题，未读正文；如无法确认影响请明确说“标题层面”）：\n"
        + news_lines
        + "\n\n请输出中文每日复盘，分三段：\n"
        "1) 市场与信号：哪些币偏多/偏空、关键位与仓位纪律（不要编造表外价格）；\n"
        "2) 新闻摘要：把最相关的 2-4 条新闻各用一句话概括，并说明可能影响的币种（区分事实与推断）；\n"
        "3) 今日风险与观察清单：2-3 条可执行观察点。\n"
        "不超过 420 字，结尾写“以上仅为模型信号与新闻标题解读，不构成投资建议”。"
    )
    text = radar_ai.llm_chat(ai_cfg, "你是严谨的加密货币量化复盘助手，只依据提供的数据说话，不承诺收益。", prompt, max_tokens=int(ai_cfg.get("review_max_tokens", 2400)))
    if text:
        source = "llm"
        summary = text
    else:
        source = "rule"
        summary = (
            f"今日规则复盘：{len(analyses)} 个标的中，偏多 {sum(1 for a in analyses if a['score'] >= cfg['thresholds']['bull'])} 个、"
            f"偏空 {sum(1 for a in analyses if a['score'] <= cfg['thresholds']['bear'])} 个；"
            f"信号等级 P1 {sum(1 for a in analyses if a.get('level') == 'P1')} 个。"
            "大模型接口不可用时已自动降级为规则摘要；以上不构成投资建议。"
        )
    doc = {
        "date": today, "ts": now_cn().strftime("%Y-%m-%d %H:%M:%S"), "source": source,
        "text": summary, "news": news, "signals": [
            {"symbol": a["symbol"], "score": a["score"], "label": a["label"], "level": a.get("level"),
             "prob_text": (f"{a['ml']['prob']*100:.0f}%" if a.get("ml", {}).get("active") else "-")}
            for a in analyses
        ],
    }
    cache_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    md_lines = [f"# CryptoRadar 加密每日 AI 复盘 · {today}", "", f"- 生成时间：{doc['ts']}（北京时间）", f"- 来源：{'大模型' if source == 'llm' else '规则降级'}", "", summary, ""]
    if news:
        md_lines += ["## 新闻标题", ""] + [f"- [{n['source']}] {n['title']}" for n in news]
    (reports / "crypto-daily-review.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    if source == "llm":
        title = f"CryptoRadar 加密每日复盘 {today}"
        body = f"### CryptoRadar 加密每日复盘 · {today}\n\n{summary}"
        if args.dry_run:
            print("[dry-run] 加密每日复盘：\n" + body)
            return 0
        ok, msg = send_dingtalk(cfg, title, body)
        print(f"[review] 钉钉推送{'成功' if ok else '失败'}: {msg}")
        try:
            with open(reports / "notify.log", "a", encoding="utf-8") as f:
                f.write(f"[{doc['ts']}] daily-review push={'ok' if ok else 'fail '+str(msg)} source=llm\n")
        except Exception:
            pass
        return 0 if ok else 1
    print("[review] LLM 不可用，已生成规则降级报告（不推送）")
    return 0


def cmd_backtest(md, cfg, args, symbols):
    bt = cfg["backtest"]
    tf = bt.get("timeframe", "1h")
    bars = int(bt.get("bars", 1000))
    fee = float(bt.get("fee_pct", 0.1)) / 100
    entry_long = bt.get("entry_score", 70)
    entry_short = bt.get("short_entry_score", 30)
    exit_long = bt.get("exit_score_long", 42)
    exit_short = bt.get("exit_score_short", 58)
    max_hold = int(bt.get("max_hold_bars", 48))
    stop_atr = float(bt.get("stop_atr", 1.5))
    tp_r = float(bt.get("tp_r", 2.5))
    trend_filter = bool(bt.get("trend_filter", True))
    long_vol_filter = bool(bt.get("long_vol_filter", True))
    long_rsi_max = float(bt.get("long_rsi_max", 70))

    all_rs = []
    all_side = {"long": [], "short": []}
    rows = []
    factor_data = []
    lines = []
    ts = now_cn().strftime("%Y-%m-%d %H:%M")
    lines.append(f"# CryptoRadar 信号回测 · {ts} (北京时间)")
    lines.append("")
    lines.append(
        f"- 周期：{tf}，每标的取最近 {bars} 根 K 线；做多：分数≥{entry_long} 且收盘>EMA50、RSI<{long_rsi_max:g}、放量(量比>1)；"
        f"做空：分数≤{entry_short} 且收盘<EMA50；"
    )
    lines.append(
        f"- 离场：止损 {stop_atr:g}×ATR / 止盈 {tp_r:g}R / 信号回落（多≤{exit_long}、空≥{exit_short}）/ 最长持有 {max_hold} 根；单边手续费 {bt.get('fee_pct')}%"
    )
    lines.append("")

    for sym in symbols:
        try:
            df, exid = md.ohlcv(sym, tf, limit=bars)
        except Exception as e:
            print(f"[error] {sym}: {e}", file=sys.stderr)
            continue
        df = add_indicators(df)
        df["score"] = df.apply(lambda r: score_row(r, None)[0], axis=1)
        factor_data.append((sym, df, _crypto_df_factor_columns(df)))
        n = len(df)
        trades = []
        side_rs = {"long": [], "short": []}
        i = 60
        while i < n - 2:
            s = float(df["score"].iat[i])
            c_i = float(df["close"].iat[i])
            e50 = float(df["ema50"].iat[i])
            rsi_i = float(df["rsi"].iat[i])
            vr_i = float(df["vol_ratio"].iat[i])
            side = None
            if s >= entry_long:
                ok = (not trend_filter or c_i > e50) and (not long_vol_filter or vr_i > 1.0) and rsi_i < long_rsi_max
                if ok:
                    side = "long"
            elif s <= entry_short:
                if not trend_filter or c_i < e50:
                    side = "short"
            if side:
                entry = float(df["open"].iat[i + 1])
                atr = max(float(df["atr"].iat[i]), entry * 0.0005)
                if side == "long":
                    stop = entry - stop_atr * atr
                else:
                    stop = entry + stop_atr * atr
                risk = abs(entry - stop)
                if risk <= 0:
                    i += 1
                    continue
                target = entry + tp_r * risk if side == "long" else entry - tp_r * risk
                exit_price = None
                exit_idx = None
                for j in range(i + 1, min(i + 1 + max_hold, n)):
                    hi = float(df["high"].iat[j])
                    lo = float(df["low"].iat[j])
                    sj = float(df["score"].iat[j])
                    if side == "long":
                        if lo <= stop:
                            exit_price, exit_idx = stop, j
                            break
                        if hi >= target:
                            exit_price, exit_idx = target, j
                            break
                        if sj <= exit_long:
                            exit_price, exit_idx = float(df["close"].iat[j]), j
                            break
                    else:
                        if hi >= stop:
                            exit_price, exit_idx = stop, j
                            break
                        if lo <= target:
                            exit_price, exit_idx = target, j
                            break
                        if sj >= exit_short:
                            exit_price, exit_idx = float(df["close"].iat[j]), j
                            break
                if exit_price is None:
                    exit_idx = min(i + max_hold, n - 1)
                    exit_price = float(df["close"].iat[exit_idx])
                gross = (exit_price - entry) if side == "long" else (entry - exit_price)
                fees = (entry + exit_price) * fee
                r = (gross - fees) / risk
                trades.append(r)
                side_rs[side].append(r)
                i = exit_idx + 1
            else:
                i += 1

        def max_dd(rs):
            eq = 0.0
            peak = 0.0
            mdd = 0.0
            for x in rs:
                eq += x
                peak = max(peak, eq)
                mdd = min(mdd, eq - peak)
            return mdd

        if trades:
            wins = sum(1 for r in trades if r > 0)
            winrate = wins / len(trades) * 100
            total_r = sum(trades)
            avg_r = total_r / len(trades)
            mdd = max_dd(trades)
        else:
            winrate = total_r = avg_r = mdd = 0.0
        bh = (float(df["close"].iloc[-1]) / float(df["close"].iloc[60]) - 1) * 100 if n > 61 else 0.0
        all_rs.extend(trades)
        all_side["long"].extend(side_rs["long"])
        all_side["short"].extend(side_rs["short"])
        rows.append(
            (
                sym,
                len(trades),
                winrate,
                total_r,
                avg_r,
                mdd,
                len(side_rs["long"]),
                sum(side_rs["long"]),
                len(side_rs["short"]),
                sum(side_rs["short"]),
                bh,
            )
        )
        lines.append(
            f"- **{sym}**：{len(trades)} 笔，胜率 {winrate:.0f}%，累计 {total_r:+.2f}R，单笔均值 {avg_r:+.2f}R，最大回撤 {mdd:.2f}R；"
            f"多头 {len(side_rs['long'])} 笔 {sum(side_rs['long']):+.1f}R，空头 {len(side_rs['short'])} 笔 {sum(side_rs['short']):+.1f}R；同期买入持有 {bh:+.1f}%"
        )

    # ---- 第二阶段：因子 IC 与建议权重 ----
    p2 = phase2_cfg(cfg)
    h = int(p2.get("ic_horizon_bars", 4))
    base_w = _normalize_factor_weights(p2.get("factor_weights"))
    ic_keys = ("trend", "macd", "rsi", "boll", "volume")
    pairs = {k: ([], []) for k in ic_keys}
    for sym, df, fcols in factor_data:
        fwd = (df["close"].shift(-h) / df["close"].replace(0, np.nan) - 1.0) * 100.0
        mask = (df.index >= 60) & fwd.notna()
        if not mask.any():
            continue
        for k in ic_keys:
            pairs[k][0].extend(fcols[k][mask].tolist())
            pairs[k][1].extend(fwd[mask].tolist())
    ic_result = {}
    for k, (xs, ys) in pairs.items():
        ic, n = _spearman_ic(xs, ys)
        ic_result[k] = {"ic": round(ic, 4), "samples": n}
    ic_map = {k: max(0.0, ic_result[k]["ic"]) for k in ic_keys}
    suggested = _ic_suggested_weights(base_w, ic_map, p2.get("max_weight_mult", 1.8)) if sum(ic_map.values()) > 1e-9 else dict(base_w)
    active = _blend_factor_weights(base_w, suggested, p2.get("ic_blend", 0.35)) if p2.get("enabled", True) else base_w
    bt_summary = {
        "trades": len(all_rs),
        "winrate": round((sum(1 for r in all_rs if r > 0) / len(all_rs) * 100) if all_rs else 0.0, 1),
        "total_r": round(sum(all_rs), 2),
        "avg_r": round((sum(all_rs) / len(all_rs)) if all_rs else 0.0, 2),
        "max_dd_r": round(_max_drawdown_r(all_rs), 2),
        "by_symbol": [
            {"symbol": r[0], "trades": r[1], "winrate": round(r[2], 1), "total_r": round(r[3], 2),
             "avg_r": round(r[4], 2), "max_dd_r": round(r[5], 2), "buy_hold_pct": round(r[10], 1)}
            for r in rows
        ],
    }
    ic_report = {
        "ts": now_cn().strftime("%Y-%m-%d %H:%M"),
        "market": "crypto",
        "timeframe": tf,
        "horizon_bars": h,
        "samples": max((v["samples"] for v in ic_result.values()), default=0),
        "factor_ic": ic_result,
        "base_weights": base_w,
        "suggested_weights": suggested,
        "active_weights": active,
        "backtest": bt_summary,
    }
    save_factor_ic("crypto", ic_report)
    lines.append("")
    lines.append(f"## 因子 IC（{tf}，未来 {h} 根收益，Spearman）")
    for k in FACTOR_KEYS:
        if k in ic_result:
            icon = "正" if ic_result[k]["ic"] > 0 else "负"
            lines.append(f"- {k}：IC {ic_result[k]['ic']:+.4f}（{icon}向，样本 {ic_result[k]['samples']}）")
    lines.append("- 建议权重：" + " / ".join(f"{k} {suggested[k]:.1f}%" for k in FACTOR_KEYS))
    lines.append("- 下场生效权重：" + " / ".join(f"{k} {active[k]:.1f}%" for k in FACTOR_KEYS))

    print("=" * 108)
    print(f" CryptoRadar 信号回测 | {ts} | {tf} × {bars} 根 | 手续费 {bt.get('fee_pct')}%/边 | 含趋势/量能过滤")
    print("=" * 108)
    print(
        pad("币种", 10)
        + pad("交易数", 7, "right")
        + pad("胜率", 7, "right")
        + pad("累计R", 8, "right")
        + pad("单笔均R", 8, "right")
        + pad("最大回撤R", 10, "right")
        + pad("多头(笔/R)", 14, "right")
        + pad("空头(笔/R)", 14, "right")
        + pad("买入持有", 10, "right")
    )
    print("-" * 108)
    for row in rows:
        sym, cnt, wr, tr, ar, md_, ln, lr, sn, sr, bh_ = row
        print(
            pad(sym, 10)
            + pad(cnt, 7, "right")
            + pad(f"{wr:.0f}%", 7, "right")
            + pad(f"{tr:+.2f}", 8, "right")
            + pad(f"{ar:+.2f}", 8, "right")
            + pad(f"{md_:.2f}", 10, "right")
            + pad(f"{ln}笔 {lr:+.1f}R", 14, "right")
            + pad(f"{sn}笔 {sr:+.1f}R", 14, "right")
            + pad(f"{bh_:+.1f}%", 10, "right")
        )
    print("-" * 108)
    if all_rs:
        wins = sum(1 for r in all_rs if r > 0)
        ln, lr = len(all_side["long"]), sum(all_side["long"])
        sn, sr = len(all_side["short"]), sum(all_side["short"])
        print(
            f" 合计：{len(all_rs)} 笔，胜率 {wins / len(all_rs) * 100:.0f}%，累计 {sum(all_rs):+.2f}R，单笔均值 {sum(all_rs) / len(all_rs):+.2f}R | "
            f"多头 {ln} 笔 {lr:+.1f}R | 空头 {sn} 笔 {sr:+.1f}R"
        )
        lines.append("")
        lines.append(
            f"**合计**：{len(all_rs)} 笔，胜率 {wins / len(all_rs) * 100:.0f}%，累计 {sum(all_rs):+.2f}R，单笔均值 {sum(all_rs) / len(all_rs):+.2f}R；"
            f"多头 {ln} 笔 {lr:+.1f}R，空头 {sn} 笔 {sr:+.1f}R"
        )
    print("=" * 108)
    print(" 注：R = 单笔盈亏 ÷ 初始风险(入场-止损)，仅历史统计，不代表未来收益。")
    lines.append("")
    lines.append("> 历史回测不代表未来表现，仅供学习研究，不构成投资建议。")
    reports = BASE / "reports"
    reports.mkdir(exist_ok=True)
    rp = reports / f"backtest-{now_cn().strftime('%Y%m%d-%H%M')}.md"
    rp.write_text("\n".join(lines), encoding="utf-8")
    (reports / "backtest-latest.md").write_text("\n".join(lines), encoding="utf-8")
    print(f" 回测报告已保存: {rp}；因子IC已写入 reports/crypto_factor_ic.json")
    print(" 因子IC: " + " ".join(f"{k}={ic_result[k]['ic']:+.3f}" for k in ic_result))
    print(" 下场生效权重: " + " ".join(f"{k}={active[k]:.1f}" for k in FACTOR_KEYS))
    return 0


def crypto_phase2_panel(analyses, cfg):
    """第二阶段：加密风险面板 + 因子权重/IC/回测摘要。"""
    from html import escape

    if not analyses:
        return ""
    regime = (analyses[0].get("regime") or {})
    n = len(analyses)
    breadth = sum(1 for a in analyses if _finite(a.get("chg24h")) > 0) / max(n, 1)
    frs = []
    crowds = []
    for a in analyses:
        d = a.get("derivatives") or {}
        if d.get("funding_rate") is not None:
            frs.append(float(d["funding_rate"]))
        c = (a.get("crowding") or {}).get("score")
        if c is not None:
            crowds.append(float(c))
    avg_fr = sum(frs) / len(frs) if frs else 0.0
    avg_crowd = sum(crowds) / len(crowds) if crowds else 50.0
    crowd_lbl = "多头拥挤" if avg_crowd >= 68 else ("空头拥挤" if avg_crowd <= 32 else "中性")
    ext = avg_crowd >= 68 or avg_crowd <= 32
    pts = 0
    pts += 1 if regime.get("vol") == "高" else 0
    pts += 1 if ext else 0
    pts += 1 if breadth < 0.4 else 0
    pts += 1 if regime.get("code") == "risk_off" else 0
    risk_lv = "高" if pts >= 3 else ("中" if pts >= 2 else "低")
    max_pos = {"高": "≤20%", "中": "≤45%", "低": "≤65%"}.get(risk_lv, "-")
    fm = (analyses[0].get("factor_model") or {}).get("weights") or _normalize_factor_weights(phase2_cfg(cfg).get("factor_weights"))
    rep = load_factor_ic("crypto")
    ic_html = ""
    if rep:
        ic_items = []
        for k, v in (rep.get("factor_ic") or {}).items():
            if isinstance(v, dict) and v.get("ic") is not None:
                color = "#16c784" if float(v["ic"]) > 0 else "#ea3943"
                ic_items.append(f'<span class="tag" style="color:{color}">{escape(k)} IC {float(v["ic"]):+.3f}</span>')
        bt = rep.get("backtest") or {}
        bt_txt = ""
        if bt.get("trades") is not None:
            bt_txt = (f'回测：{bt.get("trades")} 笔｜胜率 {bt.get("winrate")}%｜累计 {bt.get("total_r"):+}R｜'
                      f'单笔均值 {bt.get("avg_r"):+}R｜最大回撤 {bt.get("max_dd_r")}R')
        ic_html = (f'<div class="tags" style="margin-top:8px">{"".join(ic_items)}</div>'
                   f'<div class="note" style="margin-top:5px">{escape(bt_txt)}（{escape(str(rep.get("ts", "-")))}，{escape(str(rep.get("timeframe", "1h")))}·未来{rep.get("horizon_bars", 4)}根）</div>')
    weights_txt = " / ".join(f"{k} {fm.get(k, 0):.0f}%" for k in FACTOR_KEYS)
    ml_html = ""
    try:
        mp = _crypto_ml_meta_file()
        if mp.exists():
            mj = json.loads(mp.read_text(encoding="utf-8"))
            mm = mj.get("metrics") or {}
            dr = mj.get("drift") or {}
            rb = mj.get("rollback") or {}
            sel_txt = json.dumps(mj.get("regime_selected") or {}, ensure_ascii=False)
            if mj.get("active"):
                ml_html = (f'<div class="note" style="margin-top:5px;color:#16c784">🤖 加密模型 v3 已启用：'
                           f'样本外 AUC {mm.get("auc", "-")}｜Rank IC {mm.get("rank_ic", "-")}｜'
                           f'Top10命中 {mm.get("top10_precision", "-")}（基准 {mm.get("base_precision", "-")}）｜'
                           f'融合权重 {float(mj.get("blend", 0.25))*100:.0f}%（{escape(str(mj.get("ts", "-"))) }）'
                           f'<br>特征：量价+衍生品（资金费率/OI/多空比/强平/基差）｜分状态选模 {escape(sel_txt)}</div>')
            else:
                ml_html = (f'<div class="note" style="margin-top:5px">🤖 加密模型 v3 未启用：'
                           f'{escape(str(mj.get("reason", "样本外未达标")))}（降级为规则模型）</div>')
            ml_html += (f'<div class="note" style="margin-top:4px">漂移监控：等级 {escape(str(dr.get("level", "-")))}'
                        f'（max PSI {dr.get("max_psi", "-")} / 均值 {dr.get("mean_psi", "-")}）｜'
                        f'自动回退：{"已触发 — " + escape(str(rb.get("reason", ""))) if rb.get("triggered") else "未触发"}</div>')
            try:
                ap = BASE / "reports" / "attribution_crypto.json"
                if ap.exists():
                    aj = json.loads(ap.read_text(encoding="utf-8"))
                    ars = aj.get("records") or []
                    ac = [r for r in ars if r.get("status") == "closed" and r.get("outcome_net_pct") is not None]
                    if ac:
                        wins = sum(1 for r in ac if float(r.get("outcome_net_pct") or 0) > 0)
                        avg = sum(float(r.get("outcome_net_pct") or 0) for r in ac) / len(ac)
                        ml_html += (f'<div class="note" style="margin-top:4px">前瞻归因：已平仓 {len(ac)} 条｜均值 {avg:+.2f}%｜胜率 {wins/len(ac)*100:.1f}%'
                                    f'（冠军-挑战者观察期见 reports/attribution-crypto.md）</div>')
                    else:
                        ml_html += f'<div class="note" style="margin-top:4px">前瞻归因：累计记录 {len(ars)} 条，暂无到期平仓样本</div>'
            except Exception:
                pass
    except Exception:
        ml_html = ""
    return (
        '<div class="panel"><h2>🛡️ 风险面板 · 因子模型（第二阶段）</h2>'
        '<div class="tags">'
        f'<span class="tag" style="color:{"#ea3943" if risk_lv == "高" else "#f0883e" if risk_lv == "中" else "#16c784"}">风险等级 {risk_lv}｜建议总仓位 {max_pos}</span>'
        f'<span class="tag">24h 上涨占比 {breadth * 100:.0f}%</span>'
        f'<span class="tag">平均资金费率 {avg_fr * 100:.4f}%</span>'
        f'<span class="tag">平均拥挤度 {avg_crowd:.0f}（{crowd_lbl}）</span>'
        '</div>'
        f'<div class="note" style="margin-top:7px">当前生效因子权重（IC 自适应）：{escape(weights_txt)}</div>'
        f'{ic_html}{ml_html}'
        '<div class="sm2" style="margin-top:6px">风险等级综合波动率、大盘状态、上涨广度与衍生品拥挤度；拥挤度≥68 追多会降置信，≤32 空头拥挤会提示轧空风险。</div>'
        '</div>'
    )


def build_site_html(analyses, cfg):
    """生成手机端友好的盯盘看板（单文件、无外部依赖）"""
    from html import escape

    ts = now_cn().strftime("%Y-%m-%d %H:%M")
    exs = sorted({e for a in analyses for e in a["exchanges"]})
    regime = (analyses[0].get("regime") if analyses else {}) or {}
    hist = load_signal_history(signal_history_file("crypto"))
    summary = summarize_signal_history(hist, "crypto")
    history_html = signal_summary_html(summary, "📋 加密信号成绩单")

    def color_of(score):
        if score >= 72:
            return "#16c784"
        if score >= 60:
            return "#3ddc97"
        if score > 40:
            return "#9aa4b2"
        if score > 28:
            return "#ff9f6b"
        return "#ea3943"

    def level_color(lv):
        return {"P1": "#f0883e", "P2": "#58a6ff", "P3": "#8b949e"}.get(lv, "#8b949e")

    cards = []
    for a in analyses:
        p = a["plan"]
        c = color_of(a["score"])
        chg_c = "#16c784" if a["chg24h"] >= 0 else "#ea3943"
        lv = a.get("level", "P3")
        lv_c = level_color(lv)
        conf = a.get("confidence", 50)
        conf_lbl = a.get("confidence_label", confidence_label(conf))
        if p["direction"] != "观望":
            plan_html = (
                f'<div class="plan"><div class="dir">{escape(str(p["direction"]))} · 仓位 {p["position_pct"]:.1f}%</div>'
                f'<div class="kv"><span>入场</span><b>{escape(fmt_price(p["entry"]))}</b></div>'
                f'<div class="kv"><span>止损</span><b>{escape(fmt_price(p["stop"]))}</b></div>'
                f'<div class="kv"><span>止盈1</span><b>{escape(fmt_price(p["tp1"]))}</b></div>'
                f'<div class="kv"><span>止盈2</span><b>{escape(fmt_price(p["tp2"]))}</b></div>'
                f'<div class="kv"><span>盈亏比</span><b>{p.get("risk_reward", "-")}R</b></div>'
                + (f'<div class="note">胜率 {float(p.get("expected_win_prob", 0))*100:.0f}%（{escape(str(p.get("win_prob_source", "-")))}）'
                   f'｜期望 {float(p.get("expected_value_r", 0) or 0):+.2f}R / 扣成本 {float(p.get("expected_return_pct", 0) or 0):+.2f}%'
                   f'｜ATR {float(p.get("atr_pct", 0) or 0):.2f}%</div>' if p.get("expected_win_prob") is not None else "")
                + f'<div class="note">失效条件：{escape(str(a.get("invalidation", "-")))}</div></div>'
            )
        else:
            plan_html = (
                '<div class="plan"><div class="dir mute">观望</div>'
                f'<div class="note">等待关键位突破：{escape(str(a.get("invalidation", "-")))}</div></div>'
            )
        fund = ""
        if a.get("funding"):
            fund = f'<span class="tag">费率 {a["funding"]["rate"]*100:.4f}%</span>'
        deriv = a.get("derivatives") or {}
        if deriv.get("basis_rate") is not None:
            fund += f'<span class="tag">基差 {deriv["basis_rate"]:+.3f}%</span>'
        if deriv.get("oi_change_pct") is not None:
            fund += f'<span class="tag">持仓24h {deriv["oi_change_pct"]:+.1f}%</span>'
        cm = a.get("crowding") or {}
        crowd_tag = ""
        if cm:
            cm_c = "#ea3943" if cm.get("label") == "多头拥挤" else ("#16c784" if cm.get("label") == "空头拥挤" else "#8b949e")
            crowd_tag = f'<span class="tag" style="color:{cm_c}">拥挤度 {cm.get("score", 50):.0f}（{escape(str(cm.get("label", "中性")))}）</span>'
        micro = a.get("microstructure") or {}
        micro_tag = ""
        if micro.get("available"):
            ob = float(micro.get("orderbook_imbalance", 0) or 0)
            tk = float(micro.get("taker_buy_ratio", 0.5) or 0.5)
            mc = "#16c784" if (ob > 0.15 and tk > 0.55) else ("#ea3943" if (ob < -0.15 and tk < 0.45) else "#9aa4b2")
            micro_tag = (f'<span class="tag" style="color:{mc}">微观：盘口 {ob:+.2f}｜主买 {tk*100:.0f}%'
                         f'｜基差 {float(micro.get("cross_basis_pct", 0) or 0):+.3f}%</span>')
        veto = a.get("ml_veto")
        veto_tag = ""
        if veto:
            veto_tag = (f'<span class="tag" style="color:#ea3943;border:1px solid #ea3943">ML否决：胜率 '
                        f'{float(veto.get("win_prob", 0))*100:.0f}% &lt; {float(veto.get("threshold", 0))*100:.0f}% → 观察不推送</span>')
        tf = a["timeframes"]
        ml = a.get("ml") or {}
        ml_tag = ""
        if ml.get("active"):
            ml_tag = (f'<span class="tag" style="color:{"#16c784" if ml.get("prob", 0.5) >= 0.5 else "#ea3943"}">'
                      f'ML校准胜率 {float(ml.get("prob", 0.5))*100:.0f}% · 预期净收益 {float(ml.get("expected_return_pct", 0) or 0):+.2f}%</span>')
            if abs(float(a.get("score", 0)) - float(a.get("rule_score", a.get("score", 0)))) > 0.4:
                ml_tag += f'<span class="tag">规则分 {a.get("rule_score")}</span>'
        reasons_all = "；".join(a.get("reasons", [])[:4])
        risks_all = "；".join(a.get("risks", [])[:4])
        reasons = "；".join(a.get("reasons", [])[:2])
        risks = "；".join(a.get("risks", [])[:2])
        details_html = (
            f'<details class="sm2" style="margin-top:6px"><summary>查看完整信号依据 / 风险 / 失效条件</summary>'
            f'<div style="margin-top:4px">为什么推：{escape(reasons_all or "-")}</div>'
            f'<div>风险因子：{escape(risks_all or "-")}</div>'
            f'<div>失效条件：{escape(str(a.get("invalidation", "-")))}</div>'
            f'<div>模型：规则分 {a.get("rule_score", "-")} → 综合分 {a.get("score", "-")}｜'
            f'周期 {escape(str(a.get("horizon", "-")))}｜仓位缩放 ×{float((a.get("plan") or {}).get("risk_scale", 1.0) or 1.0):.2f}</div></details>'
        )
        cards.append(
            f"""<section class="card" style="border-top:3px solid {c}">
  <div class="top"><div class="sym">{escape(a['symbol'])}</div>
    <div class="score" style="color:{c}">{a['score']}<small>分</small></div></div>
  <div class="label" style="background:{c}22;color:{c}">{escape(a['label'])}</div>
  <div class="tags"><span class="tag" style="color:{lv_c};border:1px solid {lv_c}">{escape(a.get('level_label', level_label(lv)))}</span>
    <span class="tag">置信度 {conf}（{escape(conf_lbl)}）</span><span class="tag">周期 {escape(a.get('horizon', '-'))}</span>{crowd_tag}{ml_tag}{micro_tag}{veto_tag}</div>
  <div class="price-row"><span class="price">{escape(fmt_price(a['price']))}</span><span style="color:{chg_c}">{a['chg24h']:+.2f}%</span></div>
  <div class="tags"><span class="tag">RSI {a['rsi']:.0f}</span>{fund}<span class="tag">4h {tf['trend']['score']} / 1h {tf['main']['score']} / 15m {tf['entry']['score']}</span></div>
  <div class="note" style="margin-top:7px">理由：{escape(reasons or '-')}</div>
  <div class="note" style="color:#ff9f6b">风险：{escape(risks or '-')}</div>
  {plan_html}
  <div class="levels">支撑 {escape(f"{a['support']:.6g}")} · 压力 {escape(f"{a['resistance']:.6g}")}</div>
  {details_html}
</section>"""
        )

    body = "\n".join(cards)
    try:
        import radar_risk as _rr, radar_health as _rh, radar_registry as _rg, radar_attrib as _ra, radar_decisions as _rd
        extra_panels = (_rr.risk_panel_html("crypto") + _rh.health_panel_html("crypto")
                        + _ra.tracking_panel_html("crypto") + _ra.manual_positions_panel_html("crypto")
                        + _ra.history_panel_html("crypto") + _rd.panel_html("crypto") + _rg.registry_panel_html("crypto"))
    except Exception:
        extra_panels = ""
    regime_html = ""
    if regime:
        regime_html = (
            f'<div class="panel"><h2>🌐 加密大盘状态</h2>'
            f'<div class="note">当前：<b>{escape(str(regime.get("label", "-")))}</b>｜BTC 综合分 {regime.get("btc_score", "-")}｜'
            f'1h 波动率 {escape(str(regime.get("vol", "-")))}</div>'
            f'<div class="sm2">状态决定信号权重：风险偏好上行偏多、下行偏空、震荡分化要求多周期共振；信号等级 P1 强信号 / P2 预警关注 / P3 观察。</div></div>'
        )
    review_html = ""
    try:
        rp = BASE / "reports" / "crypto_daily_review.json"
        if rp.exists():
            rj = json.loads(rp.read_text(encoding="utf-8"))
            rtxt = str(rj.get("text") or "").strip()
            if rtxt:
                rtxt_html = escape(rtxt).replace("\n", "<br>")
                src = "大模型" if rj.get("source") == "llm" else "规则降级"
                review_html = (
                    '<div class="panel"><h2>🧠 加密每日 AI 复盘</h2>'
                    f'<div class="note" style="line-height:1.8">{rtxt_html}</div>'
                    f'<div class="sm2" style="margin-top:6px">生成于 {escape(str(rj.get("ts", "-")))} · 来源：{escape(src)} · 仅基于模型信号与新闻标题，不构成投资建议</div></div>'
                )
    except Exception:
        review_html = ""
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<meta http-equiv="refresh" content="120">
<title>CryptoRadar 盯盘看板</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#0d1117;color:#e6edf3;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;padding:14px 12px 30px;max-width:720px;margin:0 auto}}
h1{{font-size:19px;margin:0 0 4px}} h2{{font-size:15px;margin:0 0 8px}} .sub{{font-size:12px;color:#8b949e;margin-bottom:12px}}
.grid{{display:grid;grid-template-columns:1fr;gap:10px}}@media(min-width:620px){{.grid{{grid-template-columns:1fr 1fr}}}}
.card,.panel{{background:#161b22;border-radius:12px;padding:12px 13px;border:1px solid #21262d}}
.panel{{margin-top:10px}} .sm2{{font-size:11.5px;color:#8b949e;line-height:1.7}}
.top{{display:flex;justify-content:space-between;align-items:center}} .sym{{font-size:16px;font-weight:700}}
.score{{font-size:26px;font-weight:800;line-height:1}} .score small{{font-size:11px;margin-left:2px;font-weight:500}}
.label{{display:inline-block;font-size:12px;padding:2px 9px;border-radius:20px;margin-top:4px;font-weight:600}}
.price-row{{display:flex;gap:8px;align-items:baseline;margin-top:8px;font-size:15px;font-weight:600}}
.price{{font-size:19px}} .tags{{display:flex;flex-wrap:wrap;gap:5px;margin-top:8px}}
.tag{{font-size:11px;color:#8b949e;background:#21262d;padding:2px 7px;border-radius:6px}}
.plan{{margin-top:9px;background:#0d1117;border-radius:9px;padding:9px 10px}}
.dir{{font-size:13px;font-weight:700;color:#58a6ff;margin-bottom:5px}} .dir.mute{{color:#8b949e}}
.kv{{display:flex;justify-content:space-between;font-size:12.5px;padding:2px 0;color:#c9d1d9}} .kv span{{color:#8b949e}}
.note{{font-size:12px;color:#8b949e;line-height:1.6}} .levels{{font-size:11px;color:#8b949e;margin-top:7px}}
.legend{{font-size:11px;color:#8b949e;margin-top:14px;line-height:1.8}}
.foot{{font-size:11px;color:#6e7681;margin-top:12px;border-top:1px solid #21262d;padding-top:10px}}
.btns{{display:flex;gap:8px;margin:10px 0 4px;flex-wrap:wrap}}
.btn{{flex:1;min-width:130px;display:inline-flex;align-items:center;justify-content:center;gap:6px;padding:10px 12px;border-radius:10px;font-size:13px;font-weight:600;text-decoration:none;border:1px solid #30363d;background:#21262d;color:#e6edf3;cursor:pointer}}
.btn.primary{{background:#238636;border-color:#2ea043;color:#fff}}
.btn:active{{opacity:.75}}
.hint{{font-size:11.5px;color:#8b949e;margin:4px 0 2px;min-height:15px}}
{RUN_UI_CSS}
</style></head><body>
<h1>📡 CryptoRadar 盯盘看板</h1>
<div class="sub">更新于 {ts}（北京时间）· 数据源 {escape(', '.join(exs))} · 云端每 2 分钟巡检</div>
{run_ui_html('monitor', ts, cfg)}
{regime_html}
{extra_panels}
{crypto_phase2_panel(analyses, cfg)}
{review_html}
{history_html}
<div class="grid">
{body}
</div>
<div class="legend">评分区间：≥72 强烈看多 · 60~72 看多 · 40~60 中性 · 28~40 看空 · ≤28 强烈看空<br>参考位来自近 10 根 1h K 线；计划按账户 {cfg['risk']['account_usdt']} USDT、单笔风险 {cfg['risk']['risk_per_trade_pct']}% 测算。<br>第二阶段：六因子权重按最新因子 IC 自适应融合；衍生品拥挤度（资金费率/基差/持仓量/多空比）修正置信度；风险面板给出仓位上限参考。</div>
<div class="foot">⚠️ 以上分数与交易计划由公开行情数据自动计算，仅用于学习研究，不构成任何投资建议。加密货币波动剧烈，请自行控制仓位与风险。</div>
</body></html>
"""


def cmd_site(md, cfg, args, symbols):
    analyses = []
    for sym in symbols:
        try:
            analyses.append(analyze_symbol(md, sym, cfg))
        except Exception as e:
            print(f"[error] {sym}: {e}", file=sys.stderr)
    if not analyses:
        print("没有拿到任何数据，请检查网络或配置。")
        return 1
    apply_crypto_phase1(analyses, cfg)
    try:
        import radar_risk
        radar_risk.apply_portfolio_limits("crypto", analyses, cfg)
    except Exception as e:
        print(f"[site] 组合风控计算失败(不影响看板): {e}", file=sys.stderr)
    p1 = phase1_cfg(cfg)
    reports = BASE / "reports"
    reports.mkdir(exist_ok=True)
    md_text = build_report(analyses, None, cfg)
    # 每次生成看板顺带更新已到期信号的成绩单
    hist_path = signal_history_file("crypto")
    sig_hist = load_signal_history(hist_path)
    price_map = {a["symbol"]: a["price"] for a in analyses}
    if update_signal_history(sig_hist, "crypto", price_map, max_records=p1["history_max"]) or not hist_path.exists():
        save_signal_history(hist_path, sig_hist)
    md_text += "\n\n" + render_signal_summary_md(summarize_signal_history(sig_hist, "crypto"), "信号成绩单") + "\n"
    (reports / "latest.md").write_text(md_text, encoding="utf-8")
    docs = BASE / "docs"
    docs.mkdir(exist_ok=True)
    html_path = docs / "index.html"
    html_path.write_text(build_site_html(analyses, cfg), encoding="utf-8")
    print(f"[site] 看板已生成: {html_path}")
    return 0


def main():
    ap = argparse.ArgumentParser(description="CryptoRadar 多因子加密盯盘助手")
    ap.add_argument("--watch", action="store_true", help="循环盯盘 + 异动预警")
    ap.add_argument("--backtest", action="store_true", help="历史回测信号")
    ap.add_argument("--notify", action="store_true", help="巡检一轮，只在触发强烈信号/预警/回测占优形态时推钉钉")
    ap.add_argument("--notify-test", action="store_true", help="发一条钉钉测试消息验证 Webhook")
    ap.add_argument("--site", action="store_true", help="生成手机看板 docs/index.html 与 latest.md")
    ap.add_argument("--ml", action="store_true", help="LightGBM 因子组合滚动训练与样本外验证")
    ap.add_argument("--review", action="store_true", help="生成并推送加密每日 AI 复盘")
    ap.add_argument("--force", action="store_true", help="配合 --review：忽略当日缓存强制重新生成")
    ap.add_argument("--dry-run", action="store_true", help="配合 --notify/--review：只打印不发送")
    ap.add_argument("--no-ai", action="store_true", help="本次不调用 AI 解读")
    ap.add_argument("--symbols", default="", help="覆盖 config 里的币种，逗号分隔，如 BTC/USDT,ETH/USDT")
    ap.add_argument("--config", default=None, help="config.json 路径")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()] or cfg["symbols"]
    md = MarketData(cfg)
    if args.notify_test:
        return cmd_notify(md, cfg, args, symbols)
    if args.notify:
        return cmd_notify(md, cfg, args, symbols)
    if args.site:
        return cmd_site(md, cfg, args, symbols)
    if args.watch:
        return cmd_watch(md, cfg, args, symbols)
    if args.backtest:
        return cmd_backtest(md, cfg, args, symbols)
    if args.ml:
        return cmd_ml(md, cfg, args, symbols)
    if args.review:
        return cmd_review(md, cfg, args, symbols)
    return cmd_scan(md, cfg, args, symbols)


if __name__ == "__main__":
    sys.exit(main())