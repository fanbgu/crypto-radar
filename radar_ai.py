"""共享的大模型调用与新闻 RSS 抓取工具（OpenAI 兼容接口，失败自动降级）。"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

import requests


def _ssl_verify():
    ca = os.environ.get("CRYPTO_RADAR_CA", "").strip() or os.environ.get("REQUESTS_CA_BUNDLE", "").strip()
    if not ca and os.path.exists("/etc/ssl/certs/ca-certificates.crt"):
        ca = "/etc/ssl/certs/ca-certificates.crt"
    return ca or True


def resolve_ai(cfg_ai):
    """返回 (api_key, base_url, model, timeout_sec)；缺失则返回 None 字段。"""
    ai = cfg_ai or {}
    key = os.environ.get(str(ai.get("api_key_env") or "CRYPTO_RADAR_KEY"), "").strip()
    base_url = str(ai.get("base_url") or "").rstrip("/")
    model = str(ai.get("model") or "")
    if not key or not base_url or not model:
        pj = Path(r"D:\安装\pi\agent\models.json")
        if pj.exists():
            try:
                j = json.loads(pj.read_text(encoding="utf-8"))
                prov = (j.get("providers") or {}).get("deepseek") or {}
                key = key or str(prov.get("apiKey") or "").strip()
                base_url = base_url or str(prov.get("baseUrl") or "").rstrip("/")
                if not model and prov.get("models"):
                    model = str(prov["models"][0].get("id") or "")
            except Exception:
                pass
    return key, base_url, model, int(ai.get("timeout_sec", 90))


def llm_chat(cfg_ai, system, user, max_tokens=900, temperature=0.3):
    """调用 OpenAI 兼容 /chat/completions；成功返回文本，任何失败返回 None。"""
    ai = cfg_ai or {}
    if ai.get("enabled", True) is False:
        return None
    key, base_url, model, timeout = resolve_ai(ai)
    if not key or not base_url or not model:
        print("[ai] 未配置可用的大模型 key/base_url/model，跳过 LLM 增强", file=sys.stderr)
        return None
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": False,
    }
    last_err = ""
    for attempt in range(3):
        try:
            r = requests.post(
                base_url + "/chat/completions",
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json=payload,
                timeout=(15, timeout),
                verify=_ssl_verify(),
            )
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                wait = 3 if r.status_code == 429 else 2
                last_err = f"接口返回 {r.status_code}: {r.text[:160]}"
                time.sleep(wait * (attempt + 1))
                continue
            if r.status_code != 200:
                print(f"[ai] 接口返回 {r.status_code}: {r.text[:160]}", file=sys.stderr)
                return None
            j = r.json()
            msg = ((j.get("choices") or [{}])[0].get("message") or {})
            text = str(msg.get("content") or "").strip()
            # 部分推理模型会带 思考... 标签，去掉
            text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
            return text or None
        except Exception as e:
            last_err = f"{type(e).__name__}: {str(e)[:140]}"
            if attempt < 2:
                time.sleep(2 * (attempt + 1))
                continue
    print(f"[ai] 调用失败(已降级): {last_err}", file=sys.stderr)
    return None


def fetch_rss_headlines(urls, keywords=None, limit=8, timeout=10):
    """抓取 RSS 标题，返回 [{title, link, source, time}]；失败返回空列表。"""
    out = []
    seen = set()
    for url in urls or []:
        try:
            r = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; CryptoRadar/1.0)"},
                timeout=timeout,
                verify=_ssl_verify(),
            )
            r.raise_for_status()
            root = ET.fromstring(r.content)
            source = (root.findtext(".//channel/title") or "").strip() or url.split("/")[2]
            for item in root.findall(".//item")[:30]:
                title = (item.findtext("title") or "").strip()
                if not title or title in seen:
                    continue
                if keywords:
                    tlow = (title + " " + (item.findtext("description") or "")).lower()
                    if not any(k.lower() in tlow for k in keywords):
                        continue
                seen.add(title)
                out.append({
                    "title": title,
                    "link": (item.findtext("link") or "").strip(),
                    "source": source[:24],
                    "time": (item.findtext("pubDate") or "").strip()[:32],
                })
                if len(out) >= limit:
                    return out
        except Exception:
            continue
    return out