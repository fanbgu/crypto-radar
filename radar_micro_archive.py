"""加密微观结构特征采样存档。

实时盘口/成交流特征此前只用于当轮加减分，无法训练长历史模型。考虑到 Actions
每 2 分钟运行且仓库体积有限，这里按“每标的每 30 分钟最多一条精简样本”写入
JSONL，供后续积累 1~2 个月后做样本外验证。
"""
from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"
FILE = REPORTS / "microstructure_samples.jsonl"
CN_TZ = timezone(timedelta(hours=8))
BUCKET_MIN = 30
MAX_LINES = 20000

KEEP_KEYS = (
    "available", "orderbook_imbalance", "taker_buy_ratio", "large_trade_imbalance",
    "basis_pct", "cross_basis_pct", "spread_pct", "depth_usd", "trade_count", "sources",
)


def _now():
    return datetime.now(CN_TZ)


def _bucket(ts=None):
    dt = ts or _now()
    return dt.strftime("%Y-%m-%d %H:") + f"{(dt.minute // BUCKET_MIN) * BUCKET_MIN:02d}"


def _last_buckets():
    """读取文件尾部，得到每个 symbol 最近写入的时间桶，避免重复采样。"""
    last = {}
    if not FILE.exists():
        return last
    try:
        with FILE.open("rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 20000))
            tail = f.read().decode("utf-8", errors="ignore")
        for line in tail.splitlines()[-300:]:
            try:
                r = json.loads(line)
                if r.get("symbol") and r.get("bucket"):
                    last[r["symbol"]] = r["bucket"]
            except Exception:
                continue
    except Exception:
        pass
    return last


def append_sample(symbol, micro, price=None):
    if not isinstance(micro, dict) or not micro.get("available"):
        return False
    bucket = _bucket()
    if _last_buckets().get(symbol) == bucket:
        return False
    row = {
        "ts": _now().strftime("%Y-%m-%d %H:%M:%S"),
        "bucket": bucket,
        "symbol": symbol,
        "price": price,
    }
    for k in KEEP_KEYS:
        if k in micro:
            row[k] = micro.get(k)
    REPORTS.mkdir(parents=True, exist_ok=True)
    with FILE.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
    _maybe_trim()
    return True


def _maybe_trim():
    try:
        if not FILE.exists() or FILE.stat().st_size < 3_000_000:
            return
        lines = FILE.read_text(encoding="utf-8").splitlines()
        if len(lines) > MAX_LINES:
            FILE.write_text("\n".join(lines[-MAX_LINES:]) + "\n", encoding="utf-8")
    except Exception:
        pass
