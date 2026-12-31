"""Binance USD-M 永续合约微观结构历史回填。

免费历史数据站 data.binance.vision 提供：
- daily/aggTrades：逐笔聚合成交，含 is_buyer_maker，可重建主动买卖/大单失衡；
- daily/bookDepth：约 30 秒一条的百分比档位深度，可重建区间盘口失衡与深度金额。

本脚本只把每个“标的×小时”的精简聚合结果写入 reports/micro_binance/*.csv，
不保存原始逐笔/深度压缩包，避免仓库和磁盘膨胀。特征时间为小时桶起点（UTC ms），
下游 radar_micro_features 按“小时结束后可知”做 asof 对齐。

用法：
    python backfill_crypto_micro.py --days 60
    python backfill_crypto_micro.py --days 60 --symbols BTC/USDT ETH/USDT
"""
from __future__ import annotations

import argparse
import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
OUT_DIR = BASE / "reports" / "micro_binance"
TMP_DIR = OUT_DIR / "_tmp"

SYMBOLS = {
    "BTC/USDT": "BTCUSDT",
    "ETH/USDT": "ETHUSDT",
    "SOL/USDT": "SOLUSDT",
    "BNB/USDT": "BNBUSDT",
    "XRP/USDT": "XRPUSDT",
    "DOGE/USDT": "DOGEUSDT",
}
BASE_URL = "https://data.binance.vision/data/futures/um/daily"
HOUR_MS = 3600 * 1000
COLS = [
    "date", "hour_ms", "symbol", "taker_buy_ratio", "large_trade_imbalance",
    "orderbook_imbalance", "depth_usd", "trade_count", "source",
]


def _get_zip_csv(url: str, timeout: int = 90):
    last_err = None
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=timeout)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
                names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
                if not names:
                    return None
                with zf.open(names[0]) as f:
                    return pd.read_csv(f)
        except Exception as e:  # 网络抖动/坏包重试
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"download/parse failed {url}: {last_err}")


def _hour_ms_from_datetime(s: pd.Series) -> pd.Series:
    # 不同 pandas/输入可能是毫秒整数、日期字符串或 datetime64[ms/us/ns]。
    if pd.api.types.is_numeric_dtype(s):
        dt = pd.to_datetime(s, unit="ms", utc=True, errors="coerce")
    else:
        dt = pd.to_datetime(s, utc=True, errors="coerce")
    wall = dt.dt.tz_convert("UTC").dt.floor("h").dt.tz_localize(None)
    ns = wall.astype("datetime64[ns]").astype("int64")
    return ns // 1_000_000


def aggregate_trades(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["hour_ms", "taker_buy_ratio", "large_trade_imbalance", "trade_count"])
    if "transact_time" not in df.columns:
        df.columns = [
            "agg_trade_id", "price", "quantity", "first_trade_id",
            "last_trade_id", "transact_time", "is_buyer_maker",
        ][:len(df.columns)]
    price = pd.to_numeric(df["price"], errors="coerce")
    qty = pd.to_numeric(df["quantity"], errors="coerce")
    maker_buy = df["is_buyer_maker"].astype(str).str.lower().isin(["true", "1"])
    hour_ms = _hour_ms_from_datetime(df["transact_time"])
    notional = (price * qty).fillna(0.0)
    taker_buy = ~maker_buy

    work = pd.DataFrame({
        "hour_ms": hour_ms,
        "notional": notional,
        "buy_not": np.where(taker_buy, notional, 0.0),
        "sell_not": np.where(taker_buy, 0.0, notional),
    }).dropna(subset=["hour_ms"])

    # 与线上“最近 100 笔的 75 分位”近似：历史按当日成交额 75 分位定义大单阈值。
    valid_n = notional[notional > 0]
    threshold = float(valid_n.quantile(0.75)) if len(valid_n) else np.inf
    large = notional >= threshold
    work["large_buy"] = np.where(large & taker_buy, notional, 0.0)
    work["large_sell"] = np.where(large & ~taker_buy, notional, 0.0)

    g = work.groupby("hour_ms", as_index=False).agg(
        buy_not=("buy_not", "sum"),
        sell_not=("sell_not", "sum"),
        large_buy=("large_buy", "sum"),
        large_sell=("large_sell", "sum"),
        trade_count=("notional", "size"),
    )
    total = (g["buy_not"] + g["sell_not"]).replace(0, np.nan)
    large_total = (g["large_buy"] + g["large_sell"]).replace(0, np.nan)
    g["taker_buy_ratio"] = (g["buy_not"] / total).fillna(0.5)
    g["large_trade_imbalance"] = ((g["large_buy"] - g["large_sell"]) / large_total).fillna(0.0)
    return g[["hour_ms", "taker_buy_ratio", "large_trade_imbalance", "trade_count"]]


def aggregate_depth(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=["hour_ms", "orderbook_imbalance", "depth_usd"])
    # 只取 ±1% 档位；负 percentage 为买盘，正为卖盘。
    pct = pd.to_numeric(df.get("percentage"), errors="coerce")
    sub = df[pct.abs().sub(1.0).abs() < 0.02].copy()
    if len(sub) == 0:
        return pd.DataFrame(columns=["hour_ms", "orderbook_imbalance", "depth_usd"])
    sub["hour_ms"] = _hour_ms_from_datetime(sub["timestamp"])
    sub["notional"] = pd.to_numeric(sub["notional"], errors="coerce").fillna(0.0)
    sub["side"] = np.where(pct.loc[sub.index] < 0, "bid", "ask")
    piv = sub.pivot_table(index=["hour_ms", "timestamp"], columns="side",
                         values="notional", aggfunc="last").reset_index()
    if "bid" not in piv.columns:
        piv["bid"] = 0.0
    if "ask" not in piv.columns:
        piv["ask"] = 0.0
    piv["imb"] = (piv["bid"] - piv["ask"]) / (piv["bid"] + piv["ask"]).replace(0, np.nan)
    piv["depth_usd"] = piv["bid"] + piv["ask"]
    g = piv.groupby("hour_ms", as_index=False).agg(
        orderbook_imbalance=("imb", "mean"),
        depth_usd=("depth_usd", "mean"),
    )
    g["orderbook_imbalance"] = g["orderbook_imbalance"].fillna(0.0)
    g["depth_usd"] = g["depth_usd"].fillna(0.0)
    return g


def process_day(ccxt_symbol: str, binance_symbol: str, day: str) -> pd.DataFrame | None:
    turl = f"{BASE_URL}/aggTrades/{binance_symbol}/{binance_symbol}-aggTrades-{day}.zip"
    durl = f"{BASE_URL}/bookDepth/{binance_symbol}/{binance_symbol}-bookDepth-{day}.zip"
    trades = _get_zip_csv(turl)
    depth = _get_zip_csv(durl)
    if trades is None and depth is None:
        return None
    tg = aggregate_trades(trades)
    dg = aggregate_depth(depth)
    if len(tg) and len(dg):
        out = tg.merge(dg, on="hour_ms", how="outer")
    elif len(tg):
        out = tg.copy()
        out["orderbook_imbalance"] = np.nan
        out["depth_usd"] = np.nan
    else:
        out = dg.copy()
        out["taker_buy_ratio"] = np.nan
        out["large_trade_imbalance"] = np.nan
        out["trade_count"] = 0
    out["date"] = day
    out["symbol"] = ccxt_symbol
    out["source"] = "binance_futures"
    for c in COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out[COLS].sort_values("hour_ms")


def existing_dates(path: Path) -> set[str]:
    if not path.exists():
        return set()
    try:
        df = pd.read_csv(path, usecols=["date"])
        return set(df["date"].astype(str))
    except Exception:
        return set()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--symbols", nargs="*", default=list(SYMBOLS.keys()))
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    end = datetime.now(timezone.utc).date() - timedelta(days=1)
    days = [(end - timedelta(days=i)).strftime("%Y-%m-%d") for i in range(args.days)]

    tasks = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {}
        for sym in args.symbols:
            bs = SYMBOLS.get(sym, sym.replace("/", ""))
            path = OUT_DIR / f"{bs}.csv"
            done = existing_dates(path)
            for day in days:
                if day in done:
                    continue
                fut = ex.submit(process_day, sym, bs, day)
                futs[fut] = (sym, bs, day, path)
        total = len(futs)
        print(f"[crypto-micro] pending={total} days={args.days} symbols={len(args.symbols)}", flush=True)
        ok = fail = skip = 0
        for i, fut in enumerate(as_completed(futs), 1):
            sym, bs, day, path = futs[fut]
            try:
                out = fut.result()
                if out is None or len(out) == 0:
                    skip += 1
                    print(f"[{i}/{total}] {bs} {day} empty/404", flush=True)
                    continue
                write_header = not path.exists()
                out.to_csv(path, mode="a", index=False, header=write_header)
                ok += 1
                print(f"[{i}/{total}] {bs} {day} rows={len(out)} -> {path.name}", flush=True)
            except Exception as e:
                fail += 1
                print(f"[{i}/{total}] FAIL {bs} {day}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
        print(f"[crypto-micro] done ok={ok} skip={skip} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
