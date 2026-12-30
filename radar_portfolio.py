"""组合级回测报告脚本（P1-⑧）。

用法：python radar_portfolio.py [--market crypto|cn|both]
读取 reports/attribution_{market}.json 的前瞻记录，按最大并发/总仓位/单标的上限
模拟组合净值、回撤、换手与额外冲击成本，输出 reports/portfolio-backtest-{market}.md/.json。
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import radar_risk

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default="both", choices=["crypto", "cn", "both"])
    ap.add_argument("--capital", type=float, default=100000.0)
    ap.add_argument("--buffer", type=float, default=0.05)
    a = ap.parse_args()
    markets = ["crypto", "cn"] if a.market == "both" else [a.market]
    REPORTS.mkdir(exist_ok=True)
    for m in markets:
        cfg_path = BASE / ("config.json" if m == "crypto" else "cn_config.json")
        try:
            cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg = {}
        res = radar_risk.portfolio_backtest(m, cfg, initial_capital=a.capital, cost_buffer_pct=a.buffer)
        (REPORTS / f"portfolio-backtest-{m}.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        (REPORTS / f"portfolio-backtest-{m}.md").write_text(radar_risk.render_backtest_md(res), encoding="utf-8")
        print(f"[portfolio] {m}: trades={res['simulated_trades']} ret={res['total_return_pct']}% maxdd={res['max_drawdown_pct']}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())