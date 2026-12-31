# 加密微观因子消融实验 · 2026-12-31 18:24:11（北京时间）

- 口径：同一数据窗口（2200 根 1h K 线）、同滚动 4 折、同标签（ret，资金费率成本=计入）、同随机种子 ×3；仅池化模型。
- 同窗口：仅 micro_avail>0 的样本行参与（两变体完全相同的训练/验证行数：{'24': 8556, '36': 8484, '48': 8412}），微观特征只保留 ['micro_ob_imb', 'micro_taker_buy', 'micro_large_imb']；micro_avail/micro_spread 仅作诊断列。
- 微观覆盖：{'rows': 8772, 'days': 61, 'symbols': 6, 'enabled': True, 'sources': {'binance': 1416, 'gate': 46}, 'covered_symbols': ['BNB/USDT', 'BTC/USDT', 'DOGE/USDT', 'ETH/USDT', 'SOL/USDT', 'XRP/USDT'], 'start_ms': 1793491200000, 'end_ms': 1798711200000, 'first': '2026-11-01 00:00', 'last': '2026-12-31 10:00'}
- 跨源重叠校验：overlap_hours=0（status=no_overlap）— Binance 回填与 Gate 实时采样的时间窗不重叠（overlap_hours=0），跨源口径一致性暂无法逐小时验证
- 结论：**差异不显著/不确定**（各周期 AUC 差值均值 +0.0016，融合 AUC 差值 -0.0021）

| 周期 | 不含微观 AUC | 含微观 AUC | ΔAUC | ΔIC | ΔTopLift | Δ头部净收益% |
|---|---|---|---|---|---|---|
| h=24 | 0.5711 | 0.5696 | -0.0015 | 0.0003 | 0.0198 | 0.0953 |
| h=36 | 0.5918 | 0.5942 | 0.0024 | 0.0018 | -0.0199 | -0.0645 |
| h=48 | 0.6273 | 0.6313 | 0.004 | 0.0083 | 0.011 | 0.0385 |

| 融合 | 不含微观 | 含微观 | Δ |
|---|---|---|---|
| AUC | 0.575 | 0.5729 | -0.0021 |
| Top10命中 | 0.6827 | 0.6693 | -0.0134 |

## 含微观特征版本的特征重要性（gain 占比 Top12）

- ema50_dist: 0.184
- funding_pct: 0.130
- lsr_account: 0.097
- oi_change_24h: 0.096
- top_lsr_account: 0.089
- macd_hist_bp: 0.082
- ret24: 0.079
- rsi: 0.038
- liq_imbalance: 0.028
- ema_slope: 0.027
- bb_pct: 0.022
- ema20_dist: 0.020
- 微观 3 个特征合计 gain 占比（h=24）：0.0116
