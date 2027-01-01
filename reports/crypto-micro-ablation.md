# 加密微观因子消融实验 · 2027-01-01 16:55:50（北京时间）

- 口径：同一数据窗口（2200 根 1h K 线）、同滚动 4 折、同标签（ret，资金费率成本=计入）、同随机种子 ×3；仅池化模型。
- 同窗口：仅 micro_avail>0 的样本行参与（两变体完全相同的训练/验证行数：{'24': 8688, '36': 8616, '48': 8544}），微观特征只保留 ['micro_ob_imb', 'micro_taker_buy', 'micro_large_imb']；micro_avail/micro_spread 仅作诊断列。
- 微观覆盖：{'rows': 9042, 'days': 62, 'symbols': 6, 'enabled': True, 'sources': {'binance': 1416, 'gate': 91}, 'covered_symbols': ['BNB/USDT', 'BTC/USDT', 'DOGE/USDT', 'ETH/USDT', 'SOL/USDT', 'XRP/USDT'], 'start_ms': 1793491200000, 'end_ms': 1798792200000, 'first': '2026-11-01 00:00', 'last': '2027-01-01 08:30'}
- 跨源重叠校验：overlap_hours=0（status=no_overlap）— Binance 回填与 Gate 实时采样的时间窗不重叠（overlap_hours=0），跨源口径一致性暂无法逐小时验证
- 结论：**差异不显著/不确定**（各周期 AUC 差值均值 +0.0043，融合 AUC 差值 +0.0013）

| 周期 | 不含微观 AUC | 含微观 AUC | ΔAUC | ΔIC | ΔTopLift | Δ头部净收益% |
|---|---|---|---|---|---|---|
| h=24 | 0.5561 | 0.5596 | 0.0035 | 0.0039 | 0.0124 | 0.0171 |
| h=36 | 0.5847 | 0.5893 | 0.0046 | 0.0072 | -0.0018 | 0.111 |
| h=48 | 0.6246 | 0.6294 | 0.0048 | 0.0078 | -0.0126 | -0.0215 |

| 融合 | 不含微观 | 含微观 | Δ |
|---|---|---|---|
| AUC | 0.5814 | 0.5827 | 0.0013 |
| Top10命中 | 0.6947 | 0.6684 | -0.0263 |

## 含微观特征版本的特征重要性（gain 占比 Top12）

- ema50_dist: 0.194
- funding_pct: 0.132
- lsr_account: 0.097
- top_lsr_account: 0.090
- oi_change_24h: 0.089
- macd_hist_bp: 0.082
- ret24: 0.079
- rsi: 0.035
- ema_slope: 0.028
- liq_imbalance: 0.024
- bb_pct: 0.023
- ema20_dist: 0.021
- 微观 3 个特征合计 gain 占比（h=24）：0.0123
