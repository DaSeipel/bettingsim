# NCAAB walk-forward, 2026-12-15

Point-in-time efficiency ratings. Four factors and THREE_PT_RATE are not in the model.
Shrinkage k=4 chosen by lowest mean out-of-sample MAE. The 3-point bet threshold and 70/30 blend were not changed.

| k | mean OOS MAE |
|---:|---:|
| 0 | 9.148 |
| 4 | 9.129 |
| 8 | 9.196 |
| 12 | 9.234 |
| 16 | 9.274 |
| 24 | 9.309 |

### Test season 2023 (trained on 2021-2022)

MAE vs actual margin: 9.07. MAE vs closing line (-spread): 2.14. n=4428.

| Slice | Bets | ATS |
|---|---:|---:|
| edge >= 3 | 1096 | 55.2% |
| edge >= 5 | 320 | 56.9% |
| edge >= 7 | 96 | 58.3% |
| edge 3-5 | 776 | 54.5% |
| edge 5-7 | 224 | 56.2% |
| edge 7+ | 96 | 58.3% |
| Nov-Dec, edge >= 3 | 497 | 53.5% |
| spread > 15, bet favorite, edge >= 3 | 77 | 66.2% |
| spread > 15, bet dog, edge >= 3 | 86 | 55.8% |

### Test season 2024 (trained on 2021-2023)

MAE vs actual margin: 9.09. MAE vs closing line (-spread): 2.01. n=4361.

| Slice | Bets | ATS |
|---|---:|---:|
| edge >= 3 | 923 | 57.2% |
| edge >= 5 | 290 | 60.3% |
| edge >= 7 | 105 | 62.9% |
| edge 3-5 | 633 | 55.8% |
| edge 5-7 | 185 | 58.9% |
| edge 7+ | 105 | 62.9% |
| Nov-Dec, edge >= 3 | 453 | 56.5% |
| spread > 15, bet favorite, edge >= 3 | 81 | 65.4% |
| spread > 15, bet dog, edge >= 3 | 123 | 67.5% |

### Test season 2025 (trained on 2021-2024)

MAE vs actual margin: 9.22. MAE vs closing line (-spread): 2.20. n=4442.

| Slice | Bets | ATS |
|---|---:|---:|
| edge >= 3 | 1141 | 55.8% |
| edge >= 5 | 366 | 55.5% |
| edge >= 7 | 122 | 62.3% |
| edge 3-5 | 775 | 56.0% |
| edge 5-7 | 244 | 52.0% |
| edge 7+ | 122 | 62.3% |
| Nov-Dec, edge >= 3 | 502 | 56.2% |
| spread > 15, bet favorite, edge >= 3 | 59 | 54.2% |
| spread > 15, bet dog, edge >= 3 | 297 | 57.6% |

### Test season 2026 (trained on 2021-2025)

MAE vs actual margin: 9.25. MAE vs closing line (-spread): 2.09. n=4477.

| Slice | Bets | ATS |
|---|---:|---:|
| edge >= 3 | 1036 | 56.0% |
| edge >= 5 | 330 | 56.7% |
| edge >= 7 | 119 | 57.1% |
| edge 3-5 | 706 | 55.7% |
| edge 5-7 | 211 | 56.4% |
| edge 7+ | 119 | 57.1% |
| Nov-Dec, edge >= 3 | 526 | 54.0% |
| spread > 15, bet favorite, edge >= 3 | 107 | 59.8% |
| spread > 15, bet dog, edge >= 3 | 217 | 58.5% |

### All out-of-sample seasons 2023-2026

MAE vs actual margin: 9.16. MAE vs closing line (-spread): 2.11. n=17708.

| Slice | Bets | ATS |
|---|---:|---:|
| edge >= 3 | 4196 | 56.0% |
| edge >= 5 | 1306 | 57.2% |
| edge >= 7 | 442 | 60.2% |
| edge 3-5 | 2890 | 55.5% |
| edge 5-7 | 864 | 55.7% |
| edge 7+ | 442 | 60.2% |
| Nov-Dec, edge >= 3 | 1978 | 55.0% |
| spread > 15, bet favorite, edge >= 3 | 324 | 61.7% |
| spread > 15, bet dog, edge >= 3 | 723 | 59.3% |

Cover probability refit on these out-of-sample games: k=0.045560, intercept=-0.044552.

### 2026-27 games played so far (not used to choose k)

MAE vs actual margin: 9.85. MAE vs closing line (-spread): 2.53. n=1338.

| Slice | Bets | ATS |
|---|---:|---:|
| edge >= 3 | 444 | 54.3% |
| edge >= 5 | 167 | 53.9% |
| edge >= 7 | 58 | 46.6% |
| edge 3-5 | 277 | 54.5% |
| edge 5-7 | 109 | 57.8% |
| edge 7+ | 58 | 46.6% |
| Nov-Dec, edge >= 3 | 444 | 54.3% |
| spread > 15, bet favorite, edge >= 3 | 80 | 56.2% |
| spread > 15, bet dog, edge >= 3 | 100 | 47.0% |
