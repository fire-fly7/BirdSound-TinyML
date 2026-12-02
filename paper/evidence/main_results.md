# Existing eight-class development results

Percent; mean ± sample SD over three training seeds. External recordings are shared across seeds.

| Method | Precision | Xeno Macro-F1 | DB3V Macro-F1 | SSW Top-1 | SSW singleton Macro-F1 |
|---|---|---:|---:|---:|---:|
| LogMel | FP32 | 60.29 ± 1.81 | 64.65 ± 1.88 | 25.74 ± 2.37 | 19.72 ± 3.12 |
| LogMel | INT8 | 56.66 ± 2.68 | 65.13 ± 0.29 | 24.99 ± 4.23 | 16.33 ± 1.61 |
| PCEN | FP32 | 65.02 ± 1.27 | 68.55 ± 2.35 | 16.18 ± 6.20 | 15.18 ± 4.62 |
| PCEN | INT8 | 50.87 ± 3.49 | 65.64 ± 6.13 | 25.29 ± 8.61 | 15.42 ± 4.12 |
| Raw fusion | FP32 | 62.19 ± 0.70 | 68.06 ± 1.14 | 24.50 ± 3.30 | 16.40 ± 4.12 |
| Raw fusion | INT8 | 57.14 ± 2.06 | 64.04 ± 4.13 | 19.29 ± 5.44 | 13.29 ± 4.84 |
| Standardized same-frame fusion | FP32 | 64.48 ± 1.43 | 70.08 ± 1.10 | 31.04 ± 0.89 | 22.38 ± 1.61 |
| Standardized same-frame fusion | INT8 | 61.62 ± 3.43 | 68.36 ± 2.96 | 32.78 ± 2.89 | 22.61 ± 0.50 |
| Three-frame early fusion | FP32 | 63.56 ± 1.05 | 67.70 ± 2.40 | 26.46 ± 6.42 | 17.31 ± 4.01 |
| Three-frame early fusion | INT8 | 58.95 ± 2.64 | 67.74 ± 3.54 | 26.67 ± 6.61 | 16.22 ± 4.15 |
| Same-frame residual | FP32 | 61.17 ± 2.03 | 67.30 ± 3.41 | 24.27 ± 3.49 | 17.67 ± 2.69 |
| Same-frame residual | INT8 | 54.26 ± 4.44 | 62.80 ± 8.56 | 19.22 ± 7.29 | 12.68 ± 5.09 |
| Three-frame residual | FP32 | 61.56 ± 1.27 | 69.03 ± 1.10 | 25.00 ± 4.34 | 17.98 ± 1.76 |
| Three-frame residual | INT8 | 58.21 ± 0.72 | 67.07 ± 2.72 | 21.35 ± 6.82 | 15.28 ± 1.83 |
