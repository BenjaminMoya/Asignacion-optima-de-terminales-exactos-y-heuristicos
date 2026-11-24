# Contrastes de hipotesis (modo `full`, particion `val`)

## BPP - H1 / H1b
Friedman (permutacion): estadistico 53.040, p = 0.0002, 20 bloques

Rangos medios:
| group           |   rango_medio |
|:----------------|--------------:|
| optima          |          1.85 |
| uniforme        |          4.65 |
| aleatoria       |          4.05 |
| todo_exacto     |          2.6  |
| todo_heuristico |          1.85 |

| alt             |   h1_p |   h1_median_diff |   h1_rank_biserial |   h1_ci_lo |   h1_ci_hi |   h1_n |   h1b_mean |   h1b_upper |   h1b_p |   h1b_boot_upper | h1b_reject   |   h1b_n |   h1_p_holm |   h1b_p_holm |
|:----------------|-------:|-----------------:|-------------------:|-----------:|-----------:|-------:|-----------:|------------:|--------:|-----------------:|:-------------|--------:|------------:|-------------:|
| uniforme        | 0      |           0.4388 |             1      |     0.3815 |     0.5792 |     20 |     0.1706 |      0.2719 |       0 |           0.2661 | True         |      20 |      0      |            0 |
| aleatoria       | 0      |           0.3143 |             1      |     0.2643 |     0.6378 |     20 |     0.128  |      0.2194 |       0 |           0.2129 | True         |      20 |      0      |            0 |
| todo_exacto     | 0.0076 |           0.0417 |             0.619  |    -0.0221 |     0.4629 |     20 |    -0.3264 |     -0.1742 |       0 |          -0.1906 | True         |      20 |      0.0152 |            0 |
| todo_heuristico | 0.5602 |           0      |            -0.1455 |     0      |     0      |     20 |     0.0033 |      0.0114 |       0 |           0.0115 | True         |      20 |      0.5602 |            0 |

Referencias externas (descriptivo):
| group               |   par10 |   gap |   cpu |
|:--------------------|--------:|------:|------:|
| gp_libre            |   0.275 | 1.525 | 0.001 |
| ref_hibrido_manual  |   2.172 | 0.689 | 0.128 |
| ref_solo_exacto     |   5.357 | 0.949 | 0.429 |
| ref_solo_heuristica |   2.072 | 0.689 | 0.024 |

## BPP - H2 (G(C,H,E) > G(C,E,H))
| pair                |      p |   median_diff |   rank_biserial |   ci_lo |   ci_hi |   n |   p_holm |
|:--------------------|-------:|--------------:|----------------:|--------:|--------:|----:|---------:|
| LNS+CPSAT           | 0.3543 |        0      |          0.0882 | -0.2398 |  0.446  |  20 |   0.695  |
| LNS+SubMIP_HiGHS    | 0.3475 |        0.0857 |          0.0994 | -0.3172 |  0.6142 |  20 |   0.695  |
| SwapLS+CPSAT        | 0.003  |       11.2602 |          0.7427 |  0.6972 | 15.2502 |  20 |   0.0121 |
| SwapLS+SubMIP_HiGHS | 0.0089 |        6.6558 |          0.6316 | -0.3356 | 13.6963 |  20 |   0.0266 |

## PFSP - H1 / H1b
Friedman (permutacion): estadistico 33.860, p = 0.0002, 10 bloques

Rangos medios:
| group           |   rango_medio |
|:----------------|--------------:|
| optima          |          1.55 |
| uniforme        |          3.6  |
| aleatoria       |          3.6  |
| todo_exacto     |          4.8  |
| todo_heuristico |          1.45 |

| alt             |   h1_p |   h1_median_diff |   h1_rank_biserial |   h1_ci_lo |   h1_ci_hi |   h1_n |   h1b_mean |   h1b_upper |   h1b_p |   h1b_boot_upper | h1b_reject   |   h1b_n |   h1_p_holm |   h1b_p_holm |
|:----------------|-------:|-----------------:|-------------------:|-----------:|-----------:|-------:|-----------:|------------:|--------:|-----------------:|:-------------|--------:|------------:|-------------:|
| uniforme        |  0.001 |           2.7039 |             1      |     2.1336 |     3.3594 |     10 |    -1.1221 |     -0.9326 |       0 |          -0.9528 | True         |      10 |      0.0039 |            0 |
| aleatoria       |  0.001 |           3.0773 |             1      |     2.4958 |     3.5025 |     10 |    -0.6897 |     -0.6104 |       0 |          -0.6253 | True         |      10 |      0.0039 |            0 |
| todo_exacto     |  0.001 |           6.8495 |             1      |     6.3849 |     6.9656 |     10 |    -3.0577 |     -2.6349 |       0 |          -2.6909 | True         |      10 |      0.0039 |            0 |
| todo_heuristico |  0.75  |           0      |            -0.1667 |    -0.1161 |     0      |     10 |     0.0155 |      0.0327 |       0 |           0.0308 | True         |      10 |      0.75   |            0 |

Referencias externas (descriptivo):
| group               |   par10 |   gap |   cpu |
|:--------------------|--------:|------:|------:|
| gp_libre            |   1.328 | 2.541 | 0.063 |
| ref_hibrido_manual  |  15.109 | 2.763 | 1.005 |
| ref_solo_exacto     |  20.5   | 4.172 | 1.985 |
| ref_solo_heuristica |   2.987 | 0.692 | 2     |

## PFSP - H2 (G(C,H,E) > G(C,E,H))
| pair                     |      p |   median_diff |   rank_biserial |   ci_lo |   ci_hi |   n |   p_holm |
|:-------------------------|-------:|--------------:|----------------:|--------:|--------:|----:|---------:|
| IG+BnB_Window            | 0.0967 |        0.0743 |          0.4909 | -0.0441 |  0.3503 |  10 |   0.1934 |
| IG+CPSAT_Window          | 0.0049 |        0.1145 |          0.8909 |  0.0362 |  0.2205 |  10 |   0.0195 |
| InsertionLS+BnB_Window   | 0.0068 |        0.2324 |          0.8545 |  0.0104 |  0.4752 |  10 |   0.0205 |
| InsertionLS+CPSAT_Window | 0.1377 |        0.0125 |          0.4182 | -0.0324 |  0.1113 |  10 |   0.1934 |

## Potencia de H1b (no inferioridad, delta = 0.50 pp, Holm de 4; criterio minimo 0,80)
| domain   | alt             |   n_test |   sd_delta |   power |
|:---------|:----------------|---------:|-----------:|--------:|
| bpp      | uniforme        |       40 |      0.262 |   1     |
| bpp      | aleatoria       |       40 |      0.237 |   1     |
| bpp      | todo_exacto     |       40 |      0.394 |   1     |
| bpp      | todo_heuristico |       40 |      0.021 |   1     |
| pfsp     | uniforme        |       20 |      0.327 |   1     |
| pfsp     | aleatoria       |       20 |      0.137 |   1     |
| pfsp     | todo_exacto     |       20 |      0.729 |   0.754 |
| pfsp     | todo_heuristico |       20 |      0.03  |   1     |