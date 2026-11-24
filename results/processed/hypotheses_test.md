# Contrastes de hipotesis (modo `full`, particion `test`)

## BPP - H1 / H1b
Friedman (permutacion): estadistico 152.000, p = 0.0002, 40 bloques

Rangos medios:
| group           |   rango_medio |
|:----------------|--------------:|
| optima          |           1.5 |
| uniforme        |           5   |
| aleatoria       |           4   |
| todo_exacto     |           3   |
| todo_heuristico |           1.5 |

| alt             |   h1_p |   h1_median_diff |   h1_rank_biserial |   h1_ci_lo |   h1_ci_hi |   h1_n |   h1b_mean |   h1b_upper |   h1b_p |   h1b_boot_upper | h1b_reject   |   h1b_n |   h1_p_holm |   h1b_p_holm |
|:----------------|-------:|-----------------:|-------------------:|-----------:|-----------:|-------:|-----------:|------------:|--------:|-----------------:|:-------------|--------:|------------:|-------------:|
| uniforme        |      0 |           13.04  |                  1 |     13.04  |     13.04  |     40 |     4.4321 |      4.7358 |       1 |           4.7233 | False        |      40 |           0 |            1 |
| aleatoria       |      0 |           10.107 |                  1 |     10.107 |     10.107 |     40 |     4.7282 |      5.0992 |       1 |           5.0963 | False        |      40 |           0 |            1 |
| todo_exacto     |      0 |            0.92  |                  1 |      0.92  |      0.92  |     40 |    -2.9039 |     -2.4817 |       0 |          -2.5149 | True         |      40 |           0 |            0 |
| todo_heuristico |      1 |            0     |                  0 |      0     |      0     |     40 |    -0.0095 |      0.0538 |       0 |           0.0545 | True         |      40 |           1 |            0 |

Referencias externas (descriptivo):
| group               |   par10 |    gap |   cpu |
|:--------------------|--------:|-------:|------:|
| gp_libre            |     0.5 | 14.479 | 0     |
| ref_hibrido_manual  |    20.5 |  2.453 | 0.602 |
| ref_solo_exacto     |    20.5 | 13.184 | 0.177 |
| ref_solo_heuristica |    20.5 |  2.244 | 0.481 |

## BPP - H2 (G(C,H,E) > G(C,E,H))
| pair                |      p |   median_diff |   rank_biserial |   ci_lo |   ci_hi |   n |   p_holm |
|:--------------------|-------:|--------------:|----------------:|--------:|--------:|----:|---------:|
| LNS+CPSAT           | 0.0013 |        0.2716 |          0.5933 |  0      |  1.6279 |  40 |   0.0025 |
| LNS+SubMIP_HiGHS    | 0.7407 |       -0.0318 |         -0.1171 | -0.3266 |  0.1921 |  40 |   0.7407 |
| SwapLS+CPSAT        | 0      |       23.7933 |          0.8927 |  5.3124 | 66.9066 |  40 |   0      |
| SwapLS+SubMIP_HiGHS | 0      |        6.1127 |          0.8098 |  3.1784 | 27.2095 |  40 |   0      |

## BPP - H3 / H3b
| test         |   p |   median_diff |   rank_biserial |   ci_lo |   ci_hi |   n |   mean |   upper |   boot_upper |   reject |   lo |   hi |
|:-------------|----:|--------------:|----------------:|--------:|--------:|----:|-------:|--------:|-------------:|---------:|-----:|-----:|
| h3_total     |   1 |         -9.75 |              -1 |   -9.75 |   -9.75 |  30 |    nan |     nan |          nan |      nan |  nan |  nan |
| h3_selection |   1 |          0    |               0 |    0    |    0    |  30 |    nan |     nan |          nan |      nan |  nan |  nan |
| h3b          |   0 |        nan    |             nan |  nan    |  nan    |  30 |      0 |       0 |            0 |        1 |  nan |  nan |
| spearman     | nan |        nan    |             nan |  nan    |  nan    | nan |    nan |     nan |          nan |      nan |  nan |  nan |
Ahorro de CPU de seleccion: 0.0%

## PFSP - H1 / H1b
Friedman (permutacion): estadistico 66.320, p = 0.0002, 20 bloques

Rangos medios:
| group           |   rango_medio |
|:----------------|--------------:|
| optima          |          1.55 |
| uniforme        |          4.05 |
| aleatoria       |          3.35 |
| todo_exacto     |          4.6  |
| todo_heuristico |          1.45 |

| alt             |   h1_p |   h1_median_diff |   h1_rank_biserial |   h1_ci_lo |   h1_ci_hi |   h1_n |   h1b_mean |   h1b_upper |   h1b_p |   h1b_boot_upper | h1b_reject   |   h1b_n |   h1_p_holm |   h1b_p_holm |
|:----------------|-------:|-----------------:|-------------------:|-----------:|-----------:|-------:|-----------:|------------:|--------:|-----------------:|:-------------|--------:|------------:|-------------:|
| uniforme        | 0      |           2.9986 |                1   |     2.4866 |     4.7434 |     20 |    -1.2056 |     -1.0482 |       0 |          -1.0646 | True         |      20 |      0      |            0 |
| aleatoria       | 0      |           2.74   |                1   |     1.4808 |     3.7005 |     20 |    -0.6884 |     -0.6183 |       0 |          -0.6217 | True         |      20 |      0      |            0 |
| todo_exacto     | 0      |           6.9654 |                1   |     6.1527 |     6.9656 |     20 |    -3.0565 |     -2.6597 |       0 |          -2.6836 | True         |      20 |      0.0001 |            0 |
| todo_heuristico | 0.7895 |           0      |               -0.5 |     0      |     0      |     20 |     0.0152 |      0.0237 |       0 |           0.0236 | True         |      20 |      0.7895 |            0 |

Referencias externas (descriptivo):
| group               |   par10 |   gap |   cpu |
|:--------------------|--------:|------:|------:|
| gp_libre            |   1.119 | 2.402 | 0.066 |
| ref_hibrido_manual  |  15.471 | 2.62  | 1.064 |
| ref_solo_exacto     |  19.573 | 3.937 | 1.986 |
| ref_solo_heuristica |   2.186 | 0.654 | 2.001 |

## PFSP - H2 (G(C,H,E) > G(C,E,H))
| pair                     |      p |   median_diff |   rank_biserial |   ci_lo |   ci_hi |   n |   p_holm |
|:-------------------------|-------:|--------------:|----------------:|--------:|--------:|----:|---------:|
| IG+BnB_Window            | 0.0487 |        0.0834 |          0.4286 | -0.0413 |  0.198  |  20 |   0.1946 |
| IG+CPSAT_Window          | 0.5796 |       -0.0107 |         -0.0476 | -0.069  |  0.0605 |  20 |   1      |
| InsertionLS+BnB_Window   | 0.1274 |        0.0103 |          0.2865 | -0.0317 |  0.1945 |  20 |   0.3822 |
| InsertionLS+CPSAT_Window | 0.9892 |       -0.1468 |         -0.6023 | -0.3993 | -0.0023 |  20 |   1      |

## PFSP - H3 / H3b
| test         |   p |   median_diff |   rank_biserial |     ci_lo |     ci_hi |   n |   mean |   upper |   boot_upper |   reject |   lo |   hi |
|:-------------|----:|--------------:|----------------:|----------:|----------:|----:|-------:|--------:|-------------:|---------:|-----:|-----:|
| h3_total     |   1 |     -185.844  |              -1 | -185.844  | -185.844  |  30 |    nan |     nan |          nan |      nan |  nan |  nan |
| h3_selection |   0 |       28.2188 |               1 |   28.2188 |   28.2188 |  30 |    nan |     nan |          nan |      nan |  nan |  nan |
| h3b          |   0 |      nan      |             nan |  nan      |  nan      |  30 |      0 |       0 |            0 |        1 |  nan |  nan |
| spearman     | nan |      nan      |             nan |  nan      |  nan      | nan |      1 |     nan |          nan |      nan |    1 |    1 |
Ahorro de CPU de seleccion: 43.9%
