# OE4: racing, capping y validacion predictiva
Modo `full`. Criterio: Spearman >= 0,85 y ahorro de CPU >= 30 %.

|                       | 0      | 1       |
|:----------------------|:-------|:--------|
| domain                | bpp    | pfsp    |
| mode                  | full   | full    |
| n_candidates          | 1      | 2       |
| n_instances           | 20     | 10      |
| n_seeds               | 10     | 10      |
| tau                   | 1.0    | 2.0     |
| cpu_full_s            | 9.75   | 214.062 |
| t_first               | 4      | 4       |
| alpha                 | 0.05   | 0.05    |
| spearman_replay       | nan    | 0.6     |
| spearman_lo           | nan    | 0.6     |
| spearman_hi           | nan    | 0.6     |
| saving_replay         | 0.0    | 0.422   |
| criterio_cumplido     | False  | False   |
| live_spearman         | nan    | 1.0     |
| live_cpu_race         | 9.578  | 120.0   |
| live_saving           | 0.018  | 0.439   |
| live_winner_rank_full | 1.0    | 1.0     |
| live_regret_pct       | 0.0    | 0.0     |
| live_n_survivors      | 1      | 1       |
| live_n_capped         | 0      | 33      |
| wall_s                | 45.067 | 248.336 |

## Validacion predictiva del modelo sustituto
|              | 0      | 1     |
|:-------------|:-------|:------|
| domain       | bpp    | pfsp  |
| n_trees      | 11     | 12    |
| cpu_mae      | 0.207  | 0.12  |
| cpu_rmse     | 0.249  | 0.19  |
| cpu_bias     | -0.207 | -0.12 |
| cpu_spearman | 0.645  | 0.853 |
| gap_mae      | 0.644  | 0.592 |
| gap_rmse     | 0.65   | 0.713 |
| gap_bias     | -0.644 | -0.51 |
| gap_spearman | nan    | 0.839 |

## Calibracion (promedio de ordenes aleatorios)
| mode           |   t_first |   alpha |   spearman |   spearman_lo |   spearman_hi |   cpu_race |   cpu_full |   saving |   winner_rank_full |   regret_pct |   winner_gap |   best_gap |   n_survivors |   n_capped |   n_evals |   spearman_min | domain   |
|:---------------|----------:|--------:|-----------:|--------------:|--------------:|-----------:|-----------:|---------:|-------------------:|-------------:|-------------:|-----------:|--------------:|-----------:|----------:|---------------:|:---------|
| racing+capping |         4 |    0.05 |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing+capping |         4 |    0.1  |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing+capping |         6 |    0.05 |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing+capping |         6 |    0.1  |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing+capping |         8 |    0.05 |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing+capping |         8 |    0.1  |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| capping        |         0 |    0    |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing         |         4 |    0.05 |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing         |         4 |    0.1  |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing         |         6 |    0.05 |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing         |         6 |    0.1  |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing         |         8 |    0.05 |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing         |         8 |    0.1  |      nan   |         nan   |         nan   |      9.75  |      9.75  |    0     |                1   |        0     |        0.748 |      0.748 |             1 |        0   |     200   |            nan | bpp      |
| racing+capping |         4 |    0.05 |        0.6 |           0.6 |           0.6 |    123.756 |    214.062 |    0.422 |                1.2 |        0.833 |        0.713 |      0.726 |             1 |       31.6 |     119.4 |             -1 | pfsp     |
| racing+capping |         4 |    0.1  |        0.6 |           0.6 |           0.6 |    123.756 |    214.062 |    0.422 |                1.2 |        0.833 |        0.713 |      0.726 |             1 |       21.6 |     119.4 |             -1 | pfsp     |
| racing+capping |         6 |    0.05 |        0.6 |           0.6 |           0.6 |    123.756 |    214.062 |    0.422 |                1.2 |        0.833 |        0.713 |      0.726 |             1 |       41.6 |     119.4 |             -1 | pfsp     |
| racing+capping |         6 |    0.1  |        0.6 |           0.6 |           0.6 |    123.756 |    214.062 |    0.422 |                1.2 |        0.833 |        0.713 |      0.726 |             1 |       41.6 |     119.4 |             -1 | pfsp     |
| racing+capping |         8 |    0.05 |        0.6 |           0.6 |           0.6 |    123.756 |    214.062 |    0.422 |                1.2 |        0.833 |        0.713 |      0.726 |             1 |       61.6 |     119.4 |             -1 | pfsp     |
| racing+capping |         8 |    0.1  |        0.6 |           0.6 |           0.6 |    123.756 |    214.062 |    0.422 |                1.2 |        0.833 |        0.713 |      0.726 |             1 |       61.6 |     119.4 |             -1 | pfsp     |
| capping        |         0 |    0    |        0.6 |           0.6 |           0.6 |    123.756 |    214.062 |    0.422 |                1.2 |        0.833 |        0.713 |      0.726 |             2 |       81.6 |     119.4 |             -1 | pfsp     |
| racing         |         4 |    0.05 |        1   |           1   |           1   |    214.062 |    214.062 |    0     |                1   |        0     |        0.726 |      0.726 |             2 |        0   |     200   |              1 | pfsp     |
| racing         |         4 |    0.1  |        1   |           1   |           1   |    214.062 |    214.062 |    0     |                1   |        0     |        0.726 |      0.726 |             2 |        0   |     200   |              1 | pfsp     |
| racing         |         6 |    0.05 |        1   |           1   |           1   |    214.062 |    214.062 |    0     |                1   |        0     |        0.726 |      0.726 |             2 |        0   |     200   |              1 | pfsp     |
| racing         |         6 |    0.1  |        1   |           1   |           1   |    214.062 |    214.062 |    0     |                1   |        0     |        0.726 |      0.726 |             2 |        0   |     200   |              1 | pfsp     |
| racing         |         8 |    0.05 |        1   |           1   |           1   |    214.062 |    214.062 |    0     |                1   |        0     |        0.726 |      0.726 |             2 |        0   |     200   |              1 | pfsp     |
| racing         |         8 |    0.1  |        1   |           1   |           1   |    214.062 |    214.062 |    0     |                1   |        0     |        0.726 |      0.726 |             2 |        0   |     200   |              1 | pfsp     |