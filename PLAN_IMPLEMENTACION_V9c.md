# Plan de implementación: código alineado con la Propuesta V9c

**Objetivo.** `python run.py` ejecuta todo el flujo (entorno → datos → BKS → piloto de censura → perfilado → asignación → OE4 → OE5 → informe) y deja en `results/` tablas, pruebas estadísticas y figuras interpretables, con curvas de convergencia **suaves y graduales**.

**Estado.** Este documento es solo el plan; no se ha modificado código. Las cuatro decisiones de la revisión anterior y la regla **"todo nuevo, solo instancias oficiales"** están **adoptadas** (sección 1) y todo lo demás queda descrito aquí.

---

## 0. Diagnóstico (con datos del código y de la corrida V8)

| # | Hallazgo | Evidencia | Consecuencia en V9c |
|---|---|---|---|
| D1 | El modelo de asignación se resuelve en 0–600 ramificaciones y la traza tiene 2–4 puntos por corrida | `allocation_convergence.csv`: mediana de 2 filas por corrida; BPP con 0 iteraciones; `fig7` muestra BPP plana en 0 y PFSP con un escalón vertical | La curva "brecha vs iteraciones del solver" no puede ser suave por construcción. La convergencia interpretable es la del **proceso de diseño**; la del solver queda como figura secundaria honesta |
| D2 | `process_time` en Windows tiene resolución de **15,625 ms** | Medido: salto mínimo 0,015625 s; todo `cpu_s` de `allocation_runs.csv` es múltiplo de ese valor | Toda curva en CPU sale en escalones y los presupuestos de 0,01 s quedan bajo la resolución → reloj fino (decisión 1) |
| D3 | El modelo genera **1 candidata distinta en BPP y 2 en PFSP** para D = 2, 3 y 4 | `candidates(opt, L, 20)` | El OE4 con N = 20 es imposible con el generador actual → k mejores distintas (decisión 2) |
| D4 | Censura de exactos fuera del rango objetivo | BPP 34–54 %; PFSP 77–93 % (objetivo 30–70 %) | Piloto de censura antes de perfilar (F2) |
| D5 | En BPP el gap de σ3 es 0 en toda la mediana | `bpp_profiles.csv`, estado 3 | Se separa σ4 (gap = 0) de σ3 (0 < gap ≤ 1 %); σ3 puede quedar vacío en BPP |
| D6 | Una sola solución entrante por (instancia, estado) | `benchmark._pool` | La variabilidad de la celda es solo la del terminal; se mide con el criterio de precisión (Anexo D) |
| D7 | No hay afinidad de núcleos ni reloj fino, y las referencias del gap no son oficiales | `grep` sin resultados; BKS = L2 en BPP y **mejor costo observado** en PFSP; `_pool` fija la referencia de PFSP con una corrida de IG | Se implementan según 5.1, Anexo A y 5.2 de V9c; las referencias pasan a ser solo oficiales (1.3 y 1.4) |
| D8 | Los datos de la corrida V8 (tablas, pools, candidatas, checkpoints, BKS derivados) se calcularon con otros parámetros y se reutilizarían por reanudación automática | `results/raw_runs/*.jsonl`, `data/profiling_tables/`, `data/evaluation/`, `pool_v8_*.json` | No se reutiliza nada: se eliminan del árbol de trabajo y el flujo arranca desde las instancias oficiales (1.4) |

---

## 1. Decisiones adoptadas

### 1.1 Reloj fino calibrado (no se sube `b_min`)
- `src/core/timing.py` expone `clock()` basado en `time.perf_counter_ns` (resolución de microsegundos). Se usa solo en procesos **fijados a un núcleo físico, con un hilo y prioridad alta**, de modo que el tiempo de pared ≈ CPU del proceso.
- **Calibración inicial (etapa `env`):** con los 3 procesos cargados a la vez, cada uno ejecuta 5 bucles de trabajo fijo de ≈ 2 s y se calcula `r = Δclock / Δprocess_time`. Se acepta si `|r − 1| ≤ 3 %` en los 3 procesos (la cuantización de `process_time` en 2 s es 0,8 %).
- **Vigilancia en cada lote:** al inicio y al final de cada lote de perfilado, de matriz o de experimento se ejecuta una prueba de trabajo fijo (≈ 0,2 s) y se compara con su referencia. Si se desvía > 3 %, el lote se marca y se **repite** (se registra en `results/env.json`).
- **Plan B (se activa solo si la calibración falla):** `clock.mode: coarse` en `config/experiment.yaml`, uso de `process_time` y `b_min = 0,156 s` (Θ de 15 niveles entre 0,156 y 1,0 s, razón 1,14). El informe lo declara en la primera línea.
- **Ajuste de V9c:** 5.1 debe decir que el costo se mide con un reloj de alta resolución, calibrado contra `process_time` y verificado en cada lote.

### 1.2 Candidatas por k mejores distintas
- `dp.candidates()` se reemplaza por una selección en dos pasos (detalle en F4): (a) **conjunto de partida** = k mejores asignaciones ejecutables distintas del DP en el punto principal (B, ε, λ) más k' mejores en cada uno de los ≥ 10 valores de ε de la frontera; (b) **selección de N = 20** por distancia máxima-mínima (farthest-point) sobre el vector estandarizado (CPU predicha, gap predicho, presupuesto total, número de hojas exactas), partiendo de la óptima.
- Dos asignaciones son la misma si producen el mismo árbol ejecutable (la secuencia de pares terminal–presupuesto sin las hojas con terminal vacío).
- **Ajuste de V9c:** la sección de asignación debe decir que las N candidatas son las N mejores asignaciones distintas y espaciadas a lo largo de la frontera costo–calidad (ya lo dice de forma genérica).

### 1.3 BKS de PFSP desde la tabla publicada de Taillard, con verificación cruzada
- **Archivos en `official_instances/PFSP/`:**
  - `20261004 Better solutions PFSP v12.pdf` (ya depositado): informe de Brunner con mejoras de mejores soluciones conocidas posteriores a la tabla de Taillard. Al leerlo se comprobó que **no contiene las cotas de las instancias del proyecto**: su sección de resultados solo trae mejoras para ta081–ta089 y para instancias VFR, y ninguna de ta011–ta030 ni ta041–ta060. Se usa como **verificación cruzada**: confirma que la tabla de Taillard sigue vigente para las 40 instancias, y menciona que quedan cinco instancias abiertas de 50×20.
  - `best_lb_up.txt` (a depositar): copia de «Summary of best known lower and upper bounds of Taillard's instances» (referencia [5] del informe; actualización del 03.06.2026; `http://mistic.iict-heig-vd.ch/taillard/problemes.dir/ordonnancement.dir/flowshop.dir/best_lb_up.txt`). Es la **fuente de los valores**. Se descarga una sola vez; su URL, fecha y SHA-256 quedan en el manifiesto. La descarga es un paso manual de preparación (o se hace al iniciar F0 con aprobación), nunca parte del pipeline, para que el flujo no dependa de la red.
- **Formato comprobado** (la tabla es accesible y se leyó su estructura): bloques de 5 instancias; una línea de valores `taNNN-NNN  v1 | v2 | v3 | v4 | v5` seguida de una línea de rótulos (`n x m` y la fuente de cada valor); separadores de guiones. Un valor único indica cota inferior = superior; un rango `lb- ub` indica instancia abierta (en ta051–ta060 aparecen rangos como `3771- 3846`). Se valida con un analizador determinista:
  1. Se encuentran las 40 instancias del proyecto (ta011–ta030 y ta041–ta060); las demás se ignoran.
  2. `lower ≤ upper` en todas.
  3. Las abiertas son exactamente ta051, ta054, ta055, ta059 y ta060, lo que coincide con las "cinco instancias abiertas de 50×20" del informe. Si el conjunto difiere, la etapa falla y pide revisión manual; no se corrige en silencio.
  4. Verificación cruzada con el PDF: ninguna de las 40 instancias figura entre las mejoradas.
- **Regla:** `value = upper`; `proved = (lower == upper)`; salida `data/official_instances/bks_pfsp.csv` (`name, lower, upper, proved, source_file, sha256`), regenerada en cada corrida. Si una corrida del proyecto obtiene un costo menor que `upper`, se registra como `improved_by_project` y se reporta (el gap se recorta en 0).
- **Sin CP-SAT para PFSP y sin plan alternativo:** si falta `best_lb_up.txt` o falla la validación, la etapa `bks` termina en error. Desaparece la regla "mejor costo observado".
- **Ajustes de V9c:** ver la sección 9.

### 1.4 Todo nuevo: solo instancias oficiales
- **Regla:** no se usa ningún dato generado por corridas anteriores (perfilado, pools de soluciones, candidatas, matrices de evaluación, BKS derivados, particiones ni manifiestos antiguos). Los únicos insumos son `official_instances/` (BPPLIB, `flowshop2.txt`, `best_lb_up.txt` y el PDF de verificación), `config/` y `data/literature/` (matriz de OE1, que no es una corrida).
- **Limpieza (F0):** (1) commit de seguridad en git, para que el historial conserve V8 sin ser un insumo; (2) borrar del árbol de trabajo `results/`, `data/profiling_tables/`, `data/evaluation/`, `data/partitions/`, `data/MANIFEST_SHA256.json`, `data/official_instances/`, `.coverage`, `.pytest_cache/` y `.pytest_tmp/`; (3) no se crea `results_v8/`. Las particiones y el manifiesto se regeneran desde `official_instances/`.
- **Referencias del gap solo oficiales o calculadas sobre archivos oficiales:**
  - BPP: cota `⌈Σw/C⌉`, óptimo `n/3` en triplets y CP-SAT sobre el archivo de la instancia (BPPLIB no entrega un archivo de referencias en la carpeta). Si se agregara el `BKS.csv` de BPPLIB, tendría precedencia.
  - PFSP: tabla de Taillard (1.3).
  - Se eliminan la corrida larga de IG que fijaba la referencia de PFSP en el pool, `best_known_map` con mínimo observado y `train_refs`.
- **Garantías técnicas:**
  1. La etapa `env` falla si encuentra salidas cuyo `config_hash` no coincide con la configuración vigente.
  2. Toda salida y todo checkpoint llevan `run_id` y `config_hash` (los checkpoints se nombran con el hash).
  3. `.gitignore` excluye `results/` y las tablas generadas.
  4. Prueba `test_no_legacy_inputs`: recorre `src/` y `scripts/` y exige que toda ruta leída esté en la lista blanca anterior o dentro de `results/` del `run_id` vigente.
  5. El pool de soluciones entrantes se arma desde cero en cada corrida.

---

## 2. Contrato del código

1. **Un comando:** `python run.py` (perfil `full`, reanudable). Variantes: `--quick` (humo, < 20 min), `--from <etapa>`, `--only <etapa>`, `--report-only` (regenera figuras e informe desde los datos, < 1 min), `--fresh` (ignora checkpoints).
2. **Una sola fuente de parámetros:** `config/experiment.yaml`. Cada valor de la tabla de parámetros del Anexo D de V9c vive ahí con su tipo de justificación. Ningún número mágico en `src/`.
3. **Reanudable por etapa y por corrida:** cada etapa escribe `results/stages/<etapa>.done` con el hash de su configuración; si cambia, se invalida.
4. **Compuertas de aceptación** al final de cada etapa. Si una falla, la etapa termina con aviso visible en el informe; no se oculta ni se corrige en silencio.
5. **Salida única:** `results/REPORT.md` (texto con cifras reales y figuras), `results/summary.json`, `results/figures/*.png|pdf`.
6. **Carácter exploratorio:** banner en todo lo que use la partición de prueba.
7. **Windows:** 3 procesos con `ProcessPoolExecutor` y guarda `if __name__ == "__main__"`; ejecución recomendada con el equipo sin otra carga.
8. **Todo nuevo (1.4):** ningún dato de corridas anteriores entra al flujo; la primera ejecución parte solo de `official_instances/`.

---

## 3. Qué eliminar, conservar, editar y crear

### Eliminar
| Archivo / contenido | Motivo |
|---|---|
| `src/allocation/benders.py`, `tests/test_benders.py` | Benders sale de la tesis (solo mención) |
| `scripts/05_solve_allocation.py`: `--benders`, `p4_comparison`, `benders_convergence` | Idem |
| `plots.fig_benders_convergence` y fig11 | Idem |
| `hypotheses.py`: `h2_gains`, `h2_tests`, `h3_tests` y Friedman como contraste | H2 (posición) y H3 se reemplazan por H2 (evaluación); Friedman queda solo descriptivo |
| `07_run_hypotheses.py`: plantillas `h2_trees` y el doble flujo val/test | Se reescribe |
| `DOCUMENTO_MAESTRO.md` y todo lo generado antes (`results/`, `data/profiling_tables/`, `data/evaluation/`, `data/partitions/`, manifiesto, BKS derivados) | Obsoletos; se eliminan del árbol de trabajo (1.4). El historial de git los conserva |
| `scripts/04_generate_figures.py`, `06_statistics.py`, `run_all.py` | Reemplazados por las etapas y `run.py` |
| `01_prepare_benchmarks.py --bks-pfsp`, rutas manuales de `bks_overrides()`, `train_refs` (07), `best_known_map` con mínimo observado, `REF_TERMINAL` y la corrida de IG de `_pool` | La referencia pasa a ser solo oficial (1.3 y 1.4) |
| Dependencias sin uso (`deap`, `networkx`, `seaborn`, `joblib`, `tqdm`, `scikit-posthocs`, `pingouin`) | Verificar con `grep`; dejar solo lo importado. Agregar `psutil` |

### Conservar (retoques mínimos)
`core/instance.py`, `core/official.py`, `core/base_terminal.py` (solo el reloj), `terminals/**` (parámetros de ventana desde la configuración), `generator/tree.py`, `allocation/enumerator.py` (estados), `01_prepare_benchmarks.py`, `00_validate_taxonomy.py`, `03_run_tree_study.py` (OE2) y sus pruebas.

### Editar
| Archivo | Cambio |
|---|---|
| `profiling/exporter.py` | 5 estados; éxito = mejora de estado o, desde σ3, reducción estricta del gap; σ4 no se perfila; c̃ en fracción de B y g̃ en fracción; `b_min` desde el reloj |
| `analysis/benchmark.py` | Pool con σ1…σ3 (σ4 solo como referencia del terminal vacío), armado desde cero con la referencia oficial; sin `REF_TERMINAL`; `timing.clock()` |
| `core/official.py` | `bks_overrides()` lee solo `data/official_instances/bks_{bpp,pfsp}.csv` de la etapa `bks`; analizador de `best_lb_up.txt`; manifiesto con el PDF y la tabla de Taillard |
| `allocation/cp_model.py` | Estados 1…4 en la restricción (3); unidades normalizadas; λ por penalización exacta; callback de cota; parámetros de CP-SAT explícitos |
| `allocation/dp.py` | Estados; `candidates()` según 1.2 |
| `evaluation/racing.py` | N = 20; regret y top-k como criterios principales; ρ complementario; matriz precomputada; 30 réplicas de diseño; costo de calibración prorrateado; `N_eq` |
| `evaluation/population.py` | Estrategias de H1, firma de árbol para detectar coincidencia, línea base GP con registro por evaluación |
| `statistical/stats_utils.py` | Permutación por cambio de signo, BCa, p de unión-intersección, Holm sobre `p_j`, sensibilidad de δ, potencia simulada |
| `analysis/plots.py` | Rediseño (F6) |
| `tests/*` | Ajustar a 5 estados y a las pruebas nuevas |
| `README.md`, `pyproject.toml`, `requirements.txt` | Reescribir para V9c |

### Crear
`run.py`, `config/experiment.yaml`, `src/core/timing.py`, `src/pipeline/` (una función por etapa), `scripts/bks_compute.py`, `scripts/pilot_censoring.py`, `src/analysis/convergence.py`, `src/analysis/report.py`, pruebas de compuertas y de calidad de curvas.

---

## 4. `config/experiment.yaml` (esquema)

```yaml
clock:        {mode: fine, calibration_tol: 0.03, canary_s: 0.2}
budgets:      {b_min: auto, b_max: 1.0, levels: 15}          # auto = max(0.01, 10 x resolución)
profiling:    {seeds: 30, precision_halfwidth_max: 0.10, state_targets_gap_pct: {1: 10.0, 2: 2.5, 3: 0.5}}
states:       {cuts_pct: [5.0, 1.0, 0.0]}                    # σ1>5, σ2 (1,5], σ3 (0,1], σ4 =0
censoring:    {target: [0.30, 0.70]}
bks:          {bpp_cap_s: 3600, bpp_global_budget_h: 8,
               pfsp_file: official_instances/PFSP/best_lb_up.txt,
               pfsp_crosscheck_pdf: "official_instances/PFSP/20261004 Better solutions PFSP v12.pdf",
               pfsp_expected_open: [ta051, ta054, ta055, ta059, ta060]}
legacy:       {allow: [official_instances, config, data/literature], fail_on_stale_outputs: true}
model:        {depth_max: 4, budget_per_leaf: 0.25, eps_grid: 10, lambda_rule: dual_x10, n_candidates: 20}
oe4:          {exec_seeds: 10, design_seeds: 30, t_first: [3, 5, 8], alpha: [0.05, 0.10], criterion: min_cpu_s.t_regret_le_delta}
oe5:          {delta_pp: 0.5, delta_sensitivity: [0.25, 1.0], alpha: 0.05, savings_threshold: 0.70, savings_sensitivity: [0.5, 0.9],
               perm_exact_max_n: 20, perm_mc: 100000, bca_boot: 10000, seeds: 30, partition: test, exploratory: true}
tau_eval:     {bpp: 1.0, pfsp: 2.0}                          # gap objetivo del costo PAR10 por árbol
curves:       {min_points: 30, max_step_frac: 0.25, grid_points: 200, min_replicas: 30}
```

---

## 5. Etapas, entradas y salidas

| Etapa | Entrada | Salida | Compuerta |
|---|---|---|---|
| `env` | config | `results/env.json` (resolución, razón del reloj, núcleos, versiones, `run_id`, `config_hash`) | calibración ±3 %; sin salidas de otra configuración |
| `data` | `official_instances/` | particiones y manifiesto SHA-256 (regenerados) | disjunción de particiones; PDF y `best_lb_up.txt` registrados |
| `bks` | instancias de BPP, `best_lb_up.txt`, PDF | `data/official_instances/bks_{bpp,pfsp}.csv` con `value,proved,bound,source` | 40 instancias de PFSP leídas; `lower ≤ upper`; abiertas = {ta051, ta054, ta055, ta059, ta060}; PDF sin mejoras para las 40; `% proved` de BPP informado |
| `pilot` | validación | `config/terminals_tuned.yaml`, `results/pilot_censoring.csv` | censura de exactos 30–70 % por dominio |
| `profile` | entrenamiento, BKS, tuned | `data/profiling_tables/*`, `results/profile_precision.csv`, confusión | % de celdas bajo el criterio de precisión |
| `allocate` | tablas | asignación óptima, Pareto, 20 candidatas, `results/allocation_*.csv` | CP-SAT = DP; 20 candidatas distintas; Pareto ≥ 10 puntos |
| `oe4` | candidatas, validación | matriz, calibración, sustituto | regret y top-k reportados; ρ complementario |
| `oe5` | tablas y protocolo fijados | `h1_tests.csv`, `h2_tests.csv`, `power.csv`, descriptivos | potencia por dominio; banner exploratorio |
| `report` | todo lo anterior | `REPORT.md`, `summary.json`, figuras | calidad de curvas C1–C4 |

---

## 6. Plan paso a paso

### F0. Preparación y limpieza total (0,5 día)
1. Rama git `v9c` y commit de seguridad del estado actual (conserva V8 en el historial).
2. **Limpieza (1.4):** borrar `results/`, `data/profiling_tables/`, `data/evaluation/`, `data/partitions/`, `data/MANIFEST_SHA256.json`, `data/official_instances/`, `.coverage`, `.pytest_cache/` y `.pytest_tmp/`. Verificar con `git status` que solo quedan `official_instances/`, `config/`, `data/literature/`, `src/`, `scripts/` y `tests/`.
3. Depositar `official_instances/PFSP/best_lb_up.txt` (1.3). Confirmar que el PDF de Brunner sigue en la misma carpeta.
4. Congelar `requirements.txt` (versiones instaladas); agregar `psutil`.
5. `python -m pytest -q` en verde antes de tocar nada (línea base; las pruebas usan recortes de instancias oficiales y no datos generados).
**Aceptación:** repo sin datos generados, `best_lb_up.txt` presente y línea base de pruebas conocida.

### F1. Reloj y entorno (0,5 día)
1. `timing.py`: `measure_resolution()`, `clock()`, `pin_to_core()`, `calibrate()`, `canary()`.
2. `BaseTerminal.execute` y `expired()` usan `clock()`.
3. `env` escribe `results/env.json`.
4. Prueba `test_timing.py`: resolución < 1 ms y calibración dentro de ±3 %.
**Aceptación:** `env.json` con `r` de los 3 procesos; si falla, se activa el plan B (1.1).

### F2. BKS y censura (1 día)
1. `bks_compute.py` (`bks` en `run.py`):
   - **BPP U120 y U250** (40 instancias): CP-SAT hasta optimalidad probada o 3600 s, con parada inmediata si el incumbente alcanza `⌈Σw/C⌉`. Presupuesto global de 8 h; lo no cerrado se marca y usa la mejor cota. Orden: entrenamiento, validación.
   - **BPP triplets** (prueba): óptimo conocido `n/3`; no se calcula.
   - **PFSP:** lectura y validación de `best_lb_up.txt` con verificación cruzada contra el PDF (1.3). Sin CP-SAT y sin alternativa si falla.
2. `core/official.bks_overrides()` lee solo las tablas generadas en esta corrida; el gap usa `value`. Se eliminan el mínimo observado y la corrida de IG de referencia.
3. `pilot_censoring.py` (sobre validación): barre la ventana de CPSAT_Window y BnB_Window, `m` de CPSAT y SubMIP, y el rango de presupuestos; elige la combinación con censura de exactos entre 30 y 70 % en más celdas; escribe `config/terminals_tuned.yaml`.
4. Heatmap de censura (terminal × presupuesto × estado) con la banda objetivo.
**Aceptación:** censura media de exactos entre 30 y 70 % por dominio. Si PFSP no lo logra con ventana ≥ 4, se reporta y se acota el rango de presupuesto.

### F3. Perfilado con cinco estados (0,5 día de código + cómputo)
1. `state_of_gap` → 1…4 y corte en 0; `success`, `par10`, `build_cells` según B.2 de V9c.
2. `_pool`: se arma desde cero con constructivos y mejoradores sobre las instancias oficiales de entrenamiento, con la referencia oficial (sin corridas previas); objetivos de gap por estado (σ1 10 %, σ2 2,5 %, σ3 0,5 %); estados sin solución → sin celdas (aceptado y reportado).
3. Criterio de precisión: semiamplitud del IC95 % de la media por celda ≤ 10 % de la media; `profile_precision.csv`.
4. Reanudable por corrida; 3 procesos fijados a núcleos físicos.
**Aceptación:** tabla por dominio con celdas por estado, κ y E_trans medios y % de celdas bajo precisión.

### F4. Modelo de asignación (1 día)
1. `cp_model.py` y `dp.py` con cinco estados y coeficientes normalizados; el enumerador sigue como oráculo para D = 2.
2. **λ por penalización exacta:** relajación lineal con HiGHS → multiplicador dual de (5) → λ = 10 × ese valor; prueba de que `s = 0` cuando ε es alcanzable.
3. **Frontera de Pareto:** λ fijo y 10 valores de ε equiespaciados entre el gap mínimo alcanzable con B y el de la asignación heurística más barata.
4. **Candidatas (1.2):**
   - DP de **k mejores** por (hoja, estado, presupuesto usado) con listas de hasta K = 200 cadenas; si tras deduplicar por árbol ejecutable hay menos de 60, se duplica K hasta 1 600; si aun así faltan, CP-SAT con cortes de exclusión.
   - Selección de 20 por farthest-point sobre (CPU predicha, gap predicho, presupuesto, hojas exactas), estandarizado, desde la óptima.
   - Prueba: `len({signature}) == 20` en cada dominio y D = 3.
5. Verificación CP-SAT = DP en todas las configuraciones y = enumeración en D = 2.
6. Convergencia del solver (Anexo): ver C5 en F6.
**Aceptación:** 20 candidatas distintas por dominio, Pareto con ≥ 10 puntos, 0 discrepancias CP-SAT/DP.

### F5. OE4 y OE5 (1,5 días)
**OE4 (validación)**
1. `build_matrix`: cada candidata × instancia × semilla de ejecución (10); guarda CPU, gap y costo tras cada hoja; reanudable.
2. 30 réplicas de diseño sobre la matriz con `ReplayOracle` (reordenan instancias y semillas).
3. Métricas por réplica: `regret`, top-k frente al azar (hipergeométrica), ρ con IC bootstrap, ahorro de CPU y `N_eq`.
4. Calibración de `T_primera` ∈ {3, 5, 8} y `α` ∈ {0,05; 0,10} con el criterio fijado antes (mínimo CPU sujeto a regret ≤ δ); los valores elegidos se escriben en la configuración y quedan congelados.
5. Validación predictiva del sustituto: MAE, RMSE, sesgo y Spearman de CPU y gap.

**OE5 (prueba, exploratorio)**
1. Estrategias de H1 y `signature()` para detectar coincidencia con la óptima.
2. `stats_utils`:
   - `signflip_test(d, alternative)`: exacta si n ≤ 20 (2ⁿ), Monte Carlo 100 000 si no.
   - `bca_interval(x, stat, alpha, B=10 000)`; p-valor invirtiendo el intervalo.
   - `iut_p = max(p_costo, p_calidad)` y `holm(p_j)`.
   - `power_sim(pool, n, delta, m=4)` por remuestreo con Holm.
3. `hypotheses.py`:
   - **H1:** por alternativa j, `D_j` (permutación unilateral) y `E_j` (BCa < δ); `p_j = máx`; Holm sobre los `p_j`; las coincidencias salen como "no evaluable". Sensibilidad: Wilcoxon, t pareada, δ ∈ {0,25; 0,5; 1,0}.
   - **H2:** 30 réplicas, `r_s` (permutación de una muestra contra 0,70) y `g_s` (BCa < δ); `p = máx`. Complemento: mismo contraste sobre la búsqueda de GP.
4. Descriptivos de la posición: ganancia por hoja y estado entrante, a partir de las tablas y de los árboles ganadores (sin pruebas).
5. GP: `gp_search` registra `(cpu_acumulado, mejor_costo)` en cada evaluación; 30 semillas.
**Aceptación:** `h1_tests.csv` con 4 filas por dominio (o "coincide"), `h2_tests.csv`, potencia por dominio y banner exploratorio.

### F6. Figuras y convergencias suaves (1 día)
**Reglas (aplican a toda curva):**
1. Cada curva es el promedio o la mediana de ≥ 30 réplicas, con banda Q25–Q75 o IC bootstrap; nunca una sola corrida.
2. Grilla común de 200 puntos (logarítmica o lineal según el eje) y reglas de arrastre explícitas.
3. Envolvente monótona (`cummin`) solo donde la magnitud es monótona por definición; no se aplica LOESS ni medias móviles que cambien la forma.
4. Reloj fino (F1) para evitar los escalones de 15,6 ms.
5. **Compuerta `curve_quality(x, y)`:** ≥ 30 puntos distintos y salto máximo entre puntos consecutivos de la mediana ≤ 25 % del rango total. Si falla, el informe lo señala y la figura lleva la leyenda "convergencia abrupta".

| Figura | Qué muestra | Por qué es suave |
|---|---|---|
| **C1 Convergencia del diseño** (principal) | Calidad del árbol elegido (regret en pp) frente al CPU de diseño acumulado: evaluación completa, racing + capping y GP libre | 30 réplicas por método; cada punto agrega una evaluación |
| C2 Racing paso a paso | Candidatas vivas, CPU acumulado relativo a la evaluación completa y regret del líder frente a instancias evaluadas | Promedio de 30 réplicas; descenso gradual por eliminaciones |
| C3 Anytime por estrategia | Gap medio de cada estrategia de H1 frente al CPU acumulado dentro del árbol | Promedio sobre instancias y semillas con interpolación entre hojas |
| C4 Estimación | Semiamplitud del IC95 % de la media por celda frente al número de semillas | Curva ~ 1/√n promediada sobre celdas; respalda las 30 semillas |
| C5 Optimizador (anexo) | Brecha primal-dual frente al trabajo del solver (ramificaciones + conflictos), con `presolve` desactivado y cota por callback | Si converge en pocos pasos se muestra el tiempo al óptimo (tabla); no se simula suavidad |

**Otras figuras:** perfiles por terminal y estado con isotónica; heatmap de censura con banda 30–70 %; matrices de confusión τ; frontera de Pareto con ≥ 10 valores de ε; mapa de calor de la calibración (T_primera × α) con regret y top-k; sustituto predicho frente a observado; diferencias pareadas de H1 (puntos por instancia con línea en cero) y bosque con intervalos BCa frente a δ; H2 como ahorro `r_s` con la línea 0,70 y regret con δ.
**Aceptación:** todas las figuras se generan con `--report-only`; C1–C4 pasan la compuerta.

### F7. Orquestación (0,5 día)
1. `run.py` con las etapas de la sección 5; sellos por etapa; `--from/--only/--quick/--fresh/--report-only`.
2. `report.py` arma `REPORT.md`: decisiones de H1 y H2 por alternativa, tablas, figuras y lista de compuertas (cumplida / no cumplida / causa).
3. Perfil `quick`: 1 instancia por clase, 3 semillas, N = 6, 3 niveles de presupuesto.
4. `results/run.log` con tiempos por etapa y CPU total.
**Aceptación:** `python run.py --quick` termina sin errores y produce el informe; `python run.py` es reanudable.

### F8. Pruebas y documentación (0,5 día)
1. Pruebas nuevas o ajustadas: estados 1…4, éxito desde σ3, σ4 sin celdas, `candidates` devuelve 20 distintas, λ exacta (`s = 0`), `signflip` exacto frente a enumeración, BCa con caso conocido, IUT = máximo, Holm, `ReplayOracle`, `curve_quality`, `timing`.
2. README nuevo (un comando, estructura, parámetros) y `CAMBIOS.md` que referencie `CAMBIOS_V9.md` de la propuesta.
3. Limpieza de código muerto (`ruff` y `grep`).

---

## 7. Calendario hacia el 30 de noviembre (hoy es 24)

| Día | Trabajo | Cómputo que se deja corriendo |
|---|---|---|
| 24–25 nov | F0 (limpieza total), F1, F2 (código) | BKS de BPP (CP-SAT) en segundo plano; lectura de `best_lb_up.txt` |
| 25–26 nov | F2 (piloto de censura), F3 (código) | Piloto sobre validación |
| 26–27 nov | F3, F4 | Perfilado completo (≈ 3–4 h con 3 procesos, según el README) |
| 27–28 nov | F5 (OE4) | Matriz de validación y calibración |
| 28–30 nov | F5 (OE5), F6, F7 | H1, H2 y GP sobre la partición de prueba |
| 30 nov | F8 y entrega del informe | — |

El camino crítico es **piloto de censura → perfilado → matriz de OE4 → OE5**: el perfilado no puede arrancar antes de cerrar la censura, porque cambia las celdas.

---

## 8. Riesgos y planes B

| Riesgo | Señal | Plan B |
|---|---|---|
| La calibración del reloj falla | `|r − 1| > 3 %` | Modo `coarse` con `b_min = 0,156 s` (1.1) |
| La censura de PFSP no entra en 30–70 % | Piloto sin combinación válida | Acotar el rango de presupuesto y reportar la compuerta como no cumplida |
| El cierre de BKS de BPP excede 8 h | Presupuesto global agotado | Marcar `proved = false` y usar la mejor cota; el informe lo declara |
| Falta `best_lb_up.txt` o falla su validación | La etapa `bks` termina en error | No hay alternativa (1.3): se vuelve a descargar desde la fuente [5] del informe y se revisa a mano el conjunto de instancias abiertas |
| El DP de k mejores no da 20 distintas | `< 20` tras K = 1 600 | CP-SAT con cortes de exclusión; si persiste, reportar N efectiva |
| Quedan datos de V8 en el árbol | `test_no_legacy_inputs` o `env` fallan | Repetir la limpieza de F0; no se omite la prueba |
| Una curva sale abrupta | `curve_quality` falla | Aumentar réplicas o reducir el paso de la grilla; si persiste, se etiqueta en la figura |
| Potencia < 0,80 en un contraste | `power.csv` | Se declara exploratorio con esa salvedad (ya previsto en V9c) |
| El cómputo supera el plazo | Estimación de `run.log` | Reducir primero semillas del OE4 (10 → 5) y réplicas de GP, nunca las instancias de prueba ni la configuración congelada |

---

## 9. Ajustes que esta implementación exige a la Propuesta V9c
1. **5.1:** reloj de alta resolución calibrado contra `process_time` y verificado por lote (1.1).
2. **5.2, paso 1 y 5.3:** BKS de BPP con CP-SAT sobre los archivos oficiales con presupuesto global de 8 h; BKS de PFSP desde la tabla publicada de Taillard (`best_lb_up.txt`), con verificación cruzada contra el informe de Brunner (v12). Citar ambas fuentes y registrar sus hashes en el Anexo A.
3. **2.5 (limitaciones) y Anexo C:** el BKS de PFSP son cotas publicadas, no calculadas aquí; cinco instancias de la prueba (ta051, ta054, ta055, ta059, ta060) tienen óptimo abierto y se marcan como tales.
4. **5.2, paso 4:** las N candidatas son las N mejores asignaciones distintas y espaciadas por distancia máxima-mínima (1.2).
5. **Anexo D:** agregar a la tabla de parámetros el criterio de calibración del reloj (±3 %) y el presupuesto global de BKS (8 h).

---

## 10. Definición de terminado
- [ ] `python run.py` corre de punta a punta y es reanudable.
- [ ] `results/REPORT.md` con H1 (4 alternativas o "coincide") y H2, ambos con su condición de calidad, y banner exploratorio.
- [ ] 20 candidatas distintas por dominio; censura de exactos 30–70 % por dominio (o compuerta marcada).
- [ ] C1–C4 pasan `curve_quality`; C5 se explica honestamente.
- [ ] Pruebas en verde; sin Benders ni código de la hipótesis de posición.
- [ ] README y `CAMBIOS.md` actualizados.
- [ ] `test_no_legacy_inputs` en verde: ningún dato de corridas anteriores en el flujo.
- [ ] `bks_pfsp.csv` con 40 instancias y las 5 abiertas esperadas, verificadas contra el PDF.
