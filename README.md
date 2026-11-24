# Asignación Óptima de Terminales Exactos y Heurísticos en Árboles de Generación Automática de Algoritmos

**Tesis de Grado:** *Un enfoque de mínimo costo computacional de evaluación*
**Autor:** Benjamin Alejandro Moya Monsalve · **Profesor guía:** Dr. Víctor Parada Daza · **USACH, Depto. de Ingeniería Informática**
**Hardware de referencia:** Intel Core i3-10100 (4 núcleos / 8 hilos), 16 GB RAM, Windows 11
**Base:** Propuesta de Tesis V8 (cubre OE2 a OE5 en código)

---

## Qué hace

Asigna terminales exactos y heurísticos, con su presupuesto de tiempo, a las hojas de un árbol de generación automática de algoritmos.

1. **Perfilado por estado (OE3).** Cada terminal se mide sobre las instancias de **entrenamiento** desde cada estado de calidad entrante σ (σ0 sin solución; σ1 gap > 5 %; σ2 1–5 %; σ3 ≤ 1 %), en los **15 niveles de presupuesto Θ** (0,01 a 1 s) y con **30 semillas por celda**. Cada celda guarda la CPU esperada `c_cpu` (objetivo del modelo), el costo `c_par10` (complementario), el gap medio `g` (regresión isotónica solo sobre el gap), el estado de salida modal `τ`, el índice de consistencia `κ` y el error de transición `E_trans`. Hay además una matriz de confusión τ frente al estado observado.
2. **Asignación (OE3).** Para un árbol de |L| = 2^D ≤ 16 hojas ejecutadas en secuencia:

```
min  Σ c_cpu(o)·z[l,o] + λ·s
s.a. (1) Σ_o z[l,o] = 1                              una opción o = (terminal, presupuesto, estado entrante) por hoja
     (2) hoja 0: constructivos desde σ0; resto: mejoradores o terminal vacío (los constructivos solo van en la primera hoja)
     (3) estado entrante de l+1 = τ(o) de la hoja l   cadena de estados
     (4) Σ b(o)·z[l,o] ≤ B                            presupuesto total
     (5) g(o_última) − s ≤ ε                          calidad de la última hoja, con holgura s ≥ 0 penalizada por λ
```

Se resuelve con **CP-SAT** y con una **programación dinámica exacta** (oráculo de verificación; ambos usan los mismos coeficientes enteros ×10⁵). El DP también entrega las **N mejores asignaciones** a lo largo de la frontera costo–calidad (barrido de B, ε y λ). **La asignación solo lee tablas `train`** (`options()` lanza `ValueError` si recibe otra).

3. **Benders (P4, exploratorio).** Relajación continua del modelo (presupuesto continuo, envolvente convexa inferior de los perfiles). El maestro entero se resuelve con CP-SAT y el subproblema lineal con HiGHS; los cortes salen de los multiplicadores duales. El valor al que converge es una **cota inferior** del óptimo sobre la grilla (Apéndice A de la propuesta). La dualidad fuerte se verifica en cada iteración (`dual_gap_max`).
4. **Racing y capping (OE4).** Racing con prueba t pareada unilateral (tras `t_first` instancias, nivel `alpha`) y capping por cota determinista de la suma de costos, calibrados **solo en validación**. Criterio: Spearman ρ ≥ 0,85 con ahorro de CPU de diseño ≥ 30 %. Incluye la **validación predictiva del sustituto** (MAE, RMSE, sesgo y Spearman de CPU y gap predichos frente a observados).
5. **Contrastes (OE5).** H1 y H1b (asignación óptima frente a uniforme, aleatoria, todo exacto y todo heurístico), H2 (orden de composición (C,H,E) frente a (C,E,H)), H3 y H3b (racing + capping frente a evaluación completa) y **potencia** de la no inferioridad por dominio.

**Datos: solo instancias oficiales** de `official_instances/` (sin generadores propios):

| Dominio | Fuente | Entrenamiento (perfilado y asignación) | Validación (OE4) | Prueba (OE5) |
|---|---|---|---|---|
| BPP | BPPLIB / Falkenauer | U n=120 (20) | U n=250 (20) | T n=120 y n=249 (40) |
| PFSP | Taillard, `flowshop2.txt` (generador de las 120 instancias) | ta011–020, 20×10 (10) | ta041–050, 50×10 (10) | ta021–030, 20×20 y ta051–060, 50×20 (20) |

Los 81 archivos crudos son 80 de BPP (uno por instancia) y `flowshop2.txt`. Las matrices de PFSP se regeneran con el generador oficial de Taillard (verificado en `tests/test_official.py`). Cada archivo usado se registra con SHA-256 en `data/MANIFEST_SHA256.json`.

---

## Estructura

```text
├── README.md · pyproject.toml · requirements.txt · .gitignore
├── official_instances/      # Instancias oficiales (solo lectura): BPPLIB/ y PFSP/ (flowshop2.txt)
├── config/                  # taxonomy.yaml (OE1), domains.yaml (clases, particiones, estados, perfilado, modelo)
├── data/
│   ├── MANIFEST_SHA256.json # Hashes de los archivos oficiales
│   ├── partitions/          # Particiones train / val / test por dominio
│   ├── profiling_tables/    # <dom>_profiles (celdas), _confusion, _state_gap (CSV y Parquet)
│   └── evaluation/          # Poblaciones de árboles de OE4 (trees_<modo>_<dom>.json)
├── results/
│   ├── raw_runs/            # Checkpoints reanudables (jsonl) y pools de soluciones entrantes
│   ├── processed/           # CSV y reportes (.md) de cada fase
│   └── figures/             # Figuras (PNG y PDF)
├── src/
│   ├── core/                # Instancias, interfaz BaseTerminal, carga de instancias oficiales
│   ├── terminals/           # 8 heurísticos y 4 exactos (BPP y PFSP)
│   ├── profiling/           # Celdas por estado: CPU, PAR10, gap isotónico, τ, κ, E_trans
│   ├── allocation/          # CP-SAT (cp_model.py), DP exacto y candidatas (dp.py), enumerador, Benders, convergencia
│   ├── generator/           # Árboles tipados (GP libre = línea base): generador, mutación, cruce, validador, ejecutor
│   ├── analysis/            # Perfilado por estado (benchmark.py) y figuras
│   ├── statistical/         # Holm, Friedman por permutación, contrastes pareados, no inferioridad, potencia, H1–H3
│   └── evaluation/          # Candidatas y estrategias (population.py), racing + capping y validación predictiva (racing.py)
├── tests/                   # 65 pruebas
└── scripts/                 # CLI por fase (ver más abajo)
```

---

## Instalación

```bash
cd Asignacion-optima-de-terminales-exactos-y-heuristicos
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements.txt  # Python 3.11+
```

---

## Uso

```bash
python scripts/01_prepare_benchmarks.py     # valida instancias oficiales, escribe SHA-256 y particiones
python -m pytest -q                         # 65 pruebas (~2 min)
python scripts/run_all.py --quick           # humo de todo el pipeline (minutos)
python scripts/run_all.py                   # estándar: 3 instancias de entrenamiento, 3 semillas
python scripts/run_all.py --full            # experimentación completa (horas; ver abajo)
```

### Cómputo completo (para la experimentación)

Se recomienda por fases, porque cada una es reanudable (Ctrl+C y volver a lanzar el mismo comando):

```bash
python scripts/02_run_terminal_benchmark.py --full --workers 3     # perfilado: solo instancias de entrenamiento, 30 semillas, 15 niveles
python scripts/05_solve_allocation.py --time-limit 60 --rel-gap 1e-4 --depths 2 3 4 --lambdas 0.1 1 10 100 1000 --seeds 30 --benders
python scripts/04_calibrate_racing.py --full                        # OE4: evaluación completa en validación y calibración
python scripts/07_run_hypotheses.py --full --partition val          # potencia de H1b y plan de análisis (validación)
python scripts/07_run_hypotheses.py --full --partition test         # CONFIRMATORIO: solo después de fijar el protocolo
python scripts/06_statistics.py
python scripts/04_generate_figures.py
```

- **3 procesos** (uno por núcleo físico) y **1 hilo por solver**. Mida CPU con `time.process_time()` y no use el equipo para otra cosa mientras corre.
- **Reanudables:** perfilado (`results/raw_runs/profiling_v8_<modo>.jsonl` y `pool_v8_<modo>.json`), evaluaciones de árboles (`oe4_v8_groundtruth_*.jsonl`, `oe5_*.jsonl`). `--fresh` empieza de cero. La fase de asignación (05) no tiene checkpoint.
- **Costos de cómputo (estimación).** Perfilado: 4 mejoradores × 15 niveles × 3 estados × 30 semillas × 20 instancias ≈ 108 000 corridas en BPP más ≈ 54 000 en PFSP, con CPU media de ~0,24 s por corrida (≈ 3 a 4 h con 3 procesos). OE4 y OE5 dependen de las candidatas y de las semillas: `--quick` imprime `cpu_full_s` para extrapolar.

### Scripts

| Script | Qué hace |
|---|---|
| `00_validate_taxonomy.py` | Valida la matriz de literatura (≥ 40 trabajos, 4 ejes) |
| `01_prepare_benchmarks.py [--bks-pfsp archivo.csv]` | Valida instancias oficiales, SHA-256 y particiones; con `--bks-pfsp` instala las cotas de Taillard |
| `02_run_terminal_benchmark.py [--quick\|--full] [--workers N] [--fresh]` | Perfilado por estado → `data/profiling_tables/` |
| `03_run_tree_study.py` | OE2: valida 1000 árboles tipados por dominio |
| `05_solve_allocation.py` | CP-SAT (30 corridas), DP de verificación y, con `--benders`, la comparación P4; `--depths --lambdas --seeds --time-limit --rel-gap` |
| `04_calibrate_racing.py [--quick\|--full]` | OE4: candidatas, evaluación completa en validación, calibración, racing en vivo y validación predictiva |
| `07_run_hypotheses.py [--quick\|--full] --partition val\|test` | OE5: H1, H1b, H2, H3, H3b y potencia |
| `06_statistics.py` | Calidad del perfilado (κ, E_trans) y estadísticas del solver |
| `04_generate_figures.py` | Figuras |
| `run_all.py [--quick\|--full]` | Todo lo anterior en orden |

---

## Convergencia por iteración

Las curvas de convergencia se indexan por **iteraciones** y no por tiempo, que es mucho más ruidoso entre corridas:

| Figura | Qué muestra |
|---|---|
| `fig7_convergencia_asignacion` | Brecha de optimalidad de CP-SAT (media y banda Q25–Q75 de las 30 corridas) frente a las **ramificaciones** de la búsqueda, sobre una grilla logarítmica común de 200 puntos. Un 0 % prueba el óptimo |
| `fig11_convergencia_benders` | Cota inferior (maestro) y superior (subproblema) por **ronda de cortes** |
| `fig7b_tiempo_al_optimo` | CPU al óptimo probado por D y λ (tabla de tiempos, no es una curva de convergencia) |
| `fig6_perfiles_por_estado` | Gap medido e isotónico frente al presupuesto, por terminal y estado entrante |
| `fig8_frontera_pareto` | CPU predicha frente a gap final predicho al barrer λ |
| `fig9_correlacion_racing`, `fig10_calibracion_racing` | Fidelidad del ranking y calibración de racing + capping |

---

## Salidas principales (`results/processed/`)

| Archivo | Contenido |
|---|---|
| `terminal_benchmark.csv` | Una fila por corrida de perfilado: terminal, presupuesto, estado entrante, semilla, costo, CPU, censura |
| `allocation_runs.csv`, `allocation_convergence.csv`, `allocation_anytime.csv` | Corridas de CP-SAT con el objetivo del DP, trazas por iteración y curvas agregadas |
| `p4_comparison.csv`, `benders_convergence.csv` | P4: iteraciones, cortes, CPU, `dual_gap_max` y brecha de la relajación frente al DP |
| `oe4_summary.csv`, `oe4_calibration.csv`, `oe4_surrogate.csv`, `oe4_report.md` | Racing + capping y validación predictiva |
| `h1_tests_*`, `h1_blocks_*`, `h2_tests_*`, `h3_tests_*`, `power_h1b_val.csv`, `hypotheses_<partición>.md` | Contrastes de OE5 y potencia |
| `stats_profiles.csv`, `stats_allocation.csv`, `stats_report.md` | Calidad del perfilado y del solver |

---

## Cómo se prueba

```bash
python -m pytest -q
```

65 pruebas, que usan tablas sintéticas y recortes de instancias oficiales (`tests/fixtures.py`) y no dependen de datos generados. Cubren:

- **OE2:** ≥ 4 heurísticos y ≥ 3 exactos; factibilidad, interfaz, límite de tiempo, determinismo; 1000 árboles y 1000 mutaciones/cruces válidos por dominio.
- **OE3:** CP-SAT = DP = **enumeración exhaustiva** (D = 2 y 3) y CP-SAT = DP hasta 16 hojas; cadena de estados y constructivos solo en la primera hoja; holgura y λ; celdas (τ, κ, E_trans, isotónica, confusión); pool de soluciones entrantes; curvas por iteración.
- **P4:** la envolvente convexa, la cota de Benders ≤ óptimo del DP, la dualidad fuerte y la validez de cada corte por enumeración.
- **OE4:** capping como cota determinista (conserva al ganador), racing, calibración, estrategias de H1 con el mismo B, validación predictiva.
- **OE5:** Holm, biserial de rangos pareada, no inferioridad, potencia, Friedman por permutación, H1–H3.
- **Datos:** conteos y tamaños oficiales, particiones disjuntas, matriz de control de Taillard y hashes SHA-256.

Los tests usan `--basetemp=.pytest_tmp` (ver `pyproject.toml`) porque el `TEMP` de Windows con espacios en el usuario puede fallar.

---

## Terminales y árboles

| Dominio | Constructivos | Heurísticos (H) | Exactos (E, con warm-start) |
|---|---|---|---|
| BPP | FFD, BFD | SwapLS, LNS | CP-SAT y sub-MIP HiGHS sobre los m contenedores más vacíos |
| PFSP | NEH, Palmer | InsertionLS, Iterated Greedy | CP-SAT y Branch & Bound sobre una ventana de trabajos |

Interfaz (`src/core/base_terminal.py`): `execute(instance, current_solution, time_limit_sec, seed) -> TerminalResult(solution, cost, cpu_time, is_censored, lower_bound)`. Cada terminal devuelve la mejor solución entre la recibida y la propia. Un árbol se ejecuta como secuencia de hojas (`SEQ(constructivo, SEQ…(mejoradores))`); las hojas con terminal vacío se omiten. El modelo decide terminal **y** presupuesto por hoja, y esa asignación **es** el algoritmo; GP tipado libre (`gp_search`) es la línea base que descubre estructura, terminales y presupuesto sin usar el modelo. Gramática tipada: `ALG := BUILDER | SEQ(ALG, STEP)`; `STEP := IMPROVER | SEQ | IF_IMPROVED | REPEAT_UNTIL`.

---

## Decisiones y limitaciones

- **BKS.** `flowshop2.txt` solo trae semillas, sin cotas. Sin `bks_pfsp.csv` (`python scripts/01_prepare_benchmarks.py --bks-pfsp cotas.csv`, formato `nombre,upper[,lower]`; verifique cada valor contra la fuente de Taillard) el gap de PFSP se mide frente al mejor costo observado y es **optimista**. En BPP la referencia es la cota inferior ⌈Σw/C⌉, que en triplets es el óptimo n/3 y en U puede subestimar el óptimo. La métrica es *gap respecto de la referencia*, no gap de optimalidad.
- **Soluciones entrantes.** Una solución representante por (instancia, estado), elegida del pool de heurísticos más cercana a un gap objetivo (σ1 10 %, σ2 2,5 %, σ3 0,5 %); si una instancia no tiene solución en un estado, no aporta celdas a ese estado. Las 30 semillas varían la aleatoriedad del terminal, no la solución entrante.
- **Transición modal.** τ es una aproximación determinista; κ, E_trans y la matriz de confusión miden su error, y la validación predictiva (OE4) mide el efecto sobre CPU y gap.
- **Capping.** La cota determinista corta casi todo lo malo, así que el Spearman del ranking completo puede ser menor que la fidelidad del ganador. Se reporta `winner_rank_full` junto con ρ.
- **H3.** Racing se calibra en validación; el costo de esa calibración (`cpu_full_s` de `oe4_summary.csv`) se suma al costo de diseño (`cpu_race_total`) y se reporta aparte el ahorro de la selección. Se informa también sin calibración.
- **Benders.** Es una relajación con envolvente convexa e intervalos de presupuesto envolventes; da una cota, no una asignación, y se compara contra CP-SAT y el DP sin supuesto de superioridad. Los precios sombra son de la relajación.
- **No implementado (declarado como futuro en la propuesta):** análisis de supervivencia, modelo probabilístico de estados, ablación M0–M4, GE y representación paramétrica como referencia, modelo mixto/ART de H2 (solo se reporta la tabla descriptiva por estado entrante), y la comparación de H3 sobre la búsqueda de la línea base GP.
- **Potencia.** `power_h1b_val.csv` estima la potencia de H1b por dominio con las diferencias observadas en validación y Holm de 4 comparaciones; si es < 0,80, el contraste de ese dominio se declara exploratorio.
- **Prerregistro.** Fije las pruebas y los márgenes antes de correr `--partition test`.
