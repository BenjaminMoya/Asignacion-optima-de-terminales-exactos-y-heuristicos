# Asignación Óptima de Terminales Exactos y Heurísticos en Árboles de Generación Automática de Algoritmos

**Tesis de Grado:** *Un enfoque de mínimo costo computacional de evaluación*  
**Autor:** Benjamin Alejandro Moya Monsalve  
**Profesor Guía:** Dr. Víctor Parada Daza  
**Institución:** Universidad de Santiago de Chile (USACH) — Departamento de Ingeniería Informática  
**Hardware de referencia:** Intel Core i3-10100 (4 núcleos / 8 hilos), 16 GB RAM, Windows 11  
**Base:** Propuesta de Tesis V2

---

## Descripción del Proyecto

Este proyecto investiga la asignación óptima de terminales exactos y heurísticos junto con su presupuesto de tiempo en árboles de generación automática de algoritmos (GP / GE), minimizando el costo computacional de diseño y ejecución. La propuesta separa el problema en dos etapas:

1. **Perfilado:** se mide cada terminal en función de su presupuesto, por clase de instancia, y se construyen tablas con el costo de CPU esperado `c̄` (ajustado por censura con PAR10) y el gap esperado `ḡ`.
2. **Asignación:** un modelo de programación entera lineal (CP-SAT) elige terminal y presupuesto para cada hoja:

```
min  Σ_{l,k,b} c̄(k,b)·x[l,k,b]
s.a. (1) Σ_{k,b} x[l,k,b] = 1        ∀ hoja l
     (2) Σ b·x[l,k,b] ≤ B            presupuesto total
     (3) Σ ḡ(k,b)·x[l,k,b] ≤ ε       tolerancia de calidad
     (4) x binaria
```

Dominios: **1D Bin Packing (BPP)**, con instancias estilo Falkenauer, y **Permutation Flowshop (PFSP)**, con instancias estilo Taillard. Los exactos reciben la solución de los heurísticos previos como pista inicial (*warm-start*) y resuelven un subproblema acotado. Todo corre en Python con software libre (sin R).

**Alcance implementado:** OE1 (parcial) y OE2 (completo), más el perfilado y el modelo de asignación de OE3 para poder medir la convergencia. Lo demás (OE4 racing y capping, OE5 hipótesis) queda pendiente.

---

## Estructura del Repositorio

```text
├── .gitignore
├── README.md
├── pyproject.toml
├── requirements.txt
├── config/                  # taxonomy.yaml (OE1), domains.yaml (dominios, métricas, presupuestos)
├── data/                    # Gestión de datos de benchmark
│   ├── raw/                 # Instancias generadas (BPP y PFSP)
│   ├── partitions/          # Particiones estratificadas 40/30/30 (train, val, test)
│   ├── literature/          # Matriz de literatura de OE1 (plantilla)
│   └── profiling_tables/    # Tablas de perfilado (c̄ PAR10, ḡ) por dominio
├── results/                 # Resultados experimentales
│   ├── raw_runs/            # Checkpoint de corridas (jsonl, reanudable)
│   ├── processed/           # CSV agregados, soluciones y trazas de convergencia
│   └── figures/             # Figuras (PNG y PDF)
├── src/                     # Código fuente de la investigación
│   ├── core/                # Instancias, interfaz BaseTerminal
│   ├── terminals/           # 8 heurísticos y 4 exactos (BPP y PFSP)
│   ├── profiling/           # Tablas de perfilado con PAR10
│   ├── allocation/          # Modelo CP-SAT y enumerador exhaustivo
│   ├── generator/           # Árboles tipados: generador, mutación, cruce, validador, ejecutor
│   ├── analysis/            # Benchmark por lotes y gráficos
│   ├── evaluation/          # (OE4, pendiente) Racing y capping PAR10
│   └── statistical/         # (OE5, pendiente) Friedman, ART, TOST
├── tests/                   # Terminales, árboles y modelo de asignación
└── scripts/                 # CLI por fase (ver más abajo)
```

---

## Instalación

```bash
cd Asignacion-optima-de-terminales-exactos-y-heuristicos
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt  # Python 3.11+
```

---

## Cómo ejecutar

### Pipeline completo

```bash
python scripts/run_all.py            # estándar: ~4 min
python scripts/run_all.py --quick    # humo: ~1-2 min
```

### Dejar el modelo computando hasta el óptimo (V2 completo)

```bash
python scripts/run_all.py --full
```

Hace, en orden: pruebas, generación de 21 instancias por dominio, perfilado con **30 semillas y 8 presupuestos** (0.02 a 4 s), estudio de árboles, y **CP-SAT sin límite de tiempo** (`--time-limit 0`) con 4 a 1024 hojas hasta probar optimalidad. Son 40 425 corridas de perfilado; estimado de 5 a 6 horas en el i3-10100 (no se ejecutó completo). Se usan 3 procesos (uno por núcleo físico) y 1 hilo por solver, como fija la V2.

- **Es reanudable.** Cada corrida de perfilado se guarda al terminar en `results/raw_runs/profiling_full.jsonl`. Si el equipo se reinicia o se corta con Ctrl+C, volver a lanzar el mismo comando salta lo ya hecho. `--fresh` en el script 02 empieza de cero.
- Para correr solo el modelo de asignación sobre un perfilado ya hecho:

```bash
python scripts/05_solve_allocation.py --time-limit 0 --leaves 64 256 1024 --seeds 3
python scripts/04_generate_figures.py
```

Los casos con muchas hojas son los que tardan: en la corrida estándar, PFSP con 64 hojas no probó el óptimo en 30 s en 4 de 9 modelos.

### Scripts

| Script | Qué hace | Salida |
|---|---|---|
| `00_validate_taxonomy.py` | Valida la matriz de literatura (≥ 40 trabajos, 4 ejes) | `fig0_taxonomia_literatura` (si hay filas) |
| `01_prepare_benchmarks.py` | Genera instancias offline y particiones 40/30/30 | `data/raw/`, `data/partitions/` |
| `02_run_terminal_benchmark.py [--quick\|--full] [--workers N] [--fresh]` | Perfilado: gap y CPU por terminal, clase, presupuesto y semilla | `results/processed/terminal_benchmark.csv` |
| `03_run_tree_study.py` | Valida 1000 árboles por dominio y ejecuta árboles aleatorios | `tree_validity.csv`, `tree_benchmark.csv` |
| `05_solve_allocation.py` | Construye las tablas `c̄`, `ḡ` y resuelve el modelo con CP-SAT, registrando incumbente y cota | `data/profiling_tables/`, `allocation_solutions.csv`, `allocation_convergence.csv` |
| `04_generate_figures.py` | Figuras y tablas resumen | `results/figures/`, `summary_terminals.{csv,md}` |
| `run_all.py [--quick\|--full]` | Todo lo anterior en orden | |

`05_solve_allocation.py` acepta `--leaves`, `--time-limit` (0 = sin límite), `--budget-per-leaf`, `--eps-slack`, `--tau` (gap objetivo de PAR10), `--seeds` y `--workers`.

### Cómo se define el costo (PAR10)

Una corrida *alcanza el objetivo* si su gap es ≤ `τ` (1 % por defecto). Si lo alcanza, cuesta su tiempo de CPU; si no, cuesta `10 × presupuesto`. `c̄` es el promedio de ese costo y `ḡ` el gap medio. Por defecto, `B = hojas × 1 s` y `ε = 1.5 ×` la menor suma de gaps alcanzable.

---

## Curvas de convergencia

`python scripts/04_generate_figures.py` genera en `results/figures/` (PNG y PDF):

| Figura | Qué muestra |
|---|---|
| `fig6_convergencia_terminales` | Gap vs presupuesto de CPU por terminal: media e IC 95 % (t de Student) entre corridas, eje x logarítmico |
| `fig7_convergencia_asignacion` | CP-SAT: incumbente y cota relativos al mejor valor, y brecha de optimalidad (%) vs tiempo, eje x logarítmico. Una brecha de 0 % prueba el óptimo |

Contrastes de dominios y metodologías:

| Figura | Contraste |
|---|---|
| `fig1_contraste_dominios` | BPP vs PFSP: gap vs presupuesto |
| `fig2_contraste_metodologias` | Heurísticos vs exactos: mejora y % de corridas censuradas |
| `fig3_frontera_costo_calidad` | CPU medio vs gap por terminal |
| `fig4_gap_por_clase` | Mapa de calor terminal × clase |
| `fig5_arboles` | Validez tipada, profundidad y desempeño de árboles con y sin exactos |

La trazabilidad del solver viene de `allocation_convergence.csv` (tiempo, incumbente, cota). Para una curva más fina del perfilado, editar `GRID_FULL` en `src/analysis/benchmark.py`.

---

## Cómo se prueba

```bash
python -m pytest -q --cov=src.core --cov=src.terminals --cov=src.generator --cov=src.allocation --cov=src.profiling
```

36 tests, 96 % de cobertura. Cubren: ≥ 4 heurísticos y ≥ 3 exactos; factibilidad, interfaz, límite de tiempo (tolerancia 0.25 s) y determinismo de cada terminal; **1000 árboles y 1000 mutaciones/cruces válidos por dominio**; rechazo de árboles mal tipados; **CP-SAT igual a la enumeración exhaustiva** en árboles pequeños; infactibilidad reportada; y el cálculo de PAR10. Los tests usan `--basetemp=.pytest_tmp` (ver `pyproject.toml`) porque el `TEMP` de Windows con espacios en el usuario puede fallar.

---

## Terminales y árboles

| Dominio | Heurísticos (H) | Exactos (E, con warm-start) |
|---|---|---|
| BPP | FFD, BFD; SwapLS, LNS | CP-SAT y sub-MIP HiGHS sobre los m contenedores más vacíos |
| PFSP | NEH, Palmer; InsertionLS, Iterated Greedy | CP-SAT y Branch & Bound sobre ventana de trabajos |

Interfaz (`src/core/base_terminal.py`): `execute(instance, current_solution, time_limit_sec, seed) -> TerminalResult(solution, cost, cpu_time, is_censored, lower_bound)`. El tiempo es `time.process_time()`; *censurado* significa que el límite cortó la ejecución antes de converger o certificar.

Gramática tipada (`src/generator/tree.py`):

```
ALG  := BUILDER | SEQ(ALG, STEP)
STEP := IMPROVER | SEQ(STEP, STEP) | IF_IMPROVED(STEP, STEP) | REPEAT_UNTIL(STEP, k)
```

---

## Estado y limitaciones

| Objetivo | Estado |
|---|---|
| OE2 | Completo: 8 H, 4 E, 36 tests, 96 % de cobertura, 1000/1000 árboles válidos |
| OE1 | Parcial: taxonomía, plantilla y validador listos; matriz con **0/40** trabajos |
| OE3 | Solo lo necesario para convergencia: perfilado y modelo CP-SAT validado contra enumeración |

- Las instancias son **generadas**, no descargadas: Falkenauer (`u120`, `u250`, `t120`) y el generador de Taillard con semillas propias (`20x10`, `50x10`, `50x20`). No son las instancias oficiales; `parse_bpp` y `parse_pfsp` leen los formatos BPPLIB y OR-Library.
- El mejor conocido de PFSP es empírico (mejor costo observado, con una corrida larga de IG); el de BPP es la cota inferior.
- La restricción (3) suma los gaps por hoja, tal como está en la propuesta. Es una aproximación: el gap de un árbol no es la suma de los gaps de sus hojas. Conviene revisarla antes de OE5.
- Las tablas `c̄` y `ḡ` no dependen de la posición de la hoja, salvo por el tipado (la primera hoja es constructiva). Medir el efecto de posición es parte de H2.
- El modelo es pequeño: con hasta 16 hojas CP-SAT prueba el óptimo en milisegundos. Solo PFSP con ≥ 64 hojas exige tiempo apreciable.
- El generador de árboles es propio (sin DEAP ni PonyGE2).
- Con pocos datos (3 instancias por clase en el modo estándar), los resultados son descriptivos; la inferencia estadística es de OE5. Informe: [`results/REPORTE_FINAL.md`](results/REPORTE_FINAL.md).
