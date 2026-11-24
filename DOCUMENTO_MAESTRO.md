# Documento maestro del proyecto

**Asignación óptima de terminales exactos y heurísticos en árboles de generación automática de algoritmos**
Base: Propuesta de Tesis V4 y plan de ajuste OE3 → OE4. Este documento explica **qué hace cada pieza del código y por qué se eligió así**. Para instrucciones de uso rápido, vea el `README.md`.

> Convención: «**Por qué**» explica la decisión; «**Costo / límite**» dice qué se sacrifica o qué no cubre. Donde una decisión es mía y no viene de la propuesta, lo digo.

---

## Índice

1. [Qué problema resuelve el proyecto](#1-qué-problema-resuelve-el-proyecto)
2. [Mapa del repositorio](#2-mapa-del-repositorio)
3. [Principios de diseño transversales](#3-principios-de-diseño-transversales)
4. [Datos: instancias oficiales, particiones y BKS](#4-datos-instancias-oficiales-particiones-y-bks)
5. [Núcleo: instancias e interfaz de terminales](#5-núcleo-instancias-e-interfaz-de-terminales)
6. [Biblioteca de terminales (OE2)](#6-biblioteca-de-terminales-oe2)
7. [Árboles tipados (OE2)](#7-árboles-tipados-oe2)
8. [Perfilado (OE3, etapa 1)](#8-perfilado-oe3-etapa-1)
9. [Modelo de asignación con CP-SAT (OE3, etapa 2)](#9-modelo-de-asignación-con-cp-sat-oe3-etapa-2)
10. [Curvas anytime y tiempo al óptimo](#10-curvas-anytime-y-tiempo-al-óptimo)
11. [Racing y capping (OE4)](#11-racing-y-capping-oe4)
12. [Estadística](#12-estadística)
13. [Scripts y orquestación](#13-scripts-y-orquestación)
14. [Pruebas](#14-pruebas)
15. [Flujo de datos de extremo a extremo](#15-flujo-de-datos-de-extremo-a-extremo)
16. [Limitaciones conocidas y riesgos para la tesis](#16-limitaciones-conocidas-y-riesgos-para-la-tesis)
17. [Glosario de símbolos](#17-glosario-de-símbolos)

---

## 1. Qué problema resuelve el proyecto

Un algoritmo generado automáticamente (por GP o GE) es un **árbol** cuyas hojas son **terminales**: heurísticos (H, rápidos, sin garantía) o exactos (E, con garantía pero costosos). Hoy el presupuesto de tiempo de cada hoja se fija a mano. La tesis propone elegir, para cada hoja, **qué terminal usar y con qué presupuesto**, minimizando el costo de CPU de diseñar y ejecutar el algoritmo.

El método tiene tres partes, que corresponden a los objetivos específicos:

| Parte | Qué hace | Objetivo |
|---|---|---|
| **Perfilado** | Mide, para cada terminal y presupuesto, el costo de CPU esperado `c` y el gap esperado `g` | OE3 |
| **Asignación** | Un programa lineal entero elige (terminal, presupuesto) por hoja con esos `c` y `g` | OE3 |
| **Evaluación** | Compara árboles ahorrando cómputo con F-Race y capping | OE4 |

Los dos dominios de prueba son **empaquetado unidimensional (BPP)** y **flowshop de permutación (PFSP, makespan)**. **Por qué dos:** uno de cada familia (partición vs. secuenciación) basta para no depender de un solo tipo de problema, y ambos tienen benchmarks públicos con instancias oficiales y heurísticos clásicos bien conocidos (FFD, NEH, Iterated Greedy).

---

## 2. Mapa del repositorio

```text
config/            taxonomy.yaml (OE1), domains.yaml (clases, particiones, perfilado)
data/              MANIFEST_SHA256.json, particiones, matriz de literatura, tablas de perfilado,
                   official_instances/ (BKS), evaluation/ (poblaciones de árboles de OE4)
official_instances/  archivos oficiales descargados (solo lectura)
results/           raw_runs/ (checkpoints), processed/ (CSV), figures/
scripts/           un CLI por fase (00 … 06, run_all)
src/core/          instancias, interfaz BaseTerminal, carga de instancias oficiales
src/terminals/     12 terminales (8 H, 4 E) por dominio
src/generator/     árboles tipados: gramática, validación, ejecución, mutación, cruce
src/profiling/     tablas c y g: PAR10, isotónica, PCHIP
src/allocation/    modelo CP-SAT, enumerador exhaustivo, curvas anytime
src/evaluation/    OE4: población de árboles, F-Race, capping, calibración
src/statistical/   Holm, delta de Cliff, Friedman, Wilcoxon
src/analysis/      benchmark por lotes y gráficos
tests/             52 pruebas
```

**Por qué esta separación:** cada paquete corresponde a una fase del método y depende solo de las anteriores (`core` ← `terminals` ← `generator` ← `evaluation`; `profiling` ← `allocation`). Eso permite probar cada fase aislada y reanudar el cómputo por fase.

---

## 3. Principios de diseño transversales

1. **Solo instancias oficiales.** Ninguna instancia sintética. *Por qué:* la propuesta V4 lo exige y evita críticas de «instancias a la medida». Hasta las pruebas usan recortes de instancias oficiales (`tests/fixtures.py`).
2. **Tiempo de CPU, no de pared.** Todo costo se mide con `time.process_time()`. *Por qué:* la tesis mide costo computacional; el tiempo de pared depende de la carga del sistema. *Costo:* en Windows `process_time` tiene resolución de ~15 ms, así que terminales muy rápidos (FFD, NEH) pueden registrar 0 s; el código lo tolera (p. ej. `max(CPU, 1 ms)` para los constructivos en PAR10).
3. **Un hilo por solver, hasta 3 procesos.** *Por qué:* el i3-10100 tiene 4 núcleos físicos; 3 procesos dejan uno al sistema y evitan que hilos hermanos (SMT) comparten unidades aritméticas y caché, lo que distorsiona el CPU medido.
4. **Reanudabilidad.** Las fases largas (perfilado, referencia de OE4) escriben un `.jsonl` línea a línea y saltan lo ya hecho al relanzar. *Por qué:* son horas de cómputo en un equipo de escritorio.
5. **Anti-fuga de datos por construcción.** Las particiones `train/val/test` son disjuntas (se verifica con `assert`) y el modelo de asignación **lanza un error** si recibe una tabla que no sea `train`. *Por qué:* un compromiso metodológico que solo vive en el texto se rompe sin querer; en el código no.
6. **Determinismo y semillas explícitas.** Toda aleatoriedad usa `random.Random(seed)`; CP-SAT recibe `random_seed`. *Por qué:* reproducibilidad exigida por la propuesta.
7. **Los umbrales son metas, no garantías.** Los scripts imprimen «CUMPLIDO / NO cumplido» en vez de forzar el resultado.

---

## 4. Datos: instancias oficiales, particiones y BKS

Archivo: `src/core/official.py`.

### 4.1 Qué se usa

| Dominio | Entrenamiento | Validación | Prueba |
|---|---|---|---|
| BPP | Falkenauer U, n = 120 (20) | Falkenauer U, n = 250 (20) | Falkenauer T (tripletas), n = 120 y 249 (40) |
| PFSP | ta011–020, 20×10 (10) | ta041–050, 50×10 (10) | ta051–060, 50×20 (10) |

**Por qué estas particiones:** la validación es **del mismo tipo pero de otro tamaño** que el entrenamiento (generalización a escala), y la prueba cambia además la estructura (tripletas, más máquinas). Así los resultados de OE5 miden transferencia real y no memorización de una clase. Las 7 clases se perfilan para describirlas, pero solo `train` alimenta la asignación.

### 4.2 Instancias de Taillard (PFSP)

`flowshop2.txt` publica **solo las semillas** del generador de Taillard, no las matrices. `gen_taillard` (en `core/instance.py`) implementa el generador congruencial oficial (tiempos U[1,99], máquina a máquina) y regenera cada matriz. `tests/test_official.py` verifica que la primera coincida con la **matriz de control** que trae el mismo archivo (semilla 873654221). *Por qué así:* no hay otra fuente local; la prueba de la matriz de control es la garantía de que la regeneración es exacta.

### 4.3 Integridad: SHA-256

`manifest()` calcula el hash de cada archivo usado (y de las tablas BKS si existen) y `01_prepare_benchmarks.py` lo guarda en `data/MANIFEST_SHA256.json`. Una prueba compara el manifiesto guardado con el real. *Por qué:* si alguien edita una instancia, la prueba falla y se vuelve a certificar.

### 4.4 Mejor conocido (BKS) y gap

`gap = (costo − BKS) / BKS × 100`.

| Dominio | BKS usado | Justificación |
|---|---|---|
| BPP | cota inferior `L1 = ⌈Σw / C⌉`; en tripletas se usa `n/3` | `L1` es válida siempre y coincide con el óptimo en tripletas. En U puede subestimar el óptimo, por lo que el gap queda **conservador** |
| PFSP | mejor costo observado (con una corrida larga de IG de 10 s en modo completo) | los archivos no traen cotas |
| Oficial | si existe `official_instances/PFSP/bks_pfsp.csv` o `BPPLIB/BKS.csv`, **prevalece** | permite instalar cotas certificadas sin tocar código |

**Estado:** las cotas de Taillard **no están instaladas** (`flowshop2.txt` no las contiene y la fuente no fue accesible). Por eso los gaps de PFSP son **optimistas**. `01_prepare_benchmarks.py --bks-pfsp cotas.csv` las instala y las registra en el manifiesto. `write_bks_tables()` genera `data/official_instances/bks_bpp.csv` con `L1`.

---

## 5. Núcleo: instancias e interfaz de terminales

### 5.1 `src/core/instance.py`

- `BPPInstance`: nombre, capacidad, pesos, clase, óptimo conocido. `lower_bound = max(⌈Σw/C⌉, known_opt)`; `cost = nº de contenedores`; `is_feasible` verifica que cada ítem aparezca una vez y que ningún contenedor exceda la capacidad.
- `PFSPInstance`: matriz `p[trabajo][máquina]`; `makespan` por recurrencia de máquinas en O(n·m); `lower_bound` es la cota clásica por máquina (cabeza mínima + carga + cola mínima).

**Por qué `dataclass(frozen=True)`:** las instancias se pasan a procesos hijos y se usan como claves lógicas; inmutables evitan efectos laterales entre corridas.
**Por qué cada instancia valida su propia factibilidad:** el benchmark hace `assert inst.is_feasible(sol)` tras cada corrida, así un bug en un terminal se detecta de inmediato en vez de contaminar las tablas.

### 5.2 `src/core/base_terminal.py`

Contrato único:

```python
execute(instance, current_solution, time_limit_sec, seed) -> TerminalResult(solution, cost, cpu_time, is_censored, lower_bound)
```

- `role = "builder"` ignora la solución previa y construye; `role = "improver"` la recibe (warm start) y la mejora.
- `kind = "H"` o `"E"`.
- `is_censored = True` significa «el límite de tiempo cortó la ejecución antes de converger o certificar».
- `max_iters` permite pruebas deterministas independientes del reloj.

**Por qué una interfaz común:** el generador de árboles, el perfilado y el modelo tratan a los 12 terminales de forma idéntica; agregar uno nuevo no toca nada más (se registra en `terminals/__init__.py`).
**Por qué la censura es parte del resultado:** es lo que alimenta PAR10 y el capping; descartar corridas censuradas sesgaría el costo hacia abajo.

---

## 6. Biblioteca de terminales (OE2)

La propuesta exige ≥ 4 heurísticos y ≥ 3 exactos por dominio. Hay 8 H y 4 E:

| Dominio | Constructivos | Mejoradores H | Mejoradores E |
|---|---|---|---|
| BPP | FFD, BFD | SwapLS, LNS | CPSAT (ventana de 8 contenedores), SubMIP_HiGHS |
| PFSP | NEH, Palmer | InsertionLS, IG | CPSAT_Window, BnB_Window |

### 6.1 BPP heurístico (`terminals/bpp/heuristics.py`)

- **FFD / BFD** (constructivos): ordenan por peso decreciente y colocan en el primer contenedor que cabe (FFD) o en el más lleno que cabe (BFD). *Por qué:* son los constructivos estándar de BPP, instantáneos, y dan una solución inicial buena para los mejoradores. FFD es además el «constructivo base» que alimenta el perfilado.
- **SwapLS:** búsqueda local que mueve o intercambia ítems hacia contenedores más llenos. El criterio de mejora es **maximizar la suma de cuadrados de las cargas**, no solo reducir contenedores. *Por qué:* reducir el número de contenedores es una función casi plana (muchas soluciones empatan); la suma de cuadrados da gradiente porque concentrar carga vacía contenedores poco llenos. Termina cuando no hay movimiento mejorador (no censurado) o se agota el tiempo (censurado).
- **LNS (ruin & recreate):** libera `k = 3` contenedores al azar y reinserta sus ítems con Best Fit; acepta si el puntaje `(nº de contenedores, −Σ cargas²)` no empeora. Se detiene al alcanzar la cota inferior. *Por qué:* aporta diversificación aleatoria que SwapLS (determinista) no tiene, y se detiene temprano cuando prueba optimalidad por cota (`len(bins) == lower_bound`), lo que lo hace barato en instancias fáciles.

### 6.2 BPP exacto (`terminals/bpp/exact.py`)

Ambos **reoptimizan solo los `m` contenedores más vacíos** y dejan el resto fijo (`_split`).

- **CPSAT:** modelo clásico de asignación ítem→contenedor con `y[k]` (contenedor usado), ruptura de simetría `y[k] ≥ y[k+1]`, **hint** con la solución previa y `num_workers = 1`. En el registro se usa `m = 8`.
- **SubMIP_HiGHS:** el mismo subproblema en HiGHS (MIP), un hilo.

**Por qué ventana de `m` contenedores y no el problema completo:** con n = 250 el modelo completo no cierra en presupuestos de décimas de segundo; el subproblema acotado sí, y es exactamente lo que la propuesta llama «exactos con warm start que resuelven un subproblema acotado». Los contenedores más vacíos son donde hay más holgura para ahorrar un contenedor.
**Por qué dos exactos:** uno de CP y uno de MIP dan diversidad de paradigmas (y la tesis pide ≥ 3 exactos entre ambos dominios).
**Salvaguarda:** si el resultado empeora, se devuelve la solución previa (`out if len(out) <= len(bins) else bins`): un exacto nunca degrada.

### 6.3 PFSP heurístico (`terminals/pfsp/heuristics.py`)

- **NEH** (constructivo): ordena trabajos por suma de tiempos decreciente e inserta cada uno en la mejor posición. Usa la **aceleración de Taillard** (`best_insertion`): evalúa las `n+1` posiciones en O(n·m) con cabezas y colas precalculadas, en vez de O(n²·m).
- **Palmer** (constructivo): orden por pendiente. *Por qué ambos:* NEH es el constructivo de referencia; Palmer es mucho más rápido y peor, lo que da dos puntos distintos de la frontera costo-calidad.
- **InsertionLS:** búsqueda local por inserción, de primer orden y en orden aleatorio.
- **Iterated Greedy (IG)** de Ruiz y Stützle: destruye `d = 4` trabajos, reconstruye por inserción, aplica 2 pasos de búsqueda local y acepta con criterio tipo recocido simulado (`T = 0,4 · Σp / (n·m·10)`). *Por qué:* la propuesta lo fija como **la mejor heurística de la literatura** para flowshop y como línea base de OE5. También genera el «mejor conocido empírico» cuando no hay BKS oficial.

### 6.4 PFSP exacto (`terminals/pfsp/exact.py`)

Ambos reordenan de forma óptima una **ventana de W trabajos consecutivos** (el resto de la permutación fijo) y la **deslizan** con paso `W/2` hasta agotar el presupuesto.

- **CPSAT_Window** (W = 8): modelo de intervalos con variables de inicio por trabajo y máquina, booleanas de precedencia dentro de la ventana, hint del orden actual. Warm start = secuencia actual.
- **BnB_Window** (W = 7): ramificación DFS con cota por máquina (carga restante + sufijo + cola mínima), comprobando el reloj cada 256 nodos.

**Por qué ventanas:** reordenar toda la permutación de 50 trabajos es intratable en décimas de segundo; una ventana pequeña sí se resuelve de forma exacta y se aplica sobre una buena solución previa (NEH/IG). **Por qué dos:** CP-SAT (modelo declarativo, cierra con cotas duales) frente a B&B propio (cota ad hoc, más rápido en ventanas muy chicas).
**Salvaguarda análoga:** solo se acepta una ventana si `makespan(new) <= makespan(actual)`.

---

## 7. Árboles tipados (OE2)

Archivo: `src/generator/tree.py`.

### 7.1 Gramática

```
ALG  := BUILDER | SEQ(ALG, STEP)
STEP := IMPROVER | SEQ(STEP, STEP) | IF_IMPROVED(STEP, STEP) | REPEAT_UNTIL(STEP, k)
```

Un árbol es válido si es un `ALG`: la primera hoja ejecutada es un constructivo y el resto son mejoradores del mismo dominio. `node_type` verifica esto con un tipado independiente de la generación (`is_valid`).

**Por qué tipado fuerte:** sin tipado, GP produce árboles que intentan mejorar una solución inexistente o construir después de mejorar. El tipo hace que **todo árbol generado sea ejecutable**, y por eso la propuesta pide 1000/1000 árboles válidos por dominio (cubierto por tests y `03_run_tree_study.py`).

Semántica de los operadores:

| Operador | Efecto | Por qué existe |
|---|---|---|
| `SEQ(a, b)` | ejecuta a y luego b | composición básica |
| `IF_IMPROVED(a, b)` | ejecuta a; si no mejoró, ejecuta b | respaldo: un exacto caro solo si el heurístico se estancó |
| `REPEAT_UNTIL(a, k)` | repite a hasta k veces o hasta que no mejore | iterar un heurístico estocástico mientras valga la pena |

Cada hoja lleva su **presupuesto**, que es lo que decide OE3.

### 7.2 Ejecución y capping (`run_tree_capped`)

`run_tree` ejecuta el árbol y devuelve `(solución, costo, CPU total, nº de hojas)`. Una hoja solo reemplaza la solución si `costo ≤ previo`: **monotonía** (un terminal no empeora el árbol). El número de semilla de cada hoja es `seed + nº de hojas ejecutadas`, de modo que las hojas no comparten secuencia aleatoria.

`run_tree_capped` agrega, para OE4, un **tope de CPU acumulado**: el límite de cada hoja se recorta a `min(presupuesto, tope − CPU gastado)` y, tras cada hoja, si el CPU llegó al tope se lanza una excepción interna que aborta el árbol. Devuelve además el CPU acumulado por hoja (`cum`). `run_tree` es un envoltorio sin tope, por lo que no cambia el comportamiento previo.

**Por qué recortar el límite de la hoja y no solo abortar entre hojas:** una hoja larga podría gastar muchas veces el tope antes de que se compruebe; recortarla hace que el CPU real quede cerca del tope.

### 7.3 Generación, mutación y cruce

- `gen_tree` (aleatorio tipado), `mutate` (reemplaza un subárbol por otro **del mismo tipo**), `crossover` (intercambia subárboles de igual tipo). *Por qué:* son los operadores estándar de GP tipado y preservan la validez por construcción; tests con 1000 mutaciones/cruces lo comprueban.
- `Node.to_dict / from_dict` y `total_budget()` (suma de presupuestos; `REPEAT_UNTIL` cuenta `reps` veces, es la **cota superior del CPU del árbol**). Sirven para serializar poblaciones y calcular la penalización PAR10.

**Decisión:** el generador es propio (sin DEAP ni PonyGE2) y no limita las hojas a 16. *Por qué:* la gramática tipada con operadores de control es pequeña y propia de la tesis; adaptar una librería habría costado más que escribirla. **Límite:** el modelo de asignación trabaja con el árbol canónico balanceado de profundidad D, no con árboles arbitrarios.

---

## 8. Perfilado (OE3, etapa 1)

Archivos: `src/analysis/benchmark.py` (medición) y `src/profiling/exporter.py` (tablas).

### 8.1 Qué se mide

Para cada terminal, instancia, presupuesto y semilla: un mejorador parte de la solución del **constructivo base** (FFD en BPP, NEH en PFSP) y se ejecuta con ese presupuesto. Se registra costo, gap, CPU y censura. En modo completo: 9 presupuestos medidos (0,01…1 s) × **30 semillas** × todas las instancias oficiales.

**Por qué 30 semillas:** tamaño de muestra estándar para que la media de un algoritmo estocástico sea estable, y es lo que fija la propuesta. **Por qué 9 presupuestos medidos y no 25:** medir 25 triplicaría el cómputo; se mide una malla gruesa y se interpola (8.3).

### 8.2 Costo `c` con PAR10 y gap `g`

- Una corrida **alcanza el objetivo** si `gap ≤ τ` (τ = 1 % por defecto). Si lo alcanza, cuesta su CPU; si no, cuesta `10 × presupuesto`.
- `c̄` = promedio de ese costo; `ḡ` = gap medio. Los constructivos usan su CPU real (mínimo 1 ms) y presupuesto 0.

**Por qué PAR10:** un terminal que no llega a la calidad pedida no «cuesta poco» solo porque se cortó. La penalización 10× es el estándar de configuración de algoritmos y **no descarta las corridas censuradas** (lo exige la propuesta).
**Por qué `τ = 1 %`:** es un umbral de «suficientemente bueno» común en BPP/PFSP; es un parámetro (`--tau`).

### 8.3 Suavizado sobre Θ (25 niveles)

`smooth_tables` evalúa cada perfil en una malla **log-espaciada de 25 niveles entre 0,01 y 1 s**:

- `ḡ`: **regresión isotónica decreciente** (algoritmo PAV, `isotonic_decreasing`) y luego **PCHIP**.
- `c̄`: solo PCHIP.

**Por qué isotónica en `g`:** los terminales son *anytime*: con más tiempo no deberían empeorar. Las fluctuaciones de la media muestral (ruido) violarían eso; la isotónica proyecta al conjunto de curvas no crecientes más cercano. **Por qué PCHIP:** interpola preservando la monotonía y sin oscilar (a diferencia de un spline cúbico), de modo que no inventa mínimos falsos entre puntos medidos. **Por qué `c̄` no es isotónica:** PAR10 *no* es monótono: crece como `10·b` mientras haya censura y cae cuando el terminal empieza a alcanzar τ. Forzarlo a monótono borraría ese valle, que es justo lo que el modelo debe aprovechar.
**Detalle técnico:** la interpolación se hace en `log b` (la malla es logarítmica) y se recorta a valores ≥ 0.

El resultado se exporta en CSV y Parquet: `*_profiles_raw` (medidas) y `*_profiles` (malla Θ).

### 8.4 Régimen de entrada: hoja temprana vs. tardía

El plan 1.4 pide distinguir dos regímenes porque, si siempre se parte del mismo constructivo, `c` y `g` no dependen de la posición de la hoja y el índice `ℓ` del modelo no tiene significado empírico:

- **early:** entrada = constructivo base.
- **late:** entrada = solución pre-optimizada por un mejorador heurístico de presupuesto medio (SwapLS o InsertionLS, 0,1 s). **Ese CPU no se cobra a la hoja medida.**

`02_run_terminal_benchmark.py` guarda `early` en `terminal_benchmark.csv` (esquema y consumidores sin cambio) y `late` en `terminal_benchmark_late.csv`, más `regime_effect.csv` (gap y CPU early vs. late por terminal y presupuesto). Las claves de checkpoint de `early` no cambian, así que los checkpoints previos siguen siendo válidos.

**Por qué tablas separadas y no una columna nueva en la tabla principal:** habría obligado a revisar `06_statistics.py`, las figuras y los tests; una tabla aparte aísla el cambio.
**Decisión (mía):** la asignación **sigue usando el régimen temprano**. La propuesta declara los coeficientes independientes de la posición y delega la interacción tipo × posición a H2; usar `late` en el modelo lo habría convertido en otro modelo. **Costo:** el perfilado cuesta ~1,5–2× más.

---

## 9. Modelo de asignación con CP-SAT (OE3, etapa 2)

Archivo: `src/allocation/cp_model.py`.

### 9.1 Formulación

Árbol de profundidad `D ≤ 4`, `|L| = 2^D ≤ 16` hojas. Opciones = pares (terminal `k`, presupuesto `b` de Θ), con `idx = k·|Θ| + b`.

```
min  Σ c(k,b)·x[l,k,b] + λ·s
s.a. (1) Σ_{k,b} x[l,k,b] = 1                     ∀ hoja l
     (2) Σ b·x[l,k,b] ≤ B                          presupuesto total
     (3) Σ g(k,b)·x[l,k,b] − s ≤ ε                 calidad, holgura s ≥ 0 con costo λ
     (4) idx(l) ≤ idx(l+1),  l = 1..L−2            ruptura de simetría
     (5) x binaria, s ≥ 0
```

- **Tipado:** la hoja 0 solo puede elegir constructivos; las demás, mejoradores (se refleja en el dominio de las variables, no con restricciones extra).
- **Escala ×10⁵:** CP-SAT trabaja con enteros. `c`, `g`, `b` y `s` se multiplican por 10⁵ y λ por 100 (resolución 1/100). *Por qué 10⁵:* da cinco decimales de resolución sobre valores del orden de 10⁻² a 10 s. **Costo:** coeficientes grandes y muchos empates numéricos (ver 9.3).
- **Holgura `s` penalizada por λ (restricción 3 relajada):** si `ε` fuera duro, un `ε` demasiado exigente haría el modelo **infactible**. Con holgura el modelo siempre tiene solución y **barrer λ traza la frontera de Pareto costo–calidad** (λ alto = prioriza calidad). Un test fija un `ε` inalcanzable y comprueba que el modelo resuelve y que λ mueve el equilibrio.
- **Límites por defecto:** `B = |L| × 0,25 s` y `ε = 1,2 ×` (la menor suma de gaps alcanzable). Son parámetros (`--budget-per-leaf`, `--eps-slack`) porque la propuesta no fija valores.
- **Restricción (3) como surrogate:** suma los gaps por hoja. El gap real de un árbol **no** es esa suma; es una **cota superior aditiva** tratable en programación lineal, sin simular combinaciones de hojas. OE4 mide su correlación real (ver 11.7).

### 9.2 Ruptura de simetría completa

En V3 solo se ordenaban hojas **hermanas**. El plan (1.1) observa que eso deja abiertas las simetrías entre subárboles de niveles 2 y 3 y explota el branch-and-bound con 16 hojas. Ahora (4) ordena **todas las hojas mejoradoras** (`l = 1…L−2`).

**Por qué es exacta:** en el modelo aditivo, `c` y `g` no dependen de la posición lateral; permutar dos mejoradores cualesquiera no cambia ni costo, ni calidad, ni presupuesto. La hoja 0 queda aparte (tipada). La restricción reduce el espacio de `|K·Θ|^15` a combinaciones **con repetición**.
**Cómo se verifica:** `tests/test_allocation.py` compara CP-SAT con la **enumeración exhaustiva** (`enumerator.py`) en D = 2 y D = 3, con y sin simetría, y exige el mismo óptimo.

### 9.3 Pre-filtro de dominancia de Pareto (`pareto_prune`)

Antes de crear variables, para cada terminal se elimina todo presupuesto `b_j > b_i` con `g_j ≥ g_i` **y** `c_j ≥ c_i`. Tras el suavizado, muchos niveles altos de heurísticos rápidos tienen el mismo gap y más costo.

**Por qué no cambia el óptimo:** la opción eliminada es peor en las tres magnitudes que entran al modelo (presupuesto, gap y costo), así que cualquier solución que la use mejora (o empata) cambiándola por la dominante. Hay una prueba que lo verifica con un caso construido a propósito.
**Por qué dentro de `solve_allocation` y con interruptor (`prune`):** la enumeración de referencia usa la tabla completa; poder desactivar el filtro permite probar su equivalencia.

### 9.4 Parada y aleatorización

- `rel_gap` → `relative_gap_limit` (1e-4) y `time_limit` (60 s en `--full`). El plan documenta que el óptimo se encuentra en menos de 3 s y que el resto del tiempo se pierde cerrando cotas duales sobre empates escalados. **Costo:** con `rel_gap` el estado «OPTIMAL» significa «óptimo dentro de 0,01 %»; la meta de OE3 se redacta en esos términos (plan, parte 3).
- `randomize=True` activa `randomize_search` y `search_random_variable_pool_size = 5` con **un** hilo. *Por qué:* con un hilo CP-SAT es determinista y cambiar `random_seed` casi no altera la trayectoria, lo que da bandas Q25–Q75 artificialmente angostas. Aleatorizar la búsqueda las hace reflejar variabilidad real **sin** usar varios hilos (que contaminarían la medida de CPU).

### 9.5 Anti-fuga

`options(table)` lanza `ValueError` si la tabla trae `partition` y no todas sus filas son `train`. `05_solve_allocation.py` además filtra a `train` antes de construir los modelos. *Por qué doble:* el script es la ruta normal; la validación en `options` protege contra cualquier otro llamador (incluida la generación de la población de OE4).

### 9.6 Trayectoria del solver

Un callback registra `(CPU, incumbente, cota, evento)` con `time.process_time()`, y `best_bound_callback` registra las mejoras de cota. Es la materia prima de las curvas anytime. *Por qué `process_time`:* misma razón que en todo el proyecto.

---

## 10. Curvas anytime y tiempo al óptimo

Archivo: `src/allocation/anytime.py`.

- **`run_gap_on_grid`:** convierte la traza de una corrida en la brecha `(incumbente − cota)/incumbente` sobre una **grilla logarítmica común de 200 puntos entre 10⁻³ y 10¹ s**, con funciones escalón (arrastre hacia delante). Antes del primer incumbente la brecha es 100 %; tras terminar se mantiene el valor final.
- **`aggregate_anytime`:** media, Q25, mediana y Q75 de las 30 corridas por (dominio, clase, hojas, λ) → `fig7_convergencia_asignacion`.
- **`time_to_optimum`:** por configuración, el CPU al óptimo probado (mediana e IQR entre corridas que lo probaron), el porcentaje de corridas con óptimo y el **gap primal respecto del mejor objetivo conocido** (mínimo entre corridas) → `allocation_time_to_optimum.csv` y `fig7b_tiempo_al_optimo`.

**Por qué grilla común y logarítmica:** las corridas tienen instantes distintos; para promediarlas hay que evaluarlas en los mismos puntos, y las escalas de interés abarcan cuatro órdenes de magnitud. **Por qué mostrar la banda y no solo la media:** la propuesta pide medir variabilidad entre corridas independientes.

---

## 11. Racing y capping (OE4)

Archivos: `src/evaluation/population.py`, `src/evaluation/racing.py`, `scripts/04_calibrate_racing.py`.

### 11.1 Objetivo

Evaluar un árbol cuesta ejecutarlo en muchas instancias y semillas. Racing descarta pronto a los árboles malos; capping aborta ejecuciones que ya van demasiado lentas. La meta: **ρ de Spearman ≥ 0,85 entre el ranking completo y el del F-Race, con ≥ 50 % menos CPU de diseño**.

### 11.2 Población de prueba (`population.py`)

60 árboles válidos por dominio, ≤ 16 hojas:

| Grupo | n | Cómo se genera | Por qué |
|---|---|---|---|
| **Guiados (`opt`)** | 20 | Óptimos de CP-SAT sobre la tabla `train` para λ ∈ {1, 10, 100} × D ∈ {2,3,4} × presupuesto/hoja ∈ {0,05; 0,1; 0,25} × holgura de calidad ∈ {1,2; 1,5; 2,0}; se quitan duplicados y se eligen 20 **espaciados** | un solo óptimo daría un árbol; barrer parámetros da una familia con compromisos costo–calidad distintos |
| **Uniformes** | 20 | mismo presupuesto en todas las hojas y mejoradores en rotación | línea base «reparto parejo» (estrategia de H1) |
| **Aleatorios** | 20 | D ∈ {2,3,4}; terminales al azar; presupuesto log-uniforme en [0,01; 0,5] s | línea base «sin criterio» (estrategia de H1) |

Todos usan el **árbol canónico balanceado** `SEQ(constructivo, SEQ…(mejoradores))` (`balanced_tree`), con la rama de constructivo a la izquierda y los mejoradores en un subárbol `STEP` balanceado. **Por qué balanceado:** corresponde a «árbol de profundidad D con 2^D hojas» del modelo. El presupuesto del constructivo se fija en 0,05 s porque la tabla de perfil le da presupuesto 0 y la gramática exige presupuestos > 0.

**Decisión (mía):** presupuestos por hoja de 0,05–0,25 s (no 0,5 s o más). *Por qué:* mantienen el costo de la referencia completa en horas y no en días; el default de OE3 (0,25 s) está incluido.

### 11.3 Referencia completa (ground truth)

`full_evaluation` ejecuta todos los árboles × instancias de **validación** × semillas (10 en `--full`) en 3 procesos, con checkpoint `.jsonl`. De cada corrida guarda costo, CPU total y **CPU acumulado por hoja**. `full_ranking` calcula el costo PAR10 medio por árbol y su rango `R_full`.

**Costo de una corrida:** `run_cost` = CPU si no fue abortada y `gap ≤ τ`; si no, `10 × presupuesto total del árbol`. **τ = 1 % (BPP) y 2 % (PFSP)**: valores de trabajo míos. *Por qué distinto:* en PFSP-50×10 los heurísticos de 1 s rara vez bajan de 1 % respecto del mejor observado; con τ = 1 % casi todo sería censura y el costo solo reflejaría el presupuesto. Son parámetros (`--tau-bpp`, `--tau-pfsp`) y conviene revisarlos con los primeros datos.

**BKS de validación:** `best_known_map` usa el valor oficial si existe; en BPP, la cota inferior; en PFSP, el mínimo observado.

### 11.4 Oráculos: ejecutar o reproducir

Una clase de evaluación necesita «dame el costo de este árbol en esta instancia y semilla con este tope». Hay dos implementaciones:

- **`LiveOracle`:** ejecuta el árbol de verdad con `run_tree_capped`.
- **`ReplayOracle`:** responde desde la referencia ya medida. Si el CPU medido del árbol ≥ tope, simula el capping (costo = penalización PAR10; CPU gastado = tope).

**Por qué dos:** calibrar exige barrer ≥ 24 configuraciones × 5 órdenes aleatorios; ejecutarlas en vivo costaría varias veces la referencia. El replay reproduce el capping **exactamente** si los tiempos son los medidos. La mejor configuración se confirma después **en vivo**, que es la medida real de CPU de diseño. **Límite:** el replay supone que abortar a mitad no cambia los CPU observados antes del corte (cierto salvo ruido de reloj).

### 11.5 `AdaptiveFRaceEvaluator`

Por cada instancia, en **orden aleatorio estratificado** (instancias ordenadas por dificultad en 4 estratos, barajados y luego intercalados para que cualquier prefijo del orden mezcle fáciles y difíciles):

1. Se evalúa primero la **élite** (los `n_elite = 5` árboles con menor costo medio; en la primera instancia, 5 al azar), **sin tope**.
2. El tope por semilla es `κ × mediana(CPU de la élite en esa instancia y semilla)` (capping adaptativo: se ajusta a la dificultad de cada instancia).
3. Los demás árboles se evalúan con ese tope. Una corrida abortada cuesta la penalización PAR10.
4. El costo del bloque (instancia) de cada árbol es el promedio sobre semillas.
5. Desde la instancia `i_min`, si quedan > 3 árboles: **Friedman** sobre (vivos × instancias evaluadas). Si `p < 0,05`, **post hoc contra el líder** (menor suma de rangos) y se descartan los dominados.

**Por qué la élite sin tope:** el tope se define con los CPU de la élite *en esa misma instancia*; si la élite también se abortara, el tope se degradaría. Además protege a los candidatos mejores de ser cortados.
**Por qué Friedman:** es la prueba no paramétrica de bloques completos estándar de F-Race; el bloque es la instancia, como en la propuesta.
**Dos post hoc (`friedman_posthoc`):**

- **Wilcoxon unilateral + Holm** (el del plan). *Unilateral* porque solo interesa «el candidato es peor que el líder». *Holm* por comparaciones múltiples.
- **Conover sobre rangos + Holm** como alternativa, porque con pocas instancias Wilcoxon **no puede** significar nada: con 10 bloques el p mínimo exacto es ≈ 0,002 y multiplicado por ~59 comparaciones supera 0,05, así que en PFSP el racing casi no descartaría árboles. Conover usa la información de los rangos de todos los bloques y tiene más potencia.

**Ranking final (`R_race`):** primero los sobrevivientes (por costo medio), luego los descartados del más tardío al más temprano. *Por qué:* es la convención de F-Race (cuanto más tarde se descarta, mejor se considera). `evaluate_race` calcula Spearman contra `R_full`, ahorro de CPU, **regret** (costo del ganador respecto del mejor) y el rango del ganador en la referencia: mide si se degradó la calidad del árbol elegido (pregunta P3).

### 11.6 Calibración (`calibrate`)

Barre **κ ∈ {1,5; 2; 3} × i_min ∈ {4; 6; 8} × post hoc**, más las variantes **solo capping** y **solo racing**, promediando 5 órdenes aleatorios de instancias. Las variantes de un solo mecanismo permiten atribuir el ahorro a cada uno. La selección elige, entre las configuraciones que cumplen el criterio, la de mayor ahorro; si ninguna cumple, la de mayor ρ, **y lo declara**.

**Aviso metodológico:** calibrar y reportar sobre las mismas instancias de validación **sobreestima** el ahorro. H3 en OE5 debe medirse en prueba con la configuración fijada.

### 11.7 Gap surrogate vs. gap real

`surrogate_gap` evalúa la restricción (3) sobre un árbol (suma de `g` por hoja, interpolando en `log b` sobre la tabla de entrenamiento) y el script calcula su Spearman con el gap real y con el costo PAR10 de la referencia. **Por qué:** la propuesta declara que la suma lineal de gaps es una aproximación y que su validez se comprueba en OE4. En la corrida de humo salió **negativa** en BPP (≈ −0,5): la suma crece con el número de hojas, y más hojas dan menor gap real. Es un hallazgo a confirmar con el cómputo completo; si se mantiene, hay que discutirlo (normalizar por hojas o cambiar el surrogate).

### 11.8 Salidas

`oe4_summary.csv`, `oe4_calibration.csv`, `oe4_ranking.csv`, `oe4_trees_full.csv`, `oe4_groundtruth.csv`, `oe4_report.md`, `fig9_correlacion_racing` (dispersión de rangos con ρ por dominio) y `fig10_calibracion_racing` (ρ vs. ahorro por configuración, con las líneas del criterio).

---

## 12. Estadística

`src/statistical/stats_utils.py`:

- `holm`: corrección de Holm-Bonferroni (p ajustados monótonos). *Por qué Holm y no Bonferroni:* controla la misma tasa de error familiar con más potencia.
- `cliffs_delta`: tamaño de efecto no paramétrico `P(a>b) − P(a<b)`. *Por qué:* la propuesta pide tamaños de efecto, y el delta no supone normalidad.
- `friedman_blocks` (instancias = bloques) y `pairwise_wilcoxon_holm` (todos los pares, con Holm y Cliff).

`scripts/06_statistics.py` produce las tablas por bloque (`par10_by_instance.csv`, la unidad correcta para Friedman/Wilcoxon: un valor por instancia y celda, promediado sobre semillas, **no** una fila por semilla, para evitar pseudorreplicación), `stats_terminals.csv`, `stats_pairwise.csv`, las estadísticas del solver (`stats_allocation.csv`: % de óptimos, mediana e IQR de CPU, % de óptimo probado en < 60 s) y Kruskal-Wallis del CPU entre profundidades. Los contrastes H1–H3 en sí pertenecen a OE5 y **no** están implementados; el repositorio deja los insumos.

---

## 13. Scripts y orquestación

| Script | Qué hace | Detalle de diseño |
|---|---|---|
| `00_validate_taxonomy.py` | Valida la matriz de literatura (≥ 40 trabajos, 4 ejes) | termina con código ≠ 0 si falta la meta; hoy 0/40 |
| `01_prepare_benchmarks.py` | Valida instancias, escribe SHA-256, particiones y BKS | comprueba disjunción de particiones; `--bks-pfsp` instala cotas |
| `02_run_terminal_benchmark.py` | Perfilado (`--quick`, estándar, `--full`) | checkpoint por modo; separa regímenes early/late |
| `03_run_tree_study.py` | Valida 1000 árboles/dominio y ejecuta árboles aleatorios | evidencia de la meta de OE2 |
| `05_solve_allocation.py` | Exporta tablas Θ y resuelve el modelo (30 corridas) | solo `train`; `--rel-gap`, `--no-randomize`; modelos en paralelo, 1 hilo c/u |
| `04_calibrate_racing.py` | OE4 completo | modos quick/std/full; asegura que las instancias son de validación |
| `06_statistics.py` | Tablas por bloque y estadísticas | |
| `04_generate_figures.py` | Figuras y resúmenes | |
| `run_all.py` | Todo, en orden | `--full` usa 60 s + gap 1e-4 y OE4 completo |

**Por qué tres modos (quick/std/full):** `quick` es una prueba de humo en minutos, `std` produce resultados descriptivos en unos 8 min, `full` es el cómputo de la propuesta. Evita lanzar horas de cómputo para descubrir un error de tipeo. **Nota de nombres:** existen dos scripts con prefijo `04_` (figuras y calibración de OE4); el segundo respeta el nombre que fija el plan.

---

## 14. Pruebas

52 pruebas, ~92 % de cobertura en los paquetes del núcleo. Por qué cada grupo:

| Grupo | Qué comprueba | Por qué importa |
|---|---|---|
| Terminales | ≥ 4 H y ≥ 3 E, factibilidad, interfaz, límite de tiempo, determinismo, un exacto igual a un óptimo independiente | OE2; un terminal incorrecto contaminaría todo lo demás |
| Árboles | 1000 árboles y 1000 mutaciones/cruces válidos por dominio; rechazo de mal tipados | la validez es garantía de la gramática |
| Modelo | CP-SAT = enumeración (D = 2, 3), simetría y poda sin pérdida, holgura y λ, anytime, `train`-only | es la evidencia de que el modelo resuelve **lo que dice** |
| Datos | conteos oficiales, particiones disjuntas, matriz de control de Taillard, SHA-256 | trazabilidad |
| OE4 | PAR10, post hoc, el F-Race recupera un ranking conocido y ahorra CPU, no descarta antes de `i_min`, capping aborta, serialización de árboles, población válida | validan el evaluador contra un caso con respuesta conocida |

Las pruebas de racing usan datos **sintéticos** con calidad latente creciente: el ranking correcto se conoce, así que se puede exigir que el ganador sea `t0` y que `R_race` sea una permutación completa. `tests/fixtures.py` recorta instancias oficiales (no hay instancias inventadas). `pyproject.toml` fija `--basetemp=.pytest_tmp` porque el `TEMP` de Windows con espacios en el nombre de usuario falla.

---

## 15. Flujo de datos de extremo a extremo

```
official_instances ──01──► MANIFEST_SHA256.json, particiones, bks_bpp.csv
        │
        └─02 (perfilado, 7 clases, early+late)──► results/processed/terminal_benchmark*.csv
                                                  │
                                    export_profile_tables (c̄, ḡ, isotónica+PCHIP, Θ=25)
                                                  ▼
                                   data/profiling_tables/{bpp,pfsp}_profiles*.csv
                                                  │  solo partition == train
                         ┌────────────────────────┴───────────────┐
                         ▼                                        ▼
   05: CP-SAT (λ, D, 30 corridas) ──► allocation_*.csv     04_calibrate: población de 60 árboles
        anytime, tiempo al óptimo, Pareto                         │ (guiados por el modelo)
                                                                  ▼
                                      referencia completa en VALIDACIÓN ──► R_full
                                      calibración (replay) + F-Race en vivo ──► R_race, ρ, ahorro
                                                                  ▼
                                                  oe4_*.csv, fig9, fig10
        06 (estadísticas por bloque) · 04_generate_figures (figuras)
```

Clave de la separación: **perfilado y asignación = entrenamiento; calibración de OE4 = validación; contrastes de OE5 = prueba.**

---

## 16. Limitaciones conocidas y riesgos para la tesis

1. **BKS de PFSP no oficial.** Los gaps de PFSP usan el mejor costo observado y son optimistas hasta instalar las cotas de Taillard.
2. **Cota `L1` en BPP-U.** Puede subestimar el óptimo, dejando el gap algo inflado (conservador).
3. **Restricción (3) es una aproximación aditiva.** El hallazgo preliminar (correlación negativa con el gap real en BPP) debe confirmarse; si persiste, es un resultado de la tesis, no un bug.
4. **Coeficientes independientes de la posición.** Es una simplificación declarada; `late` existe para contrastar H2, pero no entra al modelo.
5. **Estado «OPTIMAL» con `rel_gap`.** Significa óptimo dentro de 10⁻⁴, no certificado exacto. Redactar la meta de OE3 en esos términos.
6. **τ de evaluación (1 % / 2 %).** Decisión de trabajo; cambia qué se considera «éxito» en PAR10 y por tanto el ranking. Revisar tras los primeros datos.
7. **Calibración y reporte en las mismas instancias de validación.** Sobreestima el ahorro; H3 debe repetirse en prueba.
8. **Potencia de Wilcoxon + Holm en PFSP** (10 instancias): prácticamente no descarta árboles; el ahorro viene del capping. Por eso se incluye Conover.
9. **Replay vs. en vivo.** El replay iguala al vivo salvo ruido de reloj (resolución ~15 ms en Windows). La confirmación en vivo es la cifra defendible.
10. **No se ejecutó el modo `--full`.** Sí se ejecutó `04_calibrate_racing.py --quick` de punta a punta; sus cifras son de humo (12 árboles) y no concluyen nada sobre el criterio.
11. **OE1** tiene 0/40 trabajos; la matriz y el validador están listos.
12. **Mediciones sensibles al entorno.** Las tablas dependen de la versión de los solvers y de la máquina; no use el equipo para otra cosa durante el cómputo.

---

## 17. Glosario de símbolos

| Símbolo | Significado |
|---|---|
| `L`, `D` | hojas (`2^D`) y profundidad del árbol, `D ≤ 4` |
| `k`, `b` | terminal y presupuesto de tiempo (s) |
| `Θ` | malla fina de 25 presupuestos log-espaciados entre 0,01 y 1 s |
| `c̄(k,b)` | costo de CPU esperado con PAR10 |
| `ḡ(k,b)` | gap esperado respecto del mejor conocido (%) |
| `B`, `ε`, `λ`, `s` | presupuesto total, tolerancia de calidad, penalización de la holgura y holgura |
| `idx` | `k·|Θ| + b`, orden de la ruptura de simetría |
| `τ` | gap objetivo (%) a partir del cual una corrida «alcanza el objetivo» |
| PAR10 | CPU si alcanza τ; `10 ×` presupuesto si no (o si fue abortada) |
| `κ` | factor de capping: tope = `κ ×` mediana del CPU de la élite |
| `i_min` | instancia desde la cual el racing puede descartar árboles |
| `R_full`, `R_race` | rankings con evaluación completa y con F-Race + capping |
| `ρ` | correlación de Spearman entre `R_full` y `R_race` (meta ≥ 0,85) |
| H / E | terminal heurístico / exacto |
| BKS | mejor solución (o cota) conocida |
