# Registro de cambios de la implementación V9c

Referencias: Propuesta V9c (`../Propuestas/CAMBIOS_V9.md`) y `PLAN_IMPLEMENTACION_V9c.md`. Aquí se registran las decisiones
tomadas al implementar, sobre todo donde el plan cambió por lo que mostraron los datos.

## Estado de partida
- Commit de seguridad `6e8ad7d` (rama `v9c`) con el estado V8. Después se eliminaron del árbol de trabajo todas las salidas
  generadas (`results/`, tablas, particiones, manifiesto, BKS derivados): ningún dato de corridas anteriores entra al flujo.
- `.gitattributes`: `official_instances/` se versiona byte a byte (Git convertía los finales de línea y alteraba los SHA-256).

## Medición (plan 1.1, F1)
- Reloj fino validado con datos: `perf_counter` (0,2 µs) frente a `process_time` (15,625 ms); con 3 procesos fijados a
  núcleos físicos la razón perf/process quedó entre 0,99 y 1,02 (tolerancia 3 %). No hizo falta el plan B.
- Topología leída del sistema (`GetLogicalProcessorInformation`): núcleos físicos (0,1), (2,3), (4,5), (6,7); se usan 1–3.
- **Canario (cambio):** la referencia al arrancar el proceso no sirve (en el arranque simultáneo hubo desvíos de hasta +17 %
  por el cambio de frecuencia turbo), y un umbral fijo de 3 % marcaba el 38 % de las corridas, cuando el ruido normal del
  canario es de 1–1,5 %. Criterio final: cada bloque se compara con la mediana de los canarios de su proceso durante el
  lote (la medición al arrancar se excluye: es otro régimen) y se marca solo si se aparta más que el mayor entre 3 % y
  4 desviaciones robustas (1,4826·MAD) del lote. Un proceso con un solo bloque no tiene contra qué compararse y no se marca.
  El canario es la mediana de 3 ejecuciones cortas. Las corridas marcadas se repiten una vez.

## Referencias del gap (plan 1.3, F2)
- BPP: cota inferior L2 de Martello y Toth (más fuerte que ⌈Σw/C⌉). **Cambio:** antes de CP-SAT se ejecuta una fase de
  búsqueda local (SwapLS y LNS sobre FFD) cuya mejor solución es cota superior y pista; cierra al instante instancias en
  las que CP-SAT no encontraba la solución óptima en 60 s (p. ej. u120_03, u120_06, u250_00).
- PFSP: tabla de Taillard validada (40 instancias, 5 abiertas: ta051, ta054, ta055, ta059, ta060) y verificación cruzada con
  el informe de Brunner: reporta mejoras solo para ta081 y ta085–ta089.

## Terminales y perfilado (F2, F3)
- **Reserva de tiempo de los solvers (cambio):** el margen fijo de 0,05 s de V8 dejaba a los exactos con 0,01 s en todo
  presupuesto menor que 0,06 s. Ahora la reserva es proporcional (20 % del límite, tope 0,05 s).
- **b_min efectivo por terminal (cambio, extiende V9c 2.3):** construir el modelo de HiGHS o de CP-SAT ya cuesta más que
  0,01 s. Se excluyen del modelo los pares (k, b) en los que la mediana del tiempo excede el presupuesto en más de 5 %, y
  la censura del piloto y del perfil se mide solo sobre celdas utilizables. Se reporta el presupuesto mínimo de cada terminal.
- **Censura estricta:** `timeout ∧ ¬éxito` (Anexo B.2), no la bandera del terminal (IG siempre llega al límite).
- **Pool determinista (cambio):** los mejoradores del pool se detienen por iteraciones, no por segundos, para que las
  soluciones entrantes sean reproducibles entre corridas y máquinas.
- BnB_Window revisa el tiempo cada 32 nodos (antes 256) para reducir el sobrepaso del presupuesto.
- Criterio de precisión del gap con piso absoluto de 0,05 pp (δ/10): el criterio relativo no está definido si la media es 0.

## Modelo de asignación (F4)
- **k mejores exactas (cambio respecto del DP de k mejores):** forma canónica "vacíos al final" (restricción 6), que no
  cambia el óptimo ni el algoritmo ejecutado, de modo que cada árbol ejecutable es una única solución; las k mejores se
  obtienen resolviendo CP-SAT y excluyendo cada solución con un corte. Es exacto y más simple.
- Cuantización (Anexo B.1): se verifica que la solución escalada es óptima en el problema en coma flotante (comparando
  objetivos; comparar firmas fallaba por empates legítimos entre FFD y BFD).
- C5 usa el registro de búsqueda de CP-SAT (`#Bound`, `#n`), porque la API de Python no expone un callback de cota.

## OE4 y OE5 (F5)
- **Medidas de costo (decisión del autor, 24 nov):** con τ = 1 % el PAR10 se saturaba. En el perfil de humo ninguna
  corrida alcanzó gap ≤ 1 % en las tripletas de BPP (el mínimo observado fue exactamente un contenedor: 2,5 pp en t120 y
  1,2 pp en t249, porque nadie llega al óptimo n/3) ni en PFSP 50×20 (mínimo 1,38 %); todas las estrategias habrían costado
  10 × B y H1 no habría discriminado. Se adoptó:
  - **H1:** costo = CPU consumido por el árbol (lo que minimiza el modelo y lo que pregunta P1); la calidad la controla la
    no inferioridad del gap. PAR10 con τ (`tau_eval`) e integral primal se informan como sensibilidad, junto con la
    fracción de instancias sin diferencia de PAR.
  - **Racing (OE4 y H2) y aptitud de GP:** integral primal normalizada (gap medio durante la ejecución; 100 % antes de la
    primera solución y gap final hasta B). Es no negativa y acumulativa, así que el capping sigue siendo válido: una corrida
    se corta cuando su integral parcial hace que la suma del candidato supere la del mejor; se le asigna esa cota inferior.
  - **Referencias de BPP:** se mantienen 3600 s por instancia y 8 h en total.
  - Ajustes que esto exige a V9c: 3.3 (definición de costo de H1), tabla de hipótesis (D_j en CPU), 5.2 paso 7 y la
    especificación del racing (costo = integral primal) y Anexo D (τ pasa a ser parámetro de sensibilidad).
- Estratos de la carrera: dificultad observada de cada instancia (gap medio de las candidatas), no la cota inferior.
- H2: diseño sobre entrenamiento, regret medido en prueba (V9c, tabla de hipótesis); costo de calibración de OE4 prorrateado
  entre las 30 réplicas.
- Potencia (Anexo D): las estrategias de H1 se evalúan también en validación (10 semillas) para obtener las diferencias.

## Figuras (F6)
- Curvas de "mejor hasta ahora" (C1, C1b): media e IC95 % entre réplicas; la mediana de funciones escalonadas sigue siendo
  escalonada. Solo se dibujan los puntos de la grilla con datos en al menos la mitad de las réplicas.

## Orquestación (F7)
- Las etapas son funciones de `src/pipeline/` llamadas por `run.py`; no se crearon `scripts/bks_compute.py` ni
  `scripts/pilot_censoring.py` (equivalen a `python run.py --only bks` y `--only pilot`).
- Todas las salidas viven en `results/<perfil>/`; `run.json` guarda el hash y el flujo se detiene ante salidas de otra
  configuración.

## Segunda ronda (24 nov, tarde)
- **Partición por dificultad comparable (decisión del autor):** BPP solo con tripletas (t120 entrenamiento, t60
  validación, t249 prueba; óptimo conocido n/3) y PFSP con 50×10 entrenamiento, 20×20 validación y 50×20 + 100×10 prueba
  (20 instancias). Motivo: con Falkenauer U como entrenamiento la asignación aprendida era trivial (búsqueda local llega al
  óptimo casi gratis) y no transfería a las tripletas. Ajuste a V9c 5.3. Efecto colateral: la etapa bks de BPP deja de
  necesitar CP-SAT (óptimo conocido) y el cómputo total estimado baja a ~7 h.
- **Calibración del reloj:** el criterio pasa a ser la mediana por núcleo (un bloque aislado de 2 s con interrupción del
  sistema hacía caer al modo grueso). Se sigue registrando el peor bloque.
- **Corrección del modelo (error real detectado por la verificación CP-SAT = DP en PFSP):** la restricción de calidad (5)
  se evaluaba en la última hoja aunque fuera un terminal vacío, usando el gap medio del pool. Ahora se impone en la última
  hoja ACTIVA (big-M con vacíos al final); el DP se resuelve por número de hojas activas y el enumerador puede detenerse.
- **λ:** el multiplicador de la relajación lineal no garantiza penalización exacta en el modelo entero; se parte de él y se
  multiplica por 10 hasta que la holgura sea nula en todas las ε alcanzables (verificado, no supuesto).

- **Punto principal (decisión del autor):** `eps_slack` pasa de 1,2 a 1,0 (ε = menor gap alcanzable). Justificación completa en `../Propuestas/DECISIONES_DISENO_V9c.md` (D16).

## Cuarta ronda (25 nov): preparación de la corrida completa 3 (D38-D44 de `../Propuestas/DECISIONES_DISENO_V9c.md`, Parte IV)
Motivo: la corrida 2 resolvió el reloj en modo `coarse` (calibración 4,03 % > 3 %) y su canario resultó inválido en ese modo
(M.1). Sus resultados se archivaron en `results/corrida2_full/` (no versionado). Cambios:
- **Canario de pared (D38):** `timing.canary` mide siempre con `perf_counter`; en `coarse` se cuantizaba con el tick de
  15,625 ms (los `canary_dev` tomaban 2 a 6 valores discretos). Prueba `test_canary_uses_wall_clock_in_any_mode_d38`.
- **Diagnóstico del reloj (D39):** `scripts/01_diagnose_clock.py` (Fase 0): calibración repetida más ruido del canario de
  pared; regla de decisión fijada de antemano. No modifica el procesador (D37).
- **Prueba nueva (D40):** `partition.test_rule` = `tesis-v9c-prueba-c3`; `test_per_class` BPP 20 y PFSP 10 (n = 60 por dominio,
  elegido con potencia calculada en validación). `testgen` lee la configuración del perfil `full` también en `quick` (comportamiento
  previo), así que el humo también genera 60 instancias de prueba por dominio. Las pruebas de `test_official.py` ya no fijan
  24 instancias ni la regla antigua y comprueban que las semillas no coinciden con las de la regla descartada.
- **H1 (D41):** `h1_tests` añade la no inferioridad en costo con margen δ_c = `oe5.delta_cost_frac` × B (columnas `p_cost_ni`,
  `p_j_ni`, `p_holm_ni`, `h1_sostenida`, `conclusion_h1`, sensibilidades `p_cost_ni_m<x>`) y la familia `COMPARATORS`
  (estrategias más referencias externas, con Holm sobre todas). La superioridad estricta y `classify` (D31) quedan como
  secundarias; con los valores por omisión el comportamiento anterior no cambia. La compuerta `oe5:h1_*` sigue la prueba primaria.
- **Potencia (D40):** `power_noninferiority(..., shift=)`; el informe agrega `power_obs` (en el efecto observado en validación,
  informativa), `m_family` y `mean_E_val`. La compuerta conserva el criterio nulo declarado (0,80).
- **Informe y figura:** nota de transparencia actualizada (ajuste posterior declarado); F07 muestra los ocho comparadores, el
  margen δ_c y el resultado de H1 con el tipo D31.
- **Pruebas:** 76 pasan (`pytest tests`), con pruebas nuevas de H1 (D41), potencia con efecto y canario de pared.

## Tercera ronda (24-25 nov): corrida completa 2 (D26-D36 de `../Propuestas/DECISIONES_DISENO_V9c.md`)
- **Particiones (D26, D34):** entrenamiento y validacion = instancias oficiales repartidas al azar dentro de cada clase
  (semilla `partition.seed`): BPP t60/t120/t249, 7 de entrenamiento y 6 de validacion por clase; PFSP 20x10, 20x20, 50x10,
  50x20, 100x10 y 100x20, 3 y 3 por clase. Prueba = instancias NUEVAS (`src/core/testgen.py`, nombres `new_*`): 7 tripletas
  por clase y 4 Taillard por clase, con semillas de la regla publica SHA-256(`partition.test_rule`|dominio|clase|k).
- **Tripletas nuevas (D35):** estructura de Falkenauer (1996, p. 18); el rango del item grande se estima de los archivos
  oficiales ([353, 499]) porque estos no siguen el U[380, 490] del articulo.
- **Prueba PFSP al estilo de Taillard (D35):** 40 candidatas por clase, resolucion breve (1 IG de 5 s desde NEH) y se
  conservan las 4 de mayor gap frente a la cota inferior (`data/pfsp_screen.csv`, `data/pfsp_test_selection.json`); sin
  esta seleccion las nuevas eran mas faciles que las oficiales en las 6 clases.
- **Equivalencia (D35):** etapa `data`, permutacion de dos muestras por clase y descriptor con Holm
  (`data/equivalence_<dom>.csv`); si difiere se informa, no se regenera. Instancias y SHA-256 en `data/test_instances/` y
  `data/TEST_INSTANCES.json`.
- **Referencias de PFSP nuevas:** mejor de 5 IG de 60 s desde NEH; cota inferior de Taillard en `lower`. Sensibilidad de H1
  con la cota inferior (`oe5/h1_tests_lb_pfsp.csv`).
- **Verificacion con el informe de Brunner:** ahora exige que cada mejora reportada ya este en la tabla (100x20 la tiene).
- **B = 5 s (D32):** `budget_per_leaf` 0,625 y `b_max` 2,5 (= B/2).
- **H1 (D31):** `classify` etiqueta cada comparacion (domina, dominada, compromiso, sin evidencia) y resuelve los
  compromisos con la integral primal (Holm entre compromisos).
- **Curvas (D28, D29):** C1 y C2 con 200 replicas reproducidas; la compuerta de C4 es informativa; textos de F07 y de la
  marca de "convergencia abrupta" sin superposicion.
- **Canario (D30):** `run_jobs` escribe `<ckpt>.flags.json`; el informe agrega una compuerta por etapa (maximo 10 %).
- `instances()` devuelve orden ronda por clase: los prefijos (aptitud de GP, perfil de humo) quedan estratificados.
- **Juicio del canario (D37):** los procesos con menos de 3 bloques (tipicos de la repeticion) ya no rebajan el umbral
  ni se juzgan, y el segundo juicio solo aplica a las corridas repetidas. La corrida 2 usa el procesador sin modificar
  (sin cambios de energia ni de frecuencia); la fraccion marcada se informa por etapa. `evaluate` ordena los trabajos
  por instancia y semilla con las estrategias seguidas, para que un cambio de frecuencia no recaiga sobre una sola.
