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
- `tau_eval` de PFSP pasa de 2 % (V8) a 1 %, como define V9c 3.3 para ambos dominios. Riesgo: si pocas corridas alcanzan
  1 % en 2 s, el costo PAR se satura; se vigila en la corrida completa.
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
