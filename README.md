# Asignación óptima de terminales exactos y heurísticos en árboles de generación automática de algoritmos

**Tesis de grado** · Benjamín Moya Monsalve · Profesor guía: Dr. Víctor Parada Daza · USACH
**Base:** Propuesta de Tesis V9c · Plan: `PLAN_IMPLEMENTACION_V9c.md`

## Un comando

```bash
pip install -r requirements.txt     # Python 3.11+ (probado en 3.12.4, Windows 11)
python run.py --quick               # humo: valida el flujo completo en minutos (resultados NO experimentales)
python run.py                       # experimentación completa (horas; reanudable: Ctrl+C y volver a lanzar)
python run.py --report-only         # regenera figuras e informe desde los datos
```

Resultados en `results/<perfil>/`: `REPORT.md` (informe con cifras, compuertas y figuras), `summary.json`, `figures/` y las tablas de cada etapa. Otras opciones: `--from <etapa>`, `--only <etapa>`, `--fresh` (borra el perfil y parte de cero).

## Qué hace (etapas)

| Etapa | Contenido (Propuesta V9c) | Salidas principales |
|---|---|---|
| `env` | Reloj fino `perf_counter` calibrado contra `process_time` con 3 procesos fijados a núcleos físicos (5.1, Anexo A.3) | `env.json` |
| `data` | Instancias oficiales, SHA-256, particiones disjuntas, matriz de control de Taillard, validez de 1000 árboles tipados (OE2) | `data/` |
| `bks` | Referencias del gap: BPP U con CP-SAT y cota L2 (tripletas: óptimo n/3); PFSP con la tabla de Taillard y verificación cruzada con el informe de Brunner (v12) | `bks/` |
| `pilot` | Piloto de censura de los exactos sobre validación (banda 30–70 %) | `pilot/terminals_tuned.yaml` |
| `profile` | Tablas de perfilado por estado (σ0–σ4), 30 semillas, 15 niveles de presupuesto; κ, E_trans, precisión | `profile/cells.csv` |
| `allocate` | Modelo de asignación (CP-SAT) verificado con DP y enumeración; λ por penalización exacta; frontera de Pareto (≥ 10 ε); 20 candidatas distintas | `allocate/` |
| `oe4` | Matriz en validación; calibración de racing + capping (regret, top-k, ρ); validación predictiva del sustituto | `oe4/racing_config.json` |
| `oe5` | H1 y H2 en prueba (exploratorios): permutación por cambio de signo, BCa, unión-intersección, Holm; potencia; GP libre | `oe5/` |
| `report` | Figuras F01–F08 y curvas de convergencia C1–C5 con control de suavidad | `REPORT.md` |

## Principios

- **Todo nuevo, solo datos oficiales.** El código solo lee `official_instances/`, `config/`, `data/literature/` y `results/<perfil>/` (lo verifica `tests/test_infrastructure.py::test_no_legacy_inputs`). Si `results/<perfil>/` tiene salidas de otra configuración, la ejecución se detiene.
- **Una sola fuente de parámetros:** `config/experiment.yaml` (con el tipo de justificación de cada valor). Cambiar un valor cambia el hash y obliga a recalcular.
- **Compuertas de aceptación:** cada etapa registra criterios cumplidos o no (`gates.json`); el informe las muestra sin ocultar fallos.
- **Reproducibilidad:** pool de soluciones entrantes determinista (iteraciones, no segundos), semillas fijas, checkpoints por corrida, versiones en `env.json`, archivos oficiales versionados byte a byte (`.gitattributes`).

## Estructura

```text
run.py                    # punto de entrada único
config/experiment.yaml    # parámetros
official_instances/       # BPPLIB (Falkenauer), Taillard (flowshop2.txt, best_lb_up.txt) e informe de Brunner (PDF)
src/core/                 # instancias, referencias (bks.py), reloj (timing.py), procesos fijados (parallel.py)
src/terminals/            # 8 heurísticos (4 constructivos) y 4 exactos con warm-start
src/profiling/            # celdas por estado: CPU, PAR, gap isotónico, τ, κ, E_trans, censura, precisión
src/allocation/           # modelo CP-SAT, DP exacto, enumerador, frontera y candidatas
src/evaluation/           # ejecución de árboles, racing + capping, estrategias de H1, GP libre
src/statistical/          # pruebas de V9c 3.3 e hipótesis H1 y H2
src/analysis/             # perfilado, convergencia y figuras
src/pipeline/             # una función por etapa
tests/                    # pruebas (python -m pytest -q)
```
