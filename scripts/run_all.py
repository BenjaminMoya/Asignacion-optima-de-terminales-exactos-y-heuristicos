"""Pipeline OE1-OE5 (V8): pruebas -> instancias -> perfilado por estado -> arboles -> asignacion -> OE4 -> OE5 -> estadisticas -> figuras.

    python scripts/run_all.py            # estandar (3 instancias de entrenamiento, 3 semillas; unos minutos)
    python scripts/run_all.py --quick    # humo (1 instancia/clase)
    python scripts/run_all.py --full     # completo: perfilado con 30 semillas y 15 niveles; asignacion con 30 corridas de CP-SAT,
                                         # D = 2,3,4, 5 valores de lambda y Benders; OE4 con 10 semillas; OE5 con 30 semillas sobre
                                         # POTENCIA (validacion) y luego CONFIRMATORIO (prueba). Horas; reanudable (Ctrl+C y relanzar).
"""
import subprocess
import sys

import _common

mode = "full" if "--full" in sys.argv else "quick" if "--quick" in sys.argv else "std"
py, S = sys.executable, str(_common.ROOT / "scripts")
flag = [f"--{mode}"] if mode != "std" else []
alloc = {"full": ["--time-limit", "60", "--rel-gap", "1e-4", "--depths", "2", "3", "4", "--lambdas", "0.1", "1", "10", "100", "1000", "--seeds", "30", "--benders"],
         "std": ["--time-limit", "30", "--depths", "2", "3", "4", "--lambdas", "1", "10", "100", "--seeds", "5", "--benders", "--benders-iters", "150"],
         "quick": ["--time-limit", "10", "--depths", "2", "3", "--seeds", "2", "--benders", "--benders-iters", "60"]}[mode]
steps = [[py, "-m", "pytest", "-q"],
         [py, f"{S}/01_prepare_benchmarks.py"],
         [py, f"{S}/02_run_terminal_benchmark.py", *flag],
         [py, f"{S}/03_run_tree_study.py"],
         [py, f"{S}/05_solve_allocation.py", *alloc],
         [py, f"{S}/04_calibrate_racing.py", *flag],                              # OE4
         [py, f"{S}/07_run_hypotheses.py", *flag, "--partition", "val"],           # OE5: potencia y plan sobre validacion
         [py, f"{S}/07_run_hypotheses.py", *flag, "--partition", "test"],          # OE5: confirmatorio
         [py, f"{S}/06_statistics.py"],
         [py, f"{S}/04_generate_figures.py"]]
for s in steps:
    print(">>", " ".join(s[1:3]), flush=True)
    if subprocess.run(s, cwd=_common.ROOT).returncode:
        sys.exit("fallo en: " + " ".join(s))
