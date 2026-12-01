# Preclasificación de la matriz de literatura (OE1)

Estado al 27 de noviembre de 2026: **20 de 40 trabajos** clasificados en `matriz_literatura.csv`, con 0 valores fuera de la taxonomía (`python scripts/00_validate_taxonomy.py`). Es una preclasificación hecha leyendo el resumen y los pasajes sobre presupuesto y censura de cada PDF de la carpeta `Papers/`; debe ser revisada por el autor antes de citarla como OE1 cumplido.

## Criterios de los cuatro ejes (`config/taxonomy.yaml`)

**Nivel de generación.**
- `generacion_heuristicas`: el trabajo crea algoritmos o heurísticas nuevos (GP, GE, evolución de código con LLM, diseño de un algoritmo por componentes con un configurador).
- `seleccion_heuristicas`: elige, secuencia o configura algoritmos o parámetros existentes (selección de algoritmos, portafolios y configuración de parámetros).
- `no_aplica`: diseño manual.

**Hibridación exacto-heurística.**
- `solo_heuristico`: sin componente exacto.
- `matheuristica_manual`: híbrido exacto-heurístico diseñado a mano.
- `diseno_automatico_hibrido`: híbrido diseñado de forma automática.
- `no_aplica`: el trabajo trata algoritmos como cajas negras (selección y configuración).

**Gestión del presupuesto.**
- `tiempo_fijo`: límite fijo de tiempo o de evaluaciones, sin reparto entre componentes.
- `sin_modelo`: el presupuesto se reparte o adapta por una regla, una búsqueda o un agente, sin modelo de costo explícito.
- `variable_con_modelo_explicito`: el presupuesto se decide con un modelo de costo explícito.

**Manejo de la censura.**
- `descarte`: las corridas o propuestas que fallan o se cortan se descartan.
- `penalizacion_constante`: se penalizan con un valor fijo.
- `PAR10`: media penalizada.
- `capping`: corte adaptativo de corridas.

**Valor `no_aplica` (agregado el 27 de noviembre).** Se añadió a los cuatro ejes porque 13 de 20 trabajos no tratan la censura y los diseños manuales no tienen nivel de generación; sin él habría que forzar un valor equivocado. Es un cambio aditivo en `config/taxonomy.yaml`; si se prefiere no usarlo, hay que asignar el valor más cercano a esas filas.

## Decisiones de clasificación que conviene revisar

- **Configuradores** (ParamILS, SMAC, irace): se asimilan a `seleccion_heuristicas`, porque configuran un algoritmo existente. Zhao et al. los ubican en una categoría propia. Si se prefiere un valor `configuracion_parametros`, hay que agregarlo.
- **Encuestas** (Kerschke, Zhao, Puchinger y Raidl, Pappa): se clasifican por el alcance que cubren, y no por un método propio. En especial, `variable_con_modelo_explicito` y `capping` en las encuestas indican que el tema se describe, no que se implemente.
- **ParamILS** usa tanto capping adaptativo como la media penalizada (PAR); se clasificó `capping` por ser su aporte central. **SMAC** usa PAR-10 y deja el capping como trabajo en curso.
- **AlphaEvolve y HeurEvo** se clasificaron `descarte` por su parada temprana o descarte de propuestas, no por un tratamiento estadístico de la censura.
- **Falkenauer (1996)** entra como híbrido manual y como fuente de las instancias de empaquetado.

## Distribución preliminar

| Eje | Valores |
|---|---|
| Nivel de generación | 13 generación, 4 selección, 3 no aplica |
| Hibridación | 12 solo heurístico, 3 matheurística manual, **1** diseño automático híbrido (HeurEvo), 4 no aplica |
| Presupuesto | 7 tiempo fijo, 7 sin modelo, **1** con modelo explícito (solo en una encuesta), 5 no aplica |
| Censura | 2 descarte, 1 penalización constante, 2 PAR10, 2 capping, 13 no aplica |

La distribución respalda la brecha que declara la sección 3.1, pero solo dentro de estos 20 trabajos: con 40 puede cambiar.

## PDFs de `Papers/` que no entran en la matriz (8)

Son de metodología de investigación o estadística, no de diseño automático de algoritmos: Peffers et al. (DSRM), Schuirmann (TOST), García y Herrera, Berger y Hsu (1996, unión-intersección), DiCiccio y Efron (1996, bootstrap), Lakens (equivalencia), Demšar y Rahmaniani et al. (descomposición de Benders). Se citan en otros capítulos.

## Cómo llegar a 40

Faltan 20 trabajos. La cobertura actual es débil en: híbridos exacto-heurísticos y matheurísticas, selección y portafolios de algoritmos, racing y capping, y los heurísticos y exactos de los dominios usados. Sugerencias de trabajos conocidos que cubren esos huecos; **son de memoria y hay que verificar cada referencia antes de incorporarla**:

| Hueco | Sugerencias por verificar |
|---|---|
| Racing y capping | Birattari, Stützle, Paquete y Varrentrapp (2002), *A racing algorithm for configuring metaheuristics*, GECCO; Pérez Cáceres, López-Ibáñez, Hoos y Stützle (2017), *An experimental study of adaptive capping in irace*, LION 11 |
| Configuración | Ansótegui, Sellmann y Tierney (2009), *A gender-based genetic algorithm for the automatic configuration of algorithms*, CP 2009; Kadioglu et al. (2010), *ISAC: instance-specific algorithm configuration*, ECAI |
| Selección y portafolios | Rice (1976), *The algorithm selection problem*; Xu, Hutter, Hoos y Leyton-Brown (2008), *SATzilla*, JAIR 32; Lindauer, Hoos, Hutter y Schaub (2015), *AutoFolio*, JAIR 53; Hoos, Kaminski, Lindauer y Schaub (2015), *aspeed: solver scheduling via answer set programming*, TPLP 15; Hutter, Xu, Hoos y Leyton-Brown (2014), *Algorithm runtime prediction*, AIJ 206 |
| Hiperheurísticas | Burke et al. (2013), *Hyper-heuristics: a survey of the state of the art*, JORS 64; Burke et al. (2019), *A classification of hyper-heuristic approaches: revisited*, Handbook of Metaheuristics; Sabar et al. (2015), *Automatic design of a hyper-heuristic framework with gene expression programming*, IEEE TEC 19; Branke, Nguyen, Pickardt y Zhang (2016), *Automated design of production scheduling heuristics: a review*, IEEE TEC 20 |
| Híbridos y matheurísticas | Maniezzo, Stützle y Voß (eds.) (2010), *Matheuristics: hybridizing metaheuristics and mathematical programming*, Springer; Pisinger y Ropke (2010), *Large neighborhood search*, Handbook of Metaheuristics; Blum, Pinacho, López-Ibáñez y Lozano (2016), *Construct, merge, solve and adapt*, Computers & Operations Research 68 |
| Heurísticas de los dominios | Ruiz y Stützle (2007), *A simple and effective iterated greedy algorithm for the permutation flowshop scheduling problem*, EJOR 177; Nawaz, Enscore y Ham (1983), *A heuristic algorithm for the m-machine, n-job flow-shop sequencing problem*, Omega 11; Taillard (1993), *Benchmarks for basic scheduling problems*, EJOR 64 |
| Fundamentos | Hoos y Stützle (2004), *Stochastic local search: foundations and applications*; Lourenço, Martin y Stützle (2003), *Iterated local search*, Handbook of Metaheuristics |

Con estos 22 se supera la meta de 40. Antes de clasificarlos hay que conseguir cada artículo y leer su resumen, como se hizo con los 20 actuales; no se clasifican por la sola referencia.
