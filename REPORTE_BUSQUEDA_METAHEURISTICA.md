# Reporte — Búsqueda metaheurística de especificaciones NB2 (siniestralidad vial, Washington Ex16-3)

Compatible con `TEST_Mario.py` (`washington_quick.py`) sin modificarlo.  
Fecha: 2026-12-11 | Autor: Claude Fable 5.2 (asistente de código)

---

## 1. Inspección y alineación con los archivos de referencia

### Qué se tomó de `TEST_Mario.py` (`washington_quick.py`)

El módulo de búsqueda **no modifica** `TEST_Mario.py`: lo carga como módulo de solo lectura mediante `importlib` desde la misma carpeta (`/Users/camilo/…/Testing Mario/washington_mh_search.py`) y reutiliza su lógica exacta:

| Componente | Uso en la búsqueda |
|---|---|
| `load_raw`, `build_variables`, `invalid_records`, `prepare_data` | Preparación de datos (misma lectura del libro Ex16-3, mismas 32 columnas `RAW_COLUMNS`, misma regla R1 y `DROP_IDS`) |
| `CountModel` | Definición de los 5 modelos del contexto (`FLAT`, `HIER`, `RE`, `RE_ELAST`, `RE_BASE`) con sus jerarquías de parámetros (`alpha0`, `delta[·]`, `log_beta`/`log_beta0`, `gamma[·]`, `log_alpha`, `log_sigma_u`, `log_sigma_v`) |
| `fit` / `maximise` | Estimación por ML simulada con trust-region Newton (JAX, grad/Hessian exactos) y multiarranque para efectos aleatorios |
| `coef_table` | Inferencia: SE (ML, y sandwich agrupado por ruta cuando procede), z, p bilateral normal, estrellas `***/**/*`, criterio de borde `log_sigma < log(1e-4)` |
| `Fit.bic` / `Fit.aic` | `BIC = −2·lnL + k·ln(n)`, `AIC = −2·lnL + 2k` |
| `halton_normals` | Draws de Halton scramblados (2 dimensiones) mapeados a normales; **misma semilla `SEED = 28` y `N_DRAWS = 1000` para todas las candidatas** |
| `MODELS` / `GROUPS` | Los 5 modelos canonicos se evalúan explícitamente como referencia de alineación |

### Datos y pools de variables (sin inventar nombres)

Los datos se descargaron de la URL del script (`cee.eng.usf.edu/…/Ex16-3.txt`): 275 segmentos. Tras la limpieza fija (regla R1 sobre la unión de campos de todas las variables candidatas + `DROP_IDS = [221, 217]`) quedan **n = 273 segmentos y 27 rutas**, idénticos para cada candidata — condición indispensable para comparar `lnL` y `BIC`.

Los pools de variables son **exactamente** los de la configuración de `TEST_Mario.py`, nada inventado:

- Nivel A (efecto constante / CMF constante): `UPPER_VARS = (GBRPM,)`
- Nivel B (modulan elasticidad al AADT): `LOWER_VARS = (SLOPE, TRUCK, INTPM, LOWPRE)`
- Mundlak (medias por ruta en nivel B): `MUNDLAK_VARS = (TRUCK,)`
- Opcional: `LNLENGTH = ln(LENGTH)` como regresor del nivel A en lugar de offset fijo

### Sobre los PDFs de referencia

El entorno no tiene extractor de texto de PDF (`pdftotext`, `pypdf` y `fitz` no están disponibles), por lo que **no se pudo inspeccionar textualmente** ni el artículo `S1755534523000106-main.pdf` ni la tesis `TACO MORALES`. Toda la especificación exacta (nombres de columnas, reglas de descarte, formularios de verosimilitud, criterios de inferencia y BIC) se tomó directamente del código ejecutable `TEST_Mario.py`, que es la fuente de verdad para este trabajo. Si en una sesión futura se necesita confirmar algún detalle de los PDFs, habrá que extraer su texto primero.

---

## 2. Diseño del algoritmo metaheurístico y control de significancia parámetro a parámetro

### Representación de la solución (estado/cromosoma)

Cada candidata es un objeto inmutable `Spec` con los genes:

- `form` ∈ {`flat`, `hier`}
- `random` ∈ {`none`, `both`, `elasticity`, `baseline`} (`flat` fuerza `none`, respetando la intención de `TEST_Mario.py`)
- `upper`: subconjunto de `UPPER_POOL` (nivel A, efecto constante) + opcionalmente `LNLENGTH`
- `lower`: subconjunto de `LOWER_POOL` (nivel B, elasticidad)
- `est_length`: si `ln(LENGTH)` entra como regresor estimado (nivel A) en vez de offset
- `mundlak`: si se añaden medias por ruta (`TRUCK_ROUTE`) al nivel B

### Operador de vecindad (Simulated Annealing)

Se implementó **Simulated Annealing** con reinicios, elegido porque el espacio es mixto (categórico `form`/`random` + subconjuntos de variables + flags booleanos) y cada evaluación es costosa (ajuste de modelo completo). Movimientos de vecindad (uno por iteración, con pesos configurables):

1. `form`: cambia `flat` ↔ `hier` (ajustando `random` a `none` si es `flat`)
2. `random`: cicla `none → both → elasticity → baseline → none` (solo `hier`)
3. `upper` / `lower`: añade o elimina una variable del pool correspondiente
4. `length`: activa/desactiva `LNLENGTH` como regresor
5. `mundlak` / `mundlak_var`: activa/desactiva Mundlak y sus variables

Aceptación de Metropolis: siempre se acepta si mejora el *fitness*; si empeora, con probabilidad `exp((fitness_actual − fitness_nueva)/T)`. Enfriamiento geométrico `T ← T·cooling` con varios reinicios (estado base = especificación completa `hier/none`; los demás aleatorios). El *fitness* combina **penalización + filtrado estricto**:

- **Factible**: convergente, `k < n` y **todos los parámetros requeridos significativos** → `fitness = BIC`
- **No factible**: `fitness = BIC + penalty·(# insignificantes)` (+ `BIG` si no converge o `k ≥ n`)

Así la búsqueda explora especificaciónes no factibles (guiada por la penalización) pero la tabla final solo contiene las factibles, ordenadas por `BIC` ascendente.

### Caché por firma canónica

Cada `Spec` tiene una `canonical_key` = SHA-256 sobre `{form, random, upper, lower, est_length, mundlak, mundlak_vars, huella_de_datos, N_DRAWS, SEED}`. Los resultados se guardan en un archivo `pickle` (`mh_search_cache.pkl`) para evitar re-estimar duplicados (visible en la ejecución: múltiples hits `(cached)`).

### Control de significancia, parámetro a parámetro

Tras cada ajuste se replica la inferencia de `coef_table` de `TEST_Mario.py`:

1. **Escala de informe**: parámetros `log_*` se reportan como `exp(θ)` con SE por el método del delta.
2. **Estadístico y p-valor**: `z = estimate/se`, `p = 2·sf(|z|)` (normal estándar, como el original; opcional `t` de Student con `df = n − k`). Umbral configurable `alpha` (por defecto 0,05; equivale a `|z| ≥ 1,96`). Se usan errores agrupados por ruta cuando están disponibles (modelos no aleatorios) y ML en los demás.
3. **Parámetros de dispersión y escalas aleatorias — tratamiento explícito**:
   - `log_alpha` (dispersión NB2): se prueba bilateralmente contra 0 en escala de informe (`α ≠ 0`), como cualquier otro parámetro.
   - `log_sigma_u` / `log_sigma_v` (DE de efectos aleatorios): si el optimizador los lleva al borde (`θ < log(1e-4)`, es decir σ ≈ 0), se reportan como `estimado = 0`, `se/z/p` no definidos, `significant = False`, bandera `boundary` — **no se inventa significancia para un parámetro no identificable**. Fuera del borde, se prueban como `σ/se_σ` bilateralmente (nota metodológica: un contraste formal de varianza en el borde usaría una mezcla chi-bar-square mediante LRT, que aquí no se aplica por ser una aproximación deliberadamente conservadora y documentada).
4. **Factibilidad estricta**: una candidata es válida solo si **cada parámetro requerido** (por defecto todos, incluidos `sigma_u`/`sigma_v` cuando el modelo los tiene) tiene `p < alpha`. Existe una opción `exempt` para exentar parámetros concretos (p. ej. la dispersión) si el investigador lo decide.

---

## 3. Código Python modular e integrable

### Archivo creado

`/Users/camilo/Library/CloudStorage/GoogleDrive-camiloeromerop@gmail.com/My Drive/Doctorado/Testing Mario/washington_mh_search.py`

Carga `TEST_Mario.py` como módulo de solo lectura, no lo toca, y añade:

- `prepare_fixed_data()` — base fija (misma n, mismas rutas, mismos draws Halton para toda la búsqueda)
- `Spec` — representación canónica de especificación + `canonical_key()`
- `parameter_inference()` — z/t, p-valor, frontera de varianza, significancia parámetro a parámetro
- `evaluate_spec()` — ajuste con `CountModel`/`fit` de `TEST_Mario.py`, caché, métricas `lnL/k/AIC/BIC`
- `mutate()` / `random_spec()` — operadores de vecindad
- `simulated_annealing()` — SA con Metropolis, enfriamiento geométrico y reinicios
- `results_dataframe()` / `parameters_longframe()` — tablas `pandas`
- `write_outputs()` — exportación a CSV y Markdown
- `run_search()` / `main()` — flujo CLI

### Cómo ejecutarse (macOS, Python científico del proyecto)

```bash
cd "/Users/camilo/Library/CloudStorage/GoogleDrive-camiloeromerop@gmail.com/My Drive/Doctorado/Testing Mario"
python3 washington_mh_search.py \
    --iterations 40 --restarts 2 --alpha 0.05 --stat-kind z
```

Opciones principales: `--iterations`, `--restarts`, `--t0`, `--cooling`, `--alpha` (umbral de significancia), `--stat-kind {z,t}`, `--exempt PARÁM …` (parámetros exentos de la exigencia de significancia), `--seed`, `--no-cache`, `--out-dir`, `--data`.

### Salidas generadas en `mh_search_output/`

| Archivo | Contenido |
|---|---|
| `mh_search_results.csv` | Tabla comparativa completa (43 específicas en la ejecución de ejemplo): `rank, spec, form, random, upper, lower, k, lnL, aic, bic, delta_bic_vs_best_feasible, n_significant, n_insignificant, n_boundary, all_significant, converged, feasible, min_p, max_p, fitness, …` |
| `mh_search_results.md` | Misma tabla en Markdown, lista para reportes |
| `mh_search_parameters.csv` | Detalle parámetro a parámetro de **cada** candidata (`parameter, estimate, se, z, p_value, significant, boundary, log_scale`) |
| `mh_search_cache.pkl` | Caché de firmas canónicas para reanudar/ampliar la búsqueda sin re-estimar |

---

## 4. Ejemplo de tabla comparativa y precauciones metodológicas

### Ejemplo de salida (α = 0,05, estadístico z, 43 específicas evaluadas)

Las 13 primeras son las **factibles** (todos los parámetros significativos, convergentes), ordenadas por `BIC`; a partir de la 14, no factibles (se muestra su `BIC` de referencia pero quedan excluidas de la selección final).

| rank | especificación | form | random | k | lnL | BIC | ΔBIC | sig/total | conv. | factible |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | RE_ELAST (canonico) | hier | elasticity | 9 | −905.50 | **1861.48** | 0.00 | 9/9 | ✓ | ✓ |
| 2 | RE_BASE (canonico) | hier | baseline | 9 | −906.00 | 1862.48 | 1.00 | 9/9 | ✓ | ✓ |
| 3 | FLAT {∅} / {INTPM+LOWPRE+SLOPE+TRUCK} | flat | none | 7 | −917.24 | 1873.74 | 12.27 | 7/7 | ✓ | ✓ |
| 4 | FLAT {LNLENGTH} / {…} [len] | flat | none | 8 | −917.04 | 1878.96 | 17.48 | 8/8 | ✓ | ✓ |
| 5 | HIER[baseline] {GBRPM} / {SLOPE} | hier | baseline | 6 | −923.70 | 1881.06 | 19.59 | 6/6 | ✓ | ✓ |
| 6 | FLAT {GBRPM} / {INTPM} | flat | none | 5 | −926.63 | 1881.30 | 19.83 | 5/5 | ✓ | ✓ |
| 8 | HIER {GBRPM} / {INTPM} | hier | none | 5 | −926.68 | 1881.40 | 19.93 | 5/5 | ✓ | ✓ |
| 14 | RE (canonico) | hier | both | 10 | −905.46 | 1867.01 | 5.53 | 9/10 | ✓ | ✗ (σᵤ p=0,44) |
| 15 | HIER {GBRPM} / {…+TRUCK_ROUTE} [mundlak] | hier | none | 9 | −908.58 | 1867.64 | 6.16 | 4/9 | ✓ | ✗ |

**Mejor modelo factible:** `RE_ELAST` con `BIC = 1861.48` (`lnL = −905.50`, `k = 9`), coherente con el objetivo analítico del contexto (la estructura con efecto aleatorio solo en la elasticidad tiende a minimizar BIC en estos datos). Nota: el modelo `RE` con efectos aleatorios en ambos niveles tiene el mejor `lnL` absoluto (−905.46) pero se descarta porque `σᵤ` no es significativo (`p = 0,44`) — exactamente el filtro que exige el objetivo.

### Buenas prácticas y advertencias metodológicas

1. **Data dredging / sesgo por selección múltiple.** Explorar decenas de especificaciones y elegir por el menor `BIC` infla el error de tipo I: los `p`-valores de la tabla final ya no son válidos sin ajuste por selección múltiple (el "modelo ganador" está sesgado hacia el azar de la muestra). `BIC` mitiga (penaliza `k`), pero no elimina el problema. Recomendación: tratar la tabla como *exploratoria*, validar la especificación elegida en una muestra aparte o con bootstrap, y reportar cuántas especificaciones se probaron.
2. **Convergencia numérica.** Los modelos con efectos aleatorios usan ML simulado con draws de Halton y multiarranque; el criterio de convergencia de `TEST_Mario.py` (cambio de `lnL` < 1e-6) se respeta, y se descarta cualquier candidata no convergente o con `k ≥ n`. Los draws Halton y la base de datos son fijos entre iteraciones, así que las diferencias de `lnL`/`BIC` son comparables.
3. **Coherencia física/de ingeniería de tránsito.** El filtro de significancia no comprueba signos. Un coeficiente significativo pero con signo contrario a la teoría (p. ej. elasticidad negativa del AADT o efecto positivo de pendiente en siniestralidad) debería rechazarse por criterio de ingeniería aunque sea estadísticamente significativo; se recomienda añadir esa revisión como paso posterior sobre la tabla factible.
4. **Efectos aleatorios en el borde.** `σ ≈ 0` se reporta como 0 con `p` no definido y cuenta como no significativo (evita tratar como estimado un parámetro no identificable). El contraste formal de componentes de varianza en el borde requeriría un LRT con mezcla chi-bar-square; aquí se usa la aproximación documentada de `z = σ/se_σ`.
5. **Comparabilidad de BIC.** `BIC` solo es comparable si `n` es idéntico. Por eso la preparación fija aplica la regla R1 sobre la unión de todos los campos candidatos una sola vez; ningún candidato vuelve a descartar registros.

---

El código está listo para ejecutarse tal cual y se puede ampliar (más variables en los pools, algoritmo Genético o Búsqueda Tabú como alternativas de vecindad, exportación a Excel/LaTeX) sin alterar `TEST_Mario.py`.
