# plots

Gráficos de la tesis a partir de los resultados de [`raw_results`](../raw_results/README.md).

- `thesis_data.py`: carga **todos** los experimentos en un único DataFrame y trae las funciones
  comunes (resúmenes con IC 95 %, colores, guardado de figuras). Las notebooks no leen JSON
  directamente: todo pasa por acá, así un cambio en la estructura de `raw_results` se arregla en
  un solo lugar.
- Una notebook por pregunta de la tesis. Las figuras se guardan en
  `figs/` con el prefijo de la pregunta (`P1_02_...pdf`) para usarlas con `\includegraphics`.
  - `P1_calidad_vs_recursos.ipynb`: P1, calidad vs. uso de recursos por modelo, método y tipo de tarea
    (AWQ/RTN con un backend por máquina, `BACKEND_P1`).
  - `P2_hardware_backends.ipynb`: P2, efecto de la plataforma (CUDA vs. ROCm) y del backend de AWQ/RTN:
    viabilidad, speedup contra el fp16 de la misma máquina, memoria, score y tiempo por backend.
- `archive/plots.ipynb`, `archive/plots_quantized.ipynb`: notebooks anteriores, que leen los JSON por su cuenta.
  No distinguen máquina ni backend: con la estructura actual de `raw_results` mezclan kernels
  (AWQ quedaría con k = 9 corridas de tres kernels distintos). Quedan como referencia; las reemplazan las de cada pregunta.

Requiere `pandas`, `numpy` y `matplotlib` (`scipy` opcional, para el t de Student con cualquier
nivel de confianza).

## Uso

```python
from thesis_data import *

df = load_results()          # lee raw_results/*/quantized/**/raw/*.json
check_coverage(df)           # avisa qué combinación tiene menos de 3 corridas o le falta una tarea

# filtrar lo que necesita el gráfico (pandas normal)
d = df[(df.model == "Llama-3.1-8B") & (df.metric == "decode_tok_per_s")]

# media e IC 95 % entre corridas
s = summarize_runs(d, by=["machine", "method", "backend"])

# graficar con matplotlib usando s["mean"] y s["ci_half"], y guardar
savefig(fig, "P2_02_decode_llama")   # → figs/P2_02_decode_llama.pdf y .png
```

`python plots/thesis_data.py` imprime la tabla de cobertura.

## El DataFrame

Una fila por número medido:

| columna | valores | de dónde sale |
|---|---|---|
| `machine` | `Atom`, `Gordito` | primera carpeta de `raw_results` |
| `gpu` | `AMD Radeon AI PRO R9700`, `NVIDIA A30` | `perf.device_name` |
| `platform` | `ROCm`, `CUDA` | `perf.backend` (`rocm 7.2…`, `cuda 12.9`) |
| `stack` | `rocm 7.2.53211`, `cuda 12.9` | `perf.backend` |
| `model` | `Llama-3.1-8B`, `Qwen3-8B-Base` | nombre del JSON |
| `method` | `baseline`, `AWQ`, `bnb NF4`, `RTN` | nombre del JSON |
| `backend` | `fp16`, `bitsandbytes`, `torch_awq`, `exllama_v2`, `gemm_triton`, `gemm`, `marlin` | `linear_impl` (kernel usado de verdad) |
| `run` | `0`, `1`, `2` | `results_quantized`, `-run1`, `-run2` |
| `kind` | `score`, `task`, `perf` | ver abajo |
| `task` | `boolq`, `wic`, `openbookqa`, `sqac`; `perf` | |
| `metric`, `value` | | |
| `stderr`, `n` | solo en `score` | stderr de lm-eval, cantidad de ejemplos |
| `file` | ruta del JSON | para rastrear de dónde salió un número |

| `kind` | qué es | ejemplos de `metric` |
|---|---|---|
| `score` | calidad en una tarea | `acc`, `f1`, `precision`, `recall`, `exact_match` |
| `task` | recursos de una tarea | `total_time_s`, `peak_mem_device_gb`, `peak_mem_alloc_gb`, `load_mem_gb` |
| `perf` | micro-benchmark (batch 1) | `prefill_tok_per_s`, `decode_tok_per_s`, `ttft_ms`, `perf_peak_mem_device_gb` |

Al cargar se verifica que la carpeta de backend de cada JSON coincida con su `linear_impl` y que
no haya dos archivos para la misma (máquina, modelo, método, backend, corrida); si no, falla.

## Funciones

| función | para qué |
|---|---|
| `load_results(results_dir, experiment, tasks)` | carga todo; `tasks=None` no filtra tareas |
| `check_coverage(df)` / `coverage(df)` | corridas por combinación y por tarea |
| `select_backends(df, BACKEND_P1)` | deja baseline/NF4 y un solo backend de AWQ/RTN por máquina (P1) |
| `main_scores(df)` | solo las métricas de calidad que se grafican (`acc`; `f1`, `precision`, `recall` en sqac) |
| `summarize_runs(df, by)` | **rendimiento, tiempos, memoria**: media e IC 95 % con t de Student entre corridas |
| `summarize_scores(df, by)` | **calidad**: valor e IC 95 % = 1.96 · stderr de lm-eval; falla si falta algún stderr |
| `style_ax`, `bottom_legend`, `savefig` | estilo común y guardado en `figs/` |

Constantes que se pueden cambiar arriba del archivo: `TASKS`, `BACKEND_P1`
(`{"Atom": "exllama_v2", "Gordito": "marlin"}`: el más rápido en decode de cada máquina),
`SCORE_METRIC`, `METHOD_COLORS`, `BACKEND_COLORS`.

### Por qué hay dos funciones de resumen

- **Rendimiento** cambia entre corridas (ruido de la GPU), así que el IC sale de la variación de
  las k corridas: media ± t₀.₉₇₅,ₖ₋₁ · s/√k.
- **Calidad** casi no cambia entre corridas (evaluación greedy), así que lo que importa es el
  tamaño del benchmark: valor ± 1.96 · SE. Tanto el valor como el SE son los que guardó lm-eval
  en el JSON (`value` y `stderr`), promediados entre corridas; no se recalcula nada a partir de
  las preguntas. Si a alguna fila le falta el `stderr`, `summarize_scores` falla y lista cuáles. `summarize_scores` igual devuelve `run_std`, el desvío
  entre corridas: es 0 con kernels deterministas (fp16, NF4, `torch_awq`) y del orden de 0.001 con
  `exllama_v2` y `marlin`, que no son bit a bit reproducibles. Es mucho menor que el IC.

`by=` dice qué se separa en grupos; el resto se promedia entre corridas. Si un grupo queda con
más de un valor por corrida (por ejemplo, AWQ con varios backends sin poner `backend` en `by`),
las dos funciones fallan a propósito, para no mezclar kernels en una misma media.
