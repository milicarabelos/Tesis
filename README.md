# Tesis

Código para evaluar LLMs abiertos (Llama, Qwen, etc.) en GPU, comparando calidad en
benchmarks, velocidad de inferencia y uso de memoria, con y sin cuantización
(bitsandbytes NF4/INT8, RTN, AWQ), en NVIDIA (CUDA) y AMD (ROCm).

## Estructura

| Carpeta | Contenido |
|---|---|
| [`benchmarks/`](benchmarks/README.md) | `run_eval.py`: evalúa modelos con `lm-evaluation-harness` (un subproceso por modelo) y genera un Excel con métricas, tiempos, memoria y tok/s. `run_quantized.sh` lo corre sobre los checkpoints cuantizados. `tasks/` tiene tareas propias (SQAC). |
| [`test_methods/`](test_methods/README.md) | Cuantización de modelos (RTN, AWQ) y comparación de métodos y kernels: memoria, velocidad y backend usado. |
| [`plots/`](plots/README.md) | `thesis_data.py`: carga todos los resultados de `raw_results` en un DataFrame (máquina, modelo, método, backend, corrida) con resúmenes e IC 95 %; notebooks de gráficos por pregunta de la tesis. |
| [`raw_results/`](raw_results/README.md) | Submódulo con los `raw/*.json`, Excel y logs de cada corrida, por máquina (Atom, Gordito), modelo, corrida y backend de AWQ. Su README explica cómo agregar corridas nuevas. |
| `archive/` | Scripts de experimentos anteriores. Se conservan como referencia. |

## Flujo típico

1. Cuantizar: `python test_methods/quantize_awq.py --model <modelo>`
2. Evaluar en benchmarks: `benchmarks/run_eval.py` o `benchmarks/run_quantized.sh`
   (y `benchmarks/backend_results/run_backends.sh` para forzar cada kernel de AWQ/RTN)
3. Copiar los resultados a `raw_results` siguiendo su README y commitear en el submódulo
4. Graficar con las notebooks de `plots/` (usan `plots/thesis_data.py`)

Para clonar con los resultados: `git clone --recurse-submodules ...`, o en un clon existente
`git submodule update --init`.

El detalle de configuración, salidas y versiones está en el README de cada carpeta.
