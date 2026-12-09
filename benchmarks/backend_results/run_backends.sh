#!/usr/bin/env bash
# Re-evalúa SOLO los checkpoints AWQ y RTN forzando backends de gptqmodel (sin re-cuantizar).
# Misma config que raw_results/<máquina>/quantized: boolq wic openbookqa sqac, BS 8, 0-shot, float16.
# Una corrida por (modelo, backend). La máquina se detecta por hostname:
#   atom               -> gemm_triton (env rocm72), exllama_v2 (env awqkern, ~/awq_kernel_lab)
#   jupyter-mcarabelos -> exllama_v2, gemm (env benchmarks; marlin ya está, lo elige auto)
# Resultados en benchmarks/backend_results/<modelo>/results_quantized<backend>/
set -uo pipefail

ROOT="$HOME/tesis/Tesis"
QDIR="$ROOT/test_methods/quantized"
OUT="$ROOT/benchmarks/backend_results"

case "$(hostname)" in
  atom) HOST=atom; BACKENDS=(gemm_triton exllama_v2) ;;
  jupyter-mcarabelos) HOST=gordito; BACKENDS=(exllama_v2 gemm) ;;
  *) echo "hostname desconocido: $(hostname)" >&2; exit 1 ;;
esac

activate_env() {  # backend
  if [[ $HOST == gordito ]]; then
    source "$HOME/miniconda3/bin/activate" benchmarks
  elif [[ "$1" == exllama_v2 ]]; then
    source "$HOME/awq_kernel_lab/env.sh"
  else
    source "$HOME/miniconda3/bin/activate" rocm72
  fi
}

wait_gpu_free() {
  while amd-smi process --json | grep -q '"pid"'; do
    echo "[$(date '+%F %T')] GPU ocupada:"; amd-smi process
    sleep 60
  done
  echo "[$(date '+%F %T')] GPU libre (amd-smi process sin procesos)"
}

run_one() {  # modelo_dir backend exp
  local short="$1" name="$2" backend="$3" exp="$4"
  local log="$OUT/$short/run_${exp}.log"
  mkdir -p "$OUT/$short"
  {
    echo "===== $name | $backend | --exp $exp | $(date '+%F %T') ====="
    [[ $HOST == atom ]] && wait_gpu_free
    (
      activate_env "$backend"
      echo "python: $(which python) | CONDA_DEFAULT_ENV=$CONDA_DEFAULT_ENV"
      export MODELS="$QDIR/$name-awq,awq_backend=$backend $QDIR/$name-rtn,awq_backend=$backend"
      export BENCHMARKS="boolq wic openbookqa sqac"
      export OUTPUT_DIR="$OUT/$short/results"
      export BATCH_SIZE=8 NUM_FEWSHOT=0 APPLY_CHAT_TEMPLATE=0 DTYPE=float16
      export HF_DEACTIVATE_ASYNC_LOAD=1
      python "$ROOT/benchmarks/run_eval.py" --exp "$exp"
    )
    echo "===== fin $name | $backend | rc=$? | $(date '+%F %T') ====="
  } 2>&1 | tee "$log"
}

# uso: run_backends.sh [SUFIJO ...]   ej: run_backends.sh -run1 -run2  (sin args: corrida base)
SUFFIXES=("$@"); [[ ${#SUFFIXES[@]} -eq 0 ]] && SUFFIXES=("")
for sfx in "${SUFFIXES[@]}"; do
  for m in "llama Llama-3.1-8B" "qwen Qwen3-8B-Base"; do
    for b in "${BACKENDS[@]}"; do
      run_one $m "$b" "quantized_${b//_/}$sfx"
    done
  done
done
echo "TODO TERMINADO $(date '+%F %T')"
