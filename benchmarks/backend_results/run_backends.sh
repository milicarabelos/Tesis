#!/usr/bin/env bash
# Re-evalúa SOLO los checkpoints AWQ y RTN forzando backends de gptqmodel (sin re-cuantizar).
# Misma config que raw_results/Atom/quantized: boolq wic openbookqa sqac, BS 8, 0-shot, float16.
# Una corrida por (modelo, backend). gemm_triton en env rocm72; exllama_v2 en env awqkern (~/awq_kernel_lab).
# Resultados en benchmarks/backend_results/<modelo>/results_quantized<backend>/
set -uo pipefail

ROOT="$HOME/tesis/Tesis"
QDIR="$ROOT/test_methods/quantized"
OUT="$ROOT/benchmarks/backend_results"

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
    wait_gpu_free
    (
      if [[ "$backend" == exllama_v2 ]]; then
        source "$HOME/awq_kernel_lab/env.sh"
      else
        source "$HOME/miniconda3/bin/activate" rocm72
      fi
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
  run_one llama Llama-3.1-8B  gemm_triton "quantized_gemmtriton$sfx"
  run_one llama Llama-3.1-8B  exllama_v2  "quantized_exllamav2$sfx"
  run_one qwen  Qwen3-8B-Base gemm_triton "quantized_gemmtriton$sfx"
  run_one qwen  Qwen3-8B-Base exllama_v2  "quantized_exllamav2$sfx"
done
echo "TODO TERMINADO $(date '+%F %T')"
