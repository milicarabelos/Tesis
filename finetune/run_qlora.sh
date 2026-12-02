#!/usr/bin/env bash
# Entrena un adapter QLoRA por cada modelo x tarea x seed (un proceso por corrida).
# Si el adapter ya existe se saltea, así que se puede re-lanzar para retomar.
#
#   MODELS="meta-llama/Llama-3.1-8B" TASKS="boolq" SEEDS="0" bash finetune/run_qlora.sh
#   EXTRA="--limit 64 --max-steps 5" bash finetune/run_qlora.sh     # smoke test
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS="${MODELS:-meta-llama/Llama-3.1-8B Qwen/Qwen3-8B-Base}"
# alcance de la tesis (decisión de la directora, por tiempo): sin SQAC y una sola seed
TASKS="${TASKS:-boolq wic openbookqa}"
SEEDS="${SEEDS:-0}"
EXTRA="${EXTRA:-}"
export HF_DEACTIVATE_ASYNC_LOAD="${HF_DEACTIVATE_ASYNC_LOAD:-1}"
export PYTHONUNBUFFERED=1

fail=0
for m in $MODELS; do
  for t in $TASKS; do
    for s in $SEEDS; do
      echo "=== $m :: $t :: seed $s"
      # shellcheck disable=SC2086
      python "$ROOT/finetune/train_qlora.py" --model "$m" --task "$t" --seed "$s" $EXTRA \
        || { echo "[ERROR] $m $t s$s"; fail=1; }
    done
  done
done
exit $fail
