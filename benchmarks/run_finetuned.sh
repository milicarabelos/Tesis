#!/usr/bin/env bash
# Evalúa los adapters QLoRA de finetune/adapters con run_eval.py, junto con su baseline
# (el mismo modelo en NF4 sin adapter). Todo en bf16, el compute dtype con el que se entrenó.
# Resultados en ${OUTPUT_DIR}_finetuned/resultados_finetuned.xlsx
#
# uso: run_finetuned.sh [--model ID] [--baseline 0|1]
#   ADAPTERS="ruta1 ruta2" para elegir adapters puntuales (default: todos los del modelo)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ADIR="$ROOT/finetune/adapters"

BASE_MODEL="${BASE_MODEL:-meta-llama/Llama-3.1-8B}"
BASELINE=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) BASE_MODEL="$2"; shift 2 ;;
    --baseline) BASELINE="$2"; shift 2 ;;
    *) echo "argumento desconocido: $1" >&2; exit 1 ;;
  esac
done

NAME="${BASE_MODEL%/}"; NAME="${NAME##*/}"
# misma config NF4 que train_qlora.py; el compute dtype sale de DTYPE
NF4="pretrained=$BASE_MODEL,load_in_4bit=True,bnb_4bit_quant_type=nf4,bnb_4bit_use_double_quant=True"

if [[ -z "${ADAPTERS:-}" ]]; then
  shopt -s nullglob
  ADAPTERS=""
  for d in "$ADIR/$NAME"-*; do [[ -f "$d/adapter_model.safetensors" ]] && ADAPTERS+=" $d"; done
  shopt -u nullglob
fi

# peft va primero: run_eval.py usa la entrada como label y la recorta a 150 caracteres
DEFAULT_MODELS=""
[[ "$BASELINE" == 1 ]] && DEFAULT_MODELS="$NF4"
for a in $ADAPTERS; do DEFAULT_MODELS+=" peft=$a,$NF4"; done
[[ -n "${DEFAULT_MODELS// /}" ]] || { echo "no hay adapters en $ADIR para $NAME" >&2; exit 1; }

export MODELS="${MODELS:-$DEFAULT_MODELS}"
# tareas entrenadas + MMLU para medir olvido; SQAC no se entrena (agregarla a mano si se quiere medir su olvido)
export BENCHMARKS="${BENCHMARKS:-boolq wic openbookqa mmlu}"
export OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/benchmarks/results}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
export APPLY_CHAT_TEMPLATE="${APPLY_CHAT_TEMPLATE:-0}"
# bf16: igual que el entrenamiento (run_quantized.sh usa fp16 por los kernels AWQ)
export DTYPE="${DTYPE:-bfloat16}"
export HF_DEACTIVATE_ASYNC_LOAD="${HF_DEACTIVATE_ASYNC_LOAD:-1}"

python "$ROOT/benchmarks/run_eval.py" --exp finetuned
