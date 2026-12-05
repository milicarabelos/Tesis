#!/usr/bin/env bash
# Evalúa los adapters QLoRA de finetune/adapters con run_eval.py, junto con su baseline
# (el mismo modelo en NF4 sin adapter). Todo en bf16, el compute dtype con el que se entrenó.
# Cada adapter (y el baseline) se evalúa en una corrida separada:
#   ${OUTPUT_DIR}_finetuned-<tarea>-s<seed>/resultados_finetuned-<tarea>-s<seed>.xlsx   (ej. finetuned-boolq-s0)
#   ${OUTPUT_DIR}_finetuned-baseline/...
# y el log de cada corrida en <esa carpeta>/logs/<fecha>.log (nunca se pisa).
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

[[ -n "${ADAPTERS// /}" || "$BASELINE" == 1 ]] || { echo "no hay adapters en $ADIR para $NAME" >&2; exit 1; }

# tareas entrenadas + MMLU para medir olvido; SQAC no se entrena (agregarla a mano si se quiere medir su olvido)
export BENCHMARKS="${BENCHMARKS:-boolq wic openbookqa mmlu}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/benchmarks/results}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export NUM_FEWSHOT="${NUM_FEWSHOT:-0}"
export APPLY_CHAT_TEMPLATE="${APPLY_CHAT_TEMPLATE:-0}"
# bf16: igual que el entrenamiento (run_quantized.sh usa fp16 por los kernels AWQ)
export DTYPE="${DTYPE:-bfloat16}"
export HF_DEACTIVATE_ASYNC_LOAD="${HF_DEACTIVATE_ASYNC_LOAD:-1}"

# corre run_eval.py con un solo modelo en ${OUTPUT_DIR}_<exp>, log con fecha en <carpeta>/logs/
run_one() {
  local exp="$1" model="$2"
  local logdir="${OUTPUT_DIR}_${exp}/logs"
  mkdir -p "$logdir"
  local log="$logdir/$(date +%Y%m%d_%H%M%S).log"
  echo "===== $exp $(date) -> $log ====="
  MODELS="$model" OUTPUT_DIR="$OUTPUT_DIR" python "$ROOT/benchmarks/run_eval.py" --exp "$exp" 2>&1 | tee "$log" \
    || echo "[ERROR] $exp falló (ver $log)" >&2
}

[[ "$BASELINE" == 1 ]] && run_one finetuned-baseline "$NF4"
# peft va primero: run_eval.py usa la entrada como label y la recorta a 150 caracteres
for a in $ADAPTERS; do
  task="$(basename "$a")"; task="${task#"$NAME"-}"   # Llama-3.1-8B-boolq-s0 -> boolq-s0
  run_one "finetuned-$task" "peft=$a,$NF4"
done
echo "===== FIN $(date) ====="
