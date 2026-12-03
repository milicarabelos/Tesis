#!/usr/bin/env python
"""Entrena un adapter QLoRA (NF4 + LoRA) para UNA tarea de lm-eval y lo guarda en disco.

Una corrida = 1 modelo x 1 tarea x 1 seed. El adapter queda en
finetune/adapters/<modelo>-<tarea>-s<seed>/ y se evalúa después con
benchmarks/run_finetuned.sh (run_eval.py con peft=<adapter>).

Los ejemplos de entrenamiento se arman con la misma Task de lm-eval que se usa para
evaluar (doc_to_text + target_delimiter + target), así el prompt es idéntico.

Uso:
  python finetune/train_qlora.py --model meta-llama/Llama-3.1-8B --task boolq --seed 0
  # smoke test
  python finetune/train_qlora.py --model meta-llama/Llama-3.1-8B --task boolq --limit 64 --max-steps 5
"""
import argparse
import json
import platform
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))
import run_eval as rev  # noqa: E402  (reusa TASKS_DIR y la medición de memoria)

DEV_SEED = 1234  # fija: todas las seeds de entrenamiento comparten el mismo dev
DEV_FRAC = 0.1


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--task", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", default=str(ROOT / "finetune" / "adapters"))
    # LoRA (QLoRA, Apéndice B.2)
    p.add_argument("--r", type=int, default=64)
    p.add_argument("--alpha", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--target-modules", default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj")
    # optimización (QLoRA, Apéndice B.2 y Tabla 9 para 7B/13B)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--scheduler", default="constant")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-grad-norm", type=float, default=0.3)
    p.add_argument("--adam-beta2", type=float, default=0.999)
    p.add_argument("--optim", default="adamw_torch")  # paged_* falla en gordito (HAMI vGPU)
    # duración y selección (adaptado a datasets chicos, ver README)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--dtype", default="bfloat16")
    # smoke tests
    p.add_argument("--limit", type=int, default=None, help="usa solo N docs de train")
    p.add_argument("--max-steps", type=int, default=-1)
    p.add_argument("--force", action="store_true", help="re-entrena aunque el adapter exista")
    return p.parse_args()


# ---------------------------------------------------------------- datos
def get_task(name):
    from lm_eval.tasks import TaskManager, get_task_dict

    tm = TaskManager(include_path=str(rev.TASKS_DIR))
    task = get_task_dict([name], tm)[name]
    if not task.has_training_docs():
        raise SystemExit(f"{name} no tiene partición de entrenamiento")
    return task


def to_pair(task, doc):
    """(contexto, continuación) exactamente como los arma lm-eval en zero-shot.
    Solo opción múltiple (BoolQ, WiC, OBQA): la continuación es la opción correcta."""
    if task.OUTPUT_TYPE != "multiple_choice":
        raise SystemExit(f"solo tareas de opción múltiple (esta es {task.OUTPUT_TYPE})")
    ctx = (task.config.description or "") + task.doc_to_text(doc)
    gold = task.doc_to_target(doc)
    tgt = task.doc_to_choice(doc)[gold] if isinstance(gold, int) else gold
    return ctx, f"{task.config.target_delimiter}{tgt}"


#ver al final 
def encode(tok, ctx, cont):
    """Igual que lm_eval.api.model.LM._encode_pair: los espacios finales del contexto
    pasan a la continuación, se tokeniza todo junto y se corta en len(contexto)."""
    n = len(ctx) - len(ctx.rstrip())
    if n:
        cont, ctx = ctx[-n:] + cont, ctx[:-n]
    whole = tok(ctx + cont)["input_ids"]
    n_ctx = len(tok(ctx)["input_ids"])
    return whole, n_ctx


def build_rows(task, tok, docs):
    """input_ids = contexto + target; labels = -100 en el contexto (la loss es solo sobre el target)."""
    rows = []
    for doc in docs:
        ids, n_ctx = encode(tok, *to_pair(task, doc))
        # labels = [-100] * n_ctx + ids[n_ctx:]  # solo la loss sobre el target
        # El modelo recibe todo input_ids, incluido el contexto. Pero la función de pérdida ignora las posiciones marcadas con -100
        rows.append({"input_ids": ids, "labels": [-100] * n_ctx + ids[n_ctx:]})
    return rows


class Collator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, batch):
        import torch

        n = max(len(b["input_ids"]) for b in batch)
        pad = lambda x, v: x + [v] * (n - len(x))  # noqa: E731
        return {
            "input_ids": torch.tensor([pad(b["input_ids"], self.pad_id) for b in batch]),
            "labels": torch.tensor([pad(b["labels"], -100) for b in batch]),
            "attention_mask": torch.tensor([pad([1] * len(b["input_ids"]), 0) for b in batch]),
        }


# ---------------------------------------------------------------- main
def main():
    a = parse_args()
    name = f"{a.model.rstrip('/').split('/')[-1]}-{a.task}-s{a.seed}"
    out = Path(a.output_dir) / name
    if (out / "adapter_model.safetensors").exists() and not a.force:
        print(f"[skip] {out} ya existe (usar --force para re-entrenar)")
        return

    rev.import_eval_deps()
    torch = rev.torch
    import datasets
    import peft
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainerCallback, TrainingArguments, set_seed)

    transformers.utils.logging.disable_progress_bar()
    set_seed(a.seed)
    rev.DEVICE_MEM = rev.DeviceMemMonitor()
    rev.DEVICE_MEM.start()

    # ---- datos ----
    task = get_task(a.task)
    docs = task.training_docs()  # datasets.Dataset
    if a.limit:
        docs = docs.select(range(min(a.limit, len(docs))))
    # dev = 10 % del train, nunca el validation/test que evalúa lm-eval
    split = docs.train_test_split(test_size=DEV_FRAC, seed=DEV_SEED)

    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    train_rows = build_rows(task, tok, split["train"])
    dev_rows = build_rows(task, tok, split["test"])
    max_len = max(len(r["input_ids"]) for r in train_rows + dev_rows)
    print(f"[data] {a.task}: train={len(train_rows)} dev={len(dev_rows)} max_len={max_len}", flush=True)
    ex = train_rows[0]
    n_ctx = ex["labels"].count(-100)
    print(f"[data] ejemplo:\n---contexto---\n{tok.decode(ex['input_ids'][:n_ctx])}\n"
          f"---target (con loss)---\n{tok.decode(ex['input_ids'][n_ctx:])!r}", flush=True)

    # ---- modelo ----
    dtype = getattr(torch, a.dtype)
    rev.reset_peak_mem()
    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        a.model,
        dtype=dtype,
        device_map={"": 0},
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype),
    )
    load_time = time.perf_counter() - t0
    load_mem = rev.mem_stats()
    # en vez de prepare_model_for_kbit_training (que pasa embeddings y lm_head a fp32, +4 GB):
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    lcfg = LoraConfig(r=a.r, lora_alpha=a.alpha, lora_dropout=a.dropout, bias="none",
                      task_type="CAUSAL_LM", target_modules=a.target_modules.split(","))
    # crea un peft_model que envuelve al modelo original, con los pesos de LoRA inicializados a 0
    model = get_peft_model(model, lcfg)
    trainable, total = model.get_nb_trainable_parameters()
    print(f"[lora] entrenables {trainable / 1e6:.1f}M de {total / 1e9:.2f}B ({100 * trainable / total:.2f}%)", flush=True)

    # ---- entrenamiento ----
    ckpt_dir = out.parent / f".{name}_ckpt"
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        seed=a.seed,
        num_train_epochs=a.epochs,
        max_steps=a.max_steps,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=a.batch_size,
        gradient_accumulation_steps=a.grad_accum,
        learning_rate=a.lr,
        lr_scheduler_type=a.scheduler,
        warmup_steps=0,
        weight_decay=0.0,
        adam_beta2=a.adam_beta2,
        max_grad_norm=a.max_grad_norm,
        optim=a.optim,
        bf16=dtype == torch.bfloat16,
        fp16=dtype == torch.float16,
        train_sampling_strategy="group_by_length",  # transformers>=5 (antes group_by_length=True)
        eval_strategy="steps" if a.max_steps > 0 else "epoch", # evaluar cada cierto número de pasos o al final de cada época
        save_strategy="steps" if a.max_steps > 0 else "epoch", # guardar checkpoint cada cierto número de pasos o al final de cada época
        eval_steps=a.max_steps if a.max_steps > 0 else None, 
        save_steps=a.max_steps if a.max_steps > 0 else None,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        logging_steps=10,
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,  # workers segfaultean en gordito (HAMI vGPU)
    )

    class Timer(TrainerCallback):
        epoch_times = []

        def on_epoch_begin(self, *_, **__):
            self.t = time.perf_counter()

        def on_epoch_end(self, *_, **__):
            self.epoch_times.append(time.perf_counter() - self.t)

    trainer = Trainer(
        model=model, args=args,
        train_dataset=datasets.Dataset.from_list(train_rows),
        eval_dataset=datasets.Dataset.from_list(dev_rows),
        data_collator=Collator(tok.pad_token_id),
        callbacks=[Timer()],
    )
    rev.reset_peak_mem()
    rev.sync()
    t0 = time.perf_counter()
    res = trainer.train()
    rev.sync()
    train_time = time.perf_counter() - t0
    train_mem = rev.mem_stats()
    rev.DEVICE_MEM.stop()

    # ---- guardar ----
    out.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(out)  # solo el adapter (A y B)

    epochs_done = res.metrics.get("epoch", a.epochs)
    tokens = sum(len(r["input_ids"]) for r in train_rows) * epochs_done
    hist = trainer.state.log_history
    meta = {
        "model": a.model, "task": a.task, "seed": a.seed,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_eval_loss": trainer.state.best_metric,
        "config": {k: v for k, v in vars(a).items() if k not in ("output_dir", "force")},
        "quant": {"type": "nf4", "double_quant": True, "compute_dtype": a.dtype},
        "data": {
            "n_train_docs_total": len(docs), "n_train": len(train_rows), "n_dev": len(dev_rows),
            "dev_frac": DEV_FRAC, "dev_seed": DEV_SEED, "max_len": max_len,
        },
        "trainable_params": trainable, "total_params": total,
        "load_time_s": load_time, **{f"load_{k}": v for k, v in load_mem.items()},
        "train_time_s": train_time, "epoch_times_s": Timer.epoch_times, "epochs": epochs_done,
        "steps": trainer.state.global_step,
        "train_tok_per_s": tokens / train_time,
        **{f"train_{k}": v for k, v in train_mem.items()},
        "train_loss": res.training_loss,
        "eval_history": [h for h in hist if "eval_loss" in h],
        "loss_history": [h for h in hist if "loss" in h],
        "env": {
            "backend": f"rocm {torch.version.hip}" if torch.version.hip else f"cuda {torch.version.cuda}",
            "gpu": torch.cuda.get_device_name(0), "host": platform.node(),
            "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
            "bitsandbytes": __import__("bitsandbytes").__version__, "lm_eval": rev.lm_eval.__version__,
        },
    }
    (out / "train_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    shutil.rmtree(ckpt_dir, ignore_errors=True)
    print(f"[done] {out}  train={train_time / 60:.1f}min  best_eval_loss={trainer.state.best_metric}  "
          f"peak_alloc={train_mem.get('peak_mem_alloc_gb', 0):.1f}GB", flush=True)


if __name__ == "__main__":
    main()
