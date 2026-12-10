"""Carga de resultados de la tesis desde raw_results en un único DataFrame "largo".

Uso típico desde una notebook en plots/:

    from thesis_data import *

    df = load_results()                                   # todo raw_results/*/quantized
    check_coverage(df)                                    # qué hay y qué falta
    p1 = select_backends(df, BACKEND_P1)                  # una versión de AWQ/RTN por máquina
    acc = summarize_scores(p1, by=["machine", "model", "method"])
    perf = summarize_runs(p1[p1.metric == "decode_tok_per_s"], by=["machine", "model", "method"])
    ...
    savefig(fig, "P1_02_accuracy_llama")

Una fila por número medido. Columnas:

    machine   Atom | Gordito                     (primera carpeta debajo de raw_results)
    gpu       NVIDIA A30 | AMD Radeon AI PRO R9700   (perf.device_name)
    platform  CUDA | ROCm                         (de perf.backend: "cuda 12.9", "rocm 7.2...")
    stack     "cuda 12.9", "rocm 7.2.53211"       (versión completa)
    model     Llama-3.1-8B | Qwen3-8B-Base
    method    baseline | AWQ | RTN | bnb NF4
    backend   fp16 | bitsandbytes | torch_awq | exllama_v2 | gemm_triton | marlin | ...
              (kernel que se usó de verdad, sacado de linear_impl del JSON)
    run       0, 1, 2                             (results_quantized, -run1, -run2)
    kind      score     métricas de calidad de una tarea (acc, f1, precision, ...)
              task      recursos de una tarea (total_time_s, peak_mem_device_gb, ...)
              perf      micro-benchmark de rendimiento (prefill, decode, ttft, memoria)
    task      boolq | wic | openbookqa | sqac | ... ; "perf" para kind == "perf"
    metric    nombre de la métrica
    value     valor
    stderr    stderr de lm-eval (solo kind == "score"; NaN si no hay)
    n         cantidad de ejemplos de la tarea (solo kind == "score")
    file      ruta del JSON relativa a raw_results

Correr `python thesis_data.py` imprime la cobertura.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ============================== CONFIGURACIÓN ==============================

RESULTS_DIR = "raw_results"
EXPERIMENT = "quantized"                      # subcarpeta de cada máquina que se lee
TASKS = ["boolq", "wic", "openbookqa", "sqac"]

# Backend de AWQ/RTN que representa a cada máquina en la P1: el más rápido en decode.
BACKEND_P1 = {"Atom": "exllama_v2", "Gordito": "marlin"}

# Métrica(s) de calidad de cada tarea; el resto usa "acc".
SCORE_METRIC = {"sqac": [ "precision", "recall"]}

METHOD_ORDER = ["baseline", "AWQ", "bnb NF4", "RTN"]
METHOD_COLORS = {"baseline": "#2a78d6", "AWQ": "#eb6834", "bnb NF4": "#eda100", "RTN": "#1baf7a"}

BACKEND_ORDER = ["fp16", "bitsandbytes", "torch_awq", "gemm_triton", "exllama_v2", "marlin",
                 "gemm", "machete", "gemv", "gemv_fast"]
BACKEND_COLORS = {"fp16": "#2a78d6", "bitsandbytes": "#eda100", "torch_awq": "#7b7b7b",
                  "gemm_triton": "#8a63d2", "exllama_v2": "#e87ba4", "marlin": "#008300",
                  "gemm": "#b5651d", "machete": "#17becf", "gemv": "#bcbd22", "gemv_fast": "#9edae5"}
MACHINE_ORDER = ["Atom", "Gordito"]

# Última parte de perf.linear_impl -> nombre del backend (misma tabla que el README de raw_results)
LINEAR_IMPL_BACKEND = {
    "Linear": "fp16",
    "Linear4bit": "bitsandbytes",
    "AwqTorchLinear": "torch_awq",
    "AwqMarlinLinear": "marlin",
    "AwqGEMMTritonLinear": "gemm_triton",
    "AwqExllamaV2Linear": "exllama_v2",
    "AwqGEMMLinear": "gemm",
    "AwqMacheteLinear": "machete",
    "AwqGEMVLinear": "gemv",
    "AwqGEMVFastLinear": "gemv_fast",
}

PERF_KEYS = ["load_time_s", "ttft_ms", "prefill_tok_per_s", "decode_tok_per_s", "e2e_tok_per_s",
             "load_peak_mem_device_gb", "perf_peak_mem_alloc_gb", "perf_peak_mem_device_gb"]
TASK_KEYS = ["total_time_s", "time_per_sample_s", "load_mem_gb", "peak_mem_alloc_gb", "peak_mem_device_gb"]

SUFFIX_METHODS = {"awq": "AWQ", "rtn": "RTN", "gptq": "GPTQ", "nf4": "bnb NF4", "fp4": "bnb FP4",
                  "int8": "INT8", "int4": "INT4", "fp8": "FP8", "gguf": "GGUF", "hqq": "HQQ"}

Z95 = 1.96
FIGS_DIR = Path(__file__).resolve().parent / "figs"

# ================================ CARGA ====================================


def resolve_dir(d) -> Path:
    """Busca la carpeta relativa al cwd, a sus padres y a la carpeta de este archivo."""
    d = Path(d).expanduser()
    if d.is_absolute():
        return d
    here = Path(__file__).resolve().parent
    for base in [Path.cwd(), *Path.cwd().parents, here, *here.parents]:
        if (base / d).is_dir():
            return (base / d).resolve()
    raise FileNotFoundError(f"No encuentro la carpeta {d} desde {Path.cwd()} ni desde {here}")


def parse_name(path: Path) -> tuple[str, str]:
    """(modelo, método) a partir del nombre del JSON."""
    stem = path.stem
    m = re.match(r"pretrained_(.+?)_load_in_(4|8)bit", stem)
    if m:  # bitsandbytes: pretrained_<org>_<modelo>_load_in_4bit_True_..._quant_type_nf4_...
        model = m.group(1).split("_", 1)[-1]
        if m.group(2) == "8":
            return model, "bnb INT8"
        qt = re.search(r"quant_type_([A-Za-z0-9]+)", stem)
        return model, f"bnb {(qt.group(1) if qt else 'fp4').upper()}"
    name = stem.rsplit("_", 1)[-1]                 # ..._quantized_Llama-3.1-8B-awq -> Llama-3.1-8B-awq
    base, _, suffix = name.rpartition("-")
    if base and suffix.lower() in SUFFIX_METHODS:
        return base, SUFFIX_METHODS[suffix.lower()]
    return name, "baseline"


def parse_run(folder: str) -> int:
    """results_quantized -> 0, results_quantized-run2 -> 2."""
    m = re.search(r"-run(\d+)$", folder)
    return int(m.group(1)) if m else 0


def parse_platform(stack: str | None) -> str | None:
    if not stack:
        return None
    s = stack.lower()
    return "ROCm" if "rocm" in s or "hip" in s else "CUDA" if "cuda" in s else stack


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):   # "N/A", None
        return np.nan


def _backend(perf: dict, rows: list, path: Path, raw_root: Path) -> str:
    impl = perf.get("linear_impl") or next((r.get("linear_impl") for r in rows if r.get("linear_impl")), None)
    backend = LINEAR_IMPL_BACKEND.get(impl.rsplit(".", 1)[-1], impl.rsplit(".", 1)[-1]) if impl else None
    # carpeta <backend>/raw/ si existe (estructura de multiple_backends)
    parts = path.relative_to(raw_root).parts
    folder = parts[-3] if len(parts) >= 3 and not parts[-3].startswith("results") else None
    if backend is None:
        backend = folder or "?"
    if folder and folder != backend:
        raise ValueError(f"{path}: está en la carpeta '{folder}' pero linear_impl dice '{backend}'")
    if perf.get("awq_backend") and perf["awq_backend"] not in ("auto", backend):
        raise ValueError(f"{path}: awq_backend={perf['awq_backend']} pero linear_impl dice '{backend}'")
    return backend


def load_results(results_dir=RESULTS_DIR, experiment=EXPERIMENT, tasks=TASKS) -> pd.DataFrame:
    """Lee todos los <máquina>/<experiment>/**/raw/*.json y devuelve el DataFrame largo.

    tasks=None no filtra tareas.
    """
    raw_root = resolve_dir(results_dir)
    files = sorted(raw_root.glob(f"*/{experiment}/**/raw/*.json"))
    if not files:
        raise FileNotFoundError(f"No hay ningún */{experiment}/**/raw/*.json en {raw_root}")

    out, seen = [], {}
    for path in files:
        rel = path.relative_to(raw_root)
        machine = rel.parts[0]
        run_folder = next(p for p in reversed(rel.parts[:-2]) if p.startswith("results"))
        data = json.loads(path.read_text())
        perf = data.get("perf") or {}
        rows = data.get("rows", [])
        model, method = parse_name(path)
        stack = perf.get("backend")
        ident = {
            "machine": machine,
            "gpu": perf.get("device_name"),
            "platform": parse_platform(stack),
            "stack": stack,
            "model": model,
            "method": method,
            "backend": _backend(perf, rows, path, raw_root),
            "run": parse_run(run_folder),
        }
        key = tuple(ident[k] for k in ("machine", "model", "method", "backend", "run"))
        if key in seen:
            raise ValueError(f"Duplicado {key}:\n  {seen[key]}\n  {rel}")
        seen[key] = rel

        base = {**ident, "file": str(rel)}
        sample_len = {r["task"]: r["value"] for r in rows if r["metric"] == "sample_len"}
        task_done = set()
        for r in rows:
            task = r["task"]
            if tasks is not None and task not in tasks:
                continue
            if task not in task_done:            # recursos de la tarea: iguales en todas sus filas
                task_done.add(task)
                for k in TASK_KEYS:
                    if k in r:
                        out.append({**base, "kind": "task", "task": task, "metric": k,
                                    "value": _float(r[k]), "stderr": np.nan, "n": np.nan})
            if r["metric"] == "sample_len":
                continue
            n = r.get("n_samples") or sample_len.get(task)
            out.append({**base, "kind": "score", "task": task, "metric": r["metric"],
                        "value": _float(r["value"]), "stderr": _float(r.get("stderr")),
                        "n": float(n) if n else np.nan})
        for k in PERF_KEYS:
            if k in perf:
                out.append({**base, "kind": "perf", "task": "perf", "metric": k,
                            "value": _float(perf[k]), "stderr": np.nan, "n": np.nan})

    df = pd.DataFrame(out)
    methods = METHOD_ORDER + sorted(set(df["method"]) - set(METHOD_ORDER))
    backends = BACKEND_ORDER + sorted(set(df["backend"]) - set(BACKEND_ORDER))
    machines = MACHINE_ORDER + sorted(set(df["machine"]) - set(MACHINE_ORDER))
    df["method"] = pd.Categorical(df["method"], methods, ordered=True)
    df["backend"] = pd.Categorical(df["backend"], backends, ordered=True)
    df["machine"] = pd.Categorical(df["machine"], machines, ordered=True)
    df["run"] = df["run"].astype(int)
    return df


# ============================== SELECCIÓN ==================================


def select_backends(df: pd.DataFrame, per_machine: dict = BACKEND_P1) -> pd.DataFrame:
    """Deja baseline/NF4 y, para AWQ/RTN, solo el backend elegido para cada máquina."""
    kernel = df["method"].isin(["AWQ", "RTN"])
    chosen = df["machine"].astype(str).map(per_machine)
    keep = ~kernel | (df["backend"].astype(str) == chosen)
    missing = set(df.loc[kernel, "machine"].astype(str)) - set(per_machine)
    if missing:
        raise ValueError(f"Falta elegir backend para {sorted(missing)}")
    return df[keep]


def score_metrics(task: str) -> list[str]:
    m = SCORE_METRIC.get(task, "acc")
    return [m] if isinstance(m, str) else list(m)


def main_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Solo las métricas de calidad que se grafican (acc; f1/precision/recall en sqac)."""
    s = df[df["kind"] == "score"]
    return s[[m in score_metrics(t) for t, m in zip(s["task"], s["metric"])]]


# ============================== ESTADÍSTICA ================================

try:
    from scipy import stats

    def t_crit(dof, conf=0.95):
        return float(stats.t.ppf(0.5 + conf / 2, dof))
except ImportError:  # sin scipy: solo IC 95 %
    _T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}

    def t_crit(dof, conf=0.95):
        assert conf == 0.95, "sin scipy solo está soportado conf=0.95"
        return _T95.get(dof, 1.96)


def _check_one_per_run(df, by):
    dup = df.groupby(list(by) + ["task", "metric", "run"], observed=True).size()
    dup = dup[dup > 1]
    if len(dup):
        raise ValueError("Hay más de un valor por corrida en algún grupo (¿falta agrupar por "
                         f"backend o machine?):\n{dup.head(10)}")


def summarize_runs(df: pd.DataFrame, by=("machine", "model", "method", "backend")) -> pd.DataFrame:
    """Media e IC 95 % (t de Student) entre corridas. Para rendimiento, tiempos y memoria."""
    by = list(by)
    _check_one_per_run(df, by)
    g = df.groupby(by + ["task", "metric"], observed=True)["value"]
    out = g.agg(k="count", mean="mean", std="std", min="min", max="max").reset_index()
    out["ci_half"] = [t_crit(k - 1) * s / math.sqrt(k) if k > 1 else np.nan
                      for k, s in zip(out["k"], out["std"])]
    out["ci_low"] = out["mean"] - out["ci_half"]
    out["ci_high"] = out["mean"] + out["ci_half"]
    out["cv_%"] = 100 * out["std"] / out["mean"]
    return out


def summarize_scores(df: pd.DataFrame, by=("machine", "model", "method", "backend")) -> pd.DataFrame:
    """Calidad: valor medio entre corridas e IC 95 % = 1.96 · SE.

    SE = stderr de lm-eval, tal cual viene en el JSON (promedio entre corridas). No se recalcula:
    si a alguna fila le falta el stderr, falla y dice cuáles son.
    `run_std` muestra la variación entre corridas (0 con evaluación determinista).
    """
    by = list(by)
    s = df[df["kind"] == "score"]
    missing = s[s["stderr"].isna()]
    if len(missing):
        cols = ["machine", "model", "method", "backend", "run", "task", "metric", "file"]
        raise ValueError(f"{len(missing)} filas de calidad sin stderr de lm-eval (filtralas o "
                         f"re-evaluá esas tareas):\n{missing[cols].head(20).to_string(index=False)}")
    _check_one_per_run(s, by)
    g = s.groupby(by + ["task", "metric"], observed=True)
    out = g.agg(value=("value", "mean"), run_std=("value", "std"), stderr=("stderr", "mean"),
                n=("n", "max"), k=("run", "nunique")).reset_index()
    out["se"] = out["stderr"]
    out["ci_half"] = Z95 * out["se"]
    out["ci_low"] = out["value"] - out["ci_half"]
    out["ci_high"] = out["value"] + out["ci_half"]
    return out


# ============================== COBERTURA ==================================


def coverage(df: pd.DataFrame, tasks=TASKS) -> pd.DataFrame:
    """Corridas por (máquina, modelo, método, backend): total, con perf y con cada tarea."""
    keys = ["machine", "model", "method", "backend"]
    runs = df.groupby(keys, observed=True)["run"].nunique().rename("corridas")
    perf = df[df["kind"] == "perf"].groupby(keys, observed=True)["run"].nunique().rename("perf")
    sc = df[df["kind"] == "score"]
    per_task = sc.groupby(keys + ["task"], observed=True)["run"].nunique().unstack("task")
    cols = [t for t in (tasks or sorted(per_task.columns)) if t in per_task.columns]
    out = pd.concat([runs, perf, per_task[cols]], axis=1).fillna(0).astype(int)
    return out.reset_index()


def check_coverage(df: pd.DataFrame, expected_runs=3, tasks=TASKS) -> pd.DataFrame:
    """Imprime los huecos (menos de `expected_runs` corridas) y devuelve la tabla de cobertura."""
    cov = coverage(df, tasks)
    cols = [c for c in cov.columns if c not in ("machine", "model", "method", "backend")]
    gaps = cov[(cov[cols] < expected_runs).any(axis=1)]
    if gaps.empty:
        print(f"Cobertura completa: todo tiene {expected_runs} corridas con perf y todas las tareas.")
    else:
        print(f"Combinaciones con menos de {expected_runs} corridas en algo:")
        print(gaps.to_string(index=False))
    return cov


# =============================== GRÁFICOS ==================================


def style_ax(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, alpha=0.3)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def bottom_legend(ax, n, title="Método", y=-0.1):
    ax.legend(title=title, loc="upper center", bbox_to_anchor=(0.5, y), ncol=max(n, 1), frameon=False)


def grouped_bars(ax, data, group_col, groups, series_col, series, colors, value_col="mean",
                 err_col="ci_half", fmt="{:.2f}", log=False, ylim=None, labels=True):
    """Barras agrupadas: un grupo por valor de `group_col` (eje x), una barra por `series`.

    La barra de error es `err_col` (IC 95 %). Nunca baja de 0; en escala log, de 0.95·valor.
    """
    x = np.arange(len(groups))
    series = [s for s in series if s in set(data[series_col].astype(str))]
    width = 0.8 / max(len(series), 1)
    top = ylim[1] if ylim else np.nanmax((data[value_col] + data[err_col].fillna(0)).astype(float))
    for i, s in enumerate(series):
        sub = data[data[series_col].astype(str) == s].set_index(group_col).reindex(groups)
        vals = sub[value_col].astype(float).values
        errs = np.nan_to_num(sub[err_col].astype(float).values)
        lower = np.minimum(errs, vals * 0.95) if log else np.minimum(errs, np.nan_to_num(vals))
        xx = x + (i - (len(series) - 1) / 2) * width
        ax.bar(xx, vals, width * 0.92, label=s, color=colors[s])
        ax.errorbar(xx, vals, yerr=[lower, errs], fmt="none", ecolor="#333333", elinewidth=1.2, capsize=3)
        if labels:
            for xi, v, e in zip(xx, vals, errs):
                if not np.isnan(v):
                    y_txt = (v + e) * 1.08 if log else v + e + top * 0.01
                    ax.text(xi, y_txt, fmt.format(v), ha="center", va="bottom", fontsize=7, color="#333333")
    if log:
        ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    if ylim:
        ax.set_ylim(*ylim)
    style_ax(ax)
    return series


def savefig(fig, name: str, formats=("pdf", "png"), dpi=200):
    """Guarda en plots/figs/<name>.<fmt>. Usar el prefijo de la pregunta: P1_..., P2_..."""
    FIGS_DIR.mkdir(exist_ok=True)
    for fmt in formats:
        fig.savefig(FIGS_DIR / f"{name}.{fmt}", dpi=dpi, bbox_inches="tight")


__all__ = [
    "RESULTS_DIR", "EXPERIMENT", "TASKS", "BACKEND_P1", "SCORE_METRIC", "METHOD_ORDER", "METHOD_COLORS",
    "BACKEND_ORDER", "BACKEND_COLORS", "MACHINE_ORDER", "PERF_KEYS", "TASK_KEYS", "Z95", "FIGS_DIR",
    "load_results", "select_backends", "score_metrics", "main_scores", "t_crit",
    "summarize_runs", "summarize_scores", "coverage", "check_coverage",
    "style_ax", "bottom_legend", "grouped_bars", "savefig",
]


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    df = load_results()
    print(f"{len(df)} filas de {df['file'].nunique()} archivos\n")
    cov = check_coverage(df)
    print()
    print(cov.to_string(index=False))
