"""Grafica train loss y eval_loss (dev) de cada adapter a partir de su train_meta.json.

    python finetune/plot_loss.py                       # todos los adapters de finetune/adapters
    python finetune/plot_loss.py adapters/Llama-3.1-8B-boolq-s0

Guarda loss.png dentro de la carpeta de cada adapter.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ADIR = Path(__file__).resolve().parent / "adapters"


def plot(d: Path):
    meta = json.loads((d / "train_meta.json").read_text())
    tr, ev = meta["loss_history"], meta["eval_history"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([h["step"] for h in tr], [h["loss"] for h in tr], lw=1, alpha=0.7, label="train (cada 10 steps)")
    ax.plot([h["step"] for h in ev], [h["eval_loss"] for h in ev], "o-", label="dev (eval_loss)")
    if ev:
        best = min(ev, key=lambda h: h["eval_loss"])
        ax.scatter([best["step"]], [best["eval_loss"]], s=120, facecolors="none", edgecolors="red",
                   label=f"elegido: step {best['step']}")
    for h in ev:  # fin de cada época
        ax.axvline(h["step"], color="gray", ls=":", lw=0.8)
    ax.set(xlabel="step", ylabel="loss (solo target)", title=d.name)
    ax.legend()
    fig.tight_layout()
    fig.savefig(d / "loss.png", dpi=120)
    plt.close(fig)
    print(d / "loss.png")


if __name__ == "__main__":
    dirs = [Path(p) for p in sys.argv[1:]] or sorted(p.parent for p in ADIR.glob("*/train_meta.json"))
    if not dirs:
        sys.exit(f"no hay train_meta.json en {ADIR}")
    for d in dirs:
        plot(d)
