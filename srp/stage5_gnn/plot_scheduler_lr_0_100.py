#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""Plot the actual five-fold GNN scheduler learning rates over epochs 0..60.

The scheduler experiment was actually run for 60 epochs.  Cosine and constant
are deterministic; the ``decay`` (ReduceLROnPlateau) trajectory is driven by
each fold's validation BCE, so its individual fold trajectories are preserved.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "cosine": ROOT / "loss_curve_cosine.csv",
    "constant": ROOT / "loss_curve_const.csv",
    "decay (ReduceLROnPlateau)": ROOT / "loss_curve_plateau.csv",
}
COLORS = ["#3374b8", "#e58606", "#2a9d62"]


def load_folds(path):
    folds = {}
    for row in csv.DictReader(path.open()):
        fold = int(row["fold"])
        # The CSV logs the rate used by each completed epoch; epoch 0 used the
        # same initial rate as epoch 1.
        folds.setdefault(fold, [(0, float(row["lr"]))]).append(
            (int(row["epoch"]), float(row["lr"]))
        )
    return {fold: np.asarray(rows, dtype=float) for fold, rows in folds.items()}


fig, ax = plt.subplots(figsize=(10.5, 5.4))
epoch = np.arange(61)
for (label, source), color in zip(SOURCES.items(), COLORS):
    folds = load_folds(source)
    values = []
    for fold, arr in folds.items():
        if len(arr) != 61 or arr[-1, 0] != 60:
            raise SystemExit(f"{source.name}, fold {fold}: expected epochs 0..60")
        rates = arr[:, 1]
        values.append(rates)
        if label.startswith("decay"):
            ax.plot(epoch, rates, color=color, alpha=0.28, lw=1.1,
                    drawstyle="steps-post", label=f"decay fold {fold}")
    aggregate = np.median(np.asarray(values), axis=0)
    ax.plot(epoch, aggregate, color=color, lw=2.8,
            drawstyle=("steps-post" if label.startswith("decay") else "default"),
            label=("decay median (5 folds)" if label.startswith("decay") else label))

ax.set(xlim=(0, 60), xlabel="epoch", ylabel="learning rate (log scale)",
       title="GNN learning-rate schedules (actual 5-fold runs, epochs 0–60)")
ax.set_yscale("log")
ax.grid(alpha=0.25, which="both")
ax.legend(ncol=2, fontsize=9)
ax.text(0.99, 0.02,
        "initial LR = 1e-3; cosine: T_max=100\n"
        "decay: factor=0.5, patience=10; light lines = individual folds",
        ha="right", va="bottom", transform=ax.transAxes, fontsize=8.5,
        bbox=dict(boxstyle="round", fc="white", ec="0.75", alpha=0.92))
fig.tight_layout()
out = ROOT / "gnn_lr_schedules_cosine_const_decay_epoch0_60_log.png"
fig.savefig(out, dpi=180)
print(out)
