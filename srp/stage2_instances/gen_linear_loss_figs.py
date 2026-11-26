#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""Render the five model loss curves on a linear BCE axis, including x=0.

This is intentionally a separate artifact from gen_loss_figs.py: it never
overwrites the recorded curves or their log-scale figure.

Recorded points:
  * GNN: epochs 1..60 from stage5_gnn/loss_curve_*.csv.
  * GBM: trees 25..1500 (one point per 25 trees) from gbm_curve*.csv.

Recomputed initial points (not present in those CSV files):
  * GNN epoch 0: the untrained, seeded model is evaluated in eval() mode on
    each fold's train and validation scenes.  It is not trained here.
  * GBM tree 0: the constant initial predictor, i.e. the positive-class
    prevalence of that fold's training rows, is evaluated on train/validation.

The GNN train value at epoch 0 is an evaluation loss.  The recorded GNN train
values for epochs >=1 are mean losses observed while training batches, so the
two have slightly different measurement protocols; the validation curve is
directly comparable throughout.
"""

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
G5 = HERE.parents[0] / "stage5_gnn"
sys.path.insert(0, str(G5))
import model as M  # noqa: E402
from train import PAIRS, collate, load_scene  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
FOLDS = 5
SEED = 0
VAL_FRAC = 0.1
BATCH_SCENES = 16


def rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def gnn_splits():
    r = rows(PAIRS)
    y = np.array([int(x["y"]) for x in r])
    scene = np.array([x["scene"] for x in r])
    outer = GroupKFold(n_splits=FOLDS).split(np.zeros(len(r)), y, groups=scene)
    splits = []
    for fi, (tr, _te) in enumerate(outer):
        train_scenes = sorted(set(scene[tr]))
        rng = np.random.default_rng(SEED * 1000 + fi)
        n_val = max(1, int(round(len(train_scenes) * VAL_FRAC)))
        selected = set(rng.choice(len(train_scenes), n_val, replace=False).tolist())
        val_scenes = [train_scenes[i] for i in sorted(selected)]
        fit_scenes = [s for i, s in enumerate(train_scenes) if i not in selected]
        splits.append((fit_scenes, val_scenes))
    return splits


def gnn_eval_loss(net, scenes, loss_fn):
    """Evaluate an untrained model without retaining the full scene cache."""
    net.eval()
    total = count = 0
    with torch.no_grad():
        for start in range(0, len(scenes), BATCH_SCENES):
            batch = collate([load_scene(s) for s in scenes[start:start + BATCH_SCENES]], None)
            batch = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in batch.items()}
            total += float(loss_fn(net(batch), batch["y"])) * len(batch["y"])
            count += len(batch["y"])
    return total / count


def gnn_initial_losses():
    # The three scheduler runs all used this model configuration and seed.  The
    # single seed is consumed once per fold in train.py, so construct folds in
    # the same order rather than reseeding inside this loop.
    M.NORM, M.DROPOUT = "bn", 0.0
    torch.manual_seed(SEED)
    loss_fn = nn.BCEWithLogitsLoss()
    out = {}
    for fi, (fit_scenes, val_scenes) in enumerate(gnn_splits()):
        net = M.EdgeGNN(dim=128, layers=2).to(DEV)
        out[fi] = (gnn_eval_loss(net, fit_scenes, loss_fn),
                   gnn_eval_loss(net, val_scenes, loss_fn))
        del net
        if DEV == "cuda":
            torch.cuda.empty_cache()
    return out


def gbm_initial_losses(feats_name):
    r = rows(HERE / feats_name)
    y = np.array([int(x["y"]) for x in r])
    scene = np.array([x["scene"] for x in r])
    outer = GroupKFold(n_splits=FOLDS).split(np.zeros(len(r)), y, groups=scene)
    out = {}
    for fi, (tr, _te) in enumerate(outer):
        train_scenes = sorted(set(scene[tr]))
        rng = np.random.default_rng(SEED * 1000 + fi)
        n_val = max(1, int(round(len(train_scenes) * VAL_FRAC)))
        selected = set(rng.choice(len(train_scenes), n_val, replace=False).tolist())
        val_scenes = {train_scenes[i] for i in selected}
        fit_scenes = set(train_scenes) - val_scenes
        m_fit = np.isin(scene, list(fit_scenes))
        m_val = np.isin(scene, list(val_scenes))
        prior = float(y[m_fit].mean())
        out[fi] = (log_loss(y[m_fit], np.full(m_fit.sum(), prior)),
                   log_loss(y[m_val], np.full(m_val.sum(), prior)))
    return out


MODELS = [
    ("GBM 11 features", HERE / "gbm_curve.csv", "n_trees", "pair_feats_pooled.csv", "tree 0 = train prior"),
    ("GBM 19 features", HERE / "gbm_curve19.csv", "n_trees", "pair_feats_pooled19.csv", "tree 0 = train prior"),
    ("GNN cosine", G5 / "loss_curve_cosine.csv", "epoch", None, "epoch 0 = untrained eval"),
    ("GNN plateau", G5 / "loss_curve_plateau.csv", "epoch", None, "epoch 0 = untrained eval"),
    ("GNN constant LR", G5 / "loss_curve_const.csv", "epoch", None, "epoch 0 = untrained eval"),
]


def main():
    print("Recomputing untrained GNN epoch-0 losses from the edge cache…", flush=True)
    gnn_zero = gnn_initial_losses()
    print("GNN epoch-0 (train eval, val eval):", gnn_zero, flush=True)

    all_curves = []
    for name, path, x_key, feats, zero_note in MODELS:
        zero = gnn_zero if feats is None else gbm_initial_losses(feats)
        observed = rows(path)
        for fi in range(FOLDS):
            tr0, va0 = zero[fi]
            all_curves.append(dict(model=name, fold=fi, x=0, train_loss=tr0,
                                   val_loss=va0, point_source="recomputed_initial"))
            for r in observed:
                if int(r["fold"]) == fi:
                    all_curves.append(dict(model=name, fold=fi, x=int(r[x_key]),
                                           train_loss=float(r["train_loss"]),
                                           val_loss=float(r["val_loss"]),
                                           point_source="recorded"))

    out_csv = HERE / "loss_curves_linear_with_initial.csv"
    with open(out_csv, "w", newline="") as fh:
        fields = ["model", "fold", "x", "train_loss", "val_loss", "point_source"]
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(all_curves)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ai, (name, _path, x_key, _feats, zero_note) in enumerate(MODELS):
        ax = axes.flat[ai]
        for fi in range(FOLDS):
            c = sorted((r for r in all_curves if r["model"] == name and r["fold"] == fi),
                       key=lambda r: r["x"])
            x = [r["x"] for r in c]
            ax.plot(x, [r["train_loss"] for r in c], color=f"C{fi}", lw=1.1)
            ax.plot(x, [r["val_loss"] for r in c], color=f"C{fi}", lw=1.1, ls="--")
            ax.scatter([0], [c[0]["val_loss"]], color=f"C{fi}", s=18, zorder=3)
        ax.set_xlabel(x_key)
        ax.set_ylabel("BCE loss (linear scale)")
        ax.set_ylim(bottom=0)
        ax.set_title(f"{name}\nsolid=train; dashed=validation; {zero_note}", fontsize=10)
        ax.grid(alpha=.25)

    axes.flat[5].axis("off")
    axes.flat[5].text(
        0.02, 0.98,
        "All curves use a linear y-axis.\n\n"
        "Recorded data:\n"
        "  GNN: epoch 1..60\n"
        "  GBM: trees 25..1500, step 25\n\n"
        "Added x=0 points:\n"
        "  GNN: untrained seeded model, eval() loss\n"
        "  GBM: train-label-prior baseline\n\n"
        "No training or original CSV was changed.\n"
        "GNN epoch-0 train loss is evaluation-mode\n"
        "loss; later train losses are in-training batch means.",
        va="top", fontsize=10, family="monospace",
    )
    fig.tight_layout()
    out_png = HERE / "loss_figs_linear_with_initial.png"
    fig.savefig(out_png, dpi=150)
    print(f"[saved] {out_csv}\n[saved] {out_png}")


if __name__ == "__main__":
    main()
