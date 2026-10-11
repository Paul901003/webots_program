#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plot_g3_loss_axis.py — 回答兩件事:(1) 圖上第一點是不是「起始值」(2) log 軸改變了什麼。

★ 新檔(2026-10-11)。唯讀:量一次未訓練網路的驗證 loss + 重畫 G3 的 loss(線性 vs log 軸)。
  不訓練、不改任何既有檔、不產生 data/eval root、不碰測試場。

要量的那個數:**完全未訓練**的網路(torch.manual_seed(0) 初始化後,一步都沒走)在
  fold 0 的 374 個驗證場上的 BCE。這才是 epoch 0 的值;diag_sweep_gnn2.csv 的 epoch 1
  已經是**跑完第一個 epoch(3361 場、約 210 個 batch)之後**才量的,不是起點。
  ⚠ 用 net.eval():BatchNorm 吃「未訓練的 running stats(mean 0 / var 1)」,與所有其他
    驗證數字同一套協定。另外也印 net.train() 模式(吃 batch 統計)的值作對照。

資料來源:data/eval/gnn_edge_cache/<場>.npz、srp/stage2_instances/pair_feats_pooled.csv、
  srp/stage5_gnn/diag_sweep_gnn2.csv(G3 的 train_loss / val_loss)
輸出:srp/stage5_gnn/fig_g3_loss_axis.png
用法:./plot_g3_loss_axis.py
"""
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

H = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(H))
import model as M                                                      # noqa: E402
from train import load_scene, collate, CACHE, PAIRS                    # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

R = list(csv.DictReader(open(PAIRS)))
y = np.array([int(r["y"]) for r in R]); sc = np.array([r["scene"] for r in R])
tr, te = list(GroupKFold(n_splits=5).split(np.zeros(len(R)), y, groups=sc))[0]
s_tr = sorted(set(sc[tr])); rv = np.random.default_rng(0)
nv = max(1, int(round(len(s_tr) * 0.1)))
pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
s_va = [s_tr[i] for i in sorted(pick)]
D = {s: load_scene(s) for s in s_va}

M.NORM, M.DROPOUT = "bn", 0.0
torch.manual_seed(0)
net = M.EdgeGNN(dim=128, layers=2).to(DEV)
lf = nn.BCEWithLogitsLoss()


def val_loss(mode):
    getattr(net, mode)()
    with torch.no_grad():
        lv = n = 0.0
        for b0 in range(0, len(s_va), 16):
            d = collate([D[s] for s in s_va[b0:b0 + 16]], None)
            lv += float(lf(net(d), d["y"])) * len(d["y"]); n += len(d["y"])
    return lv / n


l_eval, l_train = val_loss("eval"), val_loss("train")
p = float(np.mean([y[i] for i in range(len(y)) if sc[i] in set(s_va)]))
Hp = -(p * np.log(p) + (1 - p) * np.log(1 - p))
print(f"驗證場 {len(s_va)};正類比例 p = {p:.4f}")
print(f"★ 未訓練網路(seed 0)的驗證 BCE:eval 模式 {l_eval:.4f} / train 模式 {l_train:.4f} nats/邊")
print(f"  參照:全猜 0.5 = ln2 = {np.log(2):.4f};全猜常數 p = H(p) = {Hp:.4f}")

G = sorted((int(r["epoch"]), float(r["train_loss"]), float(r["val_loss"]))
           for r in csv.DictReader(open(H / "diag_sweep_gnn2.csv")) if r["config"] == "G3")
if len(G) != 100:
    raise SystemExit(f"[FAIL] G3 有 {len(G)} 個 epoch,應為 100")
a = np.array(G); ep, trl, vll = a[:, 0], a[:, 1], a[:, 2]
print(f"  G3 epoch 1 的 train {trl[0]:.4f} / val {vll[0]:.4f}"
      f"(已跑完 3361 場,不是起點)")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
for k, (scale, ttl) in enumerate([("linear", "線性軸(一般畫法)"), ("log", "log 軸(上一張用的)")]):
    ax[k].plot([0, *ep], [l_eval, *trl], lw=1.3, color="tab:blue", label="訓練 BCE")
    ax[k].plot([0, *ep], [l_eval, *vll], lw=1.3, ls="--", color="tab:red", label="驗證 BCE")
    ax[k].plot(0, l_eval, "ko", ms=7, label=f"epoch 0 未訓練 = {l_eval:.4f}(實測)")
    ax[k].axhline(np.log(2), color="gray", ls="-.", lw=1, label=f"全猜 0.5 = ln2 = {np.log(2):.4f}")
    ax[k].axhline(Hp, color="olive", ls=":", lw=1.2, label=f"全猜常數 p={p:.3f} → H(p) = {Hp:.4f}")
    i = int(vll.argmin())
    ax[k].plot(ep[i], vll[i], "k*", ms=12, label=f"驗證最低 {vll[i]:.4f} @ep{int(ep[i])}")
    ax[k].set_yscale(scale); ax[k].set_xlabel("epoch")
    ax[k].set_ylabel("BCE(nats / 每條邊)"); ax[k].set_title(f"G3  {ttl}")
    ax[k].grid(alpha=.25, which="both")
ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(H / "fig_g3_loss_axis.png", dpi=140)
print(f"[存檔] {H/'fig_g3_loss_axis.png'}")
