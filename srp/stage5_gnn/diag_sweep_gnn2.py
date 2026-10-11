#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_sweep_gnn2.py — GNN 超參篩選掃描【第二版,12 組 × fold 0 × 100 epoch】。

★ 新檔(2026-10-11)。唯讀:不產生任何 data/eval root、**完全不碰測試集**。
  不覆蓋 diag_sweep_gnn.py(第一版,6 組 × 30 epoch),那份與 diag_sweep_gnn.csv 成對保留。

與第一版的三個差異(為什麼要重跑):
  1. **100 epoch**。第一版 30 epoch 在 fold 0 上 spike 次數幾乎全是 0,
     而原本觀察到的 spike(cosine 13 / plateau 18 / const 24 次)是在 60 epoch × 5 fold 上數的
     → 30 epoch 的 fold 0 看不到那個現象,掃描本身必須跑到 100 epoch 才可能重現。
  2. **餘弦退火長度固定 LR_T_MAX=100**(從 train.py import,同一個常數)。
     第一版是 T_max=a.epochs → 那次內部一致(所有設定共用同一個 a.epochs),但描述的是
     「cosine 在 ep30 歸零」那條軌跡,與正式訓練(100 epoch)不是同一條。
  3. 多了兩個軸:**dim=64**(模型容量,convs 佔 95.2% 參數,2.29M → 0.60M 實測)
     與 **sched=const / plateau**(第一版只有 cosine)。

12 組 = 6 格子 + 6 單因子。baseline(G1)= 正式訓練目前的設定:
  lr 1e-3 / batch 16 場 / cosine(T_max 100)/ dim 128 / BatchNorm / 無 dropout / 無 gradclip
  格子(lr × batch 已知耦合,不能各自 OFAT):lr ∈ {1e-3, 3e-4, 1e-4} × batch ∈ {16, 64}
  單因子(從 G1 各動一軸):const / plateau / LayerNorm / dropout 0.1 / gradclip 1.0 / dim 64

切分:GroupKFold(5, groups=scene) 的 fold 0,再用 rng(seed*1000+0)=rng(0) 按場景抽 10% 當驗證
  → 訓練 3361 場 / 驗證 374 場,**與 train.py 的 fold 0 一字不差**(同一個 rng 式子)。
  測試場從頭到尾沒有載入任何一次。

判讀(事前定,只看驗證):① 最低驗證 loss(主)② 該點 train/val 比(越小 = 訓練集被記得越死)
  ③ spike 次數(定義沿用第一版:val_loss[t] > 2 × val_loss[t-1])④ 該點驗證 AUC
  ⑤ 該點負類 recall@0.5(負類 = 不同物體;= 1 − 誤併率)
  ⚠ 只跑 fold 0 → 只用來篩掉明顯壞的,**不定案**;選定設定後要用全 5 fold 確認。

輸出:diag_sweep_gnn2.csv(逐 epoch)、diag_sweep_gnn2.png、RESULT_diag_sweep_gnn2.md(總表)
用法:./diag_sweep_gnn2.py [--epochs 100] [--only G1,O6]
"""
import argparse
import csv
import time
from datetime import datetime
from pathlib import Path

# ★ 必須在 import torch 之前:cuBLAS 在 CUDA 初始化時讀這個變數,之後設沒用。
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold

H = Path(__file__).resolve().parent
REPO = H.parents[1]
import sys
sys.path.insert(0, str(H))
import model as M                                                        # noqa: E402
from train import load_scene, collate, CACHE, PAIRS, LR_T_MAX            # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ★ 確定性【預設開啟】(SRP_DET=0 可關)。實測:關掉時同一設定(同 seed)重跑兩次,
#   ep5 的驗證 loss 可以是 0.2804 vs 0.1563(1.8 倍)—— 那會讓設定之間的比較變成在比雜訊。
#   開啟後兩次逐位元相同(實測 3 epoch 逐欄一致)。warn_only=True:遇到沒有確定性實作的
#   運算只警告不中斷(否則 index_reduce 之類會直接 raise)。
DETERMINISTIC = os.environ.get("SRP_DET", "1") == "1"
if DETERMINISTIC:
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# (代號, 說明, 覆寫) —— 覆寫沒列到的鍵一律取 baseline 值
BASE = dict(lr=1e-3, batch=16, sched="cosine", dim=128, norm="bn", dropout=0.0, clip=0.0)
CFGS = [
    ("G1", "baseline lr1e-3 b16",      dict()),
    ("G2", "lr1e-3 b64",               dict(batch=64)),
    ("G3", "lr3e-4 b16",               dict(lr=3e-4)),
    ("G4", "lr3e-4 b64",               dict(lr=3e-4, batch=64)),
    ("G5", "lr1e-4 b16",               dict(lr=1e-4)),
    ("G6", "lr1e-4 b64",               dict(lr=1e-4, batch=64)),
    ("O1", "sched=const",              dict(sched="const")),
    ("O2", "sched=plateau",            dict(sched="plateau")),
    ("O3", "LayerNorm",                dict(norm="ln")),
    ("O4", "dropout=0.1",              dict(dropout=0.1)),
    ("O5", "gradclip=1.0",             dict(clip=1.0)),
    ("O6", "dim=64",                   dict(dim=64)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--only", default="", help="只跑這些代號(逗號分隔),預設全跑")
    ap.add_argument("--seed", type=int, default=0,
                    help="只影響【權重初始化 + 每 epoch 的場景順序 + x/y 交換】;"
                         "訓練/驗證/測試的切分固定用 rng(0),不受此旗標影響")
    ap.add_argument("--out", default="diag_sweep_gnn2",
                    help="輸出檔名前綴(csv/png/RESULT md 共用)")
    a = ap.parse_args()
    if a.epochs > LR_T_MAX:
        raise SystemExit(f"[FAIL] --epochs {a.epochs} > LR_T_MAX {LR_T_MAX}:餘弦會爬回去")
    want = set(a.only.split(",")) if a.only else None

    R = list(csv.DictReader(open(PAIRS)))
    key = [(r["scene"], int(r["gid_x"]), int(r["gid_y"])) for r in R]
    y_all = np.array([int(r["y"]) for r in R]); sc = np.array([k[0] for k in key])
    scenes = sorted(set(sc))
    for s in scenes:
        if not (CACHE / f"{s}.npz").is_file():
            raise SystemExit(f"[FAIL] 缺快取 {s}.npz —— 先跑 build_edge_dataset.py")
    D = {s: load_scene(s) for s in scenes}
    print(f"母體 {len(R)} 對 / {len(scenes)} 場  正 {int(y_all.sum())} 負 {int((1-y_all).sum())}",
          flush=True)

    tr, te = list(GroupKFold(n_splits=5).split(np.zeros(len(key)), y_all, groups=sc))[0]
    s_tr = sorted(set(sc[tr]))
    # ★ 切分用的 rng 固定 0,**不吃 --seed** —— 換 seed 時訓練/驗證場必須完全一樣,
    #   否則比的是「不同資料」而不是「不同初始化」。= train.py 的 rng(seed*1000+fi) 在 seed 0/fold 0。
    rv = np.random.default_rng(0)
    nv = max(1, int(round(len(s_tr) * 0.1)))
    pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
    s_va = [s_tr[i] for i in sorted(pick)]
    s_tr2 = [s_tr[i] for i in range(len(s_tr)) if i not in pick]
    if set(s_va) & set(s_tr2) or set(s_va) & set(sc[te]) or set(s_tr2) & set(sc[te]):
        raise SystemExit("[FAIL] 訓練/驗證/測試場有交集")
    print(f"fold 0:訓練 {len(s_tr2)} 場 / 驗證 {len(s_va)} 場 "
          f"(測試 {len(set(sc[te]))} 場,本腳本不使用)  裝置 {DEV}  LR_T_MAX {LR_T_MAX}", flush=True)

    rows, summ = [], []
    hdr = ("| 代號 | 設定 | 最低驗證 loss | @ep | 該點訓練 loss | train/val 比 | "
           "spike(>2倍) | 該點驗證 AUC | 該點負類 recall@0.5 | 參數量 M | 耗時 |")
    print("\n" + hdr); print("|---" * 11 + "|")
    for cid, desc, ov in CFGS:
        if want and cid not in want:
            continue
        cfg = {**BASE, **ov}
        M.NORM = cfg["norm"]; M.DROPOUT = cfg["dropout"]
        bs, lr, clip = cfg["batch"], cfg["lr"], cfg["clip"]
        torch.manual_seed(a.seed)
        net = M.EdgeGNN(dim=cfg["dim"], layers=2).to(DEV)
        npar = sum(p.numel() for p in net.parameters()) / 1e6
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        if cfg["sched"] == "cosine":
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=LR_T_MAX)
        elif cfg["sched"] == "plateau":
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                             patience=10)
        else:
            sch = None
        lf = nn.BCEWithLogitsLoss(); rng = np.random.default_rng(a.seed)
        t0 = time.time(); cur = []
        for ep in range(a.epochs):
            net.train(); order = rng.permutation(len(s_tr2)); tl = nb = 0; pend = []
            for b0 in range(0, len(order), bs):
                # batch 必須有 >=2 條邊(head 的 BatchNorm1d 吃 (1,d) 會 raise)→ 累積,不丟資料
                pend += [D[s_tr2[i]] for i in order[b0:b0 + bs]]
                if sum(len(d_["e_y"]) for d_ in pend) < 2:
                    continue
                d = collate(pend, swap_rng=rng); pend = []
                opt.zero_grad(); out = net(d); L = lf(out, d["y"]); L.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
                opt.step(); tl += float(L); nb += 1
            lr_now = opt.param_groups[0]["lr"]
            net.eval()
            with torch.no_grad():
                lv = n2 = 0.0; pv = []; yv = []
                for b0 in range(0, len(s_va), bs):
                    d = collate([D[s] for s in s_va[b0:b0 + bs]], None)
                    o_ = net(d); lv += float(lf(o_, d["y"])) * len(d["y"]); n2 += len(d["y"])
                    pv.append(torch.sigmoid(o_).cpu().numpy()); yv.append(d["y"].cpu().numpy())
                vl = lv / n2
                yv = np.concatenate(yv); pv = np.concatenate(pv)
                va = roc_auc_score(yv, pv)
                vr0 = recall_score(yv, (pv > 0.5).astype(int), pos_label=0, zero_division=0)
            if cfg["sched"] == "plateau":
                sch.step(vl)
            elif sch is not None:
                sch.step()
            cur.append((ep + 1, tl / nb, vl, va, vr0, lr_now))
            rows.append((cid, desc, ep + 1, tl / nb, vl, va, vr0, lr_now))
        c = np.array(cur); i = int(c[:, 2].argmin())
        sp = int(sum(1 for j in range(1, len(c)) if c[j, 2] > 2 * c[j - 1, 2]))
        line = (f"| {cid} | {desc} | **{c[i,2]:.4f}** | {int(c[i,0])} | {c[i,1]:.4f} | "
                f"{c[i,1]/c[i,2]:.2f} | **{sp}** | {c[i,3]:.4f} | {c[i,4]:.4f} | "
                f"{npar:.2f} | {time.time()-t0:.0f}s |")
        print(line, flush=True); summ.append(line)

    cp = H / f"{a.out}.csv"
    with open(cp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["config", "desc", "epoch", "train_loss", "val_loss", "val_auc",
                    "val_neg_recall@0.5", "lr"])
        for r_ in rows:
            w.writerow([r_[0], r_[1], r_[2], f"{r_[3]:.6f}", f"{r_[4]:.6f}",
                        f"{r_[5]:.6f}", f"{r_[6]:.6f}", f"{r_[7]:.3e}"])
    print(f"\n[存檔] {cp}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
    ids = [r[0] for r in rows]
    uniq = [c for c, _d, _o in CFGS if c in set(ids)]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    cmap = plt.get_cmap("tab20")
    for n_, cid in enumerate(uniq):
        m = [j for j, r_ in enumerate(rows) if r_[0] == cid]
        e = [rows[j][2] for j in m]
        ax[0].plot(e, [rows[j][3] for j in m], lw=1, color=cmap(n_), label=cid)
        ax[1].plot(e, [rows[j][4] for j in m], lw=1, color=cmap(n_), label=cid)
        ax[2].plot(e, [rows[j][5] for j in m], lw=1, color=cmap(n_), label=cid)
    for k, t in enumerate(["train loss", "val loss", "val AUC"]):
        ax[k].set_xlabel("epoch"); ax[k].set_title(t)
        if k < 2:
            ax[k].set_yscale("log")
    ax[0].legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(H / f"{a.out}.png", dpi=130)
    print(f"[存檔] {H / (a.out + '.png')}")

    md = [f"# {a.out} — GNN 超參篩選(fold 0,{a.epochs} epoch,seed {a.seed})", "",
          f"產生:{datetime.now().isoformat(timespec='seconds')}  腳本:`srp/stage5_gnn/diag_sweep_gnn2.py`",
          f"快取:`{CACHE.relative_to(REPO)}`  邊清單:`{PAIRS.relative_to(REPO)}`", "",
          f"母體 {len(R)} 對 / {len(scenes)} 場(正 {int(y_all.sum())} / 負 {int((1-y_all).sum())});",
          f"fold 0 訓練 {len(s_tr2)} 場、驗證 {len(s_va)} 場;**測試場完全未使用**。",
          f"LR_T_MAX = {LR_T_MAX}(餘弦退火長度,常數)。裝置 {DEV}。"
          f" seed = {a.seed}(只影響初始化與批次順序,切分固定 rng(0))。"
          f" 確定性演算法 = {DETERMINISTIC}。", "",
          "baseline(G1)= " + "、".join(f"{k} {v}" for k, v in BASE.items()), "",
          "欄位定義:**最低驗證 loss** = 該設定 100 個 epoch 裡驗證 BCE 的最小值(分母 = 驗證場的全部邊);",
          "**@ep** = 取到最小值的 epoch;**該點訓練 loss** = 同一個 epoch 的訓練 BCE;",
          "**train/val 比** = 該點訓練 loss ÷ 驗證 loss(**越小 = 訓練集被記得越死**);",
          "**spike** = 整條曲線中 val_loss[t] > 2×val_loss[t−1] 的次數(定義沿用第一版);",
          "**負類 recall@0.5** = 驗證集上 y=0(不同物體)被判為「不合併」的比例 = 1 − 誤併率。", "",
          hdr, "|---" * 11 + "|"] + summ + [
          "", "⚠ 只有 fold 0 → 用來篩掉明顯壞的設定,不定案;選定後需全 5 fold 確認。",
          "⚠ 選 checkpoint 的準則只有驗證 loss;AUC 與負類 recall 只是記錄欄位。"]
    (H / f"RESULT_{a.out}.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[存檔] {H / ('RESULT_' + a.out + '.md')}")


if __name__ == "__main__":
    main()
