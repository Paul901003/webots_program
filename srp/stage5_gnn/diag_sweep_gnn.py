#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_sweep_gnn.py — GNN 的穩定性診斷掃描(只跑 fold 0,只看驗證)。

★ 新檔(2026-10-11)。唯讀,不產生任何 root、不碰測試集。

為什麼:現有 GNN 的驗證 loss 劇烈跳動(spike:驗證 loss 比前一 epoch 高 2 倍以上,
  cosine 13 次 / plateau 18 次 / const 24 次,跨 5 fold × 60 epoch)。
  已查證 spike 時驗證 AUC 只掉 0.007~0.013 → 不是排序能力崩了;但【為什麼模型會被甩成這樣】
  沒有驗證過。本檔掃幾個嫌疑。

嫌疑(都是我設的,都沒驗證過):
  1 BatchNorm + batch 大小劇烈浮動:模型有 6 層 BatchNorm1d,而 batch=16 場時
    一個 batch 的邊數在 73~127 之間浮動(54% 變異,實測) → batch 統計一直變,
    推論時又改用 running statistics。
  2 batch 太小:平均 99 條邊 / batch,一個 epoch 只有 210 個 batch → 梯度雜訊大。
  3 學習率 1e-3 偏高:spike 次數與學習率衰減程度完全反序(const 24 > plateau 18 > cosine 13)。

切分:fold 0,內層 rng(0) 按場景抽 10% → 訓練 3361 場 / 驗證 374 場,與 train.py 完全相同。
  ⚠ 只跑 fold 0 → 結論可能不適用其他 fold,選定設定後要用全 5 fold 確認。
判讀(事前定,只看驗證):① 最低驗證 loss ② 該點 train/val 比 ③ spike 次數(越少越平滑)
輸出:diag_sweep_gnn.csv(config, epoch, train_loss, val_loss, val_auc)
用法:./diag_sweep_gnn.py [--epochs 30]
"""
import argparse
import csv
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

H = Path(__file__).resolve().parent
REPO = H.parents[1]
import sys
sys.path.insert(0, str(H))
import model as M
from train import load_scene, collate, CACHE, PAIRS                      # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
CFGS = [("A baseline", dict()),
        ("B LayerNorm", dict(norm="ln")),
        ("C batch=64", dict(batch=64)),
        ("D lr=3e-4", dict(lr=3e-4)),
        ("E dropout=0.1", dict(dropout=0.1)),
        ("F gradclip=1.0", dict(clip=1.0))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    R = list(csv.DictReader(open(PAIRS)))
    key = [(r["scene"], int(r["gid_x"]), int(r["gid_y"])) for r in R]
    y_all = np.array([int(r["y"]) for r in R]); sc = np.array([k[0] for k in key])
    scenes = sorted(set(sc))
    D = {s: load_scene(s) for s in scenes}
    tr, te = list(GroupKFold(n_splits=5).split(np.zeros(len(key)), y_all, groups=sc))[0]
    s_tr = sorted(set(sc[tr]))
    rv = np.random.default_rng(0)
    nv = max(1, int(round(len(s_tr) * 0.1)))
    pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
    s_va = [s_tr[i] for i in sorted(pick)]
    s_tr2 = [s_tr[i] for i in range(len(s_tr)) if i not in pick]
    print(f"fold 0:訓練 {len(s_tr2)} 場 / 驗證 {len(s_va)} 場  裝置 {DEV}", flush=True)

    rows = []
    print(f"\n| 設定 | 最低驗證 loss | @ep | 該點訓練 loss | train/val 比 | "
          f"spike 次數 | 最終驗證 AUC | 耗時 |")
    print("|---|---|---|---|---|---|---|---|")
    for nm, ov in CFGS:
        M.NORM = ov.get("norm", "bn"); M.DROPOUT = ov.get("dropout", 0.0)
        bs = ov.get("batch", 16); lr = ov.get("lr", 1e-3); clip = ov.get("clip", 0.0)
        torch.manual_seed(0)
        net = M.EdgeGNN(dim=128, layers=2).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
        lf = nn.BCEWithLogitsLoss(); rng = np.random.default_rng(0)
        t0 = time.time(); cur = []
        for ep in range(a.epochs):
            net.train(); order = rng.permutation(len(s_tr2)); tl = nb = 0; pend = []
            for b0 in range(0, len(order), bs):
                pend += [D[s_tr2[i]] for i in order[b0:b0 + bs]]
                if sum(len(d_["e_y"]) for d_ in pend) < 2:
                    continue
                d = collate(pend, swap_rng=rng); pend = []
                opt.zero_grad(); out = net(d); L = lf(out, d["y"]); L.backward()
                if clip:
                    torch.nn.utils.clip_grad_norm_(net.parameters(), clip)
                opt.step(); tl += float(L); nb += 1
            sch.step()
            net.eval()
            with torch.no_grad():
                lv = n2 = 0.0; pv = []; yv = []
                for b0 in range(0, len(s_va), bs):
                    d = collate([D[s] for s in s_va[b0:b0 + bs]], None)
                    o_ = net(d); lv += float(lf(o_, d["y"])) * len(d["y"]); n2 += len(d["y"])
                    pv.append(torch.sigmoid(o_).cpu().numpy()); yv.append(d["y"].cpu().numpy())
                vl = lv / n2
                va = roc_auc_score(np.concatenate(yv), np.concatenate(pv))
            cur.append((ep + 1, tl / nb, vl, va)); rows.append((nm, ep + 1, tl / nb, vl, va))
        c = np.array(cur); i = int(c[:, 2].argmin())
        sp = int(sum(1 for j in range(1, len(c)) if c[j, 2] > 2 * c[j - 1, 2]))
        print(f"| {nm} | **{c[i,2]:.4f}** | {int(c[i,0])} | {c[i,1]:.4f} | "
              f"{c[i,2]/c[i,1]:.1f} 倍 | **{sp}** | {c[-1,3]:.4f} | {time.time()-t0:.0f}s |",
              flush=True)
    with open(H / "diag_sweep_gnn.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["config", "epoch", "train_loss", "val_loss", "val_auc"])
        for r_ in rows:
            w.writerow([r_[0], r_[1], f"{r_[2]:.6f}", f"{r_[3]:.6f}", f"{r_[4]:.6f}"])
    print(f"\n[存檔] {H/'diag_sweep_gnn.csv'}")


if __name__ == "__main__":
    main()
