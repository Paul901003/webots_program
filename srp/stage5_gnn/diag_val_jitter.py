#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_val_jitter.py — 診斷驗證損失逐 epoch 劇烈跳動的來源（使用者 2026-11-18 同意；只診斷，不產正式結果）。
設定：同 train_cv3.py A 組（model_v2、cosine lr 3e-4、seed 0、排除 2 場）的 fold 0，只跑 --epochs（預設 40）。
  訓練迴圈與切分直接呼叫 train_cv3 的同一套程式碼路徑（GroupKFold、rng(seed*1000+fi) 驗證抽樣、rng(seed+fi) 批次順序）——
  本檔只在每個 epoch 結束後多做量測，不改變訓練（量測用 copy 出來的模型，原模型與優化器不動）。
每個 epoch 量測：
  H1（少數邊主導）：驗證集逐邊 BCE；記總損失、前 10 條邊與前 1% 邊的損失佔比；並記每邊 logit（存 npz）。
  H2（BatchNorm 統計晃動）：複製模型，把所有 BatchNorm 的 running stats 重設、momentum=None（累積平均），
      用整個訓練集（train mode、no_grad、不交換 x/y）跑一遍重估統計值，再算驗證損失（precise BN）。
  H3（整體刻度改變）：驗證 logit 的平均與標準差。
輸出：srp/stage5_gnn/diag_val_jitter/<tag>/{per_epoch.csv, val_logits.npz, meta.json}（已存在 raise）。
用法：./diag_val_jitter.py --tag A_f0 [--epochs 40]
"""
import argparse
import copy
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train as TR                      # noqa: E402
from model_v2 import EdgeGNN            # noqa: E402

EXCL = {"nb6_scene0111", "nb6_scene0056"}


def val_pass(net, D, s_va, bs):
    lf = nn.BCEWithLogitsLoss(reduction="none"); L, Z = [], []
    with torch.no_grad():
        for b0 in range(0, len(s_va), bs):
            d = TR.collate([D[s] for s in s_va[b0:b0 + bs]], None); z = net(d)
            L.append(lf(z, d["y"]).cpu().numpy()); Z.append(z.cpu().numpy())
    return np.concatenate(L), np.concatenate(Z)


def precise_bn(net, D, s_tr, bs):
    m = copy.deepcopy(net)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.reset_running_stats(); mod.momentum = None
    m.train()
    with torch.no_grad():
        pend = []
        for b0 in range(0, len(s_tr), bs):
            pend += [D[s] for s in s_tr[b0:b0 + bs]]
            if sum(len(x["e_y"]) for x in pend) < 2:
                continue
            m(TR.collate(pend, None)); pend = []
    m.eval()
    return m


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--fold", type=int, default=0); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); bs = 16
    out = HERE / "diag_val_jitter" / a.tag
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    R = [r for r in csv.DictReader(open(TR.PAIRS)) if r["scene"] not in EXCL]
    key = [(r["scene"], int(r["gid_x"]), int(r["gid_y"])) for r in R]; y = np.array([int(r["y"]) for r in R])
    sc_arr = np.array([k[0] for k in key]); D = {s: TR.load_scene(s) for s in sorted(set(sc_arr))}
    tr, te = list(GroupKFold(5).split(np.zeros(len(key)), y, groups=sc_arr))[a.fold]
    s_tr = sorted(set(sc_arr[tr])); rv = np.random.default_rng(a.seed * 1000 + a.fold); nv = int(round(len(s_tr) * 0.1))
    pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
    s_va = [s_tr[i] for i in sorted(pick)]; s_tr = [s_tr[i] for i in range(len(s_tr)) if i not in pick]
    net = EdgeGNN(dim=128, layers=2).to(TR.DEV); opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TR.LR_T_MAX); lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(a.seed + a.fold); rows, ZZ = [], []; t0 = time.time()
    for ep in range(a.epochs):
        net.train(); order = rng.permutation(len(s_tr)); pend = []; tl = nb = 0
        for b0 in range(0, len(order), bs):
            pend += [D[s_tr[i]] for i in order[b0:b0 + bs]]
            if sum(len(x["e_y"]) for x in pend) < 2:
                continue
            d = TR.collate(pend, swap_rng=rng); pend = []
            opt.zero_grad(); L = lossf(net(d), d["y"]); L.backward(); opt.step(); tl += float(L); nb += 1
        net.eval()
        le, z = val_pass(net, D, s_va, bs); s = np.sort(le)[::-1]; n1 = max(1, int(round(len(le) * 0.01)))
        lp, _ = val_pass(precise_bn(net, D, s_tr, bs), D, s_va, bs)
        rows.append(dict(epoch=ep + 1, lr=opt.param_groups[0]["lr"], train_loss=tl / nb, val_loss=float(le.mean()),
                         top10_share=float(s[:10].sum() / le.sum()), top1pct_share=float(s[:n1].sum() / le.sum()),
                         val_loss_wo_top10=float(s[10:].sum() / len(le)), val_loss_preciseBN=float(lp.mean()),
                         logit_mean=float(z.mean()), logit_std=float(z.std())))
        ZZ.append(z); sch.step()
        print(f"ep{ep+1} val {rows[-1]['val_loss']:.4f} top10 {rows[-1]['top10_share']:.0%} 去top10 {rows[-1]['val_loss_wo_top10']:.4f} "
              f"preciseBN {rows[-1]['val_loss_preciseBN']:.4f}  {(time.time()-t0)/60:.1f}分", flush=True)
    out.mkdir(parents=True)
    with open(out / "per_epoch.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    yv = np.concatenate([D[s]["e_y"] for s in s_va])
    np.savez_compressed(out / "val_logits.npz", logits=np.stack(ZZ), y=yv)
    (out / "meta.json").write_text(json.dumps(dict(script="srp/stage5_gnn/diag_val_jitter.py", when=datetime.now().isoformat(timespec="seconds"),
                                                   args=vars(a), n_val_edges=int(len(yv)), n_val_neg=int((yv == 0).sum()), n_train_scenes=len(s_tr),
                                                   n_val_scenes=len(s_va), rule=__doc__), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
