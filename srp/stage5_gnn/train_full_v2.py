#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""train_full_v2.py — train_full.py 原樣複製，只把模型換成 model_v2.EdgeGNN（修正邊特徵配對錯位；使用者 2026-11-17 確認）。
差別只有：import model → model_v2；meta 的 script＝train_full_v2.py、加 model 欄；參考 5-fold 改讀 train_meta_<--ref-tag>.json。
以下為 train_full.py 原說明：
train_full.py — GNN 全資料重訓：給「新場景」用的單一最終權重（使用者 2026-11-17 確認）。train.py 不改。

做什麼：不分 fold；全部場景（扣 --exclude）隨機切 --val-frac 當驗證場、其餘訓練；跑 --epochs 個 epoch，
  每個 epoch 量驗證損失，最後還原驗證損失最低那個 epoch 的權重（epoch 數由資料決定，不事先指定）。
與 train.py 的關係：load_scene、collate、LR_T_MAX、CACHE、PAIRS、EdgeGNN 直接 import（不複製）；
  單一 fold 的訓練迴圈（batch 累積到 ≥2 條邊、隨機交換 x/y、AdamW、CosineAnnealingLR(T_max=LR_T_MAX)、
  逐 epoch 驗證、還原最佳權重）抄自 train.py main() 第 216–308 行（2026-10-11 版），只拿掉測試 fold 與 OOF 推論。
參數預設＝現行 5 個 fold 權重（train_meta_lr3e4.json）：epochs 100、lr 3e-4、dim 128、layers 2、batch_scenes 16、seed 0、
  val_frac 0.1、sched cosine。
--exclude：逗號分隔場景，不進訓練也不進驗證（預設＝arm 的 llm_label/experiments/task_design_20261115/EXCLUDED_SCENES.json
  所列 nb6_scene0111、nb6_scene0056：物體超出 hull 網格 >1 體素，使用者 2026-11-17 決定後續實驗排除）。
輸入：data/eval/gnn_edge_cache/<場>.npz、srp/stage2_instances/pair_feats_pooled.csv（邊清單與標籤；斷言與快取逐筆相同）。
輸出：srp/stage5_gnn/ckpt_<tag>.pt、train_meta_<tag>.json、loss_curve_<tag>.csv（任一已存在則 raise）。
用法：./train_full.py --tag lr3e4_full
"""
import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import train as TR                      # noqa: E402  （load_scene / collate / LR_T_MAX / CACHE / PAIRS / DEV）
import model_v2 as MD                   # noqa: E402  ★ v2
from model_v2 import EdgeGNN            # noqa: E402  ★ v2

EXCL_DEFAULT = "nb6_scene0111,nb6_scene0056"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--epochs", type=int, default=100); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--dim", type=int, default=128); ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch-scenes", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.1); ap.add_argument("--exclude", default=EXCL_DEFAULT)
    ap.add_argument("--ref-tag", default="lr3e4_v2")
    a = ap.parse_args()
    outs = [HERE / f"ckpt_{a.tag}.pt", HERE / f"train_meta_{a.tag}.json", HERE / f"loss_curve_{a.tag}.csv"]
    for f_ in outs:
        if f_.exists():
            raise SystemExit(f"[FAIL] {f_} 已存在 —— 換 --tag")
    if a.epochs > TR.LR_T_MAX:
        raise SystemExit(f"[FAIL] --epochs {a.epochs} > LR_T_MAX {TR.LR_T_MAX}")
    if not 0 < a.val_frac < 1:
        raise SystemExit("[FAIL] --val-frac 必須在 (0,1)：沒有驗證集就無法依資料選 epoch")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    excl = [s for s in a.exclude.split(",") if s]

    R = list(csv.DictReader(open(TR.PAIRS)))
    all_scenes = {r["scene"] for r in R}
    if set(excl) - all_scenes:
        raise SystemExit(f"[FAIL] 排除場景不在資料內：{set(excl) - all_scenes}")
    R = [r for r in R if r["scene"] not in set(excl)]
    key = [(r["scene"], int(r["gid_x"]), int(r["gid_y"])) for r in R]
    scenes = sorted({r["scene"] for r in R})
    D, pos = {}, {}
    for sc in scenes:
        d = TR.load_scene(sc); D[sc] = d
        for k in range(len(d["e_y"])):
            pos[(sc, int(d["e_gid"][k][0]), int(d["e_gid"][k][1]))] = int(d["e_y"][k])
    if set(pos) != set(key):
        raise SystemExit(f"[FAIL] 快取邊清單與 CSV 不符：快取 {len(pos)} / CSV {len(key)}")
    for kk, r in zip(key, R):
        if pos[kk] != int(r["y"]):
            raise SystemExit(f"[FAIL] {kk} 的標籤不一致")
    print(f"母體 {len(key)} 對 / {len(scenes)} 場（排除 {excl}）  裝置 {TR.DEV}", flush=True)

    rv = np.random.default_rng(a.seed * 1000)
    nv = max(1, int(round(len(scenes) * a.val_frac)))
    pick = set(rv.choice(len(scenes), nv, replace=False).tolist())
    s_va = [scenes[i] for i in sorted(pick)]
    s_tr = [scenes[i] for i in range(len(scenes)) if i not in pick]
    if set(s_va) & set(s_tr):
        raise SystemExit("[FAIL] 驗證場與訓練場有交集")

    # ── 以下訓練迴圈抄自 train.py main() 第 216–308 行（單一 fold），未改動判定 ──
    net = EdgeGNN(dim=a.dim, layers=a.layers).to(TR.DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TR.LR_T_MAX)
    lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(a.seed)
    best_vl, best_ep, best_sd = float("inf"), -1, None
    curve, merged_small = [], [0, 0]
    t0 = time.time()
    for ep in range(a.epochs):
        net.train(); order = rng.permutation(len(s_tr)); tl = nb = 0
        pend = []
        for b0 in range(0, len(order), a.batch_scenes):
            pend += [D[s_tr[i]] for i in order[b0:b0 + a.batch_scenes]]
            if sum(len(d_["e_y"]) for d_ in pend) < 2:
                merged_small[0] += 1
                continue
            d = TR.collate(pend, swap_rng=rng); pend = []
            opt.zero_grad()
            out = net(d); L = lossf(out, d["y"])
            L.backward(); opt.step()
            tl += float(L); nb += 1
        if pend:
            merged_small[1] += sum(len(d_["e_y"]) for d_ in pend)
        net.eval()
        with torch.no_grad():
            pv, yv, lv, nv2 = [], [], 0.0, 0
            for b0 in range(0, len(s_va), a.batch_scenes):
                d = TR.collate([D[s] for s in s_va[b0:b0 + a.batch_scenes]], None)
                out = net(d)
                lv += float(lossf(out, d["y"])) * len(d["y"]); nv2 += len(d["y"])
                pv.append(torch.sigmoid(out).cpu().numpy()); yv.append(d["y"].cpu().numpy())
            vl = lv / nv2
            yv = np.concatenate(yv); pv = np.concatenate(pv)
            va = roc_auc_score(yv, pv)
        lr_now = opt.param_groups[0]["lr"]; sch.step()
        curve.append((ep + 1, tl / nb, vl, va, lr_now))
        if vl < best_vl - 1e-6:
            best_vl, best_ep = vl, ep + 1
            best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
        if (ep + 1) % 10 == 0 or ep == 0:
            print(f"  ep {ep+1}/{a.epochs}  lr {lr_now:.2e}  train {tl/nb:.4f}  val {vl:.4f}  valAUC {va:.4f}  "
                  f"({(time.time()-t0)/60:.1f} 分)", flush=True)
    # ── 抄錄結束 ──
    best_va = [c[3] for c in curve if c[0] == best_ep][0]
    torch.save(dict(state_dict=best_sd, fold="full", epoch=best_ep, val_loss=best_vl, dim=a.dim, layers=a.layers,
                    norm=MD.NORM, dropout=MD.DROPOUT, tag=a.tag, seed=a.seed), outs[0])
    with open(outs[2], "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["epoch", "train_loss", "val_loss", "val_auc", "lr"])
        for c in curve:
            w.writerow([c[0], f"{c[1]:.6f}", f"{c[2]:.6f}", f"{c[3]:.6f}", f"{c[4]:.3e}"])
    ref = json.loads((HERE / f"train_meta_{a.ref_tag}.json").read_text())
    meta = dict(script="srp/stage5_gnn/train_full_v2.py", model="model_v2.EdgeGNN", when=datetime.now().isoformat(timespec="seconds"), device=TR.DEV,
                args=vars(a), excluded=excl, n_pairs=len(key), n_scenes=len(scenes), n_train_scenes=len(s_tr), n_val_scenes=len(s_va),
                val_scenes=s_va, best_epoch=best_ep, best_val_loss=round(best_vl, 6), val_auc_at_best=round(float(best_va), 6),
                batches_merged_small=merged_small[0], tail_edges_untrained=merged_small[1], lr_t_max=TR.LR_T_MAX,
                ckpt=str(outs[0].relative_to(REPO)), secs=round(time.time() - t0, 1), cache=str(TR.CACHE.relative_to(REPO)),
                reference_5fold=dict(meta=f"srp/stage5_gnn/train_meta_{a.ref_tag}.json", early_stop_epochs=ref["early_stop_epochs"],
                                     best_val_loss_per_fold=ref["best_val_loss_per_fold"]),
                loss="BCEWithLogitsLoss only（同 train.py）")
    outs[1].write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"最佳 ep {best_ep}  val loss {best_vl:.4f}  val AUC {best_va:.4f}  耗時 {(time.time()-t0)/60:.1f} 分")
    print("參考 5-fold：" + "  ".join(f"fold{d['fold']}=ep{d['epoch']}(val {d['val_loss']:.4f})" for d in ref["early_stop_epochs"]))


if __name__ == "__main__":
    main()
