#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""train_v2.py — train.py 原樣複製，只把模型換成 model_v2.EdgeGNN（修正邊特徵配對錯位；使用者 2026-11-17 確認）。
差別只有三處：import 來源 model → model_v2；ckpt 記錄的 norm/dropout 讀 model_v2；meta 的 script＝train_v2.py。其餘一字不差。
資料不扣排除場景（與原 5-fold／OOF 母體相同，4669 場，才能和舊 OOF 逐邊比較；排除場景在下游評估時才排除）。
以下為 train.py 原說明：
train.py — GNN 最小版【第 2 步】:5-fold GroupKFold(groups=scene)訓練,產 OOF 機率。

★ 新檔(2026-10-10)。只讀 build_edge_dataset.py 的快取,不碰 hull/instances。

切分與下游介面刻意與 GBM 一字不差,才能比:
  - 5-fold GroupKFold(groups=scene),與 gbm_pair_score_pooled.py 相同
  - 母體 29091 對 / 4669 場(正 24643 / 負 4448);評估時由下游排除 stkb 的 293 場訓練集
  - 輸出 pair_score_gnn.csv,欄位 scene,group,gid_x,gid_y,same_obj,prob_V0
    → 可直接餵 split_pooled_prob.py / merge_gbm_guard.py / match_eval_v2.py

損失:BCEWithLogitsLoss,逐邊。**無 L_area / L_feat / 無語意類別**(理由見 model.py 檔首)。

驗證集(--val-frac,預設 0.0 = 原行為,既有結果可完全重現):
  >0 時,從【該 fold 的訓練場】再隨機切出這個比例當驗證場(不是從測試場!)。
  ★ 為什麼不直接拿測試場當驗證:那會洩漏 —— 用測試集選 epoch/早停,測試分數就不再是
    對未見資料的估計。切訓練場的代價是訓練資料變少(0.1 → 少 10%),但驗證曲線可以
    【合法地】用來定 epoch 與早停。
  逐 epoch 記 train_loss / val_loss / val_auc → loss_curve.csv ＋ loss_curve.png

學習率排程(--sched):
  cosine  CosineAnnealingLR(T_max = LR_T_MAX = 100,**常數**)。★ 論文(Hui et al.,
          NeurIPS 2022 §4.1)的設定:"Adam optimizer with a base learning rate of 0.001 ...
          scheduled by a cosine annealing"。
          ★ 2026-10-11 修正:原本 T_max 綁 --epochs,導致不同 --epochs 是完全不同的軌跡
          (30 epoch 的曲線無法推 60 epoch)。現改為常數 100,所有 cosine 實驗共用一條軌跡。
          餘弦是週期函數,跑超過 T_max 學習率會【爬回去】(實測 T_max=60 時 ep100 回到 7.5e-4,
          是初始值的 75%)→ 程式在 --epochs > LR_T_MAX 時直接 raise。
  const   固定學習率,不排程。與早停完全不耦合,少一個參數。
  plateau ReduceLROnPlateau(監看驗證損失,--plateau-patience 個 epoch 不降就 ×0.5)。
          與早停同一套訊號,也不耦合 --epochs。
  ⚠ 「餘弦對本任務是否必要」沒有任何依據 —— 本選項就是為了量這件事。

早停(--patience,預設 0 = 不早停;需 --val-frac > 0):
  準則 = **驗證損失**(不是驗證 AUC)。理由:下游要對機率設門檻(PROB_THR),
  門檻吃的是機率的【絕對值】,BCE 反映校準、AUC 只反映排序。
  實測(--val-frac 0.1、60 epoch、五 fold 平均):驗證損失 ep39 觸底 0.0660 後回升到 0.0757,
  而驗證 AUC 從 ep20 打平到 ep60 都沒退 → **兩個準則不一致,必須選損失**。
  連續 patience 個 epoch 沒有改善就停,並**還原驗證損失最低那個 epoch 的權重**
  (不是最後一個 epoch)。

挑 checkpoint(與早停無關,--val-frac > 0 時一律生效):
  跑滿後還原驗證 loss 最低那個 epoch 的權重 → **不改變學習率軌跡**,沒有交互作用。
  ★ 2026-10-11 起每個 fold 的最佳權重會存成 ckpt[_tag]_fold{i}.pt(先前完全沒落地)。

逐 epoch 記錄的欄位(loss_curve.csv):train_loss / val_loss / val_auc / lr / val_f1 /
  val_neg_recall@0.5(負類 = 不同物體,recall = 1 − 誤併率)。
  ⚠ 後三個只是記錄;選 checkpoint 的準則**只有驗證 loss**。

順序不變:邊點雲的類別 0(屬 x)/1(屬 y)不對稱。
  - 訓練:每個樣本以 50% 機率交換 → 資料增強
  - 推論:兩個方向各算一次,機率取平均 → 輸出與 gid 順序無關(有斷言)

一致性檢查(不過就 raise):
  - 快取的邊清單與 pair_feats_pooled.csv 的 (scene,gid_x,gid_y,y) 逐筆相同
  - 每個 fold 的 train/test 場景交集 = 0;每一對恰好被預測 1 次
  - 兩向平均後輸出【由構造】對 x/y 對稱,所以不需要再斷言。改報一個有意義的診斷:
    交換前後機率的平均絕對差(0 = 模型本來就對稱、平均沒作用;越大代表越需要這個平均)
輸出:srp/stage2_instances/pair_score_gnn[_<tag>].csv ＋ srp/stage5_gnn/train_meta[_<tag>].json
  ★ 2026-10-11 起有 --tag 就寫具名檔,且**檔案已存在直接 raise**,不覆蓋。
用法:./train.py [--epochs 30] [--lr 1e-3] [--dim 128] [--layers 2] [--folds 5] [--seed 0]
"""
import argparse
import csv
import json
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import recall_score, roc_auc_score, f1_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
CACHE = REPO / "data" / "eval" / "gnn_edge_cache"
PAIRS = REPO / "srp" / "stage2_instances" / "pair_feats_pooled.csv"
OUT = REPO / "srp" / "stage2_instances" / "pair_score_gnn.csv"
import sys
sys.path.insert(0, str(HERE))
from model_v2 import EdgeGNN, N_CAT                                     # noqa: E402  ★ v2

DEV = "cuda" if torch.cuda.is_available() else "cpu"

# ★ 2026-10-11 bug 修正:餘弦退火長度【固定為常數】,不再綁 --epochs。
#   原本 T_max=a.epochs → 同一個 cosine 設定在不同 --epochs 下是完全不同的軌跡,
#   30 epoch 的曲線無法推 60 epoch 會怎樣(不是同一條軌跡的截斷)。
#   固定 100 之後,所有 cosine 實驗共用同一條軌跡;且 --epochs 不得超過它
#   (餘弦是週期函數,超過 T_max 學習率會爬回去:實測 T_max=60 時 ep100 回到初始值的 75%)。
LR_T_MAX = 100


def load_scene(sc):
    z = np.load(CACHE / f"{sc}.npz")
    return {k: z[k] for k in z.files}


def collate(scenes, swap_rng=None):
    """把若干場組成一個 batch(ptr 式,不補零)。swap_rng 非 None 時隨機交換 x/y 類別。"""
    e_x, e_b, n_x, n_b, src, dst, ys = [], [], [], [], [], [], []
    ei_s, ei_d = [], []
    off_n = off_e = 0
    for d in scenes:
        g2i = {int(g): off_n + i for i, g in enumerate(d["n_gid"])}
        for j in range(len(d["n_gid"])):
            q = d["n_ptr"][j + 1] - d["n_ptr"][j]
            n_x.append(d["n_xyz"][d["n_ptr"][j]:d["n_ptr"][j + 1]].astype(np.float32))
            n_b.append(np.full(q, off_n + j, np.int64))
        for k in range(len(d["e_y"])):
            p0, p1 = d["e_ptr"][k], d["e_ptr"][k + 1]
            xyz = d["e_xyz"][p0:p1].astype(np.float32)
            cat = d["e_cat"][p0:p1].astype(np.int64).copy()
            if swap_rng is not None and swap_rng.random() < 0.5:
                a = cat == 0; b = cat == 1
                cat[a] = 1; cat[b] = 0
            oh = np.zeros((len(cat), N_CAT), np.float32)
            oh[np.arange(len(cat)), cat] = 1.0
            e_x.append(np.hstack([xyz, oh]))
            e_b.append(np.full(p1 - p0, off_e + k, np.int64))
            gx, gy = int(d["e_gid"][k][0]), int(d["e_gid"][k][1])
            src.append(g2i[gx]); dst.append(g2i[gy]); ys.append(int(d["e_y"][k]))
            ei_s += [g2i[gx], g2i[gy]]; ei_d += [g2i[gy], g2i[gx]]
        off_n += len(d["n_gid"]); off_e += len(d["e_y"])
    t = lambda a, dt: torch.as_tensor(a, dtype=dt, device=DEV)
    return dict(e_x=t(np.vstack(e_x), torch.float32), e_batch=t(np.concatenate(e_b), torch.long),
                n_x=t(np.vstack(n_x), torch.float32), n_batch=t(np.concatenate(n_b), torch.long),
                n_edges=off_e, n_nodes=off_n,
                edge_index=t(np.array([ei_s, ei_d]), torch.long),
                e_src=t(np.array(src), torch.long), e_dst=t(np.array(dst), torch.long),
                y=t(np.array(ys, np.float32), torch.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--batch-scenes", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.0,
                    help="從每個 fold 的訓練場切出的驗證比例;0 = 不切(原行為)")
    ap.add_argument("--curve-out", default="loss_curve")
    ap.add_argument("--sched", default="cosine", choices=["cosine", "const", "plateau"])
    ap.add_argument("--plateau-patience", type=int, default=10)
    ap.add_argument("--tag", default="", help="寫進 meta 與輸出檔名的標記")
    ap.add_argument("--patience", type=int, default=0,
                    help="驗證損失連續這麼多 epoch 沒改善就停;0 = 不早停。需 --val-frac > 0")
    a = ap.parse_args()
    # ★ 2026-10-11:輸出檔名在【開跑前】就定好並檢查,不要跑完 40 分鐘才發現要覆蓋既有檔。
    out_csv = OUT if not a.tag else OUT.with_name(f"pair_score_gnn_{a.tag}.csv")
    for f_ in (out_csv, HERE / f"{a.curve_out}.csv"):
        if f_.exists():
            raise SystemExit(f"[FAIL] {f_} 已存在 —— 換 --tag / --curve-out,不就地覆蓋")
    if a.sched == "cosine" and a.epochs > LR_T_MAX:
        raise SystemExit(f"[FAIL] --epochs {a.epochs} > LR_T_MAX {LR_T_MAX}:"
                         " 餘弦跑過 T_max 學習率會爬回去,軌跡不是單調退火")
    torch.manual_seed(a.seed); np.random.seed(a.seed)

    R = list(csv.DictReader(open(PAIRS)))
    key = [(r["scene"], int(r["gid_x"]), int(r["gid_y"])) for r in R]
    y_all = np.array([int(r["y"]) for r in R])
    grp = {r["scene"]: r["group"] for r in R}
    scenes = sorted({r["scene"] for r in R})
    print(f"母體 {len(R)} 對 / {len(scenes)} 場  正 {int(y_all.sum())} "
          f"負 {int((1-y_all).sum())}  裝置 {DEV}", flush=True)

    # 載快取並斷言邊清單一致
    D = {}
    pos = {}
    for sc in scenes:
        f = CACHE / f"{sc}.npz"
        if not f.is_file():
            raise SystemExit(f"[FAIL] 缺快取 {f.name} —— 先跑 build_edge_dataset.py")
        d = load_scene(sc); D[sc] = d
        for k in range(len(d["e_y"])):
            pos[(sc, int(d["e_gid"][k][0]), int(d["e_gid"][k][1]))] = (sc, k, int(d["e_y"][k]))
    if set(pos) != set(key):
        raise SystemExit(f"[FAIL] 快取邊清單與 CSV 不符:快取 {len(pos)} / CSV {len(key)}")
    for kk, r in zip(key, R):
        if pos[kk][2] != int(r["y"]):
            raise SystemExit(f"[FAIL] {kk} 的標籤不一致")
    print("✓ 快取邊清單與 pair_feats_pooled.csv 逐筆相同(含標籤)", flush=True)

    sc_arr = np.array([k[0] for k in key])
    gkf = GroupKFold(n_splits=a.folds)
    folds = list(gkf.split(np.zeros(len(key)), y_all, groups=sc_arr))
    for tr, te in folds:
        if set(sc_arr[tr]) & set(sc_arr[te]):
            raise SystemExit("[FAIL] fold 場景有交集")

    prob = np.full(len(key), np.nan)
    cnt = np.zeros(len(key), int)
    asym = []          # 診斷:交換 x/y 前後機率的平均絕對差(0 = 模型本來就對稱)
    idx_of = {k: i for i, k in enumerate(key)}
    t0 = time.time()
    curve = []          # (fold, epoch, train_loss, val_loss, val_auc, n_val_scene)
    merged_small = [0, 0]   # [被併入下一批的 batch 數, 尾巴未訓練到的邊數] —— 必須回報,不可靜默
    stop_ep = []            # [(fold, 早停選中的 epoch, 該 epoch 的驗證損失)]
    ckpts = []              # 每個 fold 存下的最佳權重檔
    for fi, (tr, te) in enumerate(folds):
        s_tr = sorted(set(sc_arr[tr])); s_te = sorted(set(sc_arr[te]))
        s_va = []
        if a.val_frac > 0:
            rv = np.random.default_rng(a.seed * 1000 + fi)
            nv = max(1, int(round(len(s_tr) * a.val_frac)))
            pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
            s_va = [s_tr[i] for i in sorted(pick)]
            s_tr = [s_tr[i] for i in range(len(s_tr)) if i not in pick]
            if set(s_va) & set(s_tr) or set(s_va) & set(s_te):
                raise SystemExit("[FAIL] 驗證場與訓練場/測試場有交集")
        net = EdgeGNN(dim=a.dim, layers=a.layers).to(DEV)
        if fi == 0:
            print(f"  參數量 {sum(p.numel() for p in net.parameters())/1e6:.2f} M", flush=True)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
        if a.sched == "cosine":
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=LR_T_MAX)
        elif a.sched == "plateau":
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt, mode="min", factor=0.5, patience=a.plateau_patience)
        else:
            sch = None
        lossf = nn.BCEWithLogitsLoss()
        if a.patience and not s_va:
            raise SystemExit("[FAIL] --patience 需要 --val-frac > 0(否則只能用測試集早停 = 洩漏)")
        rng = np.random.default_rng(a.seed + fi)
        best_vl, best_ep, best_sd, bad = float("inf"), -1, None, 0
        # ★ 2026-10-11:【挑最佳 checkpoint】與【早停】是兩件事,先前被我混在一起丟掉了。
        #   早停會提前中斷 → 改變 CosineAnnealingLR 的軌跡(T_max 綁 --epochs);
        #   挑 checkpoint 只是跑滿後還原最佳權重 → **軌跡完全不變**,沒有任何交互作用。
        #   所以不論 --patience 是多少,一律追蹤並還原驗證 loss 最低的那個 epoch。
        for ep in range(a.epochs):
            net.train(); order = rng.permutation(len(s_tr)); tl = nb = 0
            # ★ batch 必須有 >=2 條邊:model 的 head 用 BatchNorm1d,輸入 (1,128) 會 raise
            #   「Expected more than 1 value per channel when training」。
            #   做法是【累積場景】直到邊數 >=2,不丟資料(丟掉會是靜默的資料損失)。
            #   ⚠ 正確的修法是把 BatchNorm 換成 LayerNorm(逐樣本正規化,不依賴 batch 大小),
            #     但那會改變模型 → 已量到的 OOF AUC 不再可比。此處先用累積,換 norm 另案處理。
            pend = []
            for b0 in range(0, len(order), a.batch_scenes):
                pend += [D[s_tr[i]] for i in order[b0:b0 + a.batch_scenes]]
                if sum(len(d_["e_y"]) for d_ in pend) < 2:
                    merged_small[0] += 1
                    continue
                d = collate(pend, swap_rng=rng); pend = []
                opt.zero_grad()
                out = net(d); L = lossf(out, d["y"])
                L.backward(); opt.step()
                tl += float(L); nb += 1
            if pend:                                   # 尾巴不足 2 條邊 → 併進上一次已算過的
                merged_small[1] += sum(len(d_["e_y"]) for d_ in pend)
            vl = va = vf = vr0 = float("nan")
            if s_va:
                net.eval()
                with torch.no_grad():
                    pv, yv, lv, nv2 = [], [], 0.0, 0
                    for b0 in range(0, len(s_va), a.batch_scenes):
                        d = collate([D[s] for s in s_va[b0:b0 + a.batch_scenes]], None)
                        out = net(d)
                        lv += float(lossf(out, d["y"])) * len(d["y"]); nv2 += len(d["y"])
                        pv.append(torch.sigmoid(out).cpu().numpy()); yv.append(d["y"].cpu().numpy())
                    vl = lv / nv2
                    yv = np.concatenate(yv); pv = np.concatenate(pv)
                    va = roc_auc_score(yv, pv) if 0 < yv.sum() < len(yv) else float("nan")
                    vf = f1_score(yv, (pv > 0.5).astype(int), zero_division=0)
                    # 負類(不同物體)在 thr=0.5 的 recall = 1 − 誤併率。
                    # ★ 只記錄,**不**當選 checkpoint 的準則(準則仍是驗證 loss,理由見檔首)。
                    vr0 = recall_score(yv, (pv > 0.5).astype(int), pos_label=0,
                                       zero_division=0)
            lr_now = opt.param_groups[0]["lr"]
            if a.sched == "plateau":
                sch.step(vl if s_va else tl / nb)
            elif sch is not None:
                sch.step()
            curve.append((fi, ep + 1, tl / nb, vl, va, len(s_va), lr_now, vf, vr0))
            if s_va:
                if vl < best_vl - 1e-6:
                    best_vl, best_ep, bad = vl, ep + 1, 0
                    best_sd = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    bad += 1
                    if a.patience and bad >= a.patience:
                        print(f"    fold {fi} 早停 @ ep {ep+1}("
                              f"驗證損失連續 {a.patience} 個 epoch 未改善;"
                              f"最佳 ep {best_ep} val {best_vl:.4f})", flush=True)
                        break
            if (ep + 1) % 10 == 0 or ep == 0:
                print(f"    fold {fi} ep {ep+1}/{a.epochs}  lr {lr_now:.2e}  train {tl/nb:.4f}  "
                      f"val {vl:.4f}  valAUC {va:.4f}  ({(time.time()-t0)/60:.1f} 分)", flush=True)
        if best_sd is not None:
            net.load_state_dict(best_sd)        # ★ 還原驗證 loss 最低的權重,不是最後一個 epoch
            stop_ep.append((fi, best_ep, round(best_vl, 6)))
            # ★ 2026-10-11 bug 修正:權重先前完全沒有落地 → 跑完就只剩 OOF 機率,
            #   想重跑推論、換門檻、或事後檢查都得重訓。每個 fold 存最佳權重。
            ck = HERE / f"ckpt{('_' + a.tag) if a.tag else ''}_fold{fi}.pt"
            torch.save(dict(state_dict=best_sd, fold=fi, epoch=best_ep,
                            val_loss=best_vl, dim=a.dim, layers=a.layers,
                            norm=__import__("model_v2").NORM,
                            dropout=__import__("model_v2").DROPOUT, model="model_v2.EdgeGNN",
                            tag=a.tag, seed=a.seed), ck)
            ckpts.append(str(ck.relative_to(REPO)))
            print(f"    [存檔] {ck.name}", flush=True)
            print(f"    fold {fi} 還原 checkpoint @ ep {best_ep}(驗證 loss {best_vl:.4f};"
                  f"最後一個 epoch 是 {curve[-1][3]:.4f})", flush=True)
        # 推論:兩個方向各一次取平均(順序不變)
        net.eval()
        with torch.no_grad():
            for b0 in range(0, len(s_te), a.batch_scenes):
                bs = [D[s] for s in s_te[b0:b0 + a.batch_scenes]]
                pa = torch.sigmoid(net(collate(bs, None))).cpu().numpy()
                # 交換版:把類別 0/1 全部互換
                bs2 = []
                for d in bs:
                    d2 = dict(d); c = d["e_cat"].copy()
                    c[d["e_cat"] == 0] = 1; c[d["e_cat"] == 1] = 0
                    d2["e_cat"] = c; bs2.append(d2)
                pb = torch.sigmoid(net(collate(bs2, None))).cpu().numpy()
                p = (pa + pb) / 2
                asym.append(float(np.abs(pa - pb).mean()))
                # 逐邊回填(順序與 collate 的 off_e 遞增一致)
                j = 0
                for d, s in zip(bs, s_te[b0:b0 + a.batch_scenes]):
                    for k in range(len(d["e_y"])):
                        ii = idx_of[(s, int(d["e_gid"][k][0]), int(d["e_gid"][k][1]))]
                        prob[ii] = p[j]; cnt[ii] += 1; j += 1
                if j != len(p):
                    raise SystemExit(f"[FAIL] 回填 {j} 筆,機率 {len(p)} 筆")
        print(f"  fold {fi} 完成  訓練場 {len(s_tr)} / 驗證場 {len(s_va)} / 測試場 {len(s_te)}  "
              f"測試 AUC {roc_auc_score(y_all[te], prob[te]):.4f}", flush=True)

    if (cnt != 1).any() or not np.isfinite(prob).all():
        raise SystemExit(f"[FAIL] OOF 不完整:預測次數 {sorted(set(cnt.tolist()))}")
    print(f"  batch 累積:{merged_small[0]} 次邊數<2 被併入下一批;"
          f"尾巴未訓練到的邊共 {merged_small[1]} 筆(跨所有 fold×epoch)", flush=True)
    if stop_ep:
        print("  還原的 checkpoint:" + "  ".join(
            f"fold{f}=ep{e}(val {v:.4f})" for f, e, v in stop_ep), flush=True)
    auc = roc_auc_score(y_all, prob)
    print(f"\n★ OOF AUC(全體 {len(key)} 對)= {auc:.4f}   耗時 {(time.time()-t0)/60:.1f} 分")
    print(f"  診斷:交換 x/y 前後機率的平均絕對差 = {np.mean(asym):.5f}"
          f"(0 = 模型本來就對稱,兩向平均沒作用)")

    cp = HERE / f"{a.curve_out}.csv"
    with open(cp, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "epoch", "train_loss", "val_loss", "val_auc", "n_val_scene",
                    "lr", "val_f1", "val_neg_recall@0.5"])
        for r_ in curve:
            w.writerow([r_[0], r_[1], f"{r_[2]:.6f}",
                        "" if np.isnan(r_[3]) else f"{r_[3]:.6f}",
                        "" if np.isnan(r_[4]) else f"{r_[4]:.6f}", r_[5], f"{r_[6]:.3e}",
                        "" if np.isnan(r_[7]) else f"{r_[7]:.6f}",
                        "" if np.isnan(r_[8]) else f"{r_[8]:.6f}"])
    print(f"[存檔] {cp}")
    if a.val_frac > 0:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        C = np.array([(r_[0], r_[1], r_[2], r_[3], r_[4]) for r_ in curve], float)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for fi in sorted(set(C[:, 0].astype(int))):
            m = C[:, 0] == fi
            ax[0].plot(C[m, 1], C[m, 2], lw=1, alpha=.8, label=f"fold {fi} train")
            ax[0].plot(C[m, 1], C[m, 3], lw=1, ls="--", alpha=.8, label=f"fold {fi} val")
            ax[1].plot(C[m, 1], C[m, 4], lw=1, alpha=.8, label=f"fold {fi}")
        ax[0].set_xlabel("epoch"); ax[0].set_ylabel("BCE loss"); ax[0].set_yscale("log")
        ax[0].set_title("train(實線)vs val(虛線)"); ax[0].legend(fontsize=6, ncol=2)
        ax[1].set_xlabel("epoch"); ax[1].set_ylabel("val AUC"); ax[1].set_title("驗證 AUC")
        ax[1].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(HERE / f"{a.curve_out}.png", dpi=130)
        print(f"[存檔] {HERE / (a.curve_out + '.png')}")

    # ★ 2026-10-11:有 --tag 時輸出到 pair_score_gnn_<tag>.csv,**不覆蓋**無 tag 的舊檔。
    #   先前是固定寫 pair_score_gnn.csv,再由 wrapper 腳本事後 cp 成具名檔。
    with open(out_csv, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "group", "gid_x", "gid_y", "same_obj", "prob_V0"])
        for i, (sc, gx, gy) in enumerate(key):
            w.writerow([sc, grp[sc], gx, gy, y_all[i], f"{prob[i]:.6f}"])
    meta = dict(script="train_v2.py", model="model_v2.EdgeGNN", when=datetime.now().isoformat(timespec="seconds"),
                device=DEV, epochs=a.epochs, lr=a.lr, dim=a.dim, layers=a.layers,
                folds=a.folds, batch_scenes=a.batch_scenes, seed=a.seed,
                val_frac=a.val_frac, patience=a.patience, sched=a.sched,
                plateau_patience=a.plateau_patience, tag=a.tag,
                best_val_loss_per_fold=[v for _f, _e, v in stop_ep],
                early_stop_epochs=[dict(fold=f, epoch=e, val_loss=v) for f, e, v in stop_ep],
                batches_merged_small=merged_small[0], tail_edges_untrained=merged_small[1],
                lr_t_max=LR_T_MAX, ckpts=ckpts,
                out_csv=str(out_csv.relative_to(REPO)),
                n_pairs=len(key), n_scenes=len(scenes),
                n_pos=int(y_all.sum()), n_neg=int((1 - y_all).sum()),
                oof_auc=round(float(auc), 6), secs=round(time.time() - t0, 1),
                swap_asymmetry_mean_abs_diff=round(float(np.mean(asym)), 6),
                loss="BCEWithLogitsLoss only (no L_area / no L_feat / no semantic class)",
                cache=str(CACHE.relative_to(REPO)))
    (HERE / (f"train_meta_{a.tag}.json" if a.tag else "train_meta.json")).write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    print(f"[存檔] {out_csv}\n[存檔] {HERE / (f'train_meta_{a.tag}.json' if a.tag else 'train_meta.json')}")


if __name__ == "__main__":
    main()
