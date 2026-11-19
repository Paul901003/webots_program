#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""train_cv3.py — v2 模型三組訓練設定比較用：一次訓練同時存「早停最佳」與「全程最佳」兩份權重（使用者 2026-11-18 確認）。

三組（由參數決定，見 logs_train_full/run_cv3.sh）：
  A 對照          --lr 3e-4 --sched cosine（T_max＝train.LR_T_MAX＝100）--clip 0
  B plateau       --lr 3e-4 --sched plateau --plateau-patience 5（ReduceLROnPlateau，監看驗證損失，×0.5，其餘 PyTorch 預設）--clip 0
  C cosine＋裁剪  --lr 1e-4 --sched cosine --clip 1.0（torch.nn.utils.clip_grad_norm_，max_norm 1.0）
兩種選權重規則（同一次訓練、同一條軌跡）：
  es   ＝早停（Goodfellow et al. 2016 §7.8 Algorithm 7.1）：驗證損失連續 --es-patience（10）個 epoch 未創新低即判定停止，
         取停止前最佳；判定後**不真的停**，繼續跑到 --epochs 以取得全程最佳（cosine 軌跡與是否停止無關；plateau 的軌跡在判定前也相同）。
  best ＝全程最佳：--epochs 內驗證損失最低（train.py 現行做法；Prince 2023 §9.3.1 的描述）。
  兩者都用「低於目前最佳 1e-6」判定創新低（同 train.py）。若跑完仍未觸發早停，es＝best 並記 es_triggered=false。
資料：pair_feats_pooled.csv ＋ gnn_edge_cache，扣 --exclude（預設 nb6_scene0111、nb6_scene0056；使用者 2026-11-17 決定後續實驗排除）。
切分：--mode cv：GroupKFold(5, groups=scene)（同 train.py）→ 每 fold 訓練場抽 --val-frac 當驗證（rng(seed*1000+fi)，同 train.py）；
      --mode full：全部場景抽 --val-frac 當驗證（rng(seed*1000)，同 train_full.py）。
模型：model_v2.EdgeGNN（邊特徵配對修正）。其餘（collate、x/y 隨機交換、BatchNorm 批次 ≥2 邊累積、AdamW、BCE、兩向平均推論）同 train.py。
輸出（任一已存在則 raise）：
  cv  ：ckpt_<tag>_fold{i}_{es,best}.pt、srp/stage2_instances/pair_score_gnn_<tag>_{es,best}.csv（OOF）、loss_curve_<tag>.csv、train_meta_<tag>.json
  full：ckpt_<tag>_full_{es,best}.pt、loss_curve_<tag>_full.csv、train_meta_<tag>_full.json
用法：./train_cv3.py --mode cv --tag v2cv_A --lr 3e-4 --sched cosine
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
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import train as TR                      # noqa: E402  （load_scene / collate / LR_T_MAX / PAIRS / CACHE / DEV）
import model_v2 as MD                   # noqa: E402
from model_v2 import EdgeGNN            # noqa: E402

EXCL_DEFAULT = "nb6_scene0111,nb6_scene0056"


def swap(d):
    d2 = dict(d); c = d["e_cat"].copy(); c[d["e_cat"] == 0] = 1; c[d["e_cat"] == 1] = 0; d2["e_cat"] = c
    return d2


def train_one(a, D, s_tr, s_va, seed_off):
    """訓練一個模型；回 (es_sd, es_info, best_sd, best_info, curve, merged)。"""
    net = EdgeGNN(dim=a.dim, layers=a.layers).to(TR.DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    if a.sched == "cosine":
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TR.LR_T_MAX)
    else:
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=a.plateau_patience)
    lossf = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(a.seed + seed_off)
    best = dict(vl=float("inf"), ep=-1); best_sd = None
    es = dict(vl=float("inf"), ep=-1, bad=0, triggered=False, trigger_ep=None); es_sd = None
    curve, merged = [], [0, 0]
    for ep in range(a.epochs):
        net.train(); order = rng.permutation(len(s_tr)); tl = nb = 0; pend = []; gmax = 0.0
        for b0 in range(0, len(order), a.batch_scenes):
            pend += [D[s_tr[i]] for i in order[b0:b0 + a.batch_scenes]]
            if sum(len(d_["e_y"]) for d_ in pend) < 2:
                merged[0] += 1; continue
            d = TR.collate(pend, swap_rng=rng); pend = []
            opt.zero_grad(); L = lossf(net(d), d["y"]); L.backward()
            if a.clip > 0:
                gmax = max(gmax, float(torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip)))
            opt.step(); tl += float(L); nb += 1
        if pend:
            merged[1] += sum(len(d_["e_y"]) for d_ in pend)
        net.eval()
        with torch.no_grad():
            pv, yv, lv, n2 = [], [], 0.0, 0
            for b0 in range(0, len(s_va), a.batch_scenes):
                d = TR.collate([D[s] for s in s_va[b0:b0 + a.batch_scenes]], None); out = net(d)
                lv += float(lossf(out, d["y"])) * len(d["y"]); n2 += len(d["y"])
                pv.append(torch.sigmoid(out).cpu().numpy()); yv.append(d["y"].cpu().numpy())
        vl = lv / n2; va = roc_auc_score(np.concatenate(yv), np.concatenate(pv))
        lr_now = opt.param_groups[0]["lr"]
        if a.sched == "plateau":
            sch.step(vl)
        else:
            sch.step()
        curve.append((ep + 1, tl / nb, vl, va, lr_now, gmax))
        sd = None
        if vl < best["vl"] - 1e-6:
            best.update(vl=vl, ep=ep + 1); sd = {k: v.detach().clone() for k, v in net.state_dict().items()}; best_sd = sd
        if not es["triggered"]:
            if vl < es["vl"] - 1e-6:
                es.update(vl=vl, ep=ep + 1, bad=0)
                es_sd = sd if sd is not None else {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                es["bad"] += 1
                if es["bad"] >= a.es_patience:
                    es.update(triggered=True, trigger_ep=ep + 1)
    if not es["triggered"]:
        es_sd = best_sd
    vas = {c[0]: c[3] for c in curve}
    es_info = dict(epoch=es["ep"], val_loss=round(es["vl"], 6), val_auc=round(float(vas[es["ep"]]), 6),
                   triggered=es["triggered"], trigger_epoch=es["trigger_ep"])
    best_info = dict(epoch=best["ep"], val_loss=round(best["vl"], 6), val_auc=round(float(vas[best["ep"]]), 6))
    return es_sd, es_info, best_sd, best_info, curve, merged


def predict(a, sd, D, scenes):
    net = EdgeGNN(dim=a.dim, layers=a.layers).to(TR.DEV); net.load_state_dict(sd); net.eval(); out = {}
    with torch.no_grad():
        for b0 in range(0, len(scenes), a.batch_scenes):
            bs = [D[s] for s in scenes[b0:b0 + a.batch_scenes]]
            p = (torch.sigmoid(net(TR.collate(bs, None))) + torch.sigmoid(net(TR.collate([swap(d) for d in bs], None)))).cpu().numpy() / 2
            j = 0
            for d, s in zip(bs, scenes[b0:b0 + a.batch_scenes]):
                for k in range(len(d["e_y"])):
                    out[(s, int(d["e_gid"][k][0]), int(d["e_gid"][k][1]))] = float(p[j]); j += 1
            if j != len(p):
                raise SystemExit(f"[FAIL] 回填 {j} != {len(p)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["cv", "full"], required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--lr", type=float, required=True); ap.add_argument("--sched", choices=["cosine", "plateau"], required=True)
    ap.add_argument("--plateau-patience", type=int, default=5); ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--es-patience", type=int, default=10); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--dim", type=int, default=128); ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch-scenes", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--exclude", default=EXCL_DEFAULT)
    a = ap.parse_args()
    if a.sched == "cosine" and a.epochs > TR.LR_T_MAX:
        raise SystemExit("[FAIL] epochs > LR_T_MAX")
    sfx = "" if a.mode == "cv" else "_full"
    outs = [HERE / f"loss_curve_{a.tag}{sfx}.csv", HERE / f"train_meta_{a.tag}{sfx}.json"]
    if a.mode == "cv":
        outs += [HERE / f"ckpt_{a.tag}_fold{i}_{r}.pt" for i in range(a.folds) for r in ("es", "best")]
        outs += [REPO / "srp/stage2_instances" / f"pair_score_gnn_{a.tag}_{r}.csv" for r in ("es", "best")]
    else:
        outs += [HERE / f"ckpt_{a.tag}_full_{r}.pt" for r in ("es", "best")]
    for f_ in outs:
        if f_.exists():
            raise SystemExit(f"[FAIL] {f_} 已存在")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    excl = set(s for s in a.exclude.split(",") if s)
    R0 = list(csv.DictReader(open(TR.PAIRS)))
    if excl - {r["scene"] for r in R0}:
        raise SystemExit(f"[FAIL] 排除場景不在資料：{excl - {r['scene'] for r in R0}}")
    R = [r for r in R0 if r["scene"] not in excl]
    key = [(r["scene"], int(r["gid_x"]), int(r["gid_y"])) for r in R]
    y_all = np.array([int(r["y"]) for r in R]); grp = {r["scene"]: r["group"] for r in R}
    scenes = sorted({k[0] for k in key}); D, pos = {}, {}
    for sc in scenes:
        d = TR.load_scene(sc); D[sc] = d
        for k in range(len(d["e_y"])):
            pos[(sc, int(d["e_gid"][k][0]), int(d["e_gid"][k][1]))] = int(d["e_y"][k])
    if set(pos) != set(key) or any(pos[k] != int(r["y"]) for k, r in zip(key, R)):
        raise SystemExit("[FAIL] 快取邊清單／標籤與 CSV 不符")
    print(f"{a.mode} {a.tag}: {len(key)} 對 / {len(scenes)} 場（排除 {sorted(excl)}）lr {a.lr} {a.sched} clip {a.clip}", flush=True)
    t0 = time.time(); meta_runs, curves = [], []
    if a.mode == "cv":
        sc_arr = np.array([k[0] for k in key]); prob = {"es": {}, "best": {}}
        for fi, (tr, te) in enumerate(GroupKFold(n_splits=a.folds).split(np.zeros(len(key)), y_all, groups=sc_arr)):
            s_tr = sorted(set(sc_arr[tr])); s_te = sorted(set(sc_arr[te]))
            rv = np.random.default_rng(a.seed * 1000 + fi); nv = max(1, int(round(len(s_tr) * a.val_frac)))
            pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
            s_va = [s_tr[i] for i in sorted(pick)]; s_tr = [s_tr[i] for i in range(len(s_tr)) if i not in pick]
            if set(s_va) & set(s_tr) or (set(s_va) | set(s_tr)) & set(s_te):
                raise SystemExit("[FAIL] 訓練／驗證／測試場有交集")
            es_sd, es_i, b_sd, b_i, curve, merged = train_one(a, D, s_tr, s_va, fi)
            for r, sd, info in (("es", es_sd, es_i), ("best", b_sd, b_i)):
                torch.save(dict(state_dict=sd, fold=fi, rule=r, model="model_v2.EdgeGNN", dim=a.dim, layers=a.layers, norm=MD.NORM,
                                dropout=MD.DROPOUT, tag=a.tag, seed=a.seed, info=info), HERE / f"ckpt_{a.tag}_fold{fi}_{r}.pt")
                p = predict(a, sd, D, s_te)
                if set(p) & set(prob[r]):
                    raise SystemExit("[FAIL] 同一邊被預測兩次")
                prob[r].update(p)
            curves += [(fi,) + c for c in curve]
            meta_runs.append(dict(fold=fi, n_train=len(s_tr), n_val=len(s_va), n_test=len(s_te), es=es_i, best=b_i,
                                  batches_merged_small=merged[0], tail_edges_untrained=merged[1]))
            print(f"  fold {fi}: es ep{es_i['epoch']}（val {es_i['val_loss']:.4f}，觸發 {es_i['trigger_epoch']}）  "
                  f"best ep{b_i['epoch']}（val {b_i['val_loss']:.4f}）  {(time.time()-t0)/60:.1f} 分", flush=True)
        oof = {}
        for r in ("es", "best"):
            if set(prob[r]) != set(key):
                raise SystemExit(f"[FAIL] OOF {r} 不完整")
            pr = np.array([prob[r][k] for k in key]); oof[r] = round(float(roc_auc_score(y_all, pr)), 6)
            with open(REPO / "srp/stage2_instances" / f"pair_score_gnn_{a.tag}_{r}.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["scene", "group", "gid_x", "gid_y", "same_obj", "prob_V0"])
                for i, (sc, gx, gy) in enumerate(key):
                    w.writerow([sc, grp[sc], gx, gy, y_all[i], f"{pr[i]:.6f}"])
        print(f"OOF AUC：es {oof['es']}  best {oof['best']}  耗時 {(time.time()-t0)/60:.1f} 分", flush=True)
    else:
        rv = np.random.default_rng(a.seed * 1000); nv = max(1, int(round(len(scenes) * a.val_frac)))
        pick = set(rv.choice(len(scenes), nv, replace=False).tolist())
        s_va = [scenes[i] for i in sorted(pick)]; s_tr = [scenes[i] for i in range(len(scenes)) if i not in pick]
        es_sd, es_i, b_sd, b_i, curve, merged = train_one(a, D, s_tr, s_va, 0)
        for r, sd, info in (("es", es_sd, es_i), ("best", b_sd, b_i)):
            torch.save(dict(state_dict=sd, fold="full", rule=r, model="model_v2.EdgeGNN", dim=a.dim, layers=a.layers, norm=MD.NORM,
                            dropout=MD.DROPOUT, tag=a.tag, seed=a.seed, info=info), HERE / f"ckpt_{a.tag}_full_{r}.pt")
        curves = [("full",) + c for c in curve]; oof = None
        meta_runs.append(dict(fold="full", n_train=len(s_tr), n_val=len(s_va), val_scenes=s_va, es=es_i, best=b_i,
                              batches_merged_small=merged[0], tail_edges_untrained=merged[1]))
        print(f"full: es ep{es_i['epoch']}（val {es_i['val_loss']:.4f}）  best ep{b_i['epoch']}（val {b_i['val_loss']:.4f}）", flush=True)
    with open(outs[0], "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["fold", "epoch", "train_loss", "val_loss", "val_auc", "lr", "grad_norm_max_pre_clip"])
        for c in curves:
            w.writerow([c[0], c[1], f"{c[2]:.6f}", f"{c[3]:.6f}", f"{c[4]:.6f}", f"{c[5]:.3e}", f"{c[6]:.4f}"])
    outs[1].write_text(json.dumps(dict(
        script="srp/stage5_gnn/train_cv3.py", model="model_v2.EdgeGNN", when=datetime.now().isoformat(timespec="seconds"), device=TR.DEV,
        args=vars(a), excluded=sorted(excl), n_pairs=len(key), n_scenes=len(scenes), runs=meta_runs, oof_auc=oof,
        secs=round(time.time() - t0, 1), lr_t_max=TR.LR_T_MAX if a.sched == "cosine" else None,
        plateau="ReduceLROnPlateau(mode=min, factor=0.5, patience=plateau_patience, threshold=1e-4 rel, cooldown=0)" if a.sched == "plateau" else None,
        rules=dict(es=f"早停 P={a.es_patience}（創新低＝低於最佳 1e-6）", best="全程驗證最佳"),
        cache=str(TR.CACHE.relative_to(REPO))), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
