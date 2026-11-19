#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""train_cv5.py — train_cv4.py 加兩個選項（使用者 2026-11-18 同意：以 plateau／1e-4／precise BN／BCE 為基準做單一變因）。train_cv4.py 不改。
  --sched const：固定學習率，不衰減（不建 scheduler）。
  --norm bn｜ln：模型全部 8 個正規化層用 BatchNorm1d（預設，同 train_cv4）或 LayerNorm（設 model.NORM，model_v2 繼承 model 的 _norm）。
      ln 時不可開 --precise-bn（沒有 BatchNorm）。checkpoint／meta 的 norm 欄記實際值（train_cv4 記的是 model_v2.NORM 的匯入副本，恆為 bn）。
以下為 train_cv4.py 原說明：
train_cv4.py — train_cv3.py 加兩個選項：precise BN 與損失函數（使用者 2026-11-18 確認訓練方法比較第 2、3 項）。train_cv3.py 不改。
新增：
  --precise-bn：每個 epoch 驗證前，複製模型、BatchNorm running stats 重設且 momentum=None（累積平均），用整個訓練集（train mode、
      no_grad、不交換 x/y、批次累積到 ≥2 條邊）重估統計，再以此模型驗證；存下的 es／best 權重即為重估後的模型（OOF 與最終推論都用它）。
      原模型與優化器不受影響（訓練軌跡與不開時相同）。依據：diag_val_jitter（RESULT_diag_val_jitter_A_f0.md，跳動少 45%）。
  --loss bce｜abce｜focal（Lin et al. 2017，讀了 §1–§4、§5.1）：
      bce  ：BCEWithLogits（同 train_cv3）。
      abce ：α-balanced CE（式 3）：α_t＝類別頻率倒數，依「該次訓練場」的邊計算：正例權重 n_neg/N、負例權重 n_pos/N（負例＝不同物體＝稀有類）。
      focal：FL＝−α_t (1−p_t)^γ log p_t（式 5），γ＝--focal-gamma（論文 2），稀有類（負例）α＝--focal-alpha-neg（論文 0.25）、正例 1−α。
      逐邊平均（論文偵測任務是除以被指派的 anchor 數，本任務每條邊都有標籤，取平均）。
  選 epoch：用**該次訓練的損失函數**算驗證損失（使用者 2026-11-18）；另記普通 BCE 的驗證損失（val_bce）僅供參考。
以下為 train_cv3.py 原說明：
train_cv3.py — v2 模型三組訓練設定比較用：一次訓練同時存「早停最佳」與「全程最佳」兩份權重（使用者 2026-11-18 確認）。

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
import model as M0                      # noqa: E402  （_norm 讀 model.NORM）
from model_v2 import EdgeGNN            # noqa: E402

EXCL_DEFAULT = "nb6_scene0111,nb6_scene0056"


def swap(d):
    d2 = dict(d); c = d["e_cat"].copy(); c[d["e_cat"] == 0] = 1; c[d["e_cat"] == 1] = 0; d2["e_cat"] = c
    return d2


def make_loss(a, D, s_tr):
    """回 (loss_fn(logits, y) → 平均損失, 說明 dict)。"""
    bce = nn.BCEWithLogitsLoss(reduction="none")
    if a.loss == "bce":
        return (lambda z, y: bce(z, y).mean()), dict(loss="bce")
    if a.loss == "abce":
        ys = np.concatenate([D[s]["e_y"] for s in s_tr]); npos, nneg = int((ys == 1).sum()), int((ys == 0).sum()); N = npos + nneg
        ap_, an_ = nneg / N, npos / N
        return (lambda z, y: (bce(z, y) * (y * ap_ + (1 - y) * an_)).mean()), dict(loss="abce", alpha_pos=ap_, alpha_neg=an_, n_pos=npos, n_neg=nneg)
    g, an_ = a.focal_gamma, a.focal_alpha_neg

    def fl(z, y):
        ce = bce(z, y); p = torch.sigmoid(z); pt = y * p + (1 - y) * (1 - p)
        return ((y * (1 - an_) + (1 - y) * an_) * (1 - pt) ** g * ce).mean()
    return fl, dict(loss="focal", gamma=g, alpha_neg=an_, alpha_pos=1 - an_)


def precise_bn(net, D, s_tr, bs):
    import copy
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


def train_one(a, D, s_tr, s_va, seed_off):
    """訓練一個模型；回 (es_sd, es_info, best_sd, best_info, curve, merged, loss_info)。"""
    net = EdgeGNN(dim=a.dim, layers=a.layers).to(TR.DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    if a.sched == "cosine":
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=TR.LR_T_MAX)
    elif a.sched == "const":
        sch = None
    else:
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=a.plateau_patience)
    lossf, loss_info = make_loss(a, D, s_tr); plain = nn.BCEWithLogitsLoss()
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
        evn = precise_bn(net, D, s_tr, a.batch_scenes) if a.precise_bn else net
        with torch.no_grad():
            pv, yv, lv, lb, n2 = [], [], 0.0, 0.0, 0
            for b0 in range(0, len(s_va), a.batch_scenes):
                d = TR.collate([D[s] for s in s_va[b0:b0 + a.batch_scenes]], None); out = evn(d)
                lv += float(lossf(out, d["y"])) * len(d["y"]); lb += float(plain(out, d["y"])) * len(d["y"]); n2 += len(d["y"])
                pv.append(torch.sigmoid(out).cpu().numpy()); yv.append(d["y"].cpu().numpy())
        vl = lv / n2; vbce = lb / n2; va = roc_auc_score(np.concatenate(yv), np.concatenate(pv))
        lr_now = opt.param_groups[0]["lr"]
        if a.sched == "plateau":
            sch.step(vl)
        elif a.sched == "cosine":
            sch.step()
        curve.append((ep + 1, tl / nb, vl, va, lr_now, gmax, vbce))
        sd = None
        if vl < best["vl"] - 1e-6:
            best.update(vl=vl, ep=ep + 1); sd = {k: v.detach().clone() for k, v in evn.state_dict().items()}; best_sd = sd
        if not es["triggered"]:
            if vl < es["vl"] - 1e-6:
                es.update(vl=vl, ep=ep + 1, bad=0)
                es_sd = sd if sd is not None else {k: v.detach().clone() for k, v in evn.state_dict().items()}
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
    return es_sd, es_info, best_sd, best_info, curve, merged, loss_info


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
    ap.add_argument("--lr", type=float, required=True); ap.add_argument("--sched", choices=["cosine", "plateau", "const"], required=True)
    ap.add_argument("--plateau-patience", type=int, default=5); ap.add_argument("--clip", type=float, default=0.0)
    ap.add_argument("--es-patience", type=int, default=10); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--dim", type=int, default=128); ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch-scenes", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--exclude", default=EXCL_DEFAULT)
    ap.add_argument("--precise-bn", action="store_true"); ap.add_argument("--loss", choices=["bce", "abce", "focal"], default="bce")
    ap.add_argument("--focal-gamma", type=float, default=2.0); ap.add_argument("--focal-alpha-neg", type=float, default=0.25)
    ap.add_argument("--norm", choices=["bn", "ln"], default="bn")
    a = ap.parse_args()
    if a.norm == "ln":
        if a.precise_bn:
            raise SystemExit("[FAIL] --norm ln 不可配 --precise-bn")
        M0.NORM = "ln"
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
    print(f"{a.mode} {a.tag}: {len(key)} 對 / {len(scenes)} 場（排除 {sorted(excl)}）lr {a.lr} {a.sched} clip {a.clip} loss {a.loss} preciseBN {a.precise_bn} norm {M0.NORM}", flush=True)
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
            es_sd, es_i, b_sd, b_i, curve, merged, linfo = train_one(a, D, s_tr, s_va, fi)
            for r, sd, info in (("es", es_sd, es_i), ("best", b_sd, b_i)):
                torch.save(dict(state_dict=sd, fold=fi, rule=r, model="model_v2.EdgeGNN", dim=a.dim, layers=a.layers, norm=M0.NORM,
                                dropout=MD.DROPOUT, tag=a.tag, seed=a.seed, info=info), HERE / f"ckpt_{a.tag}_fold{fi}_{r}.pt")
                p = predict(a, sd, D, s_te)
                if set(p) & set(prob[r]):
                    raise SystemExit("[FAIL] 同一邊被預測兩次")
                prob[r].update(p)
            curves += [(fi,) + c for c in curve]
            meta_runs.append(dict(fold=fi, n_train=len(s_tr), n_val=len(s_va), n_test=len(s_te), es=es_i, best=b_i, loss_info=linfo,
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
        es_sd, es_i, b_sd, b_i, curve, merged, linfo = train_one(a, D, s_tr, s_va, 0)
        for r, sd, info in (("es", es_sd, es_i), ("best", b_sd, b_i)):
            torch.save(dict(state_dict=sd, fold="full", rule=r, model="model_v2.EdgeGNN", dim=a.dim, layers=a.layers, norm=M0.NORM,
                            dropout=MD.DROPOUT, tag=a.tag, seed=a.seed, info=info), HERE / f"ckpt_{a.tag}_full_{r}.pt")
        curves = [("full",) + c for c in curve]; oof = None
        meta_runs.append(dict(fold="full", n_train=len(s_tr), n_val=len(s_va), val_scenes=s_va, es=es_i, best=b_i, loss_info=linfo,
                              batches_merged_small=merged[0], tail_edges_untrained=merged[1]))
        print(f"full: es ep{es_i['epoch']}（val {es_i['val_loss']:.4f}）  best ep{b_i['epoch']}（val {b_i['val_loss']:.4f}）", flush=True)
    with open(outs[0], "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["fold", "epoch", "train_loss", "val_loss", "val_auc", "lr", "grad_norm_max_pre_clip", "val_bce"])
        for c in curves:
            w.writerow([c[0], c[1], f"{c[2]:.6f}", f"{c[3]:.6f}", f"{c[4]:.6f}", f"{c[5]:.3e}", f"{c[6]:.4f}", f"{c[7]:.6f}"])
    outs[1].write_text(json.dumps(dict(
        script="srp/stage5_gnn/train_cv5.py", model="model_v2.EdgeGNN", norm=M0.NORM, when=datetime.now().isoformat(timespec="seconds"), device=TR.DEV,
        args=vars(a), excluded=sorted(excl), n_pairs=len(key), n_scenes=len(scenes), runs=meta_runs, oof_auc=oof,
        secs=round(time.time() - t0, 1), lr_t_max=TR.LR_T_MAX if a.sched == "cosine" else None,
        plateau="ReduceLROnPlateau(mode=min, factor=0.5, patience=plateau_patience, threshold=1e-4 rel, cooldown=0)" if a.sched == "plateau" else None,
        rules=dict(es=f"早停 P={a.es_patience}（創新低＝低於最佳 1e-6）", best="全程驗證最佳", val_loss="該次訓練的損失函數"),
        precise_bn=bool(a.precise_bn), loss=a.loss,
        cache=str(TR.CACHE.relative_to(REPO))), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
