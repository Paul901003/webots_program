#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""train_v3.py — 合併 GNN v3 訓練(DESIGN_merge_gnn_v3_20261127.md §9 步驟 3)。新檔(2026-11-27);train_cv4.py 不改。

訓練流程照 train_cv4.py(使用者 11-26 對 c4 的設定):5-fold GroupKFold(依場景)、每 fold 訓練場抽 val-frac 當驗證(rng(seed*1000+fi))、
  AdamW、ReduceLROnPlateau(factor 0.5)、precise-BN(驗證前用整個訓練集重估 BN 統計)、BCE、epochs 100、es-patience 10、存 es 與 best。
與 cv4 的差別(依設計文件):
  - 資料 = data/eval/gnn_graph_v3/<場>.npz(build_graph_v3.py);模型 = model_v3.MergeGNN3。
  - 損失只算 e_y ∈ {0,1} 的邊;e_y = −1(無物體)/ −2(GEX)不進損失,但推論時照樣打分(合併要用全部候選邊)。
  - 邊特徵與節點純量用「該 fold 訓練場」的平均/標準差標準化(SPG 附錄 A:邊特徵以訓練集 mean/std 正規化)。
  - 邊與邊特徵已對稱,不做 x/y 交換增強,推論不取兩向平均。
輸出(任一已存在則 raise):ckpt_<tag>_fold{i}_{es,best}.pt、srp/stage2_instances/pair_score_gnn_<tag>_{es,best}.csv(scene,group,gid_x,gid_y,same_obj,prob_V0;含 −1/−2 邊)、
  loss_curve_<tag>.csv、train_meta_<tag>.json。
用法:./train_v3.py --tag v3_pbn_lr1e4 --lr 1e-4 --precise-bn [--scenes srp/stage5_gnn/scenes_mk_4350.txt] [--epochs 100]
"""
import argparse, copy, csv, json, os, sys, time
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import model as M0                 # noqa: E402
from model_v3 import MergeGNN3     # noqa: E402
from model_v4 import MergeGNN4     # noqa: E402
MODELS = {"v3": MergeGNN3, "v4": MergeGNN4}   # opt-in --model(2026-11-27),預設 v3 = 原行為
ARCH = MergeGNN3
G = REPO / "data" / "eval" / os.environ.get("GNN_GRAPH_DIR", "gnn_graph_v3")   # opt-in(2026-11-28):預設不變
DEV = "cuda" if torch.cuda.is_available() else "cpu"


def load(sc):
    z = np.load(G / f"{sc}.npz"); return {k: z[k] for k in z.files if k != "build_meta"}


def collate(ds, nrm):
    n_x, n_b, cl, scl, ef, es_, ed_, ys, ei = [], [], [], [], [], [], [], [], [[], []]
    off = 0
    for d in ds:
        nn_ = len(d["n_gid"])
        for j in range(nn_):
            p0, p1 = d["n_ptr"][j], d["n_ptr"][j + 1]
            n_x.append(d["n_xyz"][p0:p1].astype(np.float32)); n_b.append(np.full(p1 - p0, off + j, np.int64))
        cl.append(d["n_clip"]); scl.append((d["n_scalar"] - nrm["ns_m"]) / nrm["ns_s"])
        ef.append((d["e_feat"] - nrm["ef_m"]) / nrm["ef_s"]); s, t = d["e_src"] + off, d["e_dst"] + off
        es_.append(s); ed_.append(t); ys.append(d["e_y"])
        ei[0].append(np.stack([s, t], 1).reshape(-1)); ei[1].append(np.stack([t, s], 1).reshape(-1))
        off += nn_
    T = lambda a, dt: torch.as_tensor(np.concatenate(a) if isinstance(a, list) else a, dtype=dt, device=DEV)
    return dict(n_x=T(n_x, torch.float32), n_batch=T(n_b, torch.long), n_nodes=off, n_clip=T(cl, torch.float32),
                n_scalar=T(scl, torch.float32), e_feat=T(ef, torch.float32), e_src=T(es_, torch.long), e_dst=T(ed_, torch.long),
                edge_index=torch.stack([T(ei[0], torch.long), T(ei[1], torch.long)]), y=T(ys, torch.float32))


def norm_stats(D, s_tr):
    ef = np.concatenate([D[s]["e_feat"] for s in s_tr]); ns = np.concatenate([D[s]["n_scalar"] for s in s_tr])
    return dict(ef_m=ef.mean(0), ef_s=ef.std(0) + 1e-6, ns_m=ns.mean(0), ns_s=ns.std(0) + 1e-6)


def batches(D, scenes, bs, order=None):
    idx = range(len(scenes)) if order is None else order
    L = [scenes[i] for i in idx]
    for b0 in range(0, len(L), bs):
        yield [D[s] for s in L[b0:b0 + bs]]


def lossf(z, y):
    m = y >= 0
    return nn.functional.binary_cross_entropy_with_logits(z[m], y[m]) if m.any() else None


def precise_bn(net, D, s_tr, bs, nrm):
    m = copy.deepcopy(net)
    for mod in m.modules():
        if isinstance(mod, nn.BatchNorm1d):
            mod.reset_running_stats(); mod.momentum = None
    m.train()
    with torch.no_grad():
        for b in batches(D, s_tr, bs):
            d = collate(b, nrm)
            if len(d["y"]) >= 2:
                m(d)
    m.eval(); return m


def train_one(a, D, s_tr, s_va, fi):
    nrm = norm_stats(D, s_tr)
    net = ARCH(dim=a.dim, layers=a.layers).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr)
    sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=a.plateau_patience)
    rng = np.random.default_rng(a.seed + fi)
    best = dict(vl=float("inf"), ep=-1); best_sd = None
    es = dict(vl=float("inf"), ep=-1, bad=0, triggered=False, trigger_ep=None); es_sd = None; curve = []
    for ep in range(a.epochs):
        net.train(); tl = nb = 0
        for b in batches(D, s_tr, a.batch_scenes, rng.permutation(len(s_tr))):
            d = collate(b, nrm)
            if len(d["y"]) < 2:
                continue
            L = lossf(net(d), d["y"])
            if L is None:
                continue
            opt.zero_grad(); L.backward(); opt.step(); tl += float(L); nb += 1
        evn = precise_bn(net, D, s_tr, a.batch_scenes, nrm) if a.precise_bn else net.eval()
        with torch.no_grad():
            zs, yv = [], []
            for b in batches(D, s_va, a.batch_scenes):
                d = collate(b, nrm)
                if len(d["y"]) == 0:
                    continue
                zs.append(evn(d)); yv.append(d["y"])
            z = torch.cat(zs); y = torch.cat(yv); m = y >= 0
            vl = float(nn.functional.binary_cross_entropy_with_logits(z[m], y[m])); va = roc_auc_score(y[m].cpu().numpy(), torch.sigmoid(z[m]).cpu().numpy())
        lr_now = opt.param_groups[0]["lr"]; sch.step(vl); curve.append((ep + 1, tl / max(nb, 1), vl, va, lr_now))
        sd = None
        if vl < best["vl"] - 1e-6:
            best.update(vl=vl, ep=ep + 1); sd = {k: v.detach().clone() for k, v in evn.state_dict().items()}; best_sd = sd
        if not es["triggered"]:
            if vl < es["vl"] - 1e-6:
                es.update(vl=vl, ep=ep + 1, bad=0); es_sd = sd if sd is not None else {k: v.detach().clone() for k, v in evn.state_dict().items()}
            else:
                es["bad"] += 1
                if es["bad"] >= a.es_patience:
                    es.update(triggered=True, trigger_ep=ep + 1)
    if not es["triggered"]:
        es_sd = best_sd
    vas = {c[0]: c[3] for c in curve}
    return (es_sd, dict(epoch=es["ep"], val_loss=round(es["vl"], 6), val_auc=round(float(vas[es["ep"]]), 6), triggered=es["triggered"], trigger_epoch=es["trigger_ep"]),
            best_sd, dict(epoch=best["ep"], val_loss=round(best["vl"], 6), val_auc=round(float(vas[best["ep"]]), 6)), curve, nrm)


def predict(a, sd, D, scenes, nrm):
    net = ARCH(dim=a.dim, layers=a.layers).to(DEV); net.load_state_dict(sd); net.eval(); out = {}
    with torch.no_grad():
        for i0 in range(0, len(scenes), a.batch_scenes):
            ss = scenes[i0:i0 + a.batch_scenes]; d = collate([D[s] for s in ss], nrm)
            p = torch.sigmoid(net(d)).cpu().numpy() if len(d["y"]) else np.zeros(0); j = 0
            for s in ss:
                for k in range(len(D[s]["e_y"])):
                    out[(s, int(D[s]["n_gid"][D[s]["e_src"][k]]), int(D[s]["n_gid"][D[s]["e_dst"][k]]))] = (float(p[j]), int(D[s]["e_y"][k])); j += 1
            if j != len(p):
                raise SystemExit(f"[FAIL] 回填 {j} != {len(p)}")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--scenes", default=str(HERE / "scenes_mk_4350.txt")); ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--plateau-patience", type=int, default=5); ap.add_argument("--es-patience", type=int, default=10)
    ap.add_argument("--dim", type=int, default=128); ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--batch-scenes", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", type=int, default=5); ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--precise-bn", action="store_true")
    ap.add_argument("--model", choices=list(MODELS), default="v3")
    ap.add_argument("--norm", choices=["bn", "ln"], default="bn")   # opt-in(2026-11-28):ln = LayerNorm;預設 bn = 原行為
    a = ap.parse_args()
    M0.NORM = a.norm
    global ARCH
    ARCH = MODELS[a.model]
    outs = [HERE / f"loss_curve_{a.tag}.csv", HERE / f"train_meta_{a.tag}.json"] + \
           [HERE / f"ckpt_{a.tag}_fold{i}_{r}.pt" for i in range(a.folds) for r in ("es", "best")] + \
           [REPO / "srp/stage2_instances" / f"pair_score_gnn_{a.tag}_{r}.csv" for r in ("es", "best")]
    for f_ in outs:
        if f_.exists():
            raise SystemExit(f"[FAIL] {f_} 已存在")
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    scenes = sorted(Path(a.scenes).read_text().split())
    miss = [s for s in scenes if not (G / f"{s}.npz").is_file()]
    if miss:
        raise SystemExit(f"[FAIL] {len(miss)} 場沒有圖,如 {miss[:3]}")
    D = {s: load(s) for s in scenes}; grp = {s: s.split("_")[0][:-1] for s in scenes}
    ne = sum(len(D[s]["e_y"]) for s in scenes); nl = sum(int((D[s]["e_y"] >= 0).sum()) for s in scenes)
    print(f"cv {a.tag}: {len(scenes)} 場 / 邊 {ne}(進損失 {nl})lr {a.lr} plateau preciseBN {a.precise_bn}", flush=True)
    t0 = time.time(); prob = {"es": {}, "best": {}}; runs, curves = [], []
    sc_arr = np.array(scenes)
    for fi, (tr, te) in enumerate(GroupKFold(n_splits=a.folds).split(np.zeros(len(scenes)), groups=sc_arr)):
        s_tr = sorted(sc_arr[tr].tolist()); s_te = sorted(sc_arr[te].tolist())
        rv = np.random.default_rng(a.seed * 1000 + fi); nv = max(1, int(round(len(s_tr) * a.val_frac)))
        pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
        s_va = [s_tr[i] for i in sorted(pick)]; s_tr = [s_tr[i] for i in range(len(s_tr)) if i not in pick]
        if set(s_va) & set(s_tr) or (set(s_va) | set(s_tr)) & set(s_te):
            raise SystemExit("[FAIL] 訓練/驗證/測試場有交集")
        es_sd, es_i, b_sd, b_i, curve, nrm = train_one(a, D, s_tr, s_va, fi)
        for r, sd, info in (("es", es_sd, es_i), ("best", b_sd, b_i)):
            torch.save(dict(state_dict=sd, fold=fi, rule=r, model=f"{ARCH.__module__}.{ARCH.__name__}", dim=a.dim, layers=a.layers, norm=nrm, tag=a.tag, info=info),
                       HERE / f"ckpt_{a.tag}_fold{fi}_{r}.pt")
            p = predict(a, sd, D, s_te, nrm)
            if set(p) & set(prob[r]):
                raise SystemExit("[FAIL] 同一邊被預測兩次")
            prob[r].update(p)
        curves += [(fi,) + c for c in curve]
        runs.append(dict(fold=fi, n_train=len(s_tr), n_val=len(s_va), n_test=len(s_te), es=es_i, best=b_i))
        print(f"  fold {fi}: es ep{es_i['epoch']}(val {es_i['val_loss']:.4f},觸發 {es_i['trigger_epoch']}) best ep{b_i['epoch']}(val {b_i['val_loss']:.4f}) {(time.time()-t0)/60:.1f} 分", flush=True)
    oof = {}
    for r in ("es", "best"):
        if len(prob[r]) != ne:
            raise SystemExit(f"[FAIL] OOF {r} 筆數 {len(prob[r])} != {ne}")
        ks = sorted(prob[r]); yl = np.array([prob[r][k][1] for k in ks]); pr = np.array([prob[r][k][0] for k in ks]); m = yl >= 0
        oof[r] = round(float(roc_auc_score(yl[m], pr[m])), 6)
        with open(REPO / "srp/stage2_instances" / f"pair_score_gnn_{a.tag}_{r}.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["scene", "group", "gid_x", "gid_y", "same_obj", "prob_V0"])
            for (sc, gx, gy), (pp, yy) in sorted(prob[r].items()):
                w.writerow([sc, grp[sc], min(gx, gy), max(gx, gy), yy, f"{pp:.6f}"])
    print(f"OOF AUC(只算 y∈{{0,1}}):es {oof['es']} best {oof['best']} 耗時 {(time.time()-t0)/60:.1f} 分", flush=True)
    with open(outs[0], "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["fold", "epoch", "train_loss", "val_loss", "val_auc", "lr"])
        for c in curves:
            w.writerow([c[0], c[1], f"{c[2]:.6f}", f"{c[3]:.6f}", f"{c[4]:.6f}", f"{c[5]:.3e}"])
    outs[1].write_text(json.dumps(dict(script="srp/stage5_gnn/train_v3.py", model=f"{ARCH.__module__}.{ARCH.__name__}", when=datetime.now().isoformat(timespec="seconds"),
                                       device=DEV, args=vars(a), graph_dir=str(G.relative_to(REPO)), n_scenes=len(scenes), n_edges=ne, n_edges_in_loss=nl,
                                       runs=runs, oof_auc=oof, secs=round(time.time() - t0, 1), norm_bn=M0.NORM), ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
