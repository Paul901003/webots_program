#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_iou_gtbbox.py — 網路最終實例 vs 訓練用 GT 長框的 3D IoU 評估(新檔,2026-12-12,使用者同意規格)。

拿什麼:
  預測 data/eval/srp_hull_predbboxgrow_<TAG>p9_drop50_<g>/<場>/instances.npz(5-fold 交叉驗證輸出)
  GT   data/eval/srp_hull_gtbboxgrow_am1/<場>/instances.npz(訓練標籤同一份)
  兩者 labels 同編號:1..N 實例/物體、N+1 重疊、N+2 邊界、0 未涵蓋;N = build_meta.labelmap 數。
兩段(--stage,使用者 2026-12-12「兩個都報、後處理用 C」):
  final(後處理完,下游用):預測 = 上述 drop50 重長框;voxel 集合 = hull occupancy;
        重疊 N+1 → 給 overlap_members 成員中 inst_zc 最高者(同夾取規則,11-27);邊界 N+2、0 → 不算任何實例。
  merge(模型直接,網路合併 p>0.9):預測 = data/eval/srp_hull_divB_t101_<TAG>p9_<g>;voxel 集合 = 預測有群號(>0)的 voxel;
        實例 = labels 中出現的非 0 編號。
  兩段的 GT 一律:1..N 為物體,0/N+1/N+2 不算任何物體;GT 物體數 = labelmap 數(該段 voxel 集合內 0 voxel 的物體仍計入分母)。
做什麼:
  每場算 IoU[i,j] = |實例 i ∩ 物體 j| / |實例 i ∪ 物體 j|(voxel);
  Hungarian 一對一(IoU 總和最大),IoU ≥ 門檻才算對;門檻 0.5、0.25(ScanNet);無信心分數故不用貪婪排序、不算 AP;不設最小尺寸。
一致性(不符 raise):grid_min/voxel_size/shape/occupancy 相同;實例數 = 預測 labelmap 數;物體數 = GT labelmap 數。
用法:
  eval_iou_gtbbox.py --tag occmalisBCEmpdp005 --stage final|merge [--per-group 5] [--verbose] [--selftest] [--out <csv前綴>]
  --selftest:預測改讀 GT 本身(recall/precision 必為 1)。
輸出:<前綴>_obj.csv(每 GT 物體)、<前綴>_inst.csv(每預測實例)、<前綴>_scene.csv(每場其他 voxel 數)、<前綴>_meta.json。
"""
import argparse, csv, json, time
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO = Path(__file__).resolve().parents[3]
EV = REPO / "data" / "eval"
GT_ROOT = "srp_hull_gtbboxgrow_am1"
SCENES = REPO / "srp" / "stage5_gnn" / "scenes_mk_4350.txt"
THS = (0.5, 0.25)


def group_of(sc):
    return sc.split("_")[0].rstrip("0123456789")


def load(root, sc):
    z = np.load(EV / root / sc / "instances.npz", allow_pickle=True)
    bm = json.loads(str(z["build_meta"]))
    return z, bm["labelmap"]


def resolve_overlap(z, Np):
    """final 段:重疊 N+1 → overlap_members 成員中 inst_zc 最高者(夾取規則)。回傳新 labels 與被改派 voxel 數。"""
    lab = z["labels"].astype(np.int64).copy(); ov = lab == Np + 1
    if not ov.any(): return lab, 0
    mem = z["overlap_members"]; mem = mem[..., None] if mem.ndim == 3 else mem
    zc = np.asarray(z["inst_zc"], float)
    if len(zc) != Np: raise ValueError("inst_zc 長度 ≠ 實例數")
    m = mem[ov]; best = np.full(m.shape[0], -1); bz = np.full(m.shape[0], -np.inf)
    for i in range(Np):
        has = (m[:, i // 64] >> np.uint64(i % 64)) & np.uint64(1)
        upd = (has == 1) & (zc[i] > bz); best[upd] = i; bz[upd] = zc[i]
    if (best < 0).any(): raise ValueError("重疊 voxel 沒有任何成員")
    lab[ov] = best + 1
    return lab, int(ov.sum())


def scene_eval(sc, pred_root, stage):
    g = group_of(sc)
    zg, lmg = load(GT_ROOT, sc)
    Ng = len(lmg)
    if pred_root == GT_ROOT:
        zp, Np, Pfull, nres = zg, Ng, zg["labels"].astype(np.int64), 0
    elif stage == "final":
        zp, lmp = load(pred_root.format(g=g), sc); Np = len(lmp)
        Pfull, nres = resolve_overlap(zp, Np)
    else:
        zp = np.load(EV / pred_root.format(g=g) / sc / "instances.npz", allow_pickle=True)
        raw = zp["labels"].astype(np.int64); u = np.unique(raw[raw > 0]); Np = len(u)
        Pfull = np.zeros_like(raw); Pfull[raw > 0] = np.searchsorted(u, raw[raw > 0]) + 1; nres = 0
    for k in ("grid_min", "voxel_size"):
        if not np.allclose(zg[k], zp[k]): raise ValueError(f"{sc}: {k} 不同")
    if zg["labels"].shape != zp["labels"].shape: raise ValueError(f"{sc}: shape 不同")
    if stage == "final" or pred_root == GT_ROOT:
        if "occupancy" in zp.files and not np.array_equal(zg["occupancy"].astype(bool), zp["occupancy"].astype(bool)):
            raise ValueError(f"{sc}: occupancy 不同")
        occ = zg["occupancy"].astype(bool)
    else:
        occ = Pfull > 0
        if (occ & ~zg["occupancy"].astype(bool)).any(): raise ValueError(f"{sc}: 群號 voxel 落在 occupancy 外")
    G = zg["labels"][occ].astype(np.int64); P = Pfull[occ]
    oth_g = int(((G < 1) | (G > Ng)).sum()); oth_p = int(((P < 1) | (P > Np)).sum())
    G = np.where((G >= 1) & (G <= Ng), G, 0); P = np.where((P >= 1) & (P <= Np), P, 0)
    C = np.bincount(P * (Ng + 1) + G, minlength=(Np + 1) * (Ng + 1)).reshape(Np + 1, Ng + 1)
    ps = C[1:, :].sum(1); gs = C[:, 1:].sum(0); I = C[1:, 1:].astype(float)
    U = ps[:, None] + gs[None, :] - I
    IoU = np.divide(I, U, out=np.zeros_like(I), where=U > 0)
    ri, cj = linear_sum_assignment(-IoU) if Np and Ng else (np.array([], int), np.array([], int))
    m_obj = {int(j): (int(i), float(IoU[i, j])) for i, j in zip(ri, cj)}
    m_inst = {int(i): (int(j), float(IoU[i, j])) for i, j in zip(ri, cj)}
    objs = [dict(scene=sc, group=g, obj_id=j + 1, obj_name=lmg[str(j + 1)], gt_vox=int(gs[j]),
                 inst=(m_obj[j][0] + 1 if j in m_obj else 0), iou=round(m_obj[j][1], 4) if j in m_obj else 0.0,
                 **{f"tp{int(t*100)}": int(j in m_obj and m_obj[j][1] >= t) for t in THS}) for j in range(Ng)]
    insts = [dict(scene=sc, group=g, inst_id=i + 1, inst_vox=int(ps[i]),
                  obj=(m_inst[i][0] + 1 if i in m_inst else 0), iou=round(m_inst[i][1], 4) if i in m_inst else 0.0,
                  **{f"tp{int(t*100)}": int(i in m_inst and m_inst[i][1] >= t) for t in THS}) for i in range(Np)]
    srow = dict(scene=sc, group=g, n_gt=Ng, n_pred=Np, occ_vox=int(occ.sum()), gt_other_vox=oth_g, pred_other_vox=oth_p,
                overlap_resolved_vox=nres, gt_zero_obj=int((gs == 0).sum()))
    return objs, insts, srow, IoU


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="occmalisBCEmpdp005")
    ap.add_argument("--per-group", type=int, default=0, help="每組取排序後前 k 場(0=全部)")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--stage", choices=["final", "merge"], default="final")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    S = [l.strip() for l in open(SCENES) if l.strip()]
    if a.per_group:
        S = [s for g in ("stkb", "occb", "nb") for s in sorted(x for x in S if group_of(x) == g)[:a.per_group]]
    pred_root = GT_ROOT if a.selftest else (f"srp_hull_predbboxgrow_{a.tag}p9_drop50_{{g}}" if a.stage == "final" else f"srp_hull_divB_t101_{a.tag}p9_{{g}}")
    out = Path(a.out) if a.out else EV / "srp_iou_gtbbox" / (("selftest" if a.selftest else f"{a.tag}_{a.stage}"))
    out.parent.mkdir(parents=True, exist_ok=True)
    OB, IN, SR = [], [], []; t0 = time.time()
    for sc in S:
        o, i, s, M = scene_eval(sc, pred_root, a.stage); OB += o; IN += i; SR.append(s)
        if a.verbose:
            np.set_printoptions(precision=3, suppress=True)
            print(f"== {sc}  GT {s['n_gt']} 物體 / 預測 {s['n_pred']} 實例;評估 voxel {s['occ_vox']};GT 其他 {s['gt_other_vox']} 預測其他 {s['pred_other_vox']};重疊改派 {s['overlap_resolved_vox']};GT 0-voxel 物體 {s['gt_zero_obj']}")
            print("   IoU[預測實例 × GT 物體]:\n" + "\n".join("   " + str(r) for r in M))
            print("   配對:" + ", ".join(f"{r['obj_name']}←inst{r['inst']}({r['iou']:.3f})" for r in o))
    dt = time.time() - t0
    # 一致性:對的+漏的 = GT;對的+多的 = 預測
    summ = {}
    for g in ("stkb", "occb", "nb"):
        og = [r for r in OB if r["group"] == g]; ig = [r for r in IN if r["group"] == g]
        nG, nP = len(og), len(ig)
        if nG != sum(s["n_gt"] for s in SR if s["group"] == g) or nP != sum(s["n_pred"] for s in SR if s["group"] == g):
            raise ValueError(f"{g}: 列數與 labelmap 數不符")
        d = dict(scenes=sum(1 for s in SR if s["group"] == g), gt=nG, pred=nP,
                 gt_other_vox=sum(s["gt_other_vox"] for s in SR if s["group"] == g),
                 pred_other_vox=sum(s["pred_other_vox"] for s in SR if s["group"] == g),
                 occ_vox=sum(s["occ_vox"] for s in SR if s["group"] == g),
                 overlap_resolved_vox=sum(s["overlap_resolved_vox"] for s in SR if s["group"] == g),
                 gt_zero_obj=sum(s["gt_zero_obj"] for s in SR if s["group"] == g))
        for t in THS:
            k = f"tp{int(t*100)}"; tp = sum(r[k] for r in og)
            if tp != sum(r[k] for r in ig): raise ValueError(f"{g}: TP 物體端≠實例端")
            fn, fp = nG - tp, nP - tp
            rc = tp / nG if nG else 0.0; pr = tp / nP if nP else 0.0
            d[f"@{t}"] = dict(tp=tp, fn=fn, fp=fp, recall=round(rc, 4), precision=round(pr, 4),
                              f1=round(2 * rc * pr / (rc + pr), 4) if rc + pr else 0.0,
                              mean_iou_tp=round(float(np.mean([r["iou"] for r in og if r[k]])), 4) if tp else 0.0)
        summ[g] = d
    for suf, rows in (("_obj.csv", OB), ("_inst.csv", IN), ("_scene.csv", SR)):
        with open(str(out) + suf, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    meta = dict(script="srp/stage5_gnn/eval_mk/eval_iou_gtbbox.py", when=datetime.now().isoformat(timespec="seconds"),
                stage=a.stage, pred_root=pred_root, gt_root=GT_ROOT, scenes_file=str(SCENES.relative_to(REPO)), n_scenes=len(S),
                per_group=a.per_group, thresholds=list(THS), matching="Hungarian 一對一(IoU 總和最大)",
                rule=("final:預測重疊 N+1 給 overlap_members 中 inst_zc 最高者;邊界 N+2、0 不算;voxel 集合 = occupancy" if a.stage == "final"
                      else "merge:voxel 集合 = 預測群號 > 0;實例 = 非 0 編號") + ";GT 0/N+1/N+2 不算任何物體", seconds=round(dt, 1), summary=summ)
    Path(str(out) + "_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False, indent=1))
    print(f"{len(S)} 場,{dt:.1f} 秒 → {out}_*")


if __name__ == "__main__":
    main()
