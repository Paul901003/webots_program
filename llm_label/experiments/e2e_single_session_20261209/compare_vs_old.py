#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""compare_vs_old.py — SPEC_stage2_perception.md 檢查 c1／c2：E2E_RUN 各步產物 vs webots_program/data/eval 舊產物（評估用，可讀舊產物）。★ 新檔（2026-12-09）。
逐步：陣列完全相同與否；不同時給數字（hull voxel 差、群數、實例數、最終實例 vs 舊實例 3D IoU（Hungarian，voxel 集合）、場景圖節點質心差與 on/前後/左右是否相同）。
建圖只比模型輸入欄位（n_gid n_xyz n_ptr n_scalar n_clip n_clip_ok e_src e_dst e_feat）；e_y 等 GT 衍生欄位管線模式刻意不算。
輸出：<run>/compare_vs_old.json。用法：E2E_RUN=<run> compare_vs_old.py <場>"""
import json, os, sys
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

RUN = Path(os.environ["E2E_RUN"]).resolve(); A = RUN / "data" / "eval"; B = Path("/home/cho/webots_program/data/eval")
SGB = Path("/home/cho/webots_program_arm/data/eval")
sc = sys.argv[1]; g = sc.split("_")[0].rstrip("0123456789"); out = {}


def arrs(rel, keys=None):
    a, b = np.load(A / rel, allow_pickle=True), np.load(B / rel, allow_pickle=True)
    ks = keys or [k for k in b.files if k != "build_meta"]
    if keys is None and sorted(set(a.files) - {"build_meta"}) != sorted(ks): raise SystemExit(f"{rel} 欄位不同")
    return {k: (bool(np.array_equal(a[k], b[k])), a[k], b[k]) for k in ks}


def same_all(d):
    return all(v[0] for v in d.values())


# 1 遮罩
vs = sorted(p.name for p in (B / "mobilesamv2_fast" / sc).iterdir()); r = {}
for v in vs:
    ma = sorted(p.name for p in (A / "mobilesamv2_fast" / sc / v / "masks").iterdir()); mb = sorted(p.name for p in (B / "mobilesamv2_fast" / sc / v / "masks").iterdir())
    same = ma == mb and all((cv2.imread(str(A / "mobilesamv2_fast" / sc / v / "masks" / m), 0) == cv2.imread(str(B / "mobilesamv2_fast" / sc / v / "masks" / m), 0)).all() for m in ma)
    r[v] = dict(same=same, n_new=len(ma), n_old=len(mb))
out["1_mobilesamv2"] = dict(same=all(x["same"] for x in r.values()), per_view=r)
# 2 手臂剪影
r = {}
for f in sorted(p.name for p in (B / "srp_arm_masks" / sc).iterdir()):
    x, y = cv2.imread(str(A / "srp_arm_masks" / sc / f), 0), cv2.imread(str(B / "srp_arm_masks" / sc / f), 0); r[f] = int((x != y).sum())
out["2_arm_silhouette"] = dict(same=all(v == 0 for v in r.values()), diff_px=r)
# 3 hull
d = arrs(f"srp_hull_mv2_v12_am1/{sc}/hull.npz", ["occupancy", "observed", "surface", "grid_min", "voxel_size"])
oa, ob = d["occupancy"][1].astype(bool), d["occupancy"][2].astype(bool)
out["3_hull"] = dict(same=same_all(d), occ_new=int(oa.sum()), occ_old=int(ob.sum()), only_new=int((oa & ~ob).sum()), only_old=int((~oa & ob).sum()),
                     surface_same=d["surface"][0])
# 4 MVS
r = {}
for f in sorted(p.name for p in (B / "mvsanywhere" / sc / "r640_dr").glob("depth_*.npz")):
    x = np.load(A / "mvsanywhere" / sc / "r640_dr" / f)["depth"].astype(float); y = np.load(B / "mvsanywhere" / sc / "r640_dr" / f)["depth"].astype(float)
    r[f] = dict(same=bool(np.array_equal(x, y)), mean_abs_mm=round(1000 * float(np.abs(x - y).mean()), 3), median_abs_mm=round(1000 * float(np.median(np.abs(x - y))), 3))
out["4_mvs"] = dict(same=all(v["same"] for v in r.values()), per_view=r)
# 5 修正殼
d = arrs(f"srp_hull_mvssurf_r640f16_am1/{sc}/instances.npz"); la, lb = d["labels"][1] == 1, d["labels"][2] == 1
out["5_mvs_surface"] = dict(same=same_all(d), shell_new=int(la.sum()), shell_old=int(lb.sum()), only_new=int((la & ~lb).sum()), only_old=int((~la & lb).sum()))
# 6 分群
d = arrs(f"srp_hull_semclusterMVSSe2_r640f16_am1_{g}/{sc}/instances.npz")
out["6_sem_cluster"] = dict(same=same_all(d), n_groups_new=int(len(np.unique(d["labels"][1])) - 1), n_groups_old=int(len(np.unique(d["labels"][2])) - 1))
# 7 圖
d = arrs(f"gnn_graph_mvssurf_occ/{sc}.npz", ["n_gid", "n_xyz", "n_ptr", "n_scalar", "n_clip", "n_clip_ok", "e_src", "e_dst", "e_feat"])
out["7_graph"] = dict(same_model_inputs=same_all(d), n_nodes_new=int(len(d["n_gid"][1])), n_nodes_old=int(len(d["n_gid"][2])),
                      n_edges_new=int(len(d["e_src"][1])), n_edges_old=int(len(d["e_src"][2])))
# 8 分數
import csv
pa = {(r_["gid_x"], r_["gid_y"]): r_["prob"] for r_ in csv.DictReader(open(A / "pair_score" / f"pair_score_occmalisBCEmpdp005_pbn_lr1e4_{g}.csv"))}
pb = {(r_["gid_x"], r_["gid_y"]): r_["prob"] for r_ in csv.DictReader(open(Path("/home/cho/webots_program/srp/stage2_instances") / f"pair_score_occmalisBCEmpdp005_pbn_lr1e4_{g}.csv")) if r_["scene"] == sc}
out["8_score"] = dict(same=pa == pb, n_new=len(pa), n_old=len(pb), n_merge_new=sum(float(v) > 0.9 for v in pa.values()), n_merge_old=sum(float(v) > 0.9 for v in pb.values()))
# 9 最終實例
r = {}
for root in ("srp_hull_divB_t101_occmalisBCEmpdp005p9", "srp_hull_predbboxgrow_occmalisBCEmpdp005p9", "srp_hull_divB_t101_occmalisBCEmpdp005p9_drop50", "srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50"):
    d = arrs(f"{root}_{g}/{sc}/instances.npz"); r[root] = same_all(d)
fz = arrs(f"srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50_{g}/{sc}/instances.npz")
la, lb = fz["labels"][1], fz["labels"][2]
na = len(json.loads(str(np.load(A / f"srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50_{g}/{sc}/instances.npz")["build_meta"]))["labelmap"])
nb = len(json.loads(str(np.load(B / f"srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50_{g}/{sc}/instances.npz")["build_meta"]))["labelmap"])
iou = np.zeros((na, nb))
for i in range(na):
    for j in range(nb):
        x, y = la == i + 1, lb == j + 1; iou[i, j] = (x & y).sum() / max((x | y).sum(), 1)
ri, ci = linear_sum_assignment(-iou)
out["9_instances"] = dict(same=all(r.values()), per_root=r, n_inst_new=na, n_inst_old=nb,
                          matched_iou=[dict(new=int(i + 1), old=int(j + 1), iou=round(float(iou[i, j]), 4)) for i, j in zip(ri, ci)])
# 10 場景圖
sa = json.loads((A / "llm_label_sg_pred_occmalisBCEmpdp005p9_drop50_bbox" / sc / "scene_graph.json").read_text())
sb = json.loads((SGB / "llm_label_sg_pred_occmalisBCEmpdp005p9_drop50_bbox" / sc / "scene_graph.json").read_text())
sa.pop("build_meta"); sb.pop("build_meta")
rel = {k: sa[k] == sb[k] for k in ("on", "front_back", "left_right")}
cd = [round(1000 * float(np.linalg.norm(np.array(x["centroid_m"]) - np.array(y["centroid_m"]))), 1) for x, y in zip(sa["nodes"], sb["nodes"])] if len(sa["nodes"]) == len(sb["nodes"]) else None
out["10_scene_graph"] = dict(same=sa == sb, n_nodes_new=len(sa["nodes"]), n_nodes_old=len(sb["nodes"]), relations_same=rel, centroid_diff_mm=cd)
(RUN / "compare_vs_old.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
for k, v in out.items():
    print(k, {kk: vv for kk, vv in v.items() if kk not in ("per_view", "diff_px", "per_root")})
