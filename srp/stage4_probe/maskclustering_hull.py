#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""maskclustering_hull.py — 在免深度 visual hull 上試 MaskClustering(PKU-EPIC/MaskClustering @ eb2d41c)。

★ 新檔(2026-11-25,使用者確認規格)。唯讀上游;只寫新 root
  data/eval/srp_hull_maskclust_v1_am1/、srp_hull_maskclust_v2_am1/ 與 srp/stage4_probe/RESULT_maskclustering_hull.md。

原則:能直接 import 的函式一行不改(以 md5 核對原檔);只換掉需要深度的部分。
  直接 import(不改):graph/construction.py 的 process_masks / get_observer_num_thresholds / init_nodes、
                      graph/iterative_clustering.py 的 iterative_clustering、
                      utils/post_process.py 的 filter_point / merge_overlapping_objects。
  替身模組:open3d、pytorch3d(本環境沒有;上面這些函式實際執行時不會呼叫它們,只為了讓 import 通過)。
  換掉的部分(本檔實作):
    - 遮罩 → 點(原 turn_mask_to_point,要深度):改為「該遮罩是第一張遮罩的像素」對到的最前表面 voxel
      (srp_voxel_clipidx_am1 的 e_first>0)。不做 3 cm 降取樣、bbox 裁切、ball query、coverage 過濾(無深度,不適用)。
    - denoise(原 open3d):sklearn DBSCAN(eps 0.04, min_samples 4)+ 依 open3d 定義自寫統計離群去除(nb 20, std 2.0);
      之後仍套原 FEW_POINTS_THRESHOLD 25。
    - build_point_in_mask_matrix(原 L22–61 會呼叫反投影):照抄邏輯,輸入換成上述遮罩點集。
    - dbscan_process(原 open3d):sklearn DBSCAN(eps 0.1, min_samples 4),標籤 +1 後含雜訊群,照原程式。
    - 場景點 = hull 表面 voxel 中心(順序 = np.nonzero(surface));幀 = A-3 的 12 視角。
  ⚠ sklearn 的 min_samples 包含點本身;open3d cluster_dbscan 的 min_points 定義本檔未逐行核對 → 可能差 1 點。
版本:
  v1 照原樣:同一視角被 ≥2 張遮罩對到的 voxel 算 boundary point,所有視角排除(原 L53/L58/L59/L102)。
  v2(本檔改動,非原作):同一視角被多張遮罩對到時,歸給在該 voxel 上像素最多的那張,不產生 boundary point。
轉成標籤圖:一個 voxel 屬於多個最終物體時,歸給遮罩數最多的物體(本檔規則),另計數。
門檻全部照 configs/scannet.json 與程式內常數。
用法:./maskclustering_hull.py <scene> [...]   (結果寫 instances.npz;彙總另由 --report 產生)
"""
import argparse
import hashlib
import json
import sys
import types
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
MC = Path("/tmp/rs_code/PKU-EPIC_MaskClustering")
MC_FILES = {"graph/construction.py": None, "graph/iterative_clustering.py": None,
            "graph/node.py": None, "utils/post_process.py": None, "configs/scannet.json": None}
for f in MC_FILES:
    MC_FILES[f] = hashlib.md5((MC / f).read_bytes()).hexdigest()
# ── 替身模組(只為 import 通過)──
_o3d = types.ModuleType("open3d"); _o3d.geometry = types.SimpleNamespace(); _o3d.utility = types.SimpleNamespace()
sys.modules.setdefault("open3d", _o3d)
_p3 = types.ModuleType("pytorch3d"); _p3ops = types.ModuleType("pytorch3d.ops"); _p3ops.ball_query = None
sys.modules.setdefault("pytorch3d", _p3); sys.modules.setdefault("pytorch3d.ops", _p3ops)
sys.path.insert(0, str(MC))
from graph.construction import process_masks, get_observer_num_thresholds, init_nodes   # noqa: E402
from graph.iterative_clustering import iterative_clustering                               # noqa: E402
from utils.post_process import filter_point, merge_overlapping_objects                    # noqa: E402
sys.path.pop(0)

EVAL = REPO / "data" / "eval"
HULL = "srp_hull_mv2_v12_am1"
CLIPIDX = "srp_voxel_clipidx_am1"
CFG = json.loads((MC / "configs/scannet.json").read_text())
FEW_POINTS_THRESHOLD = 25          # mask_backprojection.py L10
OUT = {"v1": "srp_hull_maskclust_v1_am1", "v2": "srp_hull_maskclust_v2_am1"}


def stat_outlier_keep(P, nb=20, std_ratio=2.0):
    """open3d remove_statistical_outlier 的定義:每點到 nb 個最近鄰的平均距離 d_i;
    保留 d_i <= mean(d) + std_ratio·std(d)。點數不足 nb+1 時用 n−1 個鄰居。"""
    n = len(P)
    if n < 2:
        return np.arange(n)
    k = min(nb, n - 1)
    d, _ = cKDTree(P).query(P, k=k + 1)
    di = d[:, 1:].mean(1)
    return np.where(di <= di.mean() + std_ratio * di.std())[0]


def denoise(P):
    """照 utils/geometry.py L9–24:DBSCAN(0.04, 4) 標籤 +1(雜訊=0 也是一群),丟掉 <20% 的群,再統計離群去除。"""
    lab = DBSCAN(eps=0.04, min_samples=4).fit_predict(P) + 1
    cnt = np.bincount(lab); keep = np.ones(len(lab), bool)
    for i in range(len(cnt)):
        if cnt[i] < 0.2 * len(lab):
            keep[lab == i] = False
    rem = np.where(keep)[0]
    return rem[stat_outlier_keep(P[rem])]


class _P:
    def __init__(self, pts):
        self.points = pts


def run(sc, ver):
    hz = np.load(EVAL / HULL / sc / "hull.npz")
    surf = hz["surface"].astype(bool); gm = hz["grid_min"].astype(float); vs = float(hz["voxel_size"])
    vox = np.array(np.nonzero(surf)).T; M = len(vox); C = gm + (vox + 0.5) * vs
    z = np.load(EVAL / CLIPIDX / sc / "clipidx.npz")
    if int(z["n_surf"]) != M:
        raise ValueError(f"{sc}: clipidx n_surf 不符")
    views = [str(v) for v in z["views"]]
    ev, ep, em, ef = z["e_v"].astype(int), z["e_p"].astype(int), z["e_m"].astype(int), z["e_first"].astype(int)
    sel = ef > 0
    ev, ep, em, ef = ev[sel], ep[sel], em[sel], ef[sel]
    # v2:同一 (視角, voxel) 只留像素最多的那張
    if ver == "v2":
        order = np.lexsort((-ef, ep, ev)); ev, ep, em, ef = ev[order], ep[order], em[order], ef[order]
        key = ev * (M + 1) + ep; first = np.ones(len(key), bool); first[1:] = key[1:] != key[:-1]
        ev, ep, em, ef = ev[first], ep[first], em[first], ef[first]
    frame_list = views
    point_in_mask_matrix = np.zeros((M, len(frame_list)), dtype=np.uint16)
    point_frame_matrix = np.zeros((M, len(frame_list)), dtype=bool)
    boundary_points = set(); global_frame_mask_list = []; mask_point_clouds = {}
    n_mask_raw = n_mask_few = 0
    for fi, fid in enumerate(frame_list):
        mask_dict = {}
        for m in np.unique(em[ev == fi]):
            pts = np.unique(ep[(ev == fi) & (em == m)]); n_mask_raw += 1
            if len(pts) < FEW_POINTS_THRESHOLD:
                n_mask_few += 1; continue
            pts = pts[denoise(C[pts])]
            if len(pts) < FEW_POINTS_THRESHOLD:
                n_mask_few += 1; continue
            mask_dict[int(m) + 1] = set(pts.tolist())          # 遮罩 id 從 1 起(0 = 無遮罩)
        frame_point_ids = set().union(*mask_dict.values()) if mask_dict else set()
        if not frame_point_ids:
            continue
        # ── 照抄 construction.py L49–59 ──
        point_frame_matrix[list(frame_point_ids), fi] = True
        appeared = set(); fb = set()
        for mid, ids in mask_dict.items():
            fb.update(ids.intersection(appeared))
            mask_point_clouds[f"{fid}_{mid}"] = ids
            point_in_mask_matrix[list(ids), fi] = mid
            appeared.update(ids)
            global_frame_mask_list.append((fid, mid))
        point_in_mask_matrix[list(fb), fi] = 0
        boundary_points.update(fb)
    if not global_frame_mask_list:
        raise RuntimeError(f"{sc}: 0 張遮罩")
    args = types.SimpleNamespace(debug=False, **CFG)
    visible_frames, contained_masks, underseg = process_masks(frame_list, global_frame_mask_list, point_in_mask_matrix,
                                                              boundary_points, mask_point_clouds, args)
    thr = get_observer_num_thresholds(visible_frames)
    nodes = init_nodes(global_frame_mask_list, visible_frames, contained_masks, underseg, mask_point_clouds)
    if not nodes:
        raise RuntimeError(f"{sc}: 0 個節點")
    objs = iterative_clustering(nodes, thr, args.view_consensus_threshold, False)
    # ── 後處理(照 post_process.py L173–194;dbscan_process 換 sklearn)──
    tp, tb, tm = [], [], []
    for node in objs:
        if len(node.mask_list) < 2:
            continue
        pid = np.array(list(node.point_ids))
        lab = DBSCAN(eps=0.1, min_samples=4).fit_predict(C[pid]) + 1
        pl, il = [], []
        for i in range(len(np.bincount(lab))):
            r = np.where(lab == i)[0]
            if len(r):
                pl.append(_P(C[pid[r]])); il.append(pid[r])
        a, b, c = filter_point(point_frame_matrix, node, pl, il, mask_point_clouds, frame_list, args)
        tp += a; tb += b; tm += c
    tp, tm = merge_overlapping_objects(tp, tb, tm, overlapping_ratio=0.8)
    owner = np.zeros(M, np.int32); nm = np.zeros(M, np.int32); conflict = 0
    for k, (pids, ml) in enumerate(sorted(zip(tp, tm), key=lambda x: -len(x[1]))):
        pids = np.asarray(pids, int)
        conflict += int((owner[pids] > 0).sum())
        free = pids[owner[pids] == 0]; owner[free] = k + 1; nm[free] = len(ml)
    labels = np.zeros(surf.shape, np.int32); labels[tuple(vox.T)] = owner
    meta = dict(script="maskclustering_hull.py", version=ver, when=datetime.now().isoformat(timespec="seconds"),
                maskclustering_commit="eb2d41c", maskclustering_md5=MC_FILES, config=CFG, hull_root=HULL, clipidx_root=CLIPIDX,
                n_surf=M, n_mask_raw=n_mask_raw, n_mask_lt25=n_mask_few, n_mask_used=len(global_frame_mask_list),
                n_boundary_points=len(boundary_points), n_underseg=len(underseg), n_nodes=len(nodes),
                n_clusters=len(objs), n_objects=len(tp), n_conflict_voxels=conflict,
                n_labeled=int((owner > 0).sum()), observer_thresholds=[float(x) for x in thr])
    out = EVAL / OUT[ver] / sc; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "instances.npz", labels=labels, grid_min=hz["grid_min"], voxel_size=hz["voxel_size"],
                        occupancy=hz["occupancy"], build_meta=json.dumps(dict(meta, hull_root=HULL), ensure_ascii=False))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    for sc in a.scenes:
        for ver in ("v1", "v2"):
            m = run(sc, ver)
            print(json.dumps({k: m[k] for k in ("version", "n_surf", "n_mask_raw", "n_mask_lt25", "n_mask_used", "n_boundary_points",
                                                 "n_underseg", "n_nodes", "n_clusters", "n_objects", "n_conflict_voxels", "n_labeled")} | {"scene": sc},
                             ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
