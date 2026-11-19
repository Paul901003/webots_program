"""gnn_infer.py — 新場景的 GNN 合併機率：候選邊 → 邊點雲特徵 → EdgeGNN（使用者 2026-11-17 確認）。

組成（不改任何既有檔）：
  候選邊 c3：eval_merge_rules.signals(...) 回傳的第 4 項（3D 連通相鄰對），呼叫方式同 merge_div_guard.py main()
    （views＝viewpoints.selected_view_names(12) 排序、Rd=3 圓盤 offs、ker＝ones(KB,KB)、bg＝eval_merge_methods.baseline_groups）。
    ⚠ eval_merge_rules／eval_merge_methods／eval_mask_grouping 在 import 時讀環境變數 HULL_ROOT_NAME、BASE_ROOT、MV2_ROOT、
      CAPTURES_ROOT → 呼叫端必須在 import 本檔前設好；本檔 import 時斷言這四個都已設定。
  邊特徵：scene_sample() 抄自 srp/stage5_gnn/build_edge_dataset.py scene_sample（2026-10-10 版），唯一差別是
    hull／實例根目錄由參數給（原檔寫死常數 HULL、BASE[grp]）；radius 5、不設點數上限（同 gnn_edge_cache build_meta）。
  推論：train.collate ＋ model.EdgeGNN，x/y 兩向各推一次取平均（同 train.py 第 309–323 行）。
輸出 prob_rows()：[(scene, gid_x, gid_y, prob)]，寫成 merge_gbm_guard.load_prob 讀的 CSV 欄位 scene,gid_x,gid_y,same_obj,prob（same_obj 填 -1＝未知）。
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
for k in ("HULL_ROOT_NAME", "BASE_ROOT", "MV2_ROOT", "CAPTURES_ROOT"):
    if k not in os.environ:
        raise RuntimeError(f"import gnn_infer 前須設環境變數 {k}")
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); sys.path.insert(0, str(REPO / "srp" / "stage5_gnn"))
sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_merge_rules as RU           # noqa: E402
import eval_merge_methods as M          # noqa: E402
import viewpoints as VP                 # noqa: E402
import train as TR                      # noqa: E402
from model import EdgeGNN               # noqa: E402

EVAL = REPO / "data" / "eval"
ST26 = ndimage.generate_binary_structure(3, 3)
ST6 = ndimage.generate_binary_structure(3, 1)
RADIUS = 5


def candidate_edges(sc):
    views = sorted(VP.selected_view_names(12))
    Rd = 3; offs = [(dx, dy) for dx in range(-Rd, Rd + 1) for dy in range(-Rd, Rd + 1) if dx * dx + dy * dy <= Rd * Rd]
    ker = np.ones((RU.KB, RU.KB), np.uint8)
    bg = M.baseline_groups(sc, views)
    _, _, _, c3 = RU.signals(sc, views, bg, offs, ker)
    return sorted((min(x, y), max(x, y)) for x, y in c3)


def scene_sample(sc, hull_root, base_root, edges, radius=RADIUS):
    """抄自 build_edge_dataset.scene_sample；edges＝[(x, y, label)]；不設點數上限（rng 不需要）。"""
    hz = np.load(EVAL / hull_root / sc / "hull.npz")
    occ = hz["occupancy"].astype(bool); surf = hz["surface"].astype(bool)
    gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    iz = np.load(EVAL / base_root / sc / "instances.npz"); lab = iz["labels"]
    if not (np.allclose(gm, np.asarray(iz["grid_min"], float)) and abs(vs - float(iz["voxel_size"])) < 1e-12 and lab.shape == occ.shape):
        raise ValueError(f"{sc}: 網格不一致")
    L = lab > 0
    if int((L & ~surf).sum()):
        raise ValueError(f"{sc}: labels 落在 surface 外")
    if int((L & ~occ).sum()):
        raise ValueError(f"{sc}: labels 落在 occupancy 外")
    base_cat = np.full(occ.shape, 255, np.uint8)
    base_cat[occ & surf & ~L] = 2; base_cat[occ & ~surf] = 3; base_cat[occ & surf & L] = 4
    e_xyz, e_cat, e_ptr, e_gid, e_y, e_nraw, e_sub, e_rimc = [], [], [0], [], [], [], [], []
    for (x, y, lbl) in edges:
        mx, my = (lab == x), (lab == y)
        rim = (mx & ndimage.binary_dilation(my, ST26)) | (my & ndimage.binary_dilation(mx, ST26))
        if int(rim.sum()) == 0:
            raise ValueError(f"{sc} ({x},{y}): rim 為空")
        nbhd = ndimage.binary_dilation(rim, ST6, iterations=radius) & occ
        idx = np.array(np.nonzero(nbhd)).T
        cat = base_cat[tuple(idx.T)].copy(); cat[mx[tuple(idx.T)]] = 0; cat[my[tuple(idx.T)]] = 1
        if (cat == 255).any():
            raise ValueError(f"{sc} ({x},{y}): 有點沒分到類別")
        rimc = gm + (np.array(np.nonzero(rim)).T.mean(0) + 0.5) * vs
        xyz = (gm + (idx + 0.5) * vs - rimc) / vs
        e_xyz.append(xyz.astype(np.float16)); e_cat.append(cat); e_ptr.append(e_ptr[-1] + len(xyz))
        e_gid.append((x, y)); e_y.append(lbl); e_nraw.append(len(idx)); e_sub.append(0); e_rimc.append(rimc)
    gids = sorted(int(k) for k in np.unique(lab) if k > 0)
    n_xyz, n_ptr, n_gid, n_nraw, n_cen = [], [0], [], [], []
    for g in gids:
        idx = np.array(np.nonzero(lab == g)).T
        cen = gm + (idx.mean(0) + 0.5) * vs
        n_xyz.append(((gm + (idx + 0.5) * vs - cen) / vs).astype(np.float16)); n_ptr.append(n_ptr[-1] + len(idx))
        n_gid.append(g); n_nraw.append(len(idx)); n_cen.append(cen)
    return dict(e_xyz=np.vstack(e_xyz), e_cat=np.concatenate(e_cat), e_ptr=np.array(e_ptr, np.int64), e_gid=np.array(e_gid, np.int32),
                e_y=np.array(e_y, np.int8), e_nraw=np.array(e_nraw, np.int32), e_sub=np.array(e_sub, np.int8),
                e_rimc=np.array(e_rimc, np.float32), n_xyz=np.vstack(n_xyz), n_ptr=np.array(n_ptr, np.int64),
                n_gid=np.array(n_gid, np.int32), n_nraw=np.array(n_nraw, np.int32), n_cen=np.array(n_cen, np.float32))


def load_net(ckpt):
    ck = torch.load(ckpt, map_location=TR.DEV)
    net = EdgeGNN(dim=ck["dim"], layers=ck["layers"]).to(TR.DEV)
    net.load_state_dict(ck["state_dict"]); net.eval()
    return net, {k: v for k, v in ck.items() if k != "state_dict"}


def predict(net, d):
    """單場特徵 dict → 每條邊機率（兩向平均，同 train.py 推論）。"""
    with torch.no_grad():
        pa = torch.sigmoid(net(TR.collate([d], None))).cpu().numpy()
        d2 = dict(d); c = d["e_cat"].copy(); c[d["e_cat"] == 0] = 1; c[d["e_cat"] == 1] = 0; d2["e_cat"] = c
        pb = torch.sigmoid(net(TR.collate([d2], None))).cpu().numpy()
    return (pa + pb) / 2
