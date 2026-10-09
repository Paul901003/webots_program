#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_geom3d.py — 三維幾何品質評估:Tanks&Temples 式 precision/recall@tau + RMSE。

★ 新檔(2026-10-06)。不改 eval.py / eval_mesh.py / match_eval_v2.py / fill_solid.py。
★ 取代並廢止本 session 的 eval_prq.py 與 eval_find3d.py(兩者的核心定義都已作廢,見下)。

======================== 為什麼是這些指標,不是別的 ========================
查證過的三族 3D 指標,只有一族能用在我們這組資料上:

  (1) 點雲實例分割(ScanNet mask AP)——【不能用】
      已核對評估器程式碼:遮罩是「該場掃描點數長度的布林陣列」(`(mask == i)`),即預測與 GT
      【共用同一組點】;且必須提供每實例信心分數(`conf`)。我們的 hull 是自己雕的,與 GT
      不共用元素集;分群是 union-find 的結果,沒有信心分數。兩個條件都不符合。

  (2) 重建+實例(PRQ, Panoptic 3D Scene Reconstruction, NeurIPS 2021)——【不能用】
      要求預測與 GT 都體素化成可比集合。我們的 instances.npz labels 原生只在 hull 外殼
      (實測 stkb3_scene0001:2141 格,侵蝕後 0 格 = 純薄殼),GT 是實心體積(hull 實心 14397 格)
      → 殼對實心的 IoU 上限 ≈ 2141/14397 = 14.9%,量到的是殼厚度比,不是分群品質。
      兩條補救路都壞:(a) fill_solid 填實心 → 85.1% 的內部歸屬是插值猜的;
      (b) 把 GT 削成殼 → 「GT 的殼」只能用「離我們的方塊多近」定義 → 真實答案被預測塑形,循環。
      ★ 本檔因此【完全不算 3D IoU】。

  (3) 重建品質(Tanks&Temples / DTU)——【能用,本檔採用】
      只需要兩組點,GT 端完全不碰我們的輸出。原定義(已查證):
        Precision = 重建點中,到最近 GT 點距離 < tau 的百分比
        Recall    = GT 點中,到最近重建點距離 < tau 的百分比
        F         = 2·Pr·Re / (Pr + Re)
        距離      = e(r→G) = min_{g∈G} ‖r − g‖
      它【不評實例】—— T&T 評整場重建 vs 整場 GT,沒有物體標籤。

【結論】「物體層級找到率 + 3D 準度」合在一起的指標,文獻上沒有能用在我們這組資料的。
  所以本檔只負責【3D 幾何有多準】;【找到多少物體 / 過切 / 沒分開】沿用專案既有的
  match_eval_v2.py(對應式評估),本檔不重新實作、不另造物體層級的 3D 找到率。

============================== 硬性設計檢查 ==============================
  ★ GT 端不得碰預測資料。本檔 GT 只來自 annotations.json 的 position_m/rotation_axis_angle
    + urdfs/ycb_assets 的 CAD 網格。任何「用預測的位置去定義真實答案」的步驟都是循環錯,
    eval_find3d.py 就是因此作廢(它用「離我們的方塊多近」決定 GT 方塊標籤,導致自創參數
    TOL 主導結果:recall@IoU0.5 在 TOL 2.5/5/10mm 下為 0.167/0.480/0.600,差 3.6 倍)。
==========================================================================

【已移除:整場 precision/recall/F】T&T 的原定義是整場(整場重建 vs 整場 GT,不碰實例)。
  本檔曾實作,實測【完全無法區分合併方法】:三個 root(不合併 / 手工 / GBM)的整場
  交付版 recall@5mm 分別是 0.5771 / 0.5775 / 0.5771,相同到小數第三位 —— 因為它不碰實例,
  三個 root 共用同一份 hull、「有群的方塊」集合也幾乎相同(合併只改群編號)。
  本專案的評估對象是【逐物體】,整場數字對此無用,故移除。

【逐物體 precision/recall/F @tau】T&T 定義的逐物體延伸(★本檔標明是延伸,非原定義)
  配對 = 遮罩對應,與 match_eval_v2.py:106 同一套(群的表面方塊投影成 2D 遮罩,與各物體
         GT modal 遮罩的 2D IoU 跨 12 視角加總取 argmax);代表群 = 該物體名下方塊最多者。
  重建點 = 該代表群【全部】方塊中心(含洩漏到別物體上的,那就是輸出,該被罰)
  GT 點   = 該物體的網格表面採樣點

【逐物體 RMSE 分方向 + p95 + max + 量化下限】★非 T&T 慣例(T&T 用百分比),是工程量測慣例,
  使用者明確要求(理由:RMSE 對大偏差敏感,較能反映一個面的誤差)。兩方向分開報,不對稱平均:
    預測→真實 RMSE:我們輸出的東西離真實表面多遠(膨脹/鬼影/洩漏)
    真實→預測 RMSE:真實表面有多少沒被蓋到
  量化下限:該物體網格自己體素化(採樣點落到同一 5mm 網格,只標外殼、不填實心)→ 方塊中心
    → 對原網格採樣點算同樣兩方向 RMSE。5mm 網格本身的誤差下限;沒有它 mm 數無法解讀。

【硬性斷言(違反 raise)】
  A 網格一致:instances.npz 與 hull.npz 的 grid_min / voxel_size / shape 相同
  B labels 非零者全部落在 hull surface 內
  C labels 必須是表面版(labels>0 經 6 鄰居侵蝕後為空);*_solid root 直接拒絕
  D GT 物體名稱每場唯一
  E GT 物體數 = vis_index_12v_v2.npz 的 objs 長度(與 match_eval_v2 同分母)
  F --check-match:遮罩對應重算的 找到/沒找到/過切 必須與 match_eval_v2_<root>_perscene.csv 逐場相同
  G 實際評估場數 = 輸入清單長度

輸入:
  data/eval/<HULL_ROOT_NAME>/<場>/hull.npz              surface / grid_min / voxel_size
  data/eval/<HULL_ROOT_NAME>/<場>/vis_index_12v_v2.npz  objs / obj_names / gtarea / tot_* / gtc_* / n_surf
  data/eval/<root>/<場>/instances.npz                   labels(原生表面版)
  data/labels/<類別>/<數量>/<場>/actual/annotations.json  images[0].objects[*]
  urdfs/ycb_assets/<name>/google_16k/*                  CAD 網格
輸出:
  srp/stage2_instances/geom3d_<root>_perscene.csv
用法:
  HULL_ROOT_NAME=srp_hull_mv2_v12_am1 ./eval_geom3d.py --root srp_hull_divB_t101_GBMtest70 \
      --scenes srp/nk_lowel/scenes_stkb_heldout1268.txt [--limit 50] [--check-match]
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_mesh as EM                                    # noqa: E402
from labels import label_dir                              # noqa: E402
import camera as cam                                      # noqa: E402
import viewpoints as VP                                    # noqa: E402

EVAL = REPO / "data" / "eval"
CAPT = REPO / "data" / "captures_fast"
HULL_ROOT = EVAL / os.environ.get("HULL_ROOT_NAME", "srp_hull_mv2_v12_am1")
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
N_MESH_PTS = int(os.environ.get("N_MESH_PTS", "50000"))
# ★ 2026-10-08:原本 sample_surface 沒傳 seed → trimesh 內部用 np.random 全域狀態
#   → 每次跑的 GT 採樣點不同 → 數字不是逐位元可重現。已 commit 的 geom3d 數字受此影響。
#   改為顯式傳入,預設 0。
MESH_SEED = int(os.environ.get("MESH_SEED", "0"))
TAUS_MM = (2.5, 5.0, 10.0, 20.0)
PCTS = (10, 25, 50, 75, 90)                # 距離百分位(實測中位數 3.2mm 遠小於 RMSE 11.5mm)
RAY_EPS = 2e-3                             # 射線起點外推 2mm,避免自碰
# ★ 可見判定必須用 embree 後端:trimesh 預設挑 RayMeshIntersector(慢數十倍)。
#   實測 embree 下 50000 點 x 12 視角 x 3 物體 = 0.15s/場。
try:
    from trimesh.ray import ray_pyembree as _RPE
    RAY_ENGINE = _RPE.RayMeshIntersector
except Exception:                          # fail loud:沒有 embree 就不要默默跑慢版
    RAY_ENGINE = None


def mesh_world(scene):
    """{name: 已擺到 world 的 trimesh}。變換與 eval_mesh.solid_mesh_occ 同一套。
    ★ 只讀 annotations.json 的位置角度 + CAD 檔,不碰任何預測資料。"""
    out = {}
    for o in EM.gt_objects(scene):
        name = o["name"]
        m = EM.load_mesh(name)
        if m is None:
            continue
        aa = o.get("rotation_axis_angle", [0, 1, 0, 0])
        R = EM.aa_to_mat(aa[:3], aa[3])
        Vw = (m.vertices - EM.ycb_center(name)) @ R.T + np.asarray(o["position_m"], float)
        out[name] = trimesh.Trimesh(vertices=Vw, faces=m.faces, process=False)
    return out


def load_cams(scene):
    """回 [(視角名, 相機位置 C, 相機旋轉 Rb)];只讀 A-3 挑選的 12 視角。
    ★ 只用 captures_fast 的位姿,不碰任何預測資料。"""
    d = CAPT / f"multi_{scene.split('_')[0]}" / scene
    out = []
    for v in sorted(VP.selected_view_names(12)):
        p = d / f"{v}_pose.json"
        if not p.is_file():
            continue
        C, Rb = cam.load_pose(p)
        out.append((v, np.asarray(C, float), Rb))
    if not out:
        raise FileNotFoundError(f"{scene}: 在 {d} 找不到任何 12 視角位姿")
    return out


def visible_mask(pts, N, cams, inter, Rws=None, Ks=None, HW=None):
    """該物體每個採樣點在【至少一個視角】是否可見。
    ① 法向測試 n.(c-p) > 0  ② 遮擋測試:射線 p->c 不被場景任何網格擋住
    ③ (可選) 視野裁切:投影必須落在影像內且在相機前方
    回 (vis, n_fov_reject):vis 為布林;n_fov_reject = 因③被剔除的 (點,視角) 次數。
    ★ 驗證過(srp/stage2_instances/verify_visibility.py):判可見的點 98.72% 落在模擬器渲染的
      GT modal 遮罩內;朝下 >72 度(n_z<-0.95)的面被判可見 8/9 物體為 0.00%;
      同一物體單獨 28.0% -> 堆疊中 38.0% 不可見(遮擋測試確實在作用)。"""
    vis = np.zeros(len(pts), bool)
    nrej = 0
    for i, (vn, C, Rb) in enumerate(cams):
        d = C[None, :] - pts
        front = np.einsum("ij,ij->i", N, d) > 0
        idx = np.where(front & ~vis)[0]
        if len(idx) == 0:
            continue
        if Rws is not None:                        # ③ 視野裁切
            Rw, t = Rws[i]
            Pc = (Rw @ pts[idx].T).T + t
            inf = Pc[:, 2] > 1e-6
            uv = np.full((len(idx), 2), -1.0)
            if inf.any():
                h = (Ks[i] @ Pc[inf].T).T
                uv[inf] = h[:, :2] / h[:, 2:3]
            H_, W_ = HW
            okf = inf & (uv[:, 0] >= 0) & (uv[:, 0] < W_) & (uv[:, 1] >= 0) & (uv[:, 1] < H_)
            nrej += int((~okf).sum())
            idx = idx[okf]
            if len(idx) == 0:
                continue
        o = pts[idx]; dv = C[None, :] - o
        dn = dv / np.linalg.norm(dv, axis=1, keepdims=True)
        hit = inter.intersects_any(ray_origins=o + dn * RAY_EPS, ray_directions=dn)
        vis[idx[~hit]] = True
    return vis, nrej


def pct_mm(d):
    """距離陣列(m)→ {百分位: mm}。"""
    if d is None or len(d) == 0:
        return {p: np.nan for p in PCTS}
    q = np.percentile(d, list(PCTS))
    return {p: float(q[i]) * 1000 for i, p in enumerate(PCTS)}


def prf(P, Q, taus_m):
    """T&T 原定義。回 {tau: (Pr, Re, F)} 與 (dP, dQ)。
    Pr = P 中到最近 Q 點距離 < tau 的比例;Re = Q 中到最近 P 點距離 < tau 的比例。"""
    if len(P) == 0 or len(Q) == 0:
        return {t: (np.nan,) * 3 for t in taus_m}, None, None
    dP = cKDTree(Q).query(P)[0]
    dQ = cKDTree(P).query(Q)[0]
    out = {}
    for t in taus_m:
        pr = float((dP < t).mean()); re = float((dQ < t).mean())
        out[t] = (pr, re, 0.0 if pr + re == 0 else 2 * pr * re / (pr + re))
    return out, dP, dQ


def rmse_stats(dP, dQ):
    """回 (預測→真實 RMSE, 真實→預測 RMSE, 預測→真實 p95, 預測→真實 max),單位 m。"""
    if dP is None:
        return (np.nan,) * 4
    return (float(np.sqrt((dP ** 2).mean())), float(np.sqrt((dQ ** 2).mean())),
            float(np.percentile(dP, 95)), float(dP.max()))


def shell_centers(mw_pts, gm, vs, shape):
    """把網格採樣點落到同一 5mm 網格、只標外殼(不填實心)→ 方塊中心。量化下限基準用。"""
    idx = np.floor((mw_pts - gm) / vs).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    if not ok.any():
        return np.zeros((0, 3))
    g = np.zeros(shape, bool); i2 = idx[ok]
    g[i2[:, 0], i2[:, 1], i2[:, 2]] = True
    vx = np.array(np.nonzero(g)).T
    return gm + (vx + 0.5) * vs


def mask_correspondence(scene, labels, vox):
    """複製 match_eval_v2.py:95-121 的對應規則。回 (objs, onames, obj_of, ks, nvox)。"""
    Z = np.load(HULL_ROOT / scene / "vis_index_12v_v2.npz")
    if int(Z["n_surf"]) != len(vox):
        raise ValueError(f"{scene}: vis_index n_surf={int(Z['n_surf'])} != 表面方塊數 {len(vox)}")
    labv = labels[tuple(vox.T)]
    ks = [int(k) for k in np.unique(labv) if k > 0]
    objs = [int(o) for o in Z["objs"]]
    onames = {int(o): str(n) for o, n in zip(Z["objs"], Z["obj_names"])}
    if not ks or not objs:
        return objs, onames, None, ks, None
    kpos = {k: i for i, k in enumerate(ks)}
    grp = np.full(len(vox), -1, np.int32)
    for k in ks:
        grp[labv == k] = kpos[k]
    nV, nO = len(Z["views"]), len(objs)
    A = np.zeros((len(ks), nV)); ts = grp[Z["tot_p"]] >= 0
    np.add.at(A, (grp[Z["tot_p"]][ts], Z["tot_v"][ts]), Z["tot_c"][ts])
    I = np.zeros((len(ks), nV, nO)); gs = grp[Z["gtc_p"]] >= 0
    np.add.at(I, (grp[Z["gtc_p"]][gs], Z["gtc_v"][gs], Z["gtc_o"][gs]), Z["gtc_c"][gs])
    U = A[:, :, None] + Z["gtarea"].astype(np.float64)[None, :, :] - I
    obj_of = np.where(U > 0, I / np.maximum(U, 1e-9), 0.0).sum(axis=1).argmax(axis=1)
    nvox = np.array([int((labv == k).sum()) for k in ks])
    return objs, onames, obj_of, ks, nvox


def process(scene, root, taus_m):
    ip = EVAL / root / scene / "instances.npz"
    hp = HULL_ROOT / scene / "hull.npz"
    for p in (ip, hp):
        if not p.is_file():
            raise FileNotFoundError(f"{scene}: 缺 {p}")
    hz = np.load(hp)
    surf = hz["surface"].astype(bool)
    gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    z = np.load(ip); labels = z["labels"]
    if not (np.allclose(gm, np.asarray(z["grid_min"], float))                      # 斷言 A
            and abs(vs - float(z["voxel_size"])) < 1e-12 and labels.shape == surf.shape):
        raise ValueError(f"{scene}: 網格不一致(instances vs hull)")
    nz = labels > 0
    if int((nz & ~surf).sum()) != 0:                                               # 斷言 B
        raise ValueError(f"{scene}: {int((nz & ~surf).sum())} 個 labels 落在 hull surface 外")
    if nz.any() and ndimage.binary_erosion(nz, ndimage.generate_binary_structure(3, 1)).any():
        raise ValueError(f"{scene}: labels 侵蝕後非空 → 這是實心版(fill_solid 填過),"
                         f"本檔只吃原生表面版")                                      # 斷言 C

    vox = np.array(np.nonzero(surf)).T
    C_hull = gm + (vox + 0.5) * vs                      # hull 外殼每個方塊的中心(world, m)
    pred = labels[tuple(vox.T)]                         # 每個外殼方塊的群編號(0 = 沒預測)

    mws = mesh_world(scene)
    names = [n for n in mws if n not in GEX]
    n_gex = len(mws) - len(names)
    if len(set(names)) != len(names):                                              # 斷言 D
        raise ValueError(f"{scene}: GT 有同名物體")
    if not names:
        raise ValueError(f"{scene}: 排除 GEX 後無 GT 物體")
    n_vis = len(np.load(HULL_ROOT / scene / "vis_index_12v_v2.npz")["objs"])
    if len(mws) != n_vis:                                                          # 斷言 E
        raise ValueError(f"{scene}: GT 物體 {len(mws)} != vis_index objs {n_vis}")
    # 採樣時保留 face index → 取法向(可見判定要用)
    pts, nrm = {}, {}
    for n in names:
        q, fid = trimesh.sample.sample_surface(mws[n], N_MESH_PTS, seed=MESH_SEED)
        pts[n] = np.asarray(q, float); nrm[n] = mws[n].face_normals[fid]

    # ---- 可見表面判定(只用 GT 網格 + 相機位置,不碰預測)----
    if RAY_ENGINE is None:
        raise RuntimeError("trimesh 的 embree 後端不可用 → 可見判定會慢數十倍。"
                           "請安裝 embreex,或明確決定要用慢版再移除此檢查。")
    cams = load_cams(scene)
    scene_mesh = trimesh.util.concatenate(list(mws.values()))      # 含 GEX:遮擋是物理事實
    inter = RAY_ENGINE(scene_mesh)
    ann = json.loads((label_dir(scene) / "actual" / "annotations.json").read_text())
    W_img = int(ann["images"][0]["width"]); H_img = int(ann["images"][0]["height"])
    K1 = cam.intrinsics(W_img, H_img)
    Ks = [K1] * len(cams)
    Rws = [cam.pose_to_w2c(C, Rb) for (_v, C, Rb) in cams]
    vism, nrej = {}, 0
    for n in names:
        vism[n], r = visible_mask(pts[n], nrm[n], cams, inter, Rws, Ks, (H_img, W_img))
        nrej += r
    n_pt_all = sum(len(pts[n]) for n in names)
    n_pt_vis = sum(int(vism[n].sum()) for n in names)

    row = {"scene": scene, "n_gt": len(names), "n_gex": n_gex,
           "n_surf_vox": len(vox), "n_pred_vox": int((pred > 0).sum()),
           "n_pred_grp": int(len([k for k in np.unique(pred) if k > 0])),
           "n_views": len(cams), "n_gt_pts": n_pt_all, "n_gt_pts_vis": n_pt_vis,
           "mesh_seed": MESH_SEED, "n_mesh_pts": N_MESH_PTS,
           "invis_frac": round(1 - n_pt_vis / max(n_pt_all, 1), 4),
           "fov_reject": nrej}

    # ---- 逐物體(遮罩對應定配對)----
    objs, onames, obj_of, ks, nvox = mask_correspondence(scene, labels, vox)
    found = miss = extra = 0
    perobj = []
    if obj_of is not None:
        S = defaultdict(list)
        for a in range(len(ks)):
            S[objs[obj_of[a]]].append(a)
        for o in objs:
            if onames[o] in GEX:
                continue
            lst = S.get(o, [])
            if not lst:
                miss += 1; continue
            found += 1; extra += len(lst) - 1
            rep = lst[int(np.argmax(nvox[lst]))]
            nm = onames[o]
            if nm not in pts:
                continue
            P = C_hull[pred == ks[rep]]
            vb = vism[nm]
            res, dP, dQ = prf(P, pts[nm], taus_m)
            # 可見版 recall:分母只算該物體【可見】的採樣點
            res_vis = {t: (float((dQ[vb] < t).mean()) if (dQ is not None and vb.any())
                           else np.nan) for t in taus_m}
            a, b, p95, mx = rmse_stats(dP, dQ)
            # 真實→預測 RMSE 的可見版
            bv = float(np.sqrt((dQ[vb] ** 2).mean())) if (dQ is not None and vb.any()) else np.nan
            # 參照值:GT 網格自己體素化成同一 5mm 外殼(不填實心)→ 方塊中心
            fl = {t: (np.nan,) * 3 for t in taus_m}; fl_vis = {t: np.nan for t in taus_m}
            fa = fb = fbv = np.nan
            sc_ = shell_centers(pts[nm], gm, vs, surf.shape)
            if len(sc_):
                fl, fdP, fdQ = prf(sc_, pts[nm], taus_m)
                fa, fb, _, _ = rmse_stats(fdP, fdQ)
                if fdQ is not None and vb.any():
                    fl_vis = {t: float((fdQ[vb] < t).mean()) for t in taus_m}
                    fbv = float(np.sqrt((fdQ[vb] ** 2).mean()))
            perobj.append(dict(res=res, res_vis=res_vis, rmse=(a, b, p95, mx), rmse_t2p_vis=bv,
                               floor=(fa, fb), floor_t2p_vis=fbv, fl=fl, fl_vis=fl_vis,
                               pP=pct_mm(dP), pQ=pct_mm(dQ),
                               invis=1 - float(vb.mean())))
    row["found_mask"] = found; row["miss_mask"] = miss; row["extra_mask"] = extra
    row["n_perobj"] = len(perobj)
    AVG = lambda vals: (round(float(np.mean(vals)), 4) if vals else "")
    AVGmm = lambda vals: (round(float(np.mean(vals)) * 1000, 3) if vals else "")
    ok = lambda v: not (v is None or (isinstance(v, float) and np.isnan(v)))
    for t in taus_m:
        tm = round(t * 1000, 1)
        # 實測(全表面分母)precision / recall / F
        for i, k in enumerate(("pr", "re", "f")):
            row[f"B_{k}@{tm}"] = AVG([p["res"][t][i] for p in perobj if ok(p["res"][t][i])])
        # 實測 recall(★可見表面分母)
        row[f"B_re_vis@{tm}"] = AVG([p["res_vis"][t] for p in perobj if ok(p["res_vis"][t])])
        # 參照值(形狀完全正確 = GT 網格自己體素化)precision / recall / F
        for i, k in enumerate(("pr", "re", "f")):
            row[f"CEIL_{k}@{tm}"] = AVG([p["fl"][t][i] for p in perobj if ok(p["fl"][t][i])])
        row[f"CEIL_re_vis@{tm}"] = AVG([p["fl_vis"][t] for p in perobj if ok(p["fl_vis"][t])])
    for i, k in enumerate(("B_rmse_p2t_mm", "B_rmse_t2p_mm", "B_p95_p2t_mm", "B_max_p2t_mm")):
        row[k] = AVGmm([p["rmse"][i] for p in perobj if ok(p["rmse"][i])])
    row["B_rmse_t2p_vis_mm"] = AVGmm([p["rmse_t2p_vis"] for p in perobj if ok(p["rmse_t2p_vis"])])
    for i, k in enumerate(("floor_p2t_mm", "floor_t2p_mm")):
        row[k] = AVGmm([p["floor"][i] for p in perobj if ok(p["floor"][i])])
    row["floor_t2p_vis_mm"] = AVGmm([p["floor_t2p_vis"] for p in perobj if ok(p["floor_t2p_vis"])])
    # 距離百分位(mm):dP = 我們的方塊→真實表面;dQ = 真實表面→我們的方塊
    for tag, key in (("dP", "pP"), ("dQ", "pQ")):
        for q in PCTS:
            row[f"{tag}_p{q}_mm"] = round(float(np.mean(
                [p[key][q] for p in perobj if ok(p[key][q])])), 3) if perobj else ""
    row["invis_frac_perobj"] = AVG([p["invis"] for p in perobj if ok(p["invis"])])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check-match", action="store_true")
    a = ap.parse_args()
    if a.root.endswith("_solid"):
        raise SystemExit("[FAIL] 本檔只吃原生表面版 root,不要傳 *_solid")
    taus_m = [t / 1000.0 for t in TAUS_MM]
    scenes = [l.strip() for l in open(a.scenes) if l.strip()]
    if a.limit:
        scenes = scenes[:a.limit]
    if not scenes:      # ★ 斷言 G 的 0==0 會通過,之後才在寫 CSV 時炸 IndexError → 這裡先擋
        raise SystemExit(f"[FAIL] {a.scenes} 讀到 0 場,不是有效的場景清單")
    print(f"root={a.root}  hull={HULL_ROOT.name}  場數={len(scenes)}  "
          f"tau={list(TAUS_MM)}mm  GEX={sorted(GEX)}  "
          f"GT採樣={N_MESH_PTS}點/物體  seed={MESH_SEED}", flush=True)
    rows = []; t0 = time.time()
    for i, sc in enumerate(scenes):
        rows.append(process(sc, a.root, taus_m))
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(scenes)}  {el:.0f}s  ({el/(i+1):.2f}s/場,"
                  f"1268 場推估 {el/(i+1)*1268/60:.0f} 分)", flush=True)
    if len(rows) != len(scenes):                                                   # 斷言 G
        raise ValueError(f"評估 {len(rows)} 場 != 輸入 {len(scenes)} 場")

    if a.check_match:                                                              # 斷言 F
        f = HERE / f"match_eval_v2_{a.root}_perscene.csv"
        if not f.is_file():
            raise FileNotFoundError(f"斷言 F 需要 {f.name}")
        ref = {r["scene"]: (int(r["n_found"]), int(r["n_miss"]), int(r["n_extra"]))
               for r in csv.DictReader(open(f))}
        n_cmp = 0; bad = []
        for r in rows:
            if r["scene"] not in ref:
                bad.append((r["scene"], "不在參照 CSV")); continue
            n_cmp += 1
            mine = (r["found_mask"], r["miss_mask"], r["extra_mask"])
            if mine != ref[r["scene"]]:
                bad.append((r["scene"], f"{mine} vs {ref[r['scene']]}"))
        if n_cmp != len(rows) or bad:
            raise ValueError(f"斷言 F 失敗:比對 {n_cmp}/{len(rows)} 場,不符 {len(bad)} → {bad[:5]}")
        print(f"\n✓ 斷言 F 通過:遮罩對應與 match_eval_v2 逐場相同({n_cmp}/{len(rows)} 場)")

    out = HERE / f"geom3d_{a.root}_perscene.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    S = lambda k: sum(r[k] for r in rows)
    MN = lambda k: float(np.mean([r[k] for r in rows if r[k] != ""]))
    print("\n" + "=" * 78)
    print(f"## root={a.root}   場數={len(rows)}(= 輸入場數 ✓)")
    print(f"分母:GT 物體 {S('n_gt')}   預測群 {S('n_pred_grp')}   "
          f"hull 外殼方塊 {S('n_surf_vox')}   其中有群的 {S('n_pred_vox')}"
          f"({S('n_pred_vox')/S('n_surf_vox')*100:.1f}%)")
    print(f"排除項:GEX 物體 {S('n_gex')} 個   GT 點/物體 {N_MESH_PTS}")
    print("★ 本檔不算 3D IoU(殼對實心不相容,見檔首);找到率/過切/沒分開請看 match_eval_v2")

    print(f"\n★ 排除項:每物體有 {MN('invis_frac_perobj'):.1%} 的表面在 12 視角下【永遠看不到】"
          f"(底面/朝內面/被壓住)。全場聚合 {MN('invis_frac'):.1%}。"
          f"\n  → recall 必須看【可見分母】那一欄;全表面分母那一欄的參照值受此限制。"
          f"\n  視野裁切剔除 {S('fov_reject')} 個(點,視角)組合。可見判定已獨立驗證,"
          f"見 verify_visibility.py")

    print(f"\n### 逐物體 precision / recall / F @tau(配對=遮罩對應;分母={S('n_perobj')} 個物體)")
    print("| tau(mm) | precision 實測 | precision 參照值 | recall【可見分母】實測 | "
          "recall【可見分母】參照值 | 達成率 | recall(全表面分母)實測 | "
          "recall(全表面分母)參照值 | F 實測 | F 參照值 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t in TAUS_MM:
        rv, cv = MN(f'B_re_vis@{t}'), MN(f'CEIL_re_vis@{t}')
        print(f"| {t} | {MN(f'B_pr@{t}'):.4f} | {MN(f'CEIL_pr@{t}'):.4f} | {rv:.4f} | {cv:.4f} | "
              f"{rv/cv*100:.1f}% | {MN(f'B_re@{t}'):.4f} | {MN(f'CEIL_re@{t}'):.4f} | "
              f"{MN(f'B_f@{t}'):.4f} | {MN(f'CEIL_f@{t}'):.4f} |")

    print("\n### 逐物體距離分布(mm)dP = 我們的方塊→真實表面;dQ = 真實表面→我們的方塊")
    print("| 距離 | p10 | p25 | **p50(中位)** | p75 | p90 | RMSE | p95 | max |")
    print("|---|---|---|---|---|---|---|---|---|")
    print(f"| dP(預測→真實) | " + " | ".join(f"{MN(f'dP_p{q}_mm'):.3f}" for q in PCTS)
          + f" | {MN('B_rmse_p2t_mm'):.3f} | {MN('B_p95_p2t_mm'):.3f} | {MN('B_max_p2t_mm'):.3f} |")
    print(f"| dQ(真實→預測,全表面) | " + " | ".join(f"{MN(f'dQ_p{q}_mm'):.3f}" for q in PCTS)
          + f" | {MN('B_rmse_t2p_mm'):.3f} | — | — |")

    print("\n### 逐物體 RMSE(★非 T&T 慣例,工程量測慣例)單位 mm")
    print("| 範圍 | 預測→真實 | 真實→預測(全表面) | 真實→預測(**可見表面**) |")
    print("|---|---|---|---|")
    print(f"| 實測 | {MN('B_rmse_p2t_mm'):.3f} | {MN('B_rmse_t2p_mm'):.3f} | "
          f"{MN('B_rmse_t2p_vis_mm'):.3f} |")
    print(f"| **量化下限**(5mm 網格本身) | {MN('floor_p2t_mm'):.3f} | {MN('floor_t2p_mm'):.3f} | "
          f"{MN('floor_t2p_vis_mm'):.3f} |")
    print(f"\n[存檔] {out.name}   總耗時 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
