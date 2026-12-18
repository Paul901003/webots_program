#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gt_bbox_grow_labels_bgonly.py — 複製自 gt_bbox_grow_labels.py(原檔不改),hull 換成新管線 srp_hull_mv2bgonly_v12_am1(2026-12-18 使用者同意規格)。
★ 只改:HULL_ROOT、輸出 root(srp_hull_gtbboxgrow_bgonly_am1)、surface 改用 add_surface_mask.surface_of(occupancy) 當場算(新 hull 沒存;同定義,只用於統計)、
  輸出已存在 → raise、多檢查 labelmap 與舊 srp_hull_gtbboxgrow_am1 相同。長框與標籤規則逐字相同。
--- 原 docstring ---
gt_bbox_grow_labels.py — GT 網格 bbox 往外長到「出 hull」或「碰到別的框」,再給 hull voxel 真實物體標籤。

★ 新檔(2026-11-24,使用者指定做法 + 三個細節使用者同意照建議)。不改 gt_bbox_labels.py(緊框版)。
  唯讀上游,只寫新 root data/eval/srp_hull_gtbboxgrow_bgonly_am1/(本複製版)。不經遮罩、不經任何預測。

拿什麼:
  data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz     occupancy / surface / grid_min / voxel_size
  labels/<場>/actual/annotations.json              各物體 position_m / rotation_axis_angle
  urdfs/ycb_assets/<name>/google_16k/*             CAD 網格(eval_mesh.load_mesh)
做什麼:
  1. 初始框 = 物體自身座標系下 CAD 頂點的 min/max(隨 GT 位姿 → 世界中是 OBB)。
     變換同 eval_mesh / eval_geom3d.mesh_world:world = (v - ycb_center) @ R.T + position_m。
  2. 往外長(使用者同意的建議):
     - 所有框【同時】長,每一步每個還在長的面沿自身法向外推 1 個 voxel_size。
     - 某個面這一步要吃進的薄片(新框 − 舊框)若:
         (a) 【完全離開】:沿該面法向、在該面截面範圍內,目前面以外的整段柱體已無任何 hull occupancy voxel
             → 該面停(2026-11-24 使用者定:離開=完全離開;中間隔空層仍繼續長。原版只看下一層,已改);
             ★ 「hull」指【該框自己的那一塊 hull】,不是整場 hull(使用者 2026-11-24 更正):
               occupancy 依 26 連通切成連通塊,框的 hull = 與【初始框】有交集的連通塊聯集;
               柱體只看這些塊的 voxel,別的獨立塊不算。
         (b) 與【別的框目前範圍】有共同網格點 → 該面停(碰到別框;使用者定:一有碰到就算,整面停);
         (c) 與【別的框同一步、且沒被 (a)(b) 停下的面的薄片】有共同網格點 → 兩個面都停,
             且共同部分中屬 occupancy 的 voxel 標「邊界」(不硬判給任一邊)。
     - 沒停的面套用外推;重複直到所有面都停。
     「共同網格點」= hull 網格的 voxel 中心(整個網格,不只 occupancy),用它判定框是否相交。
  3. 給標籤(每個 occupancy voxel):
       邊界(步驟 2c 標的)          → N+2
       落在 ≥2 個最終框內(初始就重疊) → N+1
       恰在 1 個最終框內            → 該物體索引 1..N(annotations 物體順序)
       不在任何框內(未涵蓋)       → 0(gen_viz grayfill 顯灰)
輸出:data/eval/srp_hull_gtbboxgrow_bgonly_am1/<場>/instances.npz
  labels(全 occupancy,含內部)、grid_min、voxel_size、occupancy、
  build_meta:hull_root、labelmap、overlap_label、boundary_label、各類 voxel 數(表面/內部分開)、
             boxes[{label,name,corners_init(8x3),corners_final(8x3),grow_steps(6)}](供 gen_viz_objs --bbox 畫框)
一致性檢查(raise):
  - 每個 GT 物體都要找得到網格;物體名稱每場唯一
  - 各類 voxel 數加總 == occupancy voxel 數(表面、內部各自也要對)
  - 長框迴圈步數上限 = 網格最長邊的 voxel 數(超過代表停止條件寫錯,raise 不靜默截斷)
用法:./gt_bbox_grow_labels.py <scene> [<scene> ...]
"""
import argparse
import itertools
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_mesh as EM                       # noqa: E402

EVAL = REPO / "data" / "eval"
HULL_ROOT = "srp_hull_mv2bgonly_v12_am1"
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "srp" / "stage2_instances"))
from add_surface_mask import surface_of as _surface_of   # noqa: E402
OUT_ROOT = "srp_hull_gtbboxgrow_bgonly_am1"; OLD_ROOT = "srp_hull_gtbboxgrow_am1"


def corners(lo, hi, R, pos):
    c = np.array([[(lo, hi)[a][0], (lo, hi)[b][1], (lo, hi)[d][2]]
                  for a, b, d in itertools.product((0, 1), repeat=3)])
    return (c @ R.T + pos).tolist()


def inside(P, lo, hi):
    return np.all((P >= lo) & (P <= hi), axis=1)


def run(sc):
    hz = np.load(EVAL / HULL_ROOT / sc / "hull.npz")
    occ = hz["occupancy"].astype(bool); surf = _surface_of(occ) & occ
    gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    objs = EM.gt_objects(sc)
    if not objs:
        raise ValueError(f"{sc}: annotations 無物體")
    names = [o["name"] for o in objs]
    if len(set(names)) != len(names):
        raise ValueError(f"{sc}: 物體名稱重複 {names}")
    N = len(objs)
    allidx = np.indices(occ.shape).reshape(3, -1).T
    Cw = gm + (allidx + 0.5) * vs                      # 整個網格的 voxel 中心
    occf = occ.reshape(-1)
    Pl, LO, HI, Rs, POS = [], [], [], [], []
    for o in objs:
        m = EM.load_mesh(o["name"])
        if m is None:
            raise FileNotFoundError(f"{sc}: 找不到網格 {o['name']}")
        V = np.asarray(m.vertices) - EM.ycb_center(o["name"])
        aa = o.get("rotation_axis_angle", [0, 1, 0, 0])
        R = EM.aa_to_mat(aa[:3], aa[3]); pos = np.asarray(o["position_m"], float)
        Pl.append((Cw - pos) @ R)                      # 網格點在物體自身座標
        LO.append(V.min(0)); HI.append(V.max(0)); Rs.append(R); POS.append(pos)
    LO0 = [x.copy() for x in LO]; HI0 = [x.copy() for x in HI]
    cur = [inside(Pl[i], LO[i], HI[i]) for i in range(N)]
    comp, ncomp = ndimage.label(occ, structure=ndimage.generate_binary_structure(3, 3))
    compf = comp.reshape(-1)
    own = []
    for i in range(N):
        ids = np.unique(compf[cur[i] & occf]); ids = ids[ids > 0]
        own.append(np.isin(compf, ids))
    own_comps = [np.unique(compf[cur[i] & occf][compf[cur[i] & occf] > 0]).tolist() for i in range(N)]
    active = {(i, ax, s) for i in range(N) for ax in range(3) for s in (0, 1)}
    steps = {k: 0 for k in active}
    boundary = np.zeros(len(Cw), bool)
    why = {}
    max_steps = max(occ.shape) + 2
    it = 0
    while active:
        it += 1
        if it > max_steps:
            raise RuntimeError(f"{sc}: 長框超過 {max_steps} 步仍未停,停止條件有誤")
        slabs = {}
        for (i, ax, s) in active:
            lo, hi = LO[i].copy(), HI[i].copy()
            if s == 0:
                lo[ax] -= vs
            else:
                hi[ax] += vs
            slabs[(i, ax, s)] = (inside(Pl[i], lo, hi) & ~cur[i], lo, hi)
        stop = set()
        for k, (sl, _, _) in slabs.items():
            i = k[0]
            ax, sd = k[1], k[2]
            oth = [q for q in range(3) if q != ax]
            P = Pl[i]
            ahead = np.all((P[:, oth] >= LO[i][oth]) & (P[:, oth] <= HI[i][oth]), axis=1) & \
                (P[:, ax] < LO[i][ax] if sd == 0 else P[:, ax] > HI[i][ax])
            if not (ahead & own[i]).any():
                stop.add(k); why[k] = f"a:完全離開hull@{it}"; continue          # (a)
            for j in range(N):
                if j != i and (sl & cur[j]).any():
                    stop.add(k); why[k] = f"b:碰{names[j]}@{it}"; break        # (b)
        # ★ 2026-11-24 修正:(c) 只比「這一步還要長」的面。已被 (a)/(b) 停下的面不會長,
        #   它的薄片不該再讓別的面停(實測 stkb3_scene0008:wood_block 的 +z 面已因碰到杯子停下,
        #   卻在 (c) 讓杯子四個側面第 1 步就全停)。
        keys = [k for k in slabs if k not in stop]
        for a in range(len(keys)):
            for b in range(a + 1, len(keys)):
                ka, kb = keys[a], keys[b]
                if ka[0] == kb[0]:
                    continue
                common = slabs[ka][0] & slabs[kb][0]
                if common.any():                                               # (c)
                    stop.add(ka); stop.add(kb)
                    why.setdefault(ka, f"c:同步搶{names[kb[0]]}@{it}"); why.setdefault(kb, f"c:同步搶{names[ka[0]]}@{it}")
                    boundary |= common & occf
        for k in active - stop:
            i = k[0]
            LO[i], HI[i] = slabs[k][1], slabs[k][2]
            cur[i] = cur[i] | slabs[k][0]
            steps[k] += 1
        active = active - stop
    cnt = np.zeros(len(Cw), np.int32)
    for i in range(N):
        cnt += cur[i]
    lab = np.zeros(len(Cw), np.int32)
    for i in range(N):
        lab[cur[i] & (cnt == 1)] = i + 1
    lab[cnt >= 2] = N + 1
    lab[boundary] = N + 2
    lab[~occf] = 0
    labels = lab.reshape(occ.shape)
    interior = occ & ~surf
    def tally(mask):
        L = labels[mask]
        d = {"total": int(mask.sum()), "uncovered": int((L == 0).sum()),
             "overlap": int((L == N + 1).sum()), "boundary": int((L == N + 2).sum())}
        d["per_obj"] = {names[i]: int((L == i + 1).sum()) for i in range(N)}
        if d["uncovered"] + d["overlap"] + d["boundary"] + sum(d["per_obj"].values()) != d["total"]:
            raise AssertionError(f"{sc}: voxel 分類加總不符")
        return d
    t_all, t_surf, t_int = tally(occ), tally(surf), tally(interior)
    if t_surf["total"] + t_int["total"] != t_all["total"]:
        raise AssertionError(f"{sc}: 表面+內部 != occupancy")
    boxes = [dict(label=i + 1, name=names[i],
                  corners_init=corners(LO0[i], HI0[i], Rs[i], POS[i]),
                  corners_final=corners(LO[i], HI[i], Rs[i], POS[i]),
                  grow_steps=[steps[(i, ax, s)] for ax in range(3) for s in (0, 1)],
                  stop_reason=[why[(i, ax, s)] for ax in range(3) for s in (0, 1)])
             for i in range(N)]
    meta = dict(script="gt_bbox_grow_labels_bgonly.py", when=datetime.now().isoformat(timespec="seconds"),
                hull_root=HULL_ROOT,
                rule="object-frame AABB from CAD; all faces grow 1 voxel/step simultaneously; "
                     "stop if slab has no occupancy / touches other box / same-step slab clash (clash voxels=boundary)",
                labelmap={str(i + 1): n for i, n in enumerate(names)},
                overlap_label=N + 1, boundary_label=N + 2, uncovered_label=0, iterations=it,
                n_components_26=int(ncomp),
                own_components={names[i]: own_comps[i] for i in range(N)},
                all=t_all, surface=t_surf, interior=t_int, boxes=boxes)
    old = json.loads(str(np.load(EVAL / OLD_ROOT / sc / "instances.npz")["build_meta"]))["labelmap"]
    if old != meta["labelmap"]: raise AssertionError(f"{sc}: labelmap 與 {OLD_ROOT} 不同:{old} vs {meta['labelmap']}")
    out = EVAL / OUT_ROOT / sc
    if out.exists(): raise FileExistsError(out)
    out.mkdir(parents=True)
    np.savez_compressed(out / "instances.npz", labels=labels, grid_min=hz["grid_min"],
                        voxel_size=hz["voxel_size"], occupancy=hz["occupancy"],
                        build_meta=json.dumps(meta, ensure_ascii=False))
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    for sc in a.scenes:
        m = run(sc)
        print(json.dumps({"scene": sc, "iterations": m["iterations"], "all": m["all"],
                          "surface": m["surface"], "interior": m["interior"],
                          "grow_steps": {b["name"]: b["grow_steps"] for b in m["boxes"]},
                          "stop_reason(-x,+x,-y,+y,-z,+z)": {b["name"]: b["stop_reason"] for b in m["boxes"]}},
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
