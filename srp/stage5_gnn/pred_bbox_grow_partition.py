#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""pred_bbox_grow_partition.py — 複製自 pred_bbox_grow.py(原檔不改),差別:HULL_ROOT = srp_hull_mv2bgonly_v12_am1(新管線);新 hull 沒存 surface,改用 add_surface_mask.surface_of(occupancy) 當場算(只用於統計)。★ 新檔(2026-12-18,使用者同意規格)。
--- 原 docstring ---
pred_bbox_grow.py — 預測實例照 GT-bbox 長框規則框出整個物體(SPEC_pred_bbox_grow_20261127.md)。

★ 新檔(2026-11-27;使用者:「gt怎麼框就怎麼框」、方向用 (b))。不改 srp/stage4_probe/gt_bbox_grow_labels.py。
長框迴圈(LO0/HI0 起到給標籤、tally 為止)由 gt_bbox_grow_labels.py 的 run() **逐字複製**(程式化擷取),唯一不同是初始框:
  GT 版:CAD 頂點在物體座標系的 min/max(方向 = GT 位姿)。
  本檔:每個預測實例,方向 = z 固定朝上、水平軸 = 實例 voxel 中心 x/y 的主成分(僅 1 voxel 或水平共變異退化時取世界軸);
        原點 = 實例 voxel 中心平均;範圍 = 實例 voxel 中心在該座標系的 min/max 外擴半個 voxel。
拿什麼:hull data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz;預測實例 data/eval/<IN_ROOT>_<g>/<場>/instances.npz(預設 IN_ROOT=srp_hull_divB_t101_v3p9)。
輸出:data/eval/srp_hull_predbboxgrow_v3p9_<g>/<場>/instances.npz(labels 全 occupancy:1..N = 第 i 個預測實例、N+1 重疊、N+2 邊界、0 未涵蓋(同 GT 版);overlap_members(uint64 位元:該 voxel 落在哪些框)、inst_zc(各實例 z 質心;夾取時重疊由成員中最高者帶走);
      build_meta 同 GT 版格式,labelmap 值 = "inst_<預測實例號>",boxes 含 corners_init/final、grow_steps、stop_reason,可 gen_viz_objs --bbox)。
用法:./pred_bbox_grow.py <場...>
"""
import itertools, json, os, re, sys
from datetime import datetime
from pathlib import Path
import numpy as np
from scipy import ndimage
REPO = Path(__file__).resolve().parents[2]; EVAL = REPO / "data" / "eval"
import sys as _sys; _sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "srp" / "stage2_instances"))
from add_surface_mask import surface_of as _surface_of   # noqa: E402
HULL_ROOT = "srp_hull_mv2bgonly_v12_am1"   # ★ partition 版:新管線 hull
IN_ROOT = os.environ.get("IN_ROOT", "srp_hull_divB_t101_v3p9")
OUT_ROOT = os.environ.get("OUT_ROOT", "srp_hull_predbboxgrow_v3p9")   # opt-in(2026-11-28):預設不變
_MAP = json.loads(os.environ["IN_ROOT_MAP"]) if os.environ.get("IN_ROOT_MAP") else None   # opt-in:{"stkb": 完整root名,...}(c4 的 root 命名不同)
def in_root(g):
    return _MAP[g] if _MAP is not None else f"{IN_ROOT}_{g}"


def corners(lo, hi, R, pos):
    c = np.array([[(lo, hi)[a][0], (lo, hi)[b][1], (lo, hi)[d][2]]
                  for a, b, d in itertools.product((0, 1), repeat=3)])
    return (c @ R.T + pos).tolist()


def inside(P, lo, hi):
    return np.all((P >= lo) & (P <= hi), axis=1)


def yaw_frame(Pk):
    """z 朝上;水平主軸 = x/y 共變異最大特徵向量。回 R(欄 = 框的 x,y,z 軸在世界的方向)。"""
    if len(Pk) < 2:
        return np.eye(3)
    c = np.cov(Pk[:, :2].T)
    w, v = np.linalg.eigh(c)
    if not np.isfinite(w).all() or w[-1] <= 1e-12:
        return np.eye(3)
    ax = v[:, -1]; ay = np.array([-ax[1], ax[0]])
    return np.array([[ax[0], ay[0], 0.0], [ax[1], ay[1], 0.0], [0.0, 0.0, 1.0]])


def run(sc):
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    hz = np.load(EVAL / HULL_ROOT / sc / "hull.npz")
    occ = hz["occupancy"].astype(bool); surf = _surface_of(occ) & occ   # ★ partition 版:新 hull 沒存 surface,用 add_surface_mask.surface_of 當場算(同定義,只用於統計)
    gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    plab = np.load(EVAL / in_root(g) / sc / "instances.npz")["labels"]
    ids = [int(k) for k in np.unique(plab[plab > 0])]
    if not ids:
        raise ValueError(f"{sc}: 沒有預測實例")
    names = [f"inst_{k}" for k in ids]
    inst_ids = list(ids)        # ★ 下方逐字複製的長框迴圈會重用變數名 ids(連通塊),另存實例號
    N = len(ids)
    allidx = np.indices(occ.shape).reshape(3, -1).T
    Cw = gm + (allidx + 0.5) * vs
    occf = occ.reshape(-1)
    Pl, LO, HI, Rs, POS = [], [], [], [], []
    for k in ids:
        Pk = gm + (np.argwhere(plab == k) + 0.5) * vs
        R = yaw_frame(Pk); pos = Pk.mean(0)
        loc = (Pk - pos) @ R
        Pl.append((Cw - pos) @ R)
        LO.append(loc.min(0) - vs / 2); HI.append(loc.max(0) + vs / 2); Rs.append(R); POS.append(pos)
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
    # ★ 2026-11-27 使用者:網路原本預測給實例的 voxel 維持原實例(「本來就是這樣阿」)。長框只決定【新增】voxel(原本沒群號)的歸屬;
    #   原預測 voxel 不受框重疊/邊界影響。(GT 版沒有「原本預測給誰」,所以只看框;預測版不可照搬。)
    pf = plab.reshape(-1)
    orig = pf > 0
    id2i = {k: i for i, k in enumerate(inst_ids)}
    lab[orig] = np.array([id2i[int(k)] + 1 for k in pf[orig]], np.int32)
    cnt = np.where(orig, 1, cnt)            # 原預測 voxel 不再算重疊
    boundary = boundary & ~orig
    # ★ 2026-11-27 使用者:「夾取時重疊的 voxel 給上層夾走,不是直接歸給上層」→ 標籤照 GT 規則保留「重疊 N+1」;
    #   另存 overlap_members(每個 voxel 落在哪些最終框,bit i = 第 i+1 個實例)與 inst_zc(各實例 voxel 平均高度),
    #   供夾取時判斷:夾走實例 i → 帶走 labels==i+1 的 voxel,以及 overlap 中含 i 且 i 為成員中 inst_zc 最高者的 voxel。
    # 2026-11-28:實例數 ≤ 63 時格式不變(每 voxel 一個 uint64,bit i = 第 i+1 個實例);> 63 時改存 (X,Y,Z,W) uint64,
    #   W = ceil(N/64),第 w 字的 bit b = 第 64w+b+1 個實例(build_meta.overlap_members_words 註明)。
    W = 1 if N <= 63 else (N + 63) // 64
    mem = np.zeros((len(Cw), W), np.uint64)
    for i in range(N):
        mem[cur[i] & occf & (cnt >= 2), i // 64] |= np.uint64(1) << np.uint64(i % 64)
    overlap_members = mem[:, 0].reshape(occ.shape) if W == 1 else mem.reshape(*occ.shape, W)
    inst_zc = np.array([POS[i][2] for i in range(N)], np.float64)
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
    meta = dict(script="pred_bbox_grow_partition.py", when=datetime.now().isoformat(timespec="seconds"), hull_root=HULL_ROOT, in_root=in_root(g),
                rule="初始框 = 預測實例 voxel(z 朝上、水平主成分方向)min/max ± 半 voxel;長框規則逐字同 gt_bbox_grow_labels.py;網路原本預測的 voxel 維持原實例,長框只決定新增 voxel;新增 voxel 的重疊標 N+1;overlap_members 記所屬框、inst_zc 記實例高度,夾取時重疊由上層帶走",
                labelmap={str(i + 1): n for i, n in enumerate(names)},
                overlap_label=N + 1, boundary_label=N + 2, uncovered_label=0, iterations=it, overlap_members_words=W,
                n_components_26=int(ncomp), own_components={names[i]: own_comps[i] for i in range(N)},
                all=t_all, surface=t_surf, interior=t_int, boxes=boxes)
    out = EVAL / f"{OUT_ROOT}_{g}" / sc; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "instances.npz", labels=labels, grid_min=hz["grid_min"], voxel_size=hz["voxel_size"],
                        occupancy=hz["occupancy"], overlap_members=overlap_members, inst_zc=inst_zc, build_meta=json.dumps(meta, ensure_ascii=False))
    return meta


def main():
    for sc in sys.argv[1:]:
        m = run(sc)
        print(json.dumps({"scene": sc, "n_inst": len(m["boxes"]), "iterations": m["iterations"], "all": {k: v for k, v in m["all"].items() if k != "per_obj"}},
                         ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
