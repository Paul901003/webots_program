#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_mesh_owner_bgonly.py — 複製自 build_mesh_owner.py(原檔不改),唯一差別:hull = srp_hull_mv2bgonly_v12_am1(空場景差前景 hull),
輸出 srp_hull_meshowner_bgonly_am1。★ 新檔(2026-12-18,使用者同意規格)。其餘(取樣、seed、填實心、編碼)逐字相同。
--- 原 docstring ---
build_mesh_owner.py — 每個 hull voxel 屬於哪個 GT 物體(在其網格實體內)還是鬼影;存成正式產物。

★ 新檔(2026-11-28,使用者同意規格)。輸出 data/eval/srp_hull_meshowner_am1/<場>/owner.npz(已存在則 raise)。
真值:GT 網格實體 = 同 eval_mesh.solid_mesh_occ 的做法(網格表面取 N_SAMPLE 點 → 標到網格 → binary_fill_holes 填實心),
  但取樣**固定 seed**(SEED + 物體序號),結果可重現;eval_mesh.py 不改。
owner(int16,同 hull 網格):-1 = 不在 hull occupancy;0 = 在 occupancy 但不在任何 GT 網格實體內(鬼影);
  1..N = 只在第 k 號物體的網格實體內(編號 = srp_hull_gtbboxgrow_am1 的 labelmap);N+1 = 同時在 ≥2 個物體實體內(接觸面)。
另存 multi_members(uint64 位元,bit k-1 = 物體 k)給 N+1 的 voxel。
用法:build_mesh_owner.py <場...>
"""
import json, sys
from datetime import datetime
from pathlib import Path
import numpy as np, trimesh
from scipy import ndimage
R = Path(__file__).resolve().parents[2]; EV = R / "data" / "eval"
sys.path.insert(0, str(R / "srp" / "stage2_instances"))
import eval_mesh as EM   # noqa: E402
HULL = "srp_hull_mv2bgonly_v12_am1"; GTB = "srp_hull_gtbboxgrow_am1"; OUT = EV / "srp_hull_meshowner_bgonly_am1"; SEED = 20261128


def run(sc):
    out = OUT / sc
    if out.exists(): raise FileExistsError(out)
    hz = np.load(EV / HULL / sc / "hull.npz"); occ = hz["occupancy"].astype(bool); gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    lm = json.loads(str(np.load(EV / GTB / sc / "instances.npz")["build_meta"]))["labelmap"]; n2k = {v: int(k) for k, v in lm.items()}; N = len(lm)
    if N > 63: raise ValueError(f"{sc}: 物體 {N} > 63")
    objs = EM.gt_objects(sc)
    if sorted(o["name"] for o in objs) != sorted(n2k): raise AssertionError(f"{sc}: GT 物體 {sorted(o['name'] for o in objs)} != labelmap {sorted(n2k)}")
    cnt = np.zeros(occ.shape, np.int16); mem = np.zeros(occ.shape, np.uint64); one = np.zeros(occ.shape, np.int16)
    for o in objs:
        name = o["name"]; k = n2k[name]; m = EM.load_mesh(name)
        if m is None: raise FileNotFoundError(f"{sc}: {name} 沒有網格")
        Rm = EM.aa_to_mat(o.get("rotation_axis_angle", [0, 1, 0, 0])[:3], o.get("rotation_axis_angle", [0, 1, 0, 0])[3])
        Vw = (m.vertices - EM.ycb_center(name)) @ Rm.T + np.asarray(o["position_m"], float)
        pts, _ = trimesh.sample.sample_surface(trimesh.Trimesh(vertices=Vw, faces=m.faces, process=False), EM.N_SAMPLE, seed=SEED + k)
        idx = np.floor((pts - gm) / vs).astype(int); ok = np.all((idx >= 0) & (idx < np.array(occ.shape)), axis=1); idx = idx[ok]
        surf = np.zeros(occ.shape, bool); surf[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        solid = ndimage.binary_fill_holes(surf)
        cnt += solid; mem[solid] |= np.uint64(1) << np.uint64(k - 1); one[solid] = k
    owner = np.where(cnt == 1, one, np.where(cnt >= 2, N + 1, 0)).astype(np.int16); owner[~occ] = -1
    mem[(cnt < 2) | ~occ] = 0
    meta = dict(script="srp/stage4_probe/build_mesh_owner_bgonly.py", when=datetime.now().isoformat(timespec="seconds"), hull_root=HULL, labelmap_from=GTB,
                labelmap=lm, n_sample=EM.N_SAMPLE, seed=f"{SEED}+k", method="eval_mesh.solid_mesh_occ 同法(sample_surface→voxel→binary_fill_holes),固定 seed",
                codes={"-1": "不在 occupancy", "0": "鬼影(occupancy 內、不在任何 GT 實體)", "1..N": "只在該物體實體內", "N+1": "同時在 ≥2 物體實體內"},
                counts={"occ": int(occ.sum()), "ghost": int((owner == 0).sum()), "multi": int((owner == N + 1).sum()),
                        "per_obj": {lm[str(k)]: int((owner == k).sum()) for k in range(1, N + 1)}})
    out.mkdir(parents=True)
    np.savez_compressed(out / "owner.npz", owner=owner, multi_members=mem, grid_min=hz["grid_min"], voxel_size=hz["voxel_size"], build_meta=json.dumps(meta, ensure_ascii=False))
    return meta["counts"]


if __name__ == "__main__":
    for sc in sys.argv[1:]:
        c = run(sc); print(json.dumps({"scene": sc, "occ": c["occ"], "ghost": c["ghost"], "multi": c["multi"]}), flush=True)
