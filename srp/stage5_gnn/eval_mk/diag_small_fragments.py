#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_small_fragments.py — 新版合併後的小實例(<50 voxel)到底是什麼:鬼影還是物體的一部分、屬於誰、怎麼來的。

★ 新檔(2026-11-26,使用者:「這些小碎片怎麼來的、實際是什麼東西、是鬼影還是物體的一部分」)。唯讀;輸出逐場 CSV 列到 stdout。
拿什麼:合併後 srp_hull_divB_t101_mk90_<g>;合併前 srp_hull_semclusterMKks_r640f16_am1_<g>(含 small_mask = 分群時 <50 voxel 的連通塊);
       GT 網格實體 eval_mesh.solid_mesh_occ(use_cache=False);長框標籤 srp_hull_gtbboxgrow_am1。
每個小實例記:大小、真實 voxel 數(在任一 GT 實體內)、鬼影 voxel 數、長框標籤多數物體(或 未框/重疊邊界)、
  該物體在合併結果是否有 ≥50 voxel 的實例(= 是已找到物體的碎片)、
  來源:是否全在 small_mask 內(= keepsmall 保留下來的小塊);在舊規則下的去向:26 鄰接到任一大實例(合併前 ≥50)→「舊規則會併進鄰居」,否則「舊規則會丟掉」。
用法:./diag_small_fragments.py <場...>   (輸出 CSV 到 stdout)
"""
import csv, json, re, sys
import numpy as np
from pathlib import Path
from scipy import ndimage
REPO = Path(__file__).resolve().parents[3]; EVAL = REPO / "data" / "eval"
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); import eval_mesh as EM   # noqa: E402
HULL = "srp_hull_mv2_v12_am1"; GT = "srp_hull_gtbboxgrow_am1"; ST = ndimage.generate_binary_structure(3, 3)
w = csv.writer(sys.stdout)
w.writerow(["scene", "group", "inst", "n", "real", "ghost", "bbox_obj", "obj_has_big", "from_small", "old_rule"])
for sc in sys.argv[1:]:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    lab = np.load(EVAL / f"srp_hull_divB_t101_mk90_{g}" / sc / "instances.npz")["labels"]
    bz = np.load(EVAL / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz"); base = bz["labels"]; sm = bz["small_mask"]
    gz = np.load(EVAL / GT / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}; N = len(i2n); gl = gz["labels"]
    hz = np.load(EVAL / HULL / sc / "hull.npz")
    solid = np.zeros(lab.shape, bool)
    for x in EM.solid_mesh_occ(sc, hz["grid_min"], float(hz["voxel_size"]), lab.shape, use_cache=False).values():
        solid |= x
    u, c = np.unique(lab[lab > 0], return_counts=True); size = dict(zip(u.tolist(), c.tolist()))
    bu, bc = np.unique(base[base > 0], return_counts=True); bigbase = np.isin(base, bu[bc >= 50])
    bigobj = set()
    for k, n in size.items():
        if n >= 50:
            t = gl[lab == k]; t = t[(t >= 1) & (t <= N)]
            if t.size: bigobj.add(int(np.bincount(t).argmax()))
    for k, n in size.items():
        if n >= 50: continue
        m = lab == k; t = gl[m]; to = t[(t >= 1) & (t <= N)]
        ob = i2n[int(np.bincount(to).argmax())] if to.size else ("重疊或邊界" if (t > N).any() else "未框")
        has = (int(np.bincount(to).argmax()) in bigobj) if to.size else False
        old = "併進鄰居" if (ndimage.binary_dilation(m, ST) & bigbase & ~m).any() else "丟掉"
        w.writerow([sc, g, k, n, int((m & solid).sum()), int((m & ~solid).sum()), ob, int(has), int(bool(sm[m].all())), old])
    sys.stdout.flush()
