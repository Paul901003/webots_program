#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_sg_pred_bbox.py — SPEC_sg_pred_bbox_eval.md §1（使用者 2026-11-29「好」）：長框版預測實例 → 預測場景圖。★ 新檔。
輸入：data/eval/srp_hull_predbboxgrow_<TAG>_{stkb,occb,nb}/<場>/instances.npz（TAG 見 TAGS；11-29 起評 *_drop50 三份＋c4p9）。
規則（同 pp_v3bbox_build.py §1–§2，直接用它的 ownership()）：
  歸屬：labels＝k → k；重疊（N+1）→ overlap_members 中 inst_zc 最高者（同值取 label 小）；邊界（N+2）、未框到（0）→ 不歸任何節點。
  節點＝每個實例 k，依 label 排序給 O 編號，name=None；斷言每個實例歸屬後都有 voxel。
  質心＝歸屬後 voxel 中心平均（0.1 mm）；on＝on_rule_v6.on_v6a（歸屬後佔據）；前後左右＝sg_dir_sv.directions；blocks_access 不算。
斷言：場景集合＝scenes_mk_4350.txt 且與 EXCLUDED_SCENES 無交集；instances 的 grid_min／voxel_size／occupancy＝srp_hull_mv2_v12_am1 hull.npz；
  overlap_members_words 不存在或＝1。
輸出：data/eval/llm_label_sg_pred_<TAG>_bbox<SUFFIX>/<場>/scene_graph.json（已存在 raise）。
用法：build_sg_pred_bbox.py --tag TAG [--suffix _sub12] (<場 ...> | --all)
"""
import argparse
import datetime
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import on_rule_v6 as R6            # noqa: E402
import sg_dir_sv as D              # noqa: E402
import pp_v3bbox_build as PV       # noqa: E402  (只用 ownership())
import eval_sg_pred_v2 as E2       # noqa: E402

REPO = HERE.parents[2]
EVAL = REPO / "data" / "eval"
HULL_ROOT = "srp_hull_mv2_v12_am1"
SCENES = Path("/home/cho/webots_program/srp/stage5_gnn/scenes_mk_4350.txt")
DEV294 = REPO / "srp" / "nk_lowel" / "scenes_common294.txt"
TAGS = ("occmalisBCEp9", "occmalisBCEs1p9", "occmalisBCEs2p9", "c4p9",
        "occmalisBCEp9_drop50", "occmalisBCEs1p9_drop50", "occmalisBCEs2p9_drop50", "occmalisBCEmpdp005p9_drop50")   # 11-29 加 drop50（清 <50 voxel 實例後重長框）；11-30 加 mpdp005（GNN 正式設定，使用者「跑新的」）
SCRIPT = "llm_label/experiments/task_design_20261115/build_sg_pred_bbox.py"


def group(sc):
    return sc.split("_")[0].rstrip("0123456789")


def scenes(tag):
    """回傳 {scene: subset}，subset ∈ {stkb, stkbX, occb, nb}；斷言同規格 §0。"""
    S = SCENES.read_text().split()
    if len(S) != 4350 or len(set(S)) != 4350:
        raise RuntimeError("scenes_mk_4350.txt 不是 4350 場")
    if set(S) & set(E2.load_excluded()):
        raise RuntimeError("scenes_mk_4350 與 EXCLUDED_SCENES 有交集")
    have = set()
    for g in ("stkb", "occb", "nb"):
        have |= {p.name for p in (EVAL / f"srp_hull_predbboxgrow_{tag}_{g}").iterdir() if p.is_dir()}
    if have != set(S):
        raise RuntimeError(f"{tag}: 實例場景集合 ≠ scenes_mk_4350（差 {len(have ^ set(S))}）")
    dev = set(DEV294.read_text().split())
    return {s: ("stkbX" if s in dev else "stkb") if group(s) == "stkb" else group(s) for s in sorted(S)}


def inst_path(tag, sc):
    return EVAL / f"srp_hull_predbboxgrow_{tag}_{group(sc)}" / sc / "instances.npz"


def run_scene(tag, sc, sub, out_root):
    out = EVAL / out_root / sc
    if out.exists():
        raise FileExistsError(out)
    ip = inst_path(tag, sc)
    z = np.load(ip); h = np.load(EVAL / HULL_ROOT / sc / "hull.npz")
    occ = h["occupancy"].astype(bool); L = z["labels"]; gm = z["grid_min"].astype(float); vs = float(z["voxel_size"])
    if not np.array_equal(z["grid_min"], h["grid_min"]) or vs != float(h["voxel_size"]) or not np.array_equal(z["occupancy"].astype(bool), occ) \
            or (L[~occ] != 0).any():
        raise RuntimeError(f"{sc}: 實例與 hull 網格／佔據不符")
    imeta = json.loads(str(z["build_meta"]))
    if imeta.get("overlap_members_words", 1) != 1:
        raise RuntimeError(f"{sc}: overlap_members_words={imeta['overlap_members_words']}")
    own, N, _, cnt = PV.ownership(z)
    own[~occ] = 0
    occs, nodes = {}, []
    for i, k in enumerate(range(1, N + 1)):
        o = own == k
        if not o.any():
            raise RuntimeError(f"{sc}: 實例 {k} 歸屬後 0 voxel")
        occs[i] = o
        c = (gm + (np.array(np.nonzero(o)).T + 0.5) * vs).mean(0)
        nodes.append(dict(id=i, name=None, label=k, n_vox=int(o.sum()), n_vox_label_only=int((L == k).sum()), centroid_m=[round(float(x), 4) for x in c]))
    on = np.zeros((N, N), int)
    for x, y, _ in R6.on_v6a(occs, gm, vs):
        on[x, y] = 1
    fb, lr, table = D.directions([n["centroid_m"] for n in nodes], on)
    stats = dict(n_inst=N, occupancy=int(occ.sum()), uncovered=int((occ & (L == 0)).sum()), **cnt)
    res = dict(scene=sc, nodes=nodes, on=on.tolist(), front_back=fb.tolist(), left_right=lr.tolist(), blocks_access=None,
               legend=dict(D.LEGEND, name="None：預測節點無名稱"),
               build_meta=dict(script=SCRIPT, built=datetime.datetime.now().isoformat(timespec="seconds"), instances=str(ip.relative_to(REPO)),
                               instances_meta_when=imeta.get("when"), instances_in_root=imeta.get("in_root"), subset=sub, grid_hull=HULL_ROOT,
                               ownership="labels==k→k；重疊→成員中 inst_zc 最高（同值取 label 小）；邊界／未框到→無（pp_v3bbox_build.ownership）",
                               on_rule=R6.RULE_A, directions="sg_dir_sv.directions（SceneVerse 式）", table_level=table,
                               centroid="歸屬後 voxel 中心平均", blocks_access="不算（TASK_SPEC §12 #1）", stats=stats))
    out.mkdir(parents=True)
    (out / "scene_graph.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True, choices=TAGS); ap.add_argument("--suffix", default="")
    ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    allsc = scenes(a.tag)
    scs = sorted(allsc) if a.all else a.scenes
    if not scs or set(scs) - set(allsc):
        raise ValueError(f"場景不合法：{set(scs) - set(allsc)}")
    out_root = f"llm_label_sg_pred_{a.tag}_bbox{a.suffix}"
    t0 = time.time()
    for i, sc in enumerate(scs):
        r = run_scene(a.tag, sc, allsc[sc], out_root); gc.collect()
        if len(scs) <= 50 or (i + 1) % 200 == 0 or i + 1 == len(scs):
            print(f"[{i + 1}/{len(scs)}] {sc} nodes={len(r['nodes'])} on={sum(map(sum, r['on']))} t={time.time() - t0:.0f}s", flush=True)
    print("寫入", EVAL / out_root)


if __name__ == "__main__":
    main()
