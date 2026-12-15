#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""pp_bbox_build.py — SPEC_pp_llm_bbox.md §2（使用者 2026-11-30「好」「a」）：新管線長框實例 drop50 → P-P 用形狀＋檢查器格式場景圖。★ 新檔。
＝pp_v3bbox_build.py 的做法（形狀、own.npz、場景圖欄位），差別：
  - 場景＝llm_label_tasks_formal_k10_v5 題目場景 ∩ scenes_mk_4350（209 場）。
  - 實例＝srp_hull_predbboxgrow_<TAG>_{g}；歸屬＝pp_v3bbox_build.ownership（同 build_sg_pred_bbox）；每個實例都建節點（斷言歸屬後都有 voxel）。
  - on、front_back、left_right、centroid 照抄已評估的 llm_label_sg_pred_<TAG>_bbox（RESULT_sg_pred_bbox.md）；斷言節點 label、n_vox、質心＝本檔重算。
  - gt_map／node_role（只供事後分析，不給 LLM、檢查器）＝eval_sg_pred_bbox.mesh_objmap（GT 網格歸屬多數決，同場景圖評估）的代表群。
  - name＝pp_node{id:02d}（只給 oracle log）；views＝GT 世界場景圖的 12 視角；blocks_access 全 0。
輸出（已存在 raise）：data/eval/llm_label_pp_shapes_bbox_<TAG>/<場>/{node%02d.ply, own.npz, shapes.json}、
  data/eval/llm_label_pp_sg_bbox_<TAG>/<場>/scene_graph.json。
用法：pp_bbox_build.py --tag TAG (<場 ...> | --all)
"""
import argparse
import datetime
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pp_v3bbox_build as PV          # noqa: E402  (ownership、SG_ROOT)
import build_sg_pred_bbox as B        # noqa: E402  (scenes、inst_path、HULL_ROOT)
import eval_sg_pred_bbox as EB        # noqa: E402  (mesh_objmap)
import sg_dir_sv as D                 # noqa: E402
from pp_shapes import voxel_surface   # noqa: E402

EVAL = B.EVAL; REPO = B.REPO
TASKS = EVAL / "llm_label_tasks_formal_k10_v5" / "tasks.json"
TAGS = ("occmalisBCEp9_drop50", "occmalisBCEs1p9_drop50", "occmalisBCEs2p9_drop50", "occmalisBCEmpdp005p9_drop50")
SCRIPT = "llm_label/experiments/task_design_20261115/pp_bbox_build.py"


def task_scenes():
    S = set(B.SCENES.read_text().split())
    return sorted({t["scene"] for t in json.loads(TASKS.read_text())["tasks"]} & S)


def run_scene(tag, sc):
    out_sh, out_sg = EVAL / f"llm_label_pp_shapes_bbox_{tag}" / sc, EVAL / f"llm_label_pp_sg_bbox_{tag}" / sc / "scene_graph.json"
    if out_sh.exists() or out_sg.exists():
        raise FileExistsError(sc)
    g = B.group(sc); ip = B.inst_path(tag, sc); iroot = ip.parent.parent.name
    z = np.load(ip); h = np.load(EVAL / B.HULL_ROOT / sc / "hull.npz")
    occ = h["occupancy"].astype(bool); L = z["labels"]; gm = z["grid_min"].astype(float); vs = float(z["voxel_size"])
    if not np.array_equal(z["grid_min"], h["grid_min"]) or vs != float(h["voxel_size"]) or not np.array_equal(z["occupancy"].astype(bool), occ) \
            or (L[~occ] != 0).any():
        raise RuntimeError(f"{sc}: 實例與 hull 網格／佔據不符")
    imeta = json.loads(str(z["build_meta"]))
    if imeta.get("overlap_members_words", 1) != 1:
        raise RuntimeError(f"{sc}: overlap_members_words={imeta['overlap_members_words']}")
    own, N, _, cnt = PV.ownership(z)
    own[~occ] = 0
    esg_p = EVAL / f"llm_label_sg_pred_{tag}_bbox" / sc / "scene_graph.json"
    esg = json.loads(esg_p.read_text())
    if esg["build_meta"]["script"] != B.SCRIPT or esg["build_meta"]["instances"] != str(ip.relative_to(REPO)):
        raise RuntimeError(f"{sc}: 已評估場景圖來源不符")
    if [n["label"] for n in esg["nodes"]] != list(range(1, N + 1)):
        raise RuntimeError(f"{sc}: 已評估場景圖節點 ≠ 實例 1..N")
    out_sh.mkdir(parents=True)
    own_id = np.zeros(own.shape, np.int16); nodes_sh, nodes_sg = [], []
    for i, k in enumerate(range(1, N + 1)):
        o = own == k; nv = int(o.sum())
        if nv == 0:
            raise RuntimeError(f"{sc}: 實例 {k} 歸屬後 0 voxel")
        own_id[o] = i + 1
        c = [round(float(x), 4) for x in (gm + (np.array(np.nonzero(o)).T + 0.5) * vs).mean(0)]
        if esg["nodes"][i]["n_vox"] != nv or esg["nodes"][i]["centroid_m"] != c:
            raise RuntimeError(f"{sc} node{i}: n_vox／質心與已評估場景圖不同")
        V, F = voxel_surface(o, gm, vs); msh = trimesh.Trimesh(V, F, process=False); vol = float(msh.volume)
        if abs(vol - nv * vs ** 3) > 1e-6 * nv * vs ** 3:
            raise RuntimeError(f"{sc} node{i}: 網格體積不符")
        msh.export(out_sh / f"node{i:02d}.ply")
        nodes_sh.append(dict(id=i, label=k, n_vox=nv, n_vox_label_only=int((L == k).sum()), volume_m3=round(vol, 8), n_faces=len(F),
                             watertight=bool(msh.is_watertight), bbox_min=[round(float(x), 4) for x in V.min(0)], bbox_max=[round(float(x), 4) for x in V.max(0)]))
        nodes_sg.append(dict(id=i, name=f"pp_node{i:02d}", label=k, n_vox=nv, centroid_m=c))
    np.savez_compressed(out_sh / "own.npz", own=own_id, grid_min=z["grid_min"], voxel_size=z["voxel_size"])
    m = EB.mesh_objmap(iroot, B.HULL_ROOT, sc)
    gsg = json.loads((EVAL / PV.SG_ROOT[g] / sc / "scene_graph.json").read_text())
    gnames = [n["name"] for n in gsg["nodes"]]
    if set(gnames) != set(m["found"]) | set(m["miss"]):
        raise RuntimeError(f"{sc}: GT 世界場景圖物體 ≠ owner 物體")
    rep = {v["obj"]: k - 1 for k, v in m["inst"].items() if v["role"] == "rep"}
    gt_map = {nm: rep.get(nm) for nm in gnames}
    node_role = {str(k - 1): m["inst"][k]["role"] for k in range(1, N + 1)}
    views = list(gsg.get("views") or [])
    if len(views) != 12:
        raise RuntimeError(f"{sc}: 視角數 {len(views)}")
    stats = dict(n_inst=N, occupancy=int(occ.sum()), uncovered=int((occ & (L == 0)).sum()), **cnt,
                 n_found=m["n_found"], n_miss=m["n_miss"], n_ghost_only=m["n_ghost_only"])
    now = datetime.datetime.now().isoformat(timespec="seconds")
    (out_sh / "shapes.json").write_text(json.dumps(dict(scene=sc, nodes=nodes_sh, build_meta=dict(
        script=SCRIPT, built=now, inst_root=iroot, hull_root=B.HULL_ROOT, inst_build_meta_when=imeta.get("when"), voxel_size=vs, stats=stats,
        ownership="labels==i→i；重疊→成員中 inst_zc 最高（同值取 label 小）；邊界／未框到→無（pp_v3bbox_build.ownership）",
        mesh="體素外表面（pp_shapes.voxel_surface，6 鄰接外露面，各 2 三角形），世界座標 m")), indent=1, ensure_ascii=False))
    M = N
    res = dict(scene=sc, nodes=nodes_sg, views=views, on=esg["on"], front_back=esg["front_back"], left_right=esg["left_right"],
               blocks_access={v: [[0] * M for _ in range(M)] for v in views}, legend=dict(D.LEGEND, name="pp_node{id}：只給 log"),
               gt_map=gt_map, node_role=node_role,
               build_meta=dict(script=SCRIPT, built=now, inst_root=iroot, source=str(esg_p.relative_to(REPO)), shapes=f"data/eval/llm_label_pp_shapes_bbox_{tag}/{sc}",
                               relations="on／front_back／left_right 照抄 source（on_rule_v6.on_v6a、sg_dir_sv.directions）", blocks_access="全 0（§12 #1 不使用）",
                               gt_map="eval_sg_pred_bbox.mesh_objmap 代表群（GT 網格歸屬多數決；只供事後分析，不給 LLM／檢查器）", stats=stats))
    out_sg.parent.mkdir(parents=True)
    out_sg.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return stats, int(np.sum(esg["on"])), sum(v is None for v in gt_map.values())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True, choices=TAGS)
    ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    allsc = task_scenes()
    if len(allsc) != 209:
        raise RuntimeError(f"題目場景 ∩ 4350 = {len(allsc)}，不是 209")
    scs = allsc if a.all else a.scenes
    if not scs or set(scs) - set(allsc):
        raise ValueError(f"不在題目場景內：{set(scs) - set(allsc)}")
    tot = Counter()
    for i, sc in enumerate(scs):
        st, n_on, n_none = run_scene(a.tag, sc)
        for k in ("n_inst", "n_found", "n_miss", "n_ghost_only", "overlap", "boundary", "uncovered", "occupancy"):
            tot[k] += st[k]
        print(f"[{i + 1}/{len(scs)}] {sc} 節點 {st['n_inst']} on {n_on} GT 沒對到 {n_none} 全鬼影 {st['n_ghost_only']}", flush=True)
    print("合計", dict(tot), flush=True)


if __name__ == "__main__":
    main()
