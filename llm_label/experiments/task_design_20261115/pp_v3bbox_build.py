#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""pp_v3bbox_build.py — SPEC_lift_v3bbox.md §1–§2（使用者 2026-11-27「好」）：用新預測實例 srp_hull_predbboxgrow_v3p9_<g> 建
「參考解在預測世界」用的形狀與場景圖（取代 c4 的 pp_shapes_v5.py／pp_scene_graph_v5.py；那兩支不改）。★ 新檔。
對象：/home/cho/webots_program/srp/stage5_gnn/eval_mk/lift_cases_v3bbox.json 的 58 場（70 題）。
§1 形狀（每個 voxel 只歸一個節點）：labels＝i（1..N）→ 實例 i；labels＝N+1（重疊）→ overlap_members 成員中 inst_zc 最高者
   （＝GNN session 夾取規則「重疊由上層帶走」，碰撞形狀同一規則；成員 zc 相同取 label 小者）；labels＝N+2（邊界）、0（未框到）→ 不歸任何節點。
   不做填實心（新 labels 已涵蓋全部 occupancy）。歸屬後 0 voxel 的實例不建節點。節點 id＝保留實例依 label 排序 0..M−1。
   網格＝pp_shapes.voxel_surface（6 鄰接外露面），斷言網格體積＝voxel 數 × vs³。
§2 場景圖：質心＝歸屬後 voxel 中心平均；on＝on_rule_v6.on_v6a；前後左右＝sg_dir_sv.directions（與 c4 v6a 同函式）。
   gt_map（只供把參考解換成預測節點與物理反查，不給檢查器）：同 export_lift_cases_v3bbox.py——實例 k（原始 labels==k）在
   srp_hull_gtbboxgrow_am1 GT 長框標籤的多數決；同一 GT 物體多個實例取 (labels==k voxel 數, k) 最大者。
   斷言：每題 target 的對應＝題目檔 target.new_label（含 None）。
斷言：instances occupancy＝hull occupancy；overlap_label＝N+1、boundary_label＝N+2；重疊 voxel 必有成員；labels 外於 occupancy 為 0。
輸出（已存在 raise）：data/eval/llm_label_pp_shapes_v3bbox/<scene>/{node%02d.ply, own.npz(own＝節點id+1, 0＝無), shapes.json}、
  data/eval/llm_label_pp_sg_v3bbox/<scene>/scene_graph.json。
用法：pp_v3bbox_build.py <scene ...> | --all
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
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import on_rule_v6 as R6           # noqa: E402
import sg_dir_sv as D             # noqa: E402
from pp_shapes import voxel_surface   # noqa: E402

EVAL = REPO / "data" / "eval"
CASES = Path("/home/cho/webots_program/srp/stage5_gnn/eval_mk/lift_cases_v3bbox.json")
HULL_ROOT = "srp_hull_mv2_v12_am1"
GTBOX = "srp_hull_gtbboxgrow_am1"
SG_ROOT = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}
OUT_SH, OUT_SG = "llm_label_pp_shapes_v3bbox", "llm_label_pp_sg_v3bbox"
SCRIPT = "llm_label/experiments/task_design_20261115/pp_v3bbox_build.py"


def ownership(z):
    L = z["labels"]; m = json.loads(str(z["build_meta"])); N = len(m["labelmap"])
    if m["overlap_label"] != N + 1 or m["boundary_label"] != N + 2 or m["uncovered_label"] != 0:
        raise RuntimeError("labels 編碼不符")
    if [int(k) for k in m["labelmap"]] != list(range(1, N + 1)):
        raise RuntimeError("labelmap 不是 1..N")
    zc = np.asarray(z["inst_zc"], float)
    if zc.shape != (N,):
        raise RuntimeError("inst_zc 長度 ≠ N")
    own = np.where((L >= 1) & (L <= N), L, 0).astype(np.int32)
    ov = L == N + 1
    mem = z["overlap_members"][ov].astype(np.uint64)
    if (mem == 0).any() or (mem >> np.uint64(N)).any():
        raise RuntimeError("重疊 voxel 成員位元不合法")
    best = np.zeros(mem.shape, np.int32); bz = np.full(mem.shape, -np.inf)
    for q in range(N):          # label 由小到大，嚴格大於才換 → zc 相同取 label 小者
        has = ((mem >> np.uint64(q)) & np.uint64(1)).astype(bool)
        take = has & (zc[q] > bz)
        best[take] = q + 1; bz[take] = zc[q]
    own[ov] = best
    cnt = dict(overlap=int(ov.sum()), boundary=int((L == N + 2).sum()))
    return own, N, m, cnt


def gt_votes(sc, L, N):
    gz = np.load(EVAL / GTBOX / sc / "instances.npz")
    i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
    gl = gz["labels"]; G = len(i2n); by = {}
    for k in range(1, N + 1):
        t = gl[L == k]; t = t[(t >= 1) & (t <= G)]
        if t.size:
            by.setdefault(i2n[int(np.bincount(t).argmax())], []).append((int((L == k).sum()), k))
    return {nm: sorted(v, reverse=True)[0][1] for nm, v in by.items()}


def run_scene(sc, root, cases):
    o_sh, o_sg = EVAL / OUT_SH / sc, EVAL / OUT_SG / sc / "scene_graph.json"
    if o_sh.exists() or o_sg.exists():
        raise FileExistsError(sc)
    g = sc.split("_")[0].rstrip("0123456789")
    z = np.load(EVAL / root / sc / "instances.npz"); h = np.load(EVAL / HULL_ROOT / sc / "hull.npz")
    occ = h["occupancy"].astype(bool); L = z["labels"]; gm = z["grid_min"].astype(float); vs = float(z["voxel_size"])
    if not np.array_equal(z["grid_min"], h["grid_min"]) or vs != float(h["voxel_size"]) or not np.array_equal(z["occupancy"].astype(bool), occ) \
            or (L[~occ] != 0).any():
        raise RuntimeError(f"{sc}: 實例與 hull 網格／佔據不符")
    own, N, imeta, cnt = ownership(z)
    own[~occ] = 0
    keep = [k for k in range(1, N + 1) if (own == k).any()]
    k2id = {k: i for i, k in enumerate(keep)}
    own_id = np.zeros(own.shape, np.int16)
    for k, i in k2id.items():
        own_id[own == k] = i + 1
    o_sh.mkdir(parents=True)
    nodes_sh, nodes_sg, occs = [], [], {}
    for k, i in k2id.items():
        o = own == k; nv = int(o.sum()); occs[i] = o
        V, F = voxel_surface(o, gm, vs); msh = trimesh.Trimesh(V, F, process=False)
        vol = float(msh.volume)
        if abs(vol - nv * vs ** 3) > 1e-6 * nv * vs ** 3:
            raise RuntimeError(f"{sc} node{i}: 網格體積不符")
        msh.export(o_sh / f"node{i:02d}.ply")
        nodes_sh.append(dict(id=i, label=k, n_vox=nv, n_vox_label_only=int((L == k).sum()), volume_m3=round(vol, 8), n_faces=len(F),
                             watertight=bool(msh.is_watertight), bbox_min=[round(float(x), 4) for x in V.min(0)], bbox_max=[round(float(x), 4) for x in V.max(0)]))
        c = (gm + (np.array(np.nonzero(o)).T + 0.5) * vs).mean(0)
        nodes_sg.append(dict(id=i, name=f"pp_node{i:02d}", label=k, n_vox=nv, centroid_m=[round(float(x), 4) for x in c]))
    np.savez_compressed(o_sh / "own.npz", own=own_id, grid_min=z["grid_min"], voxel_size=z["voxel_size"])
    M = len(keep)
    on = np.zeros((M, M), int)
    for x, y, _ in R6.on_v6a(occs, gm, vs):
        on[x, y] = 1
    fb, lr, table = D.directions([n["centroid_m"] for n in nodes_sg], on)
    gsg = json.loads((EVAL / SG_ROOT[g] / sc / "scene_graph.json").read_text())
    votes = gt_votes(sc, L, N)
    gt_map = {gn["name"]: (k2id[votes[gn["name"]]] if gn["name"] in votes else None) for gn in gsg["nodes"]}
    for c in cases:                                        # 題目檔 target 對應一致
        want = c["target"]["new_label"]; got = votes.get(c["target"]["gt_name"])
        if want != got:
            raise RuntimeError(f"{sc} {c['key']}: target 對應 {got} ≠ 題目檔 {want}")
    views = list(gsg.get("views") or [])
    if len(views) != 12:
        raise RuntimeError(f"{sc}: 視角數 {len(views)}")
    stats = dict(n_inst=N, n_nodes=M, dropped_zero_vox=[k for k in range(1, N + 1) if k not in k2id], occupancy=int(occ.sum()),
                 uncovered=int((occ & (L == 0)).sum()), **cnt)
    (o_sh / "shapes.json").write_text(json.dumps(dict(scene=sc, nodes=nodes_sh, build_meta=dict(
        script=SCRIPT, built=datetime.datetime.now().isoformat(timespec="seconds"), inst_root=root, hull_root=HULL_ROOT,
        inst_build_meta_when=imeta.get("when"), voxel_size=vs, stats=stats,
        ownership="labels==i→i；重疊→成員中 inst_zc 最高（同值取 label 小）；邊界／未框到→無", mesh="體素外表面（6 鄰接外露面，各 2 三角形），世界座標 m")),
        indent=1, ensure_ascii=False))
    res = dict(scene=sc, nodes=nodes_sg, views=views, on=on.tolist(), front_back=fb.tolist(), left_right=lr.tolist(),
               blocks_access={v: [[0] * M for _ in range(M)] for v in views}, legend=dict(D.LEGEND, name="pp_node{id}：只給 log"),
               gt_map=gt_map, build_meta=dict(script=SCRIPT, built=datetime.datetime.now().isoformat(timespec="seconds"), inst_root=root,
                                              shapes=f"data/eval/{OUT_SH}/{sc}", on_rule=R6.RULE_A, directions="sg_dir_sv.directions（SceneVerse 式）",
                                              table_level=table, centroid="歸屬後 voxel 中心平均", blocks_access="全 0（§12 #1 不使用）",
                                              gt_map=f"{GTBOX} GT 長框標籤多數決（同 export_lift_cases_v3bbox.py；只供評估）", stats=stats))
    o_sg.parent.mkdir(parents=True)
    o_sg.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return stats, int(on.sum()), sum(v is None for v in gt_map.values())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    rows = json.loads(CASES.read_text())["rows"]
    roots = {}
    for r in rows:
        if roots.setdefault(r["scene"], r["inst_root"]) != r["inst_root"]:
            raise RuntimeError(f"{r['scene']}: inst_root 不一致")
    scs = sorted(roots) if a.all else a.scenes
    if not scs or set(scs) - set(roots):
        raise ValueError(f"不在題目場景內：{set(scs) - set(roots)}")
    tot = Counter()
    for i, sc in enumerate(scs):
        st, n_on, n_none = run_scene(sc, roots[sc], [r for r in rows if r["scene"] == sc])
        for k in ("n_inst", "n_nodes", "occupancy", "uncovered", "overlap", "boundary"):
            tot[k] += st[k]
        tot["dropped"] += len(st["dropped_zero_vox"])
        print(f"[{i + 1}/{len(scs)}] {sc} 實例 {st['n_inst']} 節點 {st['n_nodes']} on {n_on} GT 沒對到 {n_none}", flush=True)
    print("合計", dict(tot), flush=True)


if __name__ == "__main__":
    main()
