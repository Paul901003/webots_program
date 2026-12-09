#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""pp_shapes_v5.py — ＝pp_shapes.py 複本，只改題目檔＝llm_label_tasks_formal_k10_v5（新題 29 場沒有 P-P 資料；使用者 2026-11-24「好」）；輸出同一 root（只新增場景，已存在 raise）。★ 新檔。
原說明：pp_shapes.py — P-P 用的預測物體形狀：每個預測節點的「體素外表面網格」（使用者 2026-11-19 選 a；環境無 scikit-image，不做 marching cubes）。★ 新檔。
對象：v3 題目 432 場的預測場景圖 llm_label_sg_pred_c4pbnlr1e4_v6a 每個節點（含碎片）。
體素：同 build_sg_pred_v6a_c4 的填實心（on_rule_v5_solid.fill(labels, hull occupancy)）後 solid==label 的體素（5 mm）。
網格：每個體素凡相鄰（6 鄰接）位置不屬此節點的那一面輸出 2 個三角形；角點在體素角落格點上共用（世界座標＝grid_min＋index·voxel_size），
  法向朝外（軸序 (a,b,c) 循環、b×c＝a 的頂點順序）。表面為階梯狀，不平滑、不簡化。
檢查（不符 raise）：網格體積＝體素數 × voxel_size³（相對誤差 < 1e-6）；面數＝外露面數 × 2。另記 is_watertight（只以邊連接的體素會產生非流形邊，照實記錄、不 raise）。
輸出：data/eval/llm_label_pp_shapes_c4/<scene>/node{id:02d}.ply＋shapes.json（每節點 label、n_vox、volume_m3、bbox、watertight；已存在 raise）。
用法：pp_shapes.py <scene ...> | --all
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sg_pred_common_c4 as C4    # noqa: E402
import on_rule_v5_solid as S5     # noqa: E402

EVAL = C4.EVAL
PRED = "llm_label_sg_pred_c4pbnlr1e4_v6a"
OUT = "llm_label_pp_shapes_c4"
TASKS = EVAL / "llm_label_tasks_formal_k10_v5" / "tasks.json"   # v5：題目場景改 k10_v5（只補 k20_v3 沒有的 29 場）


def voxel_surface(occ, gm, vs):
    """occ：bool 3D（只含此節點）。回傳 (vertices, faces)。"""
    P = np.pad(occ, 1)
    shape = np.array(occ.shape) + 1
    vid = lambda ijk: (ijk[:, 0] * shape[1] + ijk[:, 1]) * shape[2] + ijk[:, 2]
    faces = []
    for a in range(3):
        b, c = (a + 1) % 3, (a + 2) % 3
        for d in (1, -1):
            nb = np.roll(P, -d, axis=a)                       # 往 +a（d=1）或 −a 的鄰居
            exp = (P & ~nb)[1:-1, 1:-1, 1:-1]
            idx = np.array(np.nonzero(exp)).T
            if not len(idx):
                continue
            base = idx.copy()
            if d == 1:
                base[:, a] += 1                               # 面在體素的 +a 側平面
            ea, eb, ec = np.eye(3, dtype=int)[a], np.eye(3, dtype=int)[b], np.eye(3, dtype=int)[c]
            q = [base, base + eb, base + eb + ec, base + ec]  # 從 +a 看為逆時針（法向 +a）
            if d == -1:
                q = q[::-1]
            v = [vid(x) for x in q]
            faces += [np.stack([v[0], v[1], v[2]], 1), np.stack([v[0], v[2], v[3]], 1)]
    F = np.concatenate(faces)
    used, inv = np.unique(F, return_inverse=True)
    ijk = np.stack(np.unravel_index(used, tuple(shape)), 1)
    V = gm + ijk * vs
    return V, inv.reshape(-1, 3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    by = sorted({t["scene"] for t in json.loads(TASKS.read_text())["tasks"]})
    allsc = C4.scenes()
    scs = by if a.all else a.scenes
    if not scs or set(scs) - set(by):
        raise ValueError(f"不在題目場景內：{set(scs) - set(by)}")
    for i, sc in enumerate(scs):
        out = EVAL / OUT / sc
        if (out / "shapes.json").exists():
            raise FileExistsError(out / "shapes.json")
        sub = allsc[sc]; ir = C4.INST_ROOTS[sub]
        psg = json.loads((EVAL / PRED / sc / "scene_graph.json").read_text())
        z = np.load(EVAL / ir / sc / "instances.npz"); h = np.load(EVAL / C4.HULL_ROOT / sc / "hull.npz")
        labels, gm, vs = z["labels"], z["grid_min"].astype(float), float(z["voxel_size"])
        if not np.array_equal(z["grid_min"], h["grid_min"]):
            raise RuntimeError(f"{sc}: 網格與 hull 不符")
        solid = S5.fill(labels, h["occupancy"].astype(bool))
        out.mkdir(parents=True, exist_ok=True)
        nodes = []
        for n in psg["nodes"]:
            occ = solid == n["label"]; nv = int(occ.sum())
            if nv != n["n_vox_solid"]:
                raise RuntimeError(f"{sc} node{n['id']}: 體素數 {nv} ≠ 場景圖 n_vox_solid {n['n_vox_solid']}")
            V, F = voxel_surface(occ, gm, vs)
            m = trimesh.Trimesh(V, F, process=False)
            vol = float(m.volume); want = nv * vs ** 3
            if abs(vol - want) > 1e-6 * want:
                raise RuntimeError(f"{sc} node{n['id']}: 網格體積 {vol} ≠ 體素體積 {want}")
            m.export(out / f"node{n['id']:02d}.ply")
            nodes.append(dict(id=n["id"], label=n["label"], n_vox=nv, volume_m3=round(vol, 8), n_faces=len(F), watertight=bool(m.is_watertight),
                              bbox_min=[round(float(x), 4) for x in V.min(0)], bbox_max=[round(float(x), 4) for x in V.max(0)]))
        (out / "shapes.json").write_text(json.dumps(dict(scene=sc, nodes=nodes, build_meta=dict(
            script="llm_label/experiments/task_design_20261115/pp_shapes_v5.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            pred_sg=PRED, inst_root=ir, hull_root=C4.HULL_ROOT, fill="on_rule_v5_solid.fill", voxel_size=vs,
            mesh="體素外表面（6 鄰接外露面，各 2 三角形），世界座標 m")), indent=1, ensure_ascii=False))
        print(f"[{i + 1}/{len(scs)}] {sc} 節點 {len(nodes)} 非 watertight {sum(not x['watertight'] for x in nodes)}", flush=True)


if __name__ == "__main__":
    main()
