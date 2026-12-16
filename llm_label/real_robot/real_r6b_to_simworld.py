#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""real_r6b_to_simworld.py — R6b 第 b3 步（SPEC_R6_real_perception.md §7.2）。★ 新檔（2026-12-14）。
把實機 run 的規劃輸入從「管線世界」剛體轉到「模擬世界」（MoveIt／oracle／Webots 的底座在 A＝平移(−0.4001,0,0.0005)·Rz(180°)）：
  M＝A·Twb⁻¹；Twb＝實機管線世界←DH 底座（讀 <src>/r6_input_meta.json 的 Twb，即轉換時實際用的那個）。
  A·fk(q)＝M·Twb·fk(q) → 模擬裡規劃出的關節角 q＝實機該送的 q。A 的數值見 SPEC_R5_empty_table.md §11（殘差中位 0.79 mm）。
輸出新 run（--dst，已存在 raise），原 run 不動：
  data/eval/llm_label_pp_shapes_bbox_<TAG>/<場>/node*.ply（頂點 ×M）、shapes.json（bbox 由轉換後頂點重算、體積斷言不變）
  data/eval/llm_label_pp_sg_bbox_<TAG>/<場>/scene_graph.json（centroid_m ×M；on／front_back／left_right 照抄，不重算）
  其餘規劃輸入原樣複製：llm_label_clipnames_bbox_<TAG>、llm_label_sg_formal_world、llm_label_sg_gt_v2、real_task
  （own.npz 是軸對齊 voxel 網格，旋轉後不成立 → 不複製；oracle 不讀它，見 exec/grasp_oracle_pp_bbox.py:27-38）。
  M.json：M、A、Twb、來源。
用法：real_r6b_to_simworld.py <src run> <dst run> <場>"""
import json, shutil, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import trimesh

TAG = "occmalisBCEmpdp005p9_drop50"
src, dst, sc = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), sys.argv[3]
if dst.exists():
    raise FileExistsError(dst)
Twb = np.array(json.loads((src / "r6_input_meta.json").read_text())["Twb"], float)   # r6_input_meta 存到小數 6 位 → det 誤差 ~1e-7，下方容許 1e-5
A = np.eye(4); A[:3, :3] = np.diag([-1.0, -1.0, 1.0]); A[:3, 3] = [-0.4001, 0.0, 0.0005]
M = A @ np.linalg.inv(Twb)
if abs(np.linalg.det(M[:3, :3]) - 1) > 1e-5 or abs(M[2, 2] - 1) > 1e-6:
    raise RuntimeError(f"M 不是繞 z 的剛體：{M}")
es, ed = src / "data" / "eval", dst / "data" / "eval"
tf = lambda P: P @ M[:3, :3].T + M[:3, 3]
# 形狀
ss, sd = es / f"llm_label_pp_shapes_bbox_{TAG}" / sc, ed / f"llm_label_pp_shapes_bbox_{TAG}" / sc
sd.mkdir(parents=True)
S = json.loads((ss / "shapes.json").read_text())
for n in S["nodes"]:
    m = trimesh.load(ss / f"node{n['id']:02d}.ply", process=False); v0 = float(m.volume)
    m2 = trimesh.Trimesh(tf(np.asarray(m.vertices)), np.asarray(m.faces), process=False)
    if abs(float(m2.volume) - v0) > 1e-9 * max(1.0, abs(v0)) + 1e-12:
        raise RuntimeError(f"node{n['id']} 體積變了 {v0} → {m2.volume}")
    m2.export(sd / f"node{n['id']:02d}.ply")
    V = np.asarray(m2.vertices); n["bbox_min"] = [round(float(x), 4) for x in V.min(0)]; n["bbox_max"] = [round(float(x), 4) for x in V.max(0)]
S["build_meta"]["simworld"] = dict(script="llm_label/real_robot/real_r6b_to_simworld.py", src=str(ss), M=M.round(9).tolist(), bbox="轉換後頂點重算")
(sd / "shapes.json").write_text(json.dumps(S, indent=1, ensure_ascii=False))
# 場景圖
gs, gd = es / f"llm_label_pp_sg_bbox_{TAG}" / sc / "scene_graph.json", ed / f"llm_label_pp_sg_bbox_{TAG}" / sc / "scene_graph.json"
G = json.loads(gs.read_text()); gd.parent.mkdir(parents=True)
for n in G["nodes"]:
    c0 = np.array(n["centroid_m"]); c1 = tf(c0[None])[0]
    if abs(np.linalg.norm(c1 - M[:3, 3] - M[:3, :3] @ c0)) > 1e-12:
        raise RuntimeError("質心轉換不一致")
    n["centroid_m_pipeline"] = n["centroid_m"]; n["centroid_m"] = [round(float(x), 4) for x in c1]
G["build_meta"]["simworld"] = dict(script="llm_label/real_robot/real_r6b_to_simworld.py", src=str(gs), M=M.round(9).tolist(),
                                   relations="on／front_back／left_right 照抄管線世界（不重算）")
gd.write_text(json.dumps(G, indent=1, ensure_ascii=False))
for root in (f"llm_label_clipnames_bbox_{TAG}", "llm_label_sg_formal_world", "llm_label_sg_gt_v2", "real_task"):
    shutil.copytree(es / root, ed / root)
r = np.degrees(np.arctan2(M[1, 0], M[0, 0]))
(dst / "M.json").write_text(json.dumps(dict(M=M.tolist(), A=A.tolist(), Twb=Twb.tolist(), rot_z_deg=float(r), src_run=str(src), scene=sc,
                                            built=datetime.now().isoformat(timespec="seconds"), script="llm_label/real_robot/real_r6b_to_simworld.py"), indent=1))
print(f"M：繞 z {r:.2f}°、平移 {M[:3, 3].round(4).tolist()}")
for n in G["nodes"]:
    print(f"  node{n['id']}：{n['centroid_m_pipeline']} → {n['centroid_m']}")
print("→", dst)
