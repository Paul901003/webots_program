#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_v5.py — ＝grasp_oracle_pp.py 複本，只改：場景圖／形狀的來源程式也接受 pp_scene_graph_v5.py／pp_shapes_v5.py（＝原程式複本、只換題目檔，補 k10_v5 新題 29 場；同組舊場景比對 58/58 一致）。其餘一字不差。★ 新檔。
原說明：grasp_oracle_pp.py — P-P 用 oracle（使用者 2026-11-19 確認第 3 項規格）。★ 新檔。
＝grasp_oracle_formal.py 的包法（規則、碰撞、IK 一行不改），唯一差別：GG3.load_scene 改讀預測結果——
  場景圖＝data/eval/llm_label_pp_sg_c4/<scene>/scene_graph.json（pp_scene_graph.py）；
  網格＝data/eval/llm_label_pp_shapes_c4/<scene>/node{id:02d}.ply（pp_shapes.py 體素外表面，世界座標）；
  名稱＝場景圖 nodes[].name（pp_node{id}，只給 log）。
斷言：兩個 build_meta.script 正確、節點 id 連續且與網格檔一一對應、shapes.json 的 pred_sg 與場景圖來源一致。
"""
import json
import sys
from pathlib import Path

import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_mm2_sgw as OS     # noqa: E402,F401  (與 formal 相同的 import 鏈)
import grasp_gen_v3 as GG3                      # noqa: E402
import stage1_poses_ik as S1                    # noqa: E402

SG = S1.REPO / "data" / "eval" / "llm_label_pp_sg_c4"
SH = S1.REPO / "data" / "eval" / "llm_label_pp_shapes_c4"


def load_scene_pp(scene):
    sg = json.loads((SG / scene / "scene_graph.json").read_text())
    sh = json.loads((SH / scene / "shapes.json").read_text())
    if sg["build_meta"]["script"] not in ("llm_label/experiments/task_design_20261115/pp_scene_graph.py",
                                          "llm_label/experiments/task_design_20261115/pp_scene_graph_v5.py"):
        raise RuntimeError(f"{scene}: 場景圖不是 pp_scene_graph.py 產的")
    if sh["build_meta"]["script"] not in ("llm_label/experiments/task_design_20261115/pp_shapes.py",
                                          "llm_label/experiments/task_design_20261115/pp_shapes_v5.py"):
        raise RuntimeError(f"{scene}: 形狀不是 pp_shapes.py 產的")
    if not sg["build_meta"]["source"].startswith(f"data/eval/{sh['build_meta']['pred_sg']}/"):
        raise RuntimeError(f"{scene}: 形狀與場景圖來源不同")
    ids = [n["id"] for n in sg["nodes"]]
    if ids != list(range(len(ids))) or [n["id"] for n in sh["nodes"]] != ids:
        raise RuntimeError(f"{scene}: 節點 id 不連續或與形狀不對應")
    if [n["label"] for n in sg["nodes"]] != [n["label"] for n in sh["nodes"]]:
        raise RuntimeError(f"{scene}: 節點 label 與形狀不對應")
    meshes = {i: trimesh.load(SH / scene / f"node{i:02d}.ply", process=False) for i in ids}
    return sg, meshes, [n["name"] for n in sg["nodes"]]


GG3.load_scene = load_scene_pp
import grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official as OFF   # noqa: E402  (import 即預載＋套用 official 全部替換)

if __name__ == "__main__":
    sys.stdin = OFF._Stdin(sys.stdin)
    OFF.O17c.main()
