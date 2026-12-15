#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_bbox.py — ＝grasp_oracle_pp_v3bbox.py 複本，只改：場景圖／形狀來源＝pp_bbox_build.py 的輸出
（data/eval/llm_label_pp_sg_bbox_<TAG>、llm_label_pp_shapes_bbox_<TAG>；TAG＝環境變數 PP_BBOX_TAG，必填；SPEC_pp_llm_bbox.md §2，使用者 2026-11-30「好」）。其餘一字不差。★ 新檔。
斷言：兩個 build_meta.script＝pp_bbox_build.py、inst_root 相同、節點 id 連續且與網格檔一一對應、label 對應。
"""
import json
import sys
from pathlib import Path

import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_mm2_sgw as OS     # noqa: E402,F401  (與 formal 相同的 import 鏈)
import grasp_gen_v3 as GG3                      # noqa: E402
import stage1_poses_ik as S1                    # noqa: E402

import os                                      # noqa: E402
TAG = os.environ["PP_BBOX_TAG"]
if TAG not in ("occmalisBCEp9_drop50", "occmalisBCEs1p9_drop50", "occmalisBCEs2p9_drop50", "occmalisBCEmpdp005p9_drop50"):
    raise RuntimeError(f"PP_BBOX_TAG 不合法：{TAG}")
SG = S1.REPO / "data" / "eval" / f"llm_label_pp_sg_bbox_{TAG}"
SH = S1.REPO / "data" / "eval" / f"llm_label_pp_shapes_bbox_{TAG}"
SCRIPT = "llm_label/experiments/task_design_20261115/pp_bbox_build.py"


def load_scene_pp(scene):
    sg = json.loads((SG / scene / "scene_graph.json").read_text())
    sh = json.loads((SH / scene / "shapes.json").read_text())
    if sg["build_meta"]["script"] != SCRIPT or sh["build_meta"]["script"] != SCRIPT:
        raise RuntimeError(f"{scene}: 場景圖／形狀不是 pp_bbox_build.py 產的")
    if sg["build_meta"]["inst_root"] != sh["build_meta"]["inst_root"]:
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
