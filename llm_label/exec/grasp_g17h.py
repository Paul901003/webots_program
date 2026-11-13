#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_g17h.py — g17h 夾取（使用者 2026-11-09 同意：越正上方越先試）。
＝ grasp_g17f（夾取姿態純計算；手臂 IK/碰撞/路徑同 g17f），唯一差別：合格候選的嘗試順序
  g17f：(−面積, 候選序, −sign)  →  g17h：(−θ, −面積, 候選序, −sign)，即先 θ90，不行再 75、60、45；同 θ 內依面積。
依據：g17g（只用 θ90）331 題只剩 111 可行（g17c 178），193 題 pick 失敗中 128 題所有 θ90 候選 IK 或預備點 IK 無解
（data/eval/llm_label_tasks_t2_g17g_feasible）；g17f 83 題 place 失敗 29 題中 22 題前一步為 θ45 夾。
grasp_g17f.py / grasp_g17g.py 不改。使用：import 後 patch()。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_g17 as G17                        # noqa: E402
import grasp_g17f as Ff                        # noqa: E402

_poses_f = Ff.poses


def poses_h(S, Gr, x, present, sg, meshes):
    good, allr, aux = _poses_f(S, Gr, x, present, sg, meshes)
    good.sort(key=lambda r: (-r["theta"], -r["area"], r["i"], -r["sign"]))
    return good, allr, aux


def patch():
    Ff.poses = poses_h                          # grasp_f 以模組全域名稱呼叫 poses
    G17.grasp = Ff.grasp_f
