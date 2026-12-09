#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact_bbox.py — ＝…_seq_down_exact_v3bbox.py 複本，
只換 P-P 場景來源模組＝grasp_oracle_pp_bbox（pp_bbox_build.py 的輸出；TAG＝環境變數 PP_BBOX_TAG；SPEC_pp_llm_bbox.md §2，使用者 2026-11-30「好」）。★ 新檔。
1. sys.modules["grasp_oracle_pp"]＝grasp_oracle_pp_bbox。
2. HU.shapes 換成讀 llm_label_pp_shapes_bbox_<TAG>/<sc>/own.npz（同 v3bbox 版做法與斷言）。
夾取、MoveIt、安全距離規則一字不改。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
if "grasp_oracle_pp" in sys.modules:
    raise RuntimeError("grasp_oracle_pp 已載入")
import grasp_oracle_pp_bbox as PPV3   # noqa: E402
sys.modules["grasp_oracle_pp"] = PPV3
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact as DEX   # noqa: E402
import grasp_oracle_pp_lazyapproach as LA   # noqa: E402
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull as HU   # noqa: E402
import grasp_hull_sweep as HS               # noqa: E402

if LA.PP is not PPV3:
    raise RuntimeError("P-P 鏈沒有接到 grasp_oracle_pp_bbox")
if HU._SC:
    raise RuntimeError("HU.shapes 已被用過（快取非空）")
_SC = {}


def shapes_v3(sc):
    if sc in _SC:
        return _SC[sc]
    sh = json.loads((PPV3.SH / sc / "shapes.json").read_text())
    if sh["build_meta"]["script"] != PPV3.SCRIPT:
        raise RuntimeError(f"{sc}: shapes.json 不是 pp_bbox_build.py 產的")
    z = np.load(PPV3.SH / sc / "own.npz"); own = z["own"]; gm = z["grid_min"].astype(float); vs = float(z["voxel_size"])
    out = {}
    for n in sh["nodes"]:
        S = HS.Shape(own == n["id"] + 1, gm, vs, f"O{n['id']}")
        if S.n_vox != n["n_vox"] or np.abs(S.bounds - np.array([n["bbox_min"], n["bbox_max"]])).max() > 1e-4 + 1e-9:
            raise RuntimeError(f"{sc} node{n['id']}: 體素數或外框與 shapes.json 不符")
        out[n["id"]] = S
    _SC[sc] = out
    return out


HU.shapes = shapes_v3

if __name__ == "__main__":
    sys.stdin = DEX.PPD.SEQ.TOP.REL.FIX4.BASEMOD.LA.OFF._Stdin(sys.stdin)
    DEX.PPD.SEQ.TOP.REL.FIX4.BASEMOD.LA.OFF.O17c.main()
