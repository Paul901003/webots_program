#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_formal.py — 正式出題篩題用 oracle（TASK_SPEC.md §14，使用者 2026-11-16 確認）。
＝grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official（規則、碰撞、IK 一行不改），唯一差別：場景圖根目錄依場景前綴選
  nb*/occb* → data/eval/llm_label_sg_formal_world（build_sg_formal.py）；stkb* → data/eval/llm_label_sg_stkb_world（原樣）。
機制（讀程式確認，2026-11-16）：oracle 讀場景只經 grasp_gen_v3.load_scene，它呼叫時才讀 stage1_poses_ik.SG_ROOT（場景圖 PCP.load_sg 與
  faithful.scene_meshes 都讀此屬性；網格擺位讀 labels annotations）。box 版 import 時以 ORACLE_PRELOAD 預載全部場景，之後只查表。
  故：先 import mm2_sgw（設好 stkb 根目錄與 load_scene_checked）→ 包一層依前綴設 S1.SG_ROOT → 才 import official（預載走包好的函式）。
斷言：nb/occb 檔 build_meta.wrapper＝build_sg_formal.py；stkb 檔沒有 wrapper；其他前綴 raise。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_mm2_sgw as OS     # noqa: E402  (stkb 根目錄＋load_scene_checked)
import grasp_gen_v3 as GG3                      # noqa: E402
import stage1_poses_ik as S1                    # noqa: E402

ROOTS = {"nb": S1.REPO / "data" / "eval" / "llm_label_sg_formal_world", "occb": S1.REPO / "data" / "eval" / "llm_label_sg_formal_world",
         "stkb": S1.REPO / "data" / "eval" / "llm_label_sg_stkb_world"}
WRAP = {"nb": "llm_label/experiments/task_design_20261115/build_sg_formal.py",
        "occb": "llm_label/experiments/task_design_20261115/build_sg_formal.py", "stkb": None}
if GG3.S1 is not S1:
    raise RuntimeError("grasp_gen_v3 用的 stage1_poses_ik 不是同一個模組")
_checked = GG3.load_scene


def group_of(scene):
    for g in ("occb", "nb", "stkb"):
        if scene.startswith(g):
            return g
    raise ValueError(f"{scene}: 不認得的場景前綴")


def load_scene_routed(scene):
    g = group_of(scene)
    S1.SG_ROOT = ROOTS[g]
    try:
        sg, meshes, names = _checked(scene)
    finally:
        S1.SG_ROOT = ROOTS["stkb"]
    if sg.get("build_meta", {}).get("wrapper") != WRAP[g]:
        raise RuntimeError(f"{scene}: 場景圖 wrapper {sg.get('build_meta', {}).get('wrapper')} != {WRAP[g]}")
    return sg, meshes, names


GG3.load_scene = load_scene_routed
import grasp_oracle_g17h_lazy_mm2_sgw_fast_round_official as OFF   # noqa: E402,F401  (import 即預載＋套用 official 全部替換)

if __name__ == "__main__":
    sys.stdin = OFF._Stdin(sys.stdin)
    OFF.O17c.main()
