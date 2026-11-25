#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h_lazy_sgw.py — 同 grasp_oracle_g17h_lazy（規則完全相同），只把場景圖根目錄改為
data/eval/llm_label_sg_stkb_world（build_sg_stkb_world.py；使用者 2026-11-10 分層抽題）。
oracle 讀場景圖唯一入口：grasp_gen_v3.load_scene → stage1_poses_ik.SG_ROOT（呼叫時才讀屬性，故改模組屬性即生效）。
啟動時斷言：GG3 用的 S1 就是這裡改的模組；且 load_scene 讀到的檔 build_meta.script 為 build_sg_stkb_world.py。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy as O                # noqa: E402  (import 即 patch g17h_lazy，並已斷言)
import grasp_gen_v3 as GG3                        # noqa: E402
import stage1_poses_ik as S1                      # noqa: E402

S1.SG_ROOT = S1.REPO / "data" / "eval" / "llm_label_sg_stkb_world"
if GG3.S1 is not S1:
    raise RuntimeError("grasp_gen_v3 用的 stage1_poses_ik 不是同一個模組")
_load = GG3.load_scene


def load_scene_checked(scene):
    sg, meshes, names = _load(scene)
    if sg.get("build_meta", {}).get("script") != "llm_label/build_sg_stkb_world.py":
        raise RuntimeError(f"{scene}: oracle 讀到的場景圖不是 build_sg_stkb_world.py 產的")
    return sg, meshes, names


GG3.load_scene = load_scene_checked

if __name__ == "__main__":
    O.O17c.main()
