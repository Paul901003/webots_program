#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""main_worker_real_v3.py — ＝main_worker_real_v2.py，唯一差別：步驟 6_sem_cluster 換 wrap/w_voxel_sem_cluster_mvssurf_fast.py
（只加速、結果不變；3 場驗證 labels／instances.json／CLIP 特徵與原版及 session 原輸出全同，SPEC_R8c_home_return.md §7.13）。★ 新檔 2026-12-16，v2 不動。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402
import main_worker_real_v2 as V2W  # noqa: E402
MW = V2W.MW; _steps_v2 = MW.steps


def steps_v3(run, sc):
    s = _steps_v2(run, sc)
    if s["6_sem_cluster"][0].name != "w_voxel_sem_cluster_mvssurf.py":
        raise RuntimeError(f"6_sem_cluster 不是預期的原包裝：{s['6_sem_cluster']}")
    s["6_sem_cluster"] = (MW.WRAP / "w_voxel_sem_cluster_mvssurf_fast.py", s["6_sem_cluster"][1])
    return s


MW.steps = steps_v3

if __name__ == "__main__":
    _proto.serve(V2W.init, dict(step=V2W.MR.step, modules=MW.modules), _proto.torch_gpu)
