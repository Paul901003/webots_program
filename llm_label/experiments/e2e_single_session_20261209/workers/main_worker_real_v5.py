#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""main_worker_real_v5.py — ＝main_worker_real_v4.py，再把 6_sem_cluster、7_graph 換成 *_fast2.py（遮罩重疊改多格編號；結果不變，
RESULT_mask_overlap_methods_20261216.md、SPEC_R8c_home_return.md §7.16）。★ 新檔 2026-12-16，v4 不動。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402
import main_worker_real_v4 as V4W  # noqa: E402
MW = V4W.MW; _steps_v4 = MW.steps
EXPECT = {"6_sem_cluster": "w_voxel_sem_cluster_mvssurf_fast.py", "7_graph": "w_build_graph_mvssurf_occ_fast.py"}


def steps_v5(run, sc):
    s = _steps_v4(run, sc)
    for k, nm in EXPECT.items():
        if s[k][0].name != nm:
            raise RuntimeError(f"{k} 不是預期的 v4 包裝：{s[k]}")
        s[k] = (MW.WRAP / nm.replace("_fast.py", "_fast2.py"), s[k][1])
    return s


MW.steps = steps_v5

if __name__ == "__main__":
    _proto.serve(V4W.V3W.V2W.init, dict(step=V4W.V3W.V2W.MR.step, modules=MW.modules), _proto.torch_gpu)
