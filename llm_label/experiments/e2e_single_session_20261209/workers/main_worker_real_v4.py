#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""main_worker_real_v4.py — ＝main_worker_real_v3.py，再把步驟 7_graph、9_merge_bbox 換成 wrap/*_fast.py
（只加速、結果不變；3 場驗證輸出陣列全同，SPEC_R8c_home_return.md §7.15）。★ 新檔 2026-12-16，v3 不動。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402
import main_worker_real_v3 as V3W  # noqa: E402
MW = V3W.MW; _steps_v3 = MW.steps
EXPECT = {"7_graph": "w_build_graph_mvssurf_occ.py", "9_merge_bbox": "w_merge_bbox.py"}


def steps_v4(run, sc):
    s = _steps_v3(run, sc)
    for k, nm in EXPECT.items():
        if s[k][0].name != nm:
            raise RuntimeError(f"{k} 不是預期的原包裝：{s[k]}")
        s[k] = (MW.WRAP / nm.replace(".py", "_fast.py"), s[k][1])
    if s["6_sem_cluster"][0].name != "w_voxel_sem_cluster_mvssurf_fast.py":
        raise RuntimeError("v3 的 6_sem_cluster 替換不在")
    return s


MW.steps = steps_v4

if __name__ == "__main__":
    _proto.serve(V3W.V2W.init, dict(step=V3W.V2W.MR.step, modules=MW.modules), _proto.torch_gpu)
