#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""main_worker_real_v6.py — ＝main_worker_real_v5.py，只把 9_merge_bbox 換成 wrap/w_merge_bbox_fast2.py（既有 12-10 長框加速版；結果不變，
SPEC_R8c_home_return.md §7.17）。★ 新檔 2026-12-16，v5 不動。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402
import main_worker_real_v5 as V5W  # noqa: E402
MW = V5W.MW; _steps_v5 = MW.steps


def steps_v6(run, sc):
    s = _steps_v5(run, sc)
    if s["9_merge_bbox"][0].name != "w_merge_bbox_fast.py":
        raise RuntimeError(f"9_merge_bbox 不是預期的 v5 包裝：{s['9_merge_bbox']}")
    s["9_merge_bbox"] = (MW.WRAP / "w_merge_bbox_fast2.py", s["9_merge_bbox"][1])
    return s


MW.steps = steps_v6

if __name__ == "__main__":
    _proto.serve(V5W.V4W.V3W.V2W.init, dict(step=V5W.V4W.V3W.V2W.MR.step, modules=MW.modules), _proto.torch_gpu)
