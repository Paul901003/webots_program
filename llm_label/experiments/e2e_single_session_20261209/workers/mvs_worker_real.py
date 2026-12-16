#!/home/cho/.venvs/mvsa/bin/python
"""mvs_worker_real.py — 實機版 MVS 常駐程序（SPEC_R6b_session_real.md §2）。★ 新檔（2026-12-14）。mvs_worker.py 不改，import 沿用。
唯一差別：init 前把 real_robot/camera_realk.py 放進 sys.modules["camera"]（REAL_K_JSON 必填）→ run_mvsanywhere 取內參用實機 K；mvs 回傳累計 intrinsics 呼叫次數。"""
import importlib.util, os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402
import mvs_worker as MV  # noqa: E402

if "REAL_K_JSON" not in os.environ:
    raise RuntimeError("REAL_K_JSON 未設定")
spec = importlib.util.spec_from_file_location("camera", "/home/cho/webots_program_arm/llm_label/real_robot/camera_realk.py")
CAM = importlib.util.module_from_spec(spec); spec.loader.exec_module(CAM); sys.modules["camera"] = CAM


def mvs(st, d):
    r = MV.mvs(st, d) or {}
    r["realk_calls"] = CAM.CALLS
    return r


if __name__ == "__main__":
    _proto.serve(MV.init, dict(mvs=mvs), _proto.torch_gpu)
