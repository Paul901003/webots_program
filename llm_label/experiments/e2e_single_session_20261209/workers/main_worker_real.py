#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""main_worker_real.py — 實機版主計算常駐程序（SPEC_R6b_session_real.md §2）。★ 新檔（2026-12-14）。main_worker.py 不改，import 它沿用全部邏輯，只換三處：
  1. init：手臂剪影改複製實機夾爪遮罩（環境變數 REAL_ARM_SRC＝轉換輸出 data/eval/srp_arm_masks/<場>，12 張），不用模擬共用剪影。
  2. 每步 runpy 前（main_worker.step 已清掉專案模組之後）重新載入 real_robot/camera_realk.py 放進 sys.modules["camera"]（REAL_K_JSON 必填）；
     步驟結束回傳該步 intrinsics 呼叫次數 realk_calls。
  3. 步驟 12、13 換成 w_pp_bbox_build_real.py、w_clipnames_bbox_real.py（題目輸入＝real_r6b_task_inputs.py）。"""
import importlib.util, os, runpy as _runpy, shutil, sys, types
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402
import main_worker as MW  # noqa: E402

CAMK = Path("/home/cho/webots_program_arm/llm_label/real_robot/camera_realk.py")
_last = {}


def _run_path(path, run_name=None):
    spec = importlib.util.spec_from_file_location("camera", CAMK); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    sys.modules["camera"] = m; _last["m"] = m
    return _runpy.run_path(path, run_name=run_name)


MW.runpy = types.SimpleNamespace(run_path=_run_path)
_steps0 = MW.steps


def steps_real(run, sc):
    s = _steps0(run, sc)
    s["12_pp_bbox_build"] = (MW.WRAP / "w_pp_bbox_build_real.py", [sc])
    s["13_clipnames"] = (MW.WRAP / "w_clipnames_bbox_real.py", [sc])
    return s


MW.steps = steps_real


def init():
    if "REAL_K_JSON" not in os.environ:
        raise RuntimeError("REAL_K_JSON 未設定")
    src = Path(os.environ["REAL_ARM_SRC"]); views = sorted(src.glob("view_*_arm.png"))
    if len(views) != 12:
        raise RuntimeError(f"實機夾爪遮罩 {len(views)} 張")
    shared = MW.ARM_SHARED
    MW.ARM_SHARED = src   # main_worker.init 從 ARM_SHARED 複製 12 張 → 改成實機來源
    try:
        return MW.init()
    finally:
        MW.ARM_SHARED = shared


def step(st, d):
    _last.clear()
    r = MW.step(st, d)
    r["realk_calls"] = _last["m"].CALLS if "m" in _last else None
    return r


if __name__ == "__main__":
    _proto.serve(init, dict(step=step, modules=MW.modules), _proto.torch_gpu)
