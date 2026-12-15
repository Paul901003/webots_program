#!/home/cho/.venvs/mvsa/bin/python
"""mvs_worker.py — MVSAnywhere 常駐程序（★ 新檔 2026-12-09，SPEC_stage4_runtime_flow.md）。
載入一次 run_mvsanywhere.load_model（/home/cho/webots_program/srp/stage4_probe 版）；{"cmd":"mvs","run":…,"scene":…} 時
同上一版 w_run_mvsanywhere.py：模組 REPO 換成 run，呼叫 process_scene(model, 場, ["r640"], "hullbbox", write_fused=False, save_f16=True)
（＝原參數 --res r640 --depth-range hullbbox --no-ply --save-f16）。"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _proto  # noqa: E402

SRC = Path("/home/cho/webots_program/srp/stage4_probe")


def init():
    sys.path.insert(0, str(SRC))
    import run_mvsanywhere as M
    return dict(M=M, model=M.load_model())


def mvs(st, d):
    M = st["M"]; run = Path(d["run"]).resolve()
    if not (run / "data" / "captures_fast").is_dir():
        raise RuntimeError(f"run 下沒有 data/captures_fast：{run}")
    M.REPO = run
    M.process_scene(st["model"], d["scene"], ["r640"], "hullbbox", False, True)
    return {}


if __name__ == "__main__":
    _proto.serve(init, dict(mvs=mvs), _proto.torch_gpu)
