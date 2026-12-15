"""camera_realk.py — 實機版 camera 模組（SPEC_R6 §5 (B)）。★ 新檔（2026-12-14）。srp/io/camera.py 不改。
＝ /home/cho/webots_program/srp/io/camera.py 全部內容（原樣載入），只覆寫 intrinsics(W, H)：回傳環境變數 REAL_K_JSON 指定的 K（real_r6_to_pipeline_v3.py 寫的 real_K.json）。
(W,H) 必須等於該 K 的影像尺寸，否則 raise（不默默縮放；呼叫端自己會按輸出解析度縮放）。hfov_rad 參數被傳入時 raise（實機不用 HFOV）。
只由 wrap/w_realk.py 放進 sys.modules["camera"]；記錄呼叫次數 CALLS 供 w_realk 結束時印出。"""
import importlib.util
import json
import os
import numpy as np

_spec = importlib.util.spec_from_file_location("camera_sim_orig", "/home/cho/webots_program/srp/io/camera.py")
_orig = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_orig)
for _k, _v in vars(_orig).items():
    if not _k.startswith("__"):
        globals()[_k] = _v

_J = json.loads(open(os.environ["REAL_K_JSON"]).read())
K_REAL = np.array(_J["K"], dtype=np.float64); W_REAL, H_REAL = int(_J["width"]), int(_J["height"])
CALLS = 0


def intrinsics(W, H, hfov_rad=None):
    global CALLS
    if hfov_rad is not None:
        raise RuntimeError("camera_realk：實機不接受 hfov_rad")
    if (int(W), int(H)) != (W_REAL, H_REAL):
        raise RuntimeError(f"camera_realk：影像尺寸 {W}×{H} ≠ 實機 K 的 {W_REAL}×{H_REAL}")
    CALLS += 1
    return K_REAL.copy()
