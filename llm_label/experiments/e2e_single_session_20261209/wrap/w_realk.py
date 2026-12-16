"""w_realk.py — 用實機內參執行管線程式（SPEC_R6 §5 (B)）。★ 新檔（2026-12-14）。目標程式不改。
用法：<目標程式的直譯器> w_realk.py <目標.py> <參數…>；需環境變數 REAL_K_JSON。
做法：sys.modules["camera"]＝camera_realk（目標或其 import 的模組 `import camera` 都拿到它）→ runpy 以 __main__ 執行目標（sys.argv、sys.path[0] 照一般腳本設定）。
結束時印 `[w_realk] intrinsics 呼叫 N 次 K=…`，e2e_perception_real_v3 據此檢查有沒有真的用到實機 K。"""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/real_robot")
import camera_realk  # noqa: E402
sys.modules["camera"] = camera_realk
tgt = Path(sys.argv[1]).resolve(); sys.argv = [str(tgt)] + sys.argv[2:]; sys.path.insert(0, str(tgt.parent))
try:
    runpy.run_path(str(tgt), run_name="__main__")
finally:
    print(f"[w_realk] intrinsics 呼叫 {camera_realk.CALLS} 次 K={camera_realk.K_REAL.round(3).tolist()}", flush=True)
