#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_merge_bbox_fast2.py — ＝w_merge_bbox.py（照原樣執行），只把 pred_bbox_grow 換成既有的 12-10 加速版 srp/stage5_gnn/pred_bbox_grow_fast.py
（只改長框迴圈、規則不變；4,350 場驗證 verify_pred_bbox_grow_fast.py；build_meta 多 impl="fast"）。取代本目錄 w_merge_bbox_fast.py（§7.15 自寫逐欄版，較慢）。
★ 新檔 2026-12-16（SPEC_R8c_home_return.md §7.17）。用法同原包裝。"""
import importlib.util, runpy, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
P = Path("/home/cho/webots_program/srp/stage5_gnn/pred_bbox_grow_fast.py")
if "pred_bbox_grow" in sys.modules: raise RuntimeError("pred_bbox_grow 已載入，替換來不及")
spec = importlib.util.spec_from_file_location("pred_bbox_grow", P); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.modules["pred_bbox_grow"] = m
runpy.run_path(str(HERE / "w_merge_bbox.py"), run_name="__main__")
