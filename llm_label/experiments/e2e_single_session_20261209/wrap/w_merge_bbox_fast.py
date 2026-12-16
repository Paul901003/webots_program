#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_merge_bbox_fast.py — ＝w_merge_bbox.py（照原樣執行），只先把 pred_bbox_grow 換成 fast_patches.patched_pred_bbox_grow()（三處逐欄比較）。
結果須與原版逐位元相同（§7.15 驗證）。★ 新檔 2026-12-16，原包裝不動。用法同原包裝。"""
import runpy, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import fast_patches as FP   # noqa: E402
if "pred_bbox_grow" in sys.modules: raise RuntimeError("pred_bbox_grow 已載入，替換來不及")
FP.patched_pred_bbox_grow()
runpy.run_path(str(HERE / "w_merge_bbox.py"), run_name="__main__")
