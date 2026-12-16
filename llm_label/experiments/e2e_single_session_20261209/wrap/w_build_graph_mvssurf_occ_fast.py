#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_build_graph_mvssurf_occ_fast.py — ＝w_build_graph_mvssurf_occ.py（照原樣執行），只先把 voxel_sem_cluster_donut.donut_masks 換成 fast_patches.donut_masks_fast
（建圖檔以 from … import donut_masks 取用，故需在它 import 前換）。結果須與原版逐位元相同（§7.15 驗證）。★ 新檔 2026-12-16，原包裝不動。用法同原包裝。"""
import runpy, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, "/home/cho/webots_program/srp/stage2_instances")
import fast_patches as FP   # noqa: E402
import voxel_sem_cluster_donut as VD   # noqa: E402
if "build_graph_mvssurf_occ" in sys.modules: raise RuntimeError("建圖模組已載入，替換來不及")
VD.donut_masks = FP.donut_masks_fast
runpy.run_path(str(HERE / "w_build_graph_mvssurf_occ.py"), run_name="__main__")
