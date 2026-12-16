#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_build_graph_mvssurf_occ_fast2.py — ＝w_build_graph_mvssurf_occ_fast.py，唯一差別：donut_masks 換 fast_patches_v2.donut_masks_slots（多格編號）。
★ 新檔 2026-12-16（RESULT_mask_overlap_methods_20261216.md、SPEC_R8c_home_return.md §7.16）。用法同原包裝。"""
import runpy, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, "/home/cho/webots_program/srp/stage2_instances")
import fast_patches_v2 as FP2   # noqa: E402
import voxel_sem_cluster_donut as VD   # noqa: E402
if "build_graph_mvssurf_occ" in sys.modules: raise RuntimeError("建圖模組已載入，替換來不及")
VD.donut_masks = FP2.donut_masks_slots
runpy.run_path(str(HERE / "w_build_graph_mvssurf_occ.py"), run_name="__main__")
