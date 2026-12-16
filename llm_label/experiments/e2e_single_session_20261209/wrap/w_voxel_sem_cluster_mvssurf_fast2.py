#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_voxel_sem_cluster_mvssurf_fast2.py — ＝w_voxel_sem_cluster_mvssurf_fast.py，唯一差別：donut_masks 換 fast_patches_v2.donut_masks_slots（多格編號）。
★ 新檔 2026-12-16（RESULT_mask_overlap_methods_20261216.md、SPEC_R8c_home_return.md §7.16），fast 版不改。做法：讀 fast 版原文，換掉指定一行（斷言恰好一次）後執行。用法同原包裝。"""
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
F = HERE / "w_voxel_sem_cluster_mvssurf_fast.py"; s = F.read_text()
old = "_MK.kept_object_masks = _kept_once; M.donut_masks = _donut_masks_fast\n"
new = ("import fast_patches_v2 as FP2   # noqa: E402\n"
       "_MK.kept_object_masks = _kept_once; M.donut_masks = lambda masks, thr=M.NEST_THR: FP2.donut_masks_slots(masks, thr)\n")
if s.count(old) != 1: raise SystemExit("fast 版找不到恰好一處 donut_masks 指定")
exec(compile(s.replace(old, new), str(F), "exec"), {"__name__": "__main__", "__file__": str(F)})
