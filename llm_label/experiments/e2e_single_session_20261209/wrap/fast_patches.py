"""fast_patches.py — 只加速、結果逐位元相同的替換函式（SPEC_R8c_home_return.md §7.15）。★ 新檔 2026-12-16。
donut_masks_fast：＝voxel_sem_cluster_donut.donut_masks（兩兩交集改位元打包一次算；判斷與挖洞順序不變），同 w_voxel_sem_cluster_mvssurf_fast.py 內那份。
patched_pred_bbox_grow()：讀 srp/stage5_gnn/pred_bbox_grow.py 原文，三處文字替換（各斷言恰好一次）後載成模組放進 sys.modules：
  (1) Pl 改存欄優先（np.asfortranarray，數值不變）；(2) inside 改逐欄比較；(3) 長框迴圈 ahead 改逐欄比較。浮點比較與原式相同，只是不做 (N,3) 暫存陣列。"""
import sys, types
from pathlib import Path
import numpy as np


def donut_masks_fast(masks, thr):
    n = len(masks); areas = [int(m.sum()) for m in masks]; out = [m.copy() for m in masks]
    if n == 0: return out
    Pk = np.stack([np.packbits(m.reshape(-1)) for m in masks])
    for i in range(n):
        inter = np.bitwise_count(Pk[i] & Pk).sum(axis=1, dtype=np.int64)
        for j in range(n):
            if i == j or areas[j] == 0: continue
            if areas[i] > areas[j] and inter[j] / areas[j] >= thr:
                out[i] = out[i] & (~masks[j])
    return out


PBG = Path("/home/cho/webots_program/srp/stage5_gnn/pred_bbox_grow.py")
PBG_REP = [
    ("        Pl.append((Cw - pos) @ R)\n", "        Pl.append(np.asfortranarray((Cw - pos) @ R))\n"),
    ("def inside(P, lo, hi):\n    return np.all((P >= lo) & (P <= hi), axis=1)\n",
     "def inside(P, lo, hi):\n    r = P[:, 0] >= lo[0]; r &= P[:, 0] <= hi[0]; r &= P[:, 1] >= lo[1]; r &= P[:, 1] <= hi[1]; r &= P[:, 2] >= lo[2]; r &= P[:, 2] <= hi[2]\n    return r\n"),
    ("            ahead = np.all((P[:, oth] >= LO[i][oth]) & (P[:, oth] <= HI[i][oth]), axis=1) & \\\n"
     "                (P[:, ax] < LO[i][ax] if sd == 0 else P[:, ax] > HI[i][ax])\n",
     "            ahead = (P[:, oth[0]] >= LO[i][oth[0]]) & (P[:, oth[0]] <= HI[i][oth[0]]) & (P[:, oth[1]] >= LO[i][oth[1]]) & (P[:, oth[1]] <= HI[i][oth[1]]) & \\\n"
     "                (P[:, ax] < LO[i][ax] if sd == 0 else P[:, ax] > HI[i][ax])\n"),
]


def patched_pred_bbox_grow():
    src = PBG.read_text()
    for o, n in PBG_REP:
        if src.count(o) != 1: raise RuntimeError(f"pred_bbox_grow.py 替換目標不是恰好一次：{o[:60]!r}")
        src = src.replace(o, n)
    m = types.ModuleType("pred_bbox_grow"); m.__file__ = str(PBG)
    exec(compile(src, str(PBG), "exec"), m.__dict__)
    sys.modules["pred_bbox_grow"] = m
    return m
