#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h_lazy_mm2_sgw_fast.py — 同 grasp_oracle_g17h_lazy_mm2_sgw（規則、場景圖、排序完全相同），只替換計算實作以加速
（使用者 2026-11-11「把檢查加速」「b」「開始」；原 oracle 不改）：
  1. IK：stage1c_moveit.ik_all（經 grasp_oracle_g17b.ik_all_fixed）→ ik_ur5e_webots.ik_all（解析解；接近可達邊界且無精確解時退回原數值 IK）。
  2. grasp_g17f.sweep_t 用到的 _dot / _cross：(a*b).sum(-1) → a0*b0＋a1*b1＋a2*b2（同加法順序）；np.stack 三分量 → 預配置陣列填入（同算式）。
     數學與浮點運算順序不變，結果應逐位元相同（check_sweep_fast.py 逐次斷言相等）。
驗證：llm_label/experiments/sayplan_nl_20261111/check_ik_fast.py（10,000 組隨機 FK 反解；重放 v3 試跑 28 請求，數值解全在解析解中、第一解相同）、
  check_oracle_fast.py（端對端：T2 190 題參考解＋28 請求，可行判定與失敗原因逐次比對）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_mm2_sgw as OM        # noqa: E402  (import 即套用 g17h_lazy_mm2＋sgw)
import grasp_oracle_g17b as O17b                   # noqa: E402
import grasp_g17 as G17                            # noqa: E402
import ik_ur5e_webots as IK                        # noqa: E402

if G17.C.ik_all is not O17b.ik_all_fixed:
    raise RuntimeError("替換前 C.ik_all 不是 ik_all_fixed")
G17.C.ik_all = IK.ik_all
import grasp_g17f as Ff                            # noqa: E402
import numpy as np                                 # noqa: E402
if Ff.C is not G17.C or Ff.C.ik_all is not IK.ik_all:
    raise RuntimeError("IK 替換未生效")
_dot0, _cross0 = Ff._dot, Ff._cross


def _dot_fast(a, b):
    a, b = np.broadcast_arrays(a, b)
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _cross_fast(a, b):
    a, b = np.broadcast_arrays(a, b)
    out = np.empty(a.shape, dtype=np.result_type(a, b))
    out[..., 0] = a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1]
    out[..., 1] = a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2]
    out[..., 2] = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
    return out


Ff._dot, Ff._cross = _dot_fast, _cross_fast

if __name__ == "__main__":
    OM.OS.O.O17c.main()
