#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h_lazy_mm2_sgw_fast_pad.py — 同 grasp_oracle_g17h_lazy_mm2_sgw_fast（規則、場景圖、排序、IK 完全相同），
只把 MoveIt 客戶端換成 faithful_v3_pad.Server（依段落切換 padding；規格見 faithful_v3_pad.py；使用者 2026-11-14）。原 oracle 不改。
替換方式：grasp_oracle_g17c.main 以 F2.Server() 建立客戶端（模組全域名稱），故替換 faithful_v2.Server。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_mm2_sgw_fast as OF  # noqa: E402  (import 即套用 fast 版全部替換)
import faithful_v2 as F2                           # noqa: E402
import faithful_v3_pad as F3                       # noqa: E402
import grasp_oracle_g17c as O17c                   # noqa: E402

if O17c.F2 is not F2:
    raise RuntimeError("grasp_oracle_g17c 的 F2 不是 faithful_v2 模組")
F2.Server = F3.Server
if OF.OM.OS.O.O17c is not O17c:
    raise RuntimeError("oracle main 不是 grasp_oracle_g17c")

if __name__ == "__main__":
    O17c.main()
