#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h_lazy.py — g17h_lazy oracle（使用者 2026-11-09）：
＝ grasp_oracle_g17c（放置區 6 格＋IK 種子修正）＋ grasp_g17h_lazy.patch()（＝g17h 規則，依 θ 分組逐組計算）。
指令格式同 grasp_oracle_g17.py。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_g17 as G17                        # noqa: E402
import grasp_g17h_lazy as G17h                 # noqa: E402
import grasp_oracle_g17c as O17c               # noqa: E402

G17h.patch()
if G17.grasp is not G17h.grasp_h_lazy:
    raise RuntimeError("g17h_lazy 夾取規則未套用")

if __name__ == "__main__":
    O17c.main()
