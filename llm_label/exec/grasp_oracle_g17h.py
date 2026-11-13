#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h.py — g17h oracle（使用者 2026-11-09）：
＝ grasp_oracle_g17c（放置區 6 格＋IK 種子修正）＋ grasp_g17h.patch()（＝g17f 夾取＋候選依 θ 由正上方往斜排序）。
指令格式同 grasp_oracle_g17.py。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_g17 as G17                        # noqa: E402
import grasp_g17h as G17h                      # noqa: E402
import grasp_oracle_g17c as O17c               # noqa: E402

G17h.patch()
if G17.grasp is not G17h.Ff.grasp_f or G17h.Ff.poses is not G17h.poses_h:
    raise RuntimeError("g17h 夾取規則未套用")

if __name__ == "__main__":
    O17c.main()
