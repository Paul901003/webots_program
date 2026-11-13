#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17g.py — g17g oracle（使用者 2026-11-09）：
＝ grasp_oracle_g17c（放置區 6 格＋IK 種子修正）＋ grasp_g17g.patch()（＝g17f 夾取＋一律正上方 θ90）。
g17 / g17c / g17d 檔案不改。指令格式同 grasp_oracle_g17.py。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_g17 as G17                        # noqa: E402
import grasp_g17g as G17g                      # noqa: E402
import grasp_oracle_g17c as O17c               # noqa: E402

G17g.patch()
if G17.grasp is not G17g.Ff.grasp_f or not isinstance(G17g.Ff.GG, G17g._TopOnly):
    raise RuntimeError("g17g 夾取規則未套用")

if __name__ == "__main__":
    O17c.main()
