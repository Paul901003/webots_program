#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17e.py — g17e oracle（使用者 2026-11-09）：
＝ grasp_oracle_g17c（放置區 6 格＋IK 種子修正）＋ grasp_g17e.patch()（夾爪位置用 bbox、指墊接觸面積最大；合爪到指墊幾何接觸為止）。
g17 / g17c / g17d 檔案不改。指令格式同 grasp_oracle_g17.py。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_g17 as G17                        # noqa: E402
import grasp_g17e as G17e                      # noqa: E402
import grasp_oracle_g17c as O17c               # noqa: E402

G17e.patch()
if G17.grasp is not G17e.grasp_e:
    raise RuntimeError("g17e 夾取規則未套用")

if __name__ == "__main__":
    O17c.main()
