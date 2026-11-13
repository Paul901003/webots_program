#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17d.py — g17d oracle（使用者 2026-11-09：最終夾取時指墊頂端要通過質心）。
＝ grasp_oracle_g17c（放置區 6 格＋IK 種子修正）＋ grasp_g17d.patch()（夾入深度改為合爪後指墊頂端＝質心，見 grasp_g17d.py）。
g17c / g17 檔案不改。指令格式同 grasp_oracle_g17.py。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_g17 as G17                        # noqa: E402
import grasp_g17d as G17d                      # noqa: E402
import grasp_oracle_g17c as O17c               # noqa: E402

G17d.patch()
if G17.eval_cand is not G17d.eval_cand_d or G17d.F.grasp_width is not G17d.grasp_width_exact:
    raise RuntimeError("g17d 深度規則未套用")

if __name__ == "__main__":
    O17c.main()
