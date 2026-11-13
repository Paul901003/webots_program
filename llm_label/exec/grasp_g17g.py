#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_g17g.py — g17g 夾取（使用者 2026-11-09：一律從正上方夾）。
＝ grasp_g17f（夾取姿態純計算：bbox＋夾爪網格求不碰最深深度、指墊表求合爪角；手臂 IK/碰撞/路徑同 g17f），
唯一差別：候選只留 θ=90（正上方，u=−z）；OBB 兩軸 × 閉合方向 ±a 照舊，寬 > 0.12 m 照舊跳過。正上方不行 → 不可夾（不改用斜夾）。
依據：g17f 83 題（data/eval/llm_label_g17f_lost83）place 失敗 29 題中 22 題前一步為 θ45 夾（面積比 θ90 大 0.1–1.5 cm²），
放置時夾爪姿態與夾取時相同（grasp_g17.place 只平移）。grasp_g17f.py 不改。
使用：import 後 patch()。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_g17 as G17                        # noqa: E402
import grasp_g17f as Ff                        # noqa: E402

THETA_TOP = 90.0


class _TopOnly:
    """grasp_gen 模組代理：candidates 只回傳 θ=90 與被跳過（過寬）的項目；其餘屬性照原模組。"""

    def __init__(self, gg):
        self._gg = gg

    def __getattr__(self, n):
        return getattr(self._gg, n)

    def candidates(self, mesh, c):
        cands, ext = self._gg.candidates(mesh, c)
        return [cd for cd in cands if "skipped" in cd or cd["theta"] == THETA_TOP], ext


def patch():
    if not isinstance(Ff.GG, _TopOnly):
        Ff.GG = _TopOnly(Ff.GG)
    G17.grasp = Ff.grasp_f
