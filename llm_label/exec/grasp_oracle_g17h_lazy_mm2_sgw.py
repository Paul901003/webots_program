#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h_lazy_mm2_sgw.py — grasp_oracle_g17h_lazy_sgw（場景圖 llm_label_sg_stkb_world）＋ 面積取到 1 mm² 排序
（grasp_g17h_lazy_mm2，使用者 2026-11-10）。其餘同 grasp_oracle_g17h_lazy。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_sgw as OS            # noqa: E402  (場景圖根目錄＋檢查)
import grasp_g17 as G17                            # noqa: E402
import grasp_g17h_lazy as L                        # noqa: E402
import grasp_g17h_lazy_mm2 as M                    # noqa: E402

M.patch()
if not (G17.grasp is L.grasp_h_lazy and L.poses_theta is M.poses_theta_mm2):
    raise RuntimeError("g17h_lazy_mm2 規則未套用")

if __name__ == "__main__":
    OS.O.O17c.main()
