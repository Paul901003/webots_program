#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc.py — ＝grasp_oracle_pp_closedform_abscan_round_line4.py，唯一差別：G 只檢查碰不碰（grasp_gc.py：非指墊 0→指墊角 凸塊 fcl，碰到即判先碰，不做精確解）。
（使用者 2026-11-21「是」）★ 新檔。先 import grasp_oracle_pp_closedform_abscan_round_line4（場景與規則鏈），再 import grasp_gc（替換 _nonpad_fast）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line4 as BASE   # noqa: E402
import grasp_gc as GC  # noqa: E402

LA = BASE.LA
if GC.CFA._nonpad_fast is not GC.nonpad_collide:
    raise RuntimeError("替換失敗")

if __name__ == "__main__":
    sys.stdin = LA.OFF._Stdin(sys.stdin)
    LA.OFF.O17c.main()
