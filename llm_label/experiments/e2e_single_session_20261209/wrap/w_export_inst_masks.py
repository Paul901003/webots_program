#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_export_inst_masks.py — 第 11 步：包裝 srp/stage5_gnn/export_inst_masks.py（原檔不改）。★ 新檔（2026-12-09，SPEC_stage3_plan_exec.md）。
原檔是頂層腳本；讀原始碼、斷言「R = …; EV = R / "data" / "eval"」那一行恰好一次，換成 E2E_RUN 後 exec（同 w_merge_bbox.py 的 drop 步驟做法）。
參數固定＝正式（MERGE＝srp_hull_divB_t101_occmalisBCEmpdp005p9、BBOX＝…predbboxgrow…_drop50、OUT＝srp_instmasks_occmalisBCEmpdp005p9_drop50）。用法：<場...>"""
import os, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve()
F = Path("/home/cho/webots_program/srp/stage5_gnn/export_inst_masks.py")
src = F.read_text(); line = 'R = Path(__file__).resolve().parents[2]; EV = R / "data" / "eval"'
if src.count(line) != 1: raise SystemExit("export_inst_masks.py 路徑行不符，停止")
sys.argv = [str(F), "srp_hull_divB_t101_occmalisBCEmpdp005p9", "srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50", "srp_instmasks_occmalisBCEmpdp005p9_drop50", *sys.argv[1:]]
exec(compile(src.replace(line, f'R = Path({str(RUN)!r}); EV = R / "data" / "eval"'), str(F), "exec"), {"__name__": "__main__", "__file__": str(F)})
