#!/home/cho/.pyenv/versions/llava/bin/python3
"""w_plan_pp.py — 第 14 步：＝task_design_20261115/plan_formal_pp_bbox_maxw1285.py（P-P 最終設定，--keys 選題）原樣執行。★ 新檔（2026-12-09，SPEC_stage3_plan_exec.md）。
差別：
  1. plan_formal_pp_bbox 的 EV／PPSG／NAMES（場景圖、CLIP 名稱、輸出 root）換成 E2E_RUN/data/eval；題目檔 TASKS、G-G 名稱用的 GT 世界場景圖不變（題目輸入）。
  3. build_meta.src_record 仍指正式紀錄（maxw1285 檔的 SRC 一行換回真實路徑）。
  2. ORACLE：maxw1285 檔中「P.ORACLE = …rangemax_maxw1285.py」一行（斷言恰好一次）換成 wrap/w_oracle_pp.py（同 oracle，只改路徑）。
必須經 run_with_move_group_range.sh（LLM_RRTC_RANGE=0.2）執行；PP_BBOX_TAG＝occmalisBCEmpdp005p9_drop50。參數同 maxw1285（--out-root、--keys、--url）。"""
import os, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve(); EV = RUN / "data" / "eval"
TD = Path("/home/cho/webots_program_arm/llm_label/experiments/task_design_20261115"); sys.path.insert(0, str(TD))
import plan_formal_pp_bbox as P   # noqa: E402
P.EV = EV; P.PPSG = EV / f"llm_label_pp_sg_bbox_{P.TAG}"; P.NAMES = EV / f"llm_label_clipnames_bbox_{P.TAG}"
F = TD / "plan_formal_pp_bbox_maxw1285.py"; s = F.read_text()
line = 'P.ORACLE = P.REPO / "llm_label" / "exec" / "grasp_oracle_pp_bbox_rangemax_maxw1285.py"'
if s.count(line) != 1: raise SystemExit("maxw1285 ORACLE 行不符")
s = s.replace(line, f'P.ORACLE = Path({str(Path(__file__).resolve().parent / "w_oracle_pp.py")!r})')
l2 = 'SRC = P.EV / "llm_label_plan_formal_pp_bbox_mpdp005_range0p2"'
if s.count(l2) != 1: raise SystemExit("maxw1285 SRC 行不符")
s = s.replace(l2, 'SRC = Path("/home/cho/webots_program_arm/data/eval/llm_label_plan_formal_pp_bbox_mpdp005_range0p2")')   # 只寫進 build_meta.src_record（正式紀錄位置）
exec(compile(s, str(F), "exec"), {"__name__": "__main__", "__file__": str(F)})
