#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_clipnames_bbox_real.py — ★ 新檔（2026-12-14，SPEC_R6 §7 b1）：＝ w_clipnames_bbox.py，差別：不呼叫 EC.task_inputs（實機題目輸入已在 run）；題目檔 PB.TASKS＝<run>/data/eval/real_task/tasks.json。
原說明：w_clipnames_bbox.py — 第 13 步：包裝 task_design_20261115/clipnames_bbox.py（原檔不改）。★ 新檔（2026-12-09，SPEC_stage3_plan_exec.md）。
- 路徑：clipnames_bbox.EV、build_sg_pred_bbox.EVAL/REPO、clipnames_c4.EVAL/SAM/CAP 換成 E2E_RUN。
- 原 main 的場景集合斷言（B.scenes 要 4350 場、PB.task_scenes 209 場）換成只回本場（subset 照原規則）。main 本體原樣執行。
- 評估層不讀：mesh_objmap → e2e_common.objmap_stub（obj／role None，故 correct 皆 False、只記錄）；clipnames_c4.gt_masks（GT 遮罩算 purity）→ 空。
  名稱決定只用 CLIP 相似度與 resolve，不受這兩項影響（見 clipnames_c4.run_scene、clipnames_bbox.main）。
- 名詞＝GT 場景圖節點名稱轉名詞（題目輸入，同正式 P-P；e2e_common.task_inputs）。用法：<場>"""
import json, os, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve(); EV = RUN / "data" / "eval"
sys.path[:0] = [str(Path(__file__).resolve().parent), "/home/cho/webots_program_arm/llm_label/experiments/task_design_20261115"]
import e2e_common as EC   # noqa: E402
import clipnames_bbox as CB   # noqa: E402
TAG = "occmalisBCEmpdp005p9_drop50"
sc = sys.argv[1]; g = CB.B.group(sc)
if g == "stkb": raise SystemExit("stkb 的 stkb/stkbX subset 未處理")
PB_TASKS = EV / "real_task" / "tasks.json"
if not PB_TASKS.is_file(): raise SystemExit("缺實機題目檔（先跑 real_r6b_task_inputs.py）")
CB.EV = EV; CB.B.EVAL = EV; CB.B.REPO = RUN; CB.PB.EVAL = EV
CB.CC.EVAL = EV; CB.CC.SAM = EV / "mobilesamv2_fast"; CB.CC.CAP = RUN / "data" / "captures_fast"
CB.B.scenes = lambda tag: {sc: g}; CB.PB.task_scenes = lambda: [sc]; CB.PB.TASKS = PB_TASKS
gn = [n["name"] for n in json.loads((EV / CB.CC.GT_SG / sc / "scene_graph.json").read_text())["nodes"]]
CB.EB.mesh_objmap = lambda iroot, hroot, s: EC.objmap_stub(gn, EV / iroot / s / "instances.npz")
CB.CC.gt_masks = lambda s: {}
sys.argv = ["clipnames_bbox.py", "--tag", TAG, sc]
CB.main()
