#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_pp_bbox_build_real.py — ★ 新檔（2026-12-14，SPEC_R6 §7 b1）：＝ w_pp_bbox_build.py，唯一差別：不呼叫 EC.task_inputs（實機題目輸入已由 real_robot/real_r6b_task_inputs.py 寫進 run；斷言存在）。
原說明：w_pp_bbox_build.py — 第 12 步：包裝 task_design_20261115/pp_bbox_build.py（原檔不改）。★ 新檔（2026-12-09，SPEC_stage3_plan_exec.md）。
- EVAL／REPO（pp_bbox_build、build_sg_pred_bbox 兩模組）換成 E2E_RUN；直接呼叫 run_scene（原 main 斷言 209 場，批次用）。
- mesh_objmap（GT 網格，只算 gt_map／node_role 供事後歸因，不給 LLM／檢查器）換成 e2e_common.objmap_stub → gt_map 全 None、node_role None。
- GT 世界場景圖只取節點名稱與 12 視角名（題目輸入，e2e_common.task_inputs 複製進 run）。用法：<場...>"""
import json, os, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve(); EV = RUN / "data" / "eval"
sys.path[:0] = [str(Path(__file__).resolve().parent), "/home/cho/webots_program_arm/llm_label/experiments/task_design_20261115"]
import e2e_common as EC   # noqa: E402
import pp_bbox_build as PB   # noqa: E402
TAG = "occmalisBCEmpdp005p9_drop50"
PB.B.EVAL = EV; PB.B.REPO = RUN; PB.EVAL = EV; PB.REPO = RUN
for sc in sys.argv[1:]:
    if not (EV / PB.PV.SG_ROOT[PB.B.group(sc)] / sc / "scene_graph.json").is_file(): raise SystemExit("缺實機題目場景圖（先跑 real_r6b_task_inputs.py）")
    gn = [n["name"] for n in json.loads((EV / PB.PV.SG_ROOT[PB.B.group(sc)] / sc / "scene_graph.json").read_text())["nodes"]]
    PB.EB.mesh_objmap = lambda iroot, hroot, s, gn=gn: EC.objmap_stub(gn, EV / iroot / s / "instances.npz")
    st, n_on, n_none = PB.run_scene(TAG, sc)
    print(sc, "節點", st["n_inst"], "on", n_on, flush=True)
