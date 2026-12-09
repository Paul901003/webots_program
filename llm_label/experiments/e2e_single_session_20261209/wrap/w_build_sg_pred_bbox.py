#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_build_sg_pred_bbox.py — 第 10 步：包裝 task_design_20261115/build_sg_pred_bbox.py（原檔不改）。★ 新檔（2026-12-09，SPEC_stage2_perception.md）。
原檔 main 會斷言場景集合＝scenes_mk_4350（批次用），不適用單場；這裡直接呼叫它的 run_scene（規則同一份），EVAL／REPO 換成 E2E_RUN。
subset：nb／occb 同組名；stkb 依 scenes_common294 分 stkb／stkbX（同原檔 scenes()）。用法：<場...>"""
import os, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve()
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/experiments/task_design_20261115")
import build_sg_pred_bbox as B   # noqa: E402
TAG = "occmalisBCEmpdp005p9_drop50"; assert TAG in B.TAGS
dev = set(B.DEV294.read_text().split())
B.REPO = RUN; B.EVAL = RUN / "data" / "eval"
for sc in sys.argv[1:]:
    g = B.group(sc); sub = ("stkbX" if sc in dev else "stkb") if g == "stkb" else g
    r = B.run_scene(TAG, sc, sub, f"llm_label_sg_pred_{TAG}_bbox")
    print(sc, "nodes", len(r["nodes"]), "on", sum(map(sum, r["on"])), flush=True)
