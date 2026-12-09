"""e2e_common.py — 段 3 包裝檔共用（★ 新檔 2026-12-09，SPEC_stage3_plan_exec.md）。
1. task_inputs(run, sc)：把「題目輸入」複製進 run（GT 世界場景圖只取節點名稱＝指令名詞的命名來源，同正式 P-P）。每份加註來源。
2. objmap_stub(...)：取代 eval_sg_pred_bbox.mesh_objmap（GT 網格歸屬，評估層）。管線模式不讀 GT：所有實例 obj／role＝None、GT 物體全列 miss。"""
import json, shutil
from pathlib import Path
import numpy as np
REAL = Path("/home/cho/webots_program_arm/data/eval")
TASK_SG = {"nb": "llm_label_sg_formal_world", "occb": "llm_label_sg_formal_world", "stkb": "llm_label_sg_stkb_world"}


def task_inputs(run, sc):
    g = sc.split("_")[0].rstrip("0123456789"); ev = Path(run) / "data" / "eval"; out = []
    for root in (TASK_SG[g], "llm_label_sg_gt_v2"):
        src = REAL / root / sc / "scene_graph.json"; dst = ev / root / sc / "scene_graph.json"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(src, dst)
            (dst.parent / "E2E_SOURCE.txt").write_text(f"題目輸入（只用節點名稱命名指令名詞，同正式 P-P）；複製自 {src}\n")
        out.append(str(dst))
    return out


def objmap_stub(gnames, inst_npz):
    z = np.load(inst_npz); N = len(json.loads(str(z["build_meta"]))["labelmap"])
    return dict(found=[], miss=list(gnames), inst={k: dict(obj=None, role=None) for k in range(1, N + 1)},
                n_found=0, n_miss=len(gnames), n_ghost_only=0, note="e2e 管線模式：不讀 GT 網格歸屬")
