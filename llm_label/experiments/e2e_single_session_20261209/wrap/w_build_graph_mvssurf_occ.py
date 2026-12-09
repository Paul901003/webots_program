#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_build_graph_mvssurf_occ.py — 包裝 srp/stage5_gnn/build_graph_mvssurf_occ.py（原檔不改）。★ 新檔（2026-12-09，SPEC_stage2_perception.md）。
- 原檔 REPO／EVAL／OUT 寫死 → 換成 E2E_RUN/data。
- 原檔會讀 GT（srp_hull_meshowner_am1 owner、srp_hull_gtbboxgrow_am1 labels），只用來算 e_y／n_real／n_main／n_pur（訓練標籤與評估），
  模型不吃（model_v4.forward 只用 n_x、n_scalar、e_feat、edge_index；train_v3_malis.collate）。管線不得讀 GT，
  所以這裡在 E2E_RUN 寫「空白 GT」（全 0、labelmap 空）→ e_y 全為 −1、n_pur 0；檔內 build_meta 標明非真值。
用法：<場...>"""
import json, os, sys
from pathlib import Path
import numpy as np
RUN = Path(os.environ["E2E_RUN"]).resolve(); EV = RUN / "data" / "eval"
sys.path.insert(0, "/home/cho/webots_program/srp/stage5_gnn")
import build_graph_mvssurf_occ as M   # noqa: E402
M.REPO = RUN; M.EVAL = EV; M.OUT = EV / "gnn_graph_mvssurf_occ"
STUB = json.dumps(dict(script="e2e wrap/w_build_graph_mvssurf_occ.py", note="e2e 管線模式空白 GT（全 0），非真值；只為讓原建圖程式不讀 GT", labelmap={}), ensure_ascii=False)
M.OUT.mkdir(parents=True, exist_ok=True)
for sc in sys.argv[1:]:
    if (M.OUT / f"{sc}.npz").exists(): raise FileExistsError(M.OUT / f"{sc}.npz")
    shape = np.load(EV / M.HULL / sc / "hull.npz")["occupancy"].shape
    for root, fn, arr in (("srp_hull_meshowner_am1", "owner.npz", "owner"), ("srp_hull_gtbboxgrow_am1", "instances.npz", "labels")):
        p = EV / root / sc / fn
        if p.exists(): raise FileExistsError(p)
        p.parent.mkdir(parents=True); np.savez_compressed(p, **{arr: np.zeros(shape, np.int32)}, build_meta=STUB)
    n, e = M.process(sc); print(sc, n, e, flush=True)
