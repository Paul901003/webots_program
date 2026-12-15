#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_mvs_surface_hull.py — 包裝 srp/stage4_probe/mvs_surface_hull.py（原檔不改）。★ 新檔（2026-12-09，SPEC_stage2_perception.md）。
原檔模組常數 R／EV／OUT 寫死在 webots_program/data；這裡換成 E2E_RUN/data，其餘照舊。用法同原檔。"""
import json, os, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve()
sys.path.insert(0, "/home/cho/webots_program/srp/stage4_probe")
import mvs_surface_hull as M   # noqa: E402
M.R = RUN; M.EV = RUN / "data" / "eval"; M.OUT = M.EV / "srp_hull_mvssurf_r640f16_am1"
for sc in sys.argv[1:]:
    print(json.dumps({"scene": sc, **M.run(sc)}), flush=True)
