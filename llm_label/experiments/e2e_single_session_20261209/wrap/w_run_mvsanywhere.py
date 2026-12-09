#!/home/cho/.venvs/mvsa/bin/python
"""w_run_mvsanywhere.py — 包裝 srp/stage4_probe/run_mvsanywhere.py（原檔不改）。★ 新檔（2026-12-09，SPEC_stage2_perception.md）。
原檔讀寫路徑寫死為 REPO/data/{captures_fast,eval/...}；這裡把模組的 REPO 換成 E2E_RUN（其下有 data/captures_fast、data/eval），
其餘（模型、A-3 視角、相機內參）照舊。參數同原檔。"""
import os, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve()
SRC = Path("/home/cho/webots_program/srp/stage4_probe")
sys.path.insert(0, str(SRC))
import run_mvsanywhere as M   # noqa: E402
if not (RUN / "data" / "captures_fast").is_dir():
    raise SystemExit(f"E2E_RUN 下沒有 data/captures_fast：{RUN}")
M.REPO = RUN
M.main()
