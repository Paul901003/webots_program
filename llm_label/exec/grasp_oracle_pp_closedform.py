#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform.py — P-P oracle：＝grasp_oracle_pp_lazyapproach.py，唯一差別是夾取幾何換成
grasp_closedform_approach.geometry_cf（規格 llm_label/experiments/task_design_20261115/SPEC_grasp_closedform.md，使用者 2026-11-20「好」、§4 選 b）。
★ 新檔；grasp_oracle_pp_lazyapproach.py、grasp_lazy_approach.py 不改。合爪後各段兩角度檢查、放置等全部沿用 lazyapproach。
2026-11-20 加：每次夾取寫 GRASP_LOG/timing_O{x}_{ms}.json（geometry_cf 每次呼叫的分項秒數，只記錄）。"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_lazyapproach as LA      # noqa: E402  (P-P 場景＋official 鏈＋lazyapproach 三處替換)
import grasp_closedform_approach as CFA        # noqa: E402  (import 即替換 GLA.geometry)

if LA.GLA.geometry is not CFA.geometry_cf or LA.OB._grasp0 is not LA.GLA.grasp_lazy_approach:
    raise RuntimeError("替換鏈不符")

_g0 = LA.OB._grasp0


def grasp_timed(S, Gr, x, *a, **k):
    """每次夾取：把本次所有 geometry_cf 呼叫的計時（含 log 標 not_computed 者）寫 GRASP_LOG/timing_O{x}_{ms}.json。只記錄。"""
    CFA._TIMES.clear(); t = time.perf_counter()
    r = _g0(S, Gr, x, *a, **k)
    if os.environ.get("GRASP_LOG"):
        Path(os.environ["GRASP_LOG"], f"timing_O{x}_{int(time.time() * 1000)}.json").write_text(json.dumps(
            dict(x=x, t_wall=round(time.perf_counter() - t, 3), t_total=r.get("t_total"), G_mode=CFA.G_MODE, calls=list(CFA._TIMES)), ensure_ascii=False))
    return r


LA.OB._grasp0 = grasp_timed

if __name__ == "__main__":
    sys.stdin = LA.OFF._Stdin(sys.stdin)
    LA.OFF.O17c.main()
