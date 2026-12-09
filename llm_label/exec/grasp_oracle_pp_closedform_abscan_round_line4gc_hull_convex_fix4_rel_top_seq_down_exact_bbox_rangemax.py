#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact_bbox_rangemax.py — ＝…_exact_bbox.py 原樣執行（runpy），
唯一差別：grasp_convex_pairs_v3._advance 的步數上限改成依推進範圍計算（使用者 2026-12-06「是」；SPEC_diag_convex_150.md）。★ 新檔；原檔都不改。
依據（logs/diag_convex_150/step2_trace.json，mpdp005 stkb3_scene0114 節點 3）：凸塊沿 z 推 27.86 cm，距離從第 3 步起固定 0.10094 mm（只比 TOL 大 0.00094 mm），
  每步只走 距離−TOL/2 ≈ 0.0509 mm → 需約 5,470 步 > 固定上限 MAXIT＝5000 → raise。原邏輯本身會停：距離 > TOL 時每步 ≥ TOL/2，
  最多 |d_stop − d|/(TOL/2) 步就越過 d_stop。固定 5000 步只保證 25 cm（5000 × 0.05 mm），不是演算法需要的上限。
改：上限＝ceil(|d_stop − d| / (TOL/2)) + 10（正常情況不可能到）；距離或 d 為 NaN／inf → 立即 raise（取代原上限想防的「算錯不停」）。
  推進的每一步、停止條件、回傳值與原 _advance 一字不差 → 原本沒 raise 的呼叫結果完全相同。
first_clear／pair_intervals 以 CP._advance（模組屬性）呼叫，換屬性即生效（grasp_convex_grasp_v3/v4 都是 CP._advance）。
"""
import math
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grasp_convex_pairs_v3 as CP   # noqa: E402


def _advance_rangemax(P, ob, r, d, w, sgn, d_stop):
    """＝grasp_convex_pairs_v3._advance，只換上限（依範圍）並加 NaN／inf 檢查。"""
    lim = math.ceil(abs(d_stop - d) / (CP.TOL / 2)) + 10
    it = 0
    while True:
        x = CP._dist(P, ob, r, d, w)
        if not (math.isfinite(x) and math.isfinite(d)):
            raise RuntimeError(f"凸塊推進距離非有限值（d={d}, x={x}）")
        if x <= CP.TOL:
            return d, it
        it += 1
        if it > lim:
            raise RuntimeError(f"凸塊推進超過依範圍上限 {lim} 步（d={d}）")
        d += sgn * (x - CP.TOL / 2)
        if (sgn < 0 and d < d_stop) or (sgn > 0 and d > d_stop):
            return None, it


CP._advance = _advance_rangemax
if __name__ == "__main__":
    runpy.run_path(str(HERE / "grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact_bbox.py"), run_name="__main__")
