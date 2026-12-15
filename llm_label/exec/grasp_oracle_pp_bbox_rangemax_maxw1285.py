#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_bbox_rangemax_maxw1285.py — ＝…_exact_bbox_rangemax.py（P-P range0p2 規劃實際用的 oracle）原樣執行，
唯一差別：grasp_gen.MAX_W 0.12 → 0.1285（2F-140 全開指墊內側實測淨寬；SPEC_maxw_1285_pp_range0p2.md，使用者 2026-12-08「好」）。★ 新檔；原檔不改。
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grasp_gen             # noqa: E402  （只 import grasp_gen：它不載入任何 oracle 模組；先 import grasp_lazy_approach 會改變載入順序，
#                                          使預載場景沒經過 hull 版 load_pre_rec 登記 → apply「不知道場景」，2026-12-08 實測）
if grasp_gen.MAX_W != 0.12:
    raise RuntimeError(f"原 MAX_W 不是 0.12：{grasp_gen.MAX_W}")
grasp_gen.MAX_W = 0.1285
print(f"[maxw1285] grasp_gen.MAX_W = {grasp_gen.MAX_W}", file=sys.stderr, flush=True)
if __name__ == "__main__":
    import atexit
    def _chk():   # 鏈上實際用的 grasp_gen 與上限（結束時斷言，印到 stderr）
        m = sys.modules.get("grasp_lazy_approach")
        ok = m is not None and m.GG is grasp_gen and grasp_gen.MAX_W == 0.1285
        print(f"[maxw1285] 結束檢查 GLA.GG is grasp_gen 且 MAX_W=0.1285：{ok}", file=sys.stderr, flush=True)
    atexit.register(_chk)
    runpy.run_path(str(HERE / "grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact_bbox_rangemax.py"), run_name="__main__")
