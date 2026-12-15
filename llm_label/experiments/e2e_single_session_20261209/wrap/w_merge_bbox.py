#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_merge_bbox.py — 第 9 步：合併 p>0.9 → 長框 → 清 <50 → 重長框（照 run_formal_pipeline.sh 的 merge／bbox／drop／regrow，參數原樣）。
★ 新檔（2026-12-09，SPEC_stage2_perception.md）。原檔都不改：
  merge_gbm_guard.py：env 同 run_formal_pipeline.sh；PAIR_SCORE 用絕對路徑（原檔 Path(__file__).parent / 絕對＝絕對）；
    依賴模組寫死的 eval_mask_grouping.EVAL／MV2 改成 E2E_RUN。原檔每場例外只印 [fail] 不停 → 這裡斷言輸出存在。
  pred_bbox_grow.py：import 後改 EVAL、IN_ROOT、OUT_ROOT。
  drop_small_regrow.py：是頂層腳本無法 import；讀原始碼、斷言「R = …; EV = R / "data" / "eval"」那一行恰好一次，換成 E2E_RUN 後 exec（其餘逐字）。
用法：<場...>（同組）"""
import os, re, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve(); EV = RUN / "data" / "eval"
TAG = "occmalisBCEmpdp005"; T = f"{TAG}_pbn_lr1e4"
SC = sys.argv[1:]; gs = {re.match(r"([a-z]+)\d_", s).group(1) for s in SC}
if len(gs) != 1: raise SystemExit("一次只跑同一組")
g = gs.pop()
MG, BB = f"srp_hull_divB_t101_{TAG}p9", f"srp_hull_predbboxgrow_{TAG}p9"
os.environ.update(BASE_ROOT=f"srp_hull_semclusterMVSSe2_r640f16_am1_{g}", HULL_ROOT_NAME="srp_hull_mv2_v12_am1", CAPTURES_ROOT=str(RUN / "data" / "captures_fast"),
                  PROB_THR="0.9", THETAS="1.01", PAIR_SCORE=str(EV / "pair_score" / f"pair_score_{T}_{g}.csv"), OUT_SUFFIX=f"_{TAG}p9_{g}", OMP_NUM_THREADS="2")
S5 = "/home/cho/webots_program/srp/stage5_gnn"; sys.path[:0] = ["/home/cho/webots_program/srp/stage2_instances", S5]
for r in (f"{MG}_{g}", f"{BB}_{g}", f"{MG}_drop50_{g}", f"{BB}_drop50_{g}"):
    for s in SC:
        if (EV / r / s).exists(): raise FileExistsError(EV / r / s)

def need(root):
    for s in SC:
        if not (EV / root / s / "instances.npz").is_file(): raise SystemExit(f"{root}/{s} 沒有輸出")

# 1 合併
import merge_gbm_guard as MGG   # noqa: E402
MGG.G.EVAL = EV; MGG.G.MV2 = EV / "mobilesamv2_fast"
assert MGG.M.BASE == os.environ["BASE_ROOT"] and MGG.RU.HULL == "srp_hull_mv2_v12_am1" and MGG.PROB_THR == 0.9 and MGG.THETAS == [1.01]
sys.argv = ["merge_gbm_guard.py", *SC]; MGG.main(); need(f"{MG}_{g}")
# 2 第一次長框
import pred_bbox_grow as PB   # noqa: E402
PB.EVAL = EV; PB.IN_ROOT = MG; PB.OUT_ROOT = BB; PB._MAP = None
for s in SC: PB.run(s)
need(f"{BB}_{g}")
# 3 清 <50
src = Path(S5, "drop_small_regrow.py").read_text(); line = 'R = Path(__file__).resolve().parents[2]; EV = R / "data" / "eval"'
if src.count(line) != 1: raise SystemExit("drop_small_regrow.py 路徑行不符，停止")
sys.argv = ["drop_small_regrow.py", MG, BB, "50", *SC]
exec(compile(src.replace(line, f'R = Path({str(RUN)!r}); EV = R / "data" / "eval"'), str(Path(S5, "drop_small_regrow.py")), "exec"), {"__name__": "__main__", "__file__": str(Path(S5, "drop_small_regrow.py"))})
need(f"{MG}_drop50_{g}")
# 4 重長框
PB.IN_ROOT = f"{MG}_drop50"; PB.OUT_ROOT = f"{BB}_drop50"
for s in SC: PB.run(s)
need(f"{BB}_drop50_{g}")
print("第 9 步完成", flush=True)
