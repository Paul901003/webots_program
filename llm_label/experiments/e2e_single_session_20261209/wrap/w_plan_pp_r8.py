#!/home/cho/.pyenv/versions/llava/bin/python3
"""w_plan_pp_r8.py — R8 規劃（SPEC_R8_task_menu_viz.md §3.2）。★ 新檔（2026-12-15）。＝w_plan_pp_r7.py，只把題目場景圖來源斷言改為 real_r8_task_inputs.py。
原說明（r7）：w_plan_pp_r7.py — R7 規劃（SPEC_R7_one_command.md §16.9）。
＝w_plan_pp_real.py，唯一差別：第 3 處斷言的題目場景圖來源改為 llm_label/real_robot/real_r7_task_inputs.py（R7 由指令產生）。
原說明（w_plan_pp_real.py）：
w_plan_pp_real.py — R6b 第 b4 步：實機場景的 P-P 規劃（SPEC_R6_real_perception.md §7.3）。★ 新檔（2026-12-14）。w_plan_pp.py 與規劃程式不改。
＝ w_plan_pp.py（maxw1285 ＋ oracle 換 w_oracle_pp.py、EV／PPSG／NAMES 換成 E2E_RUN），另外三處（都在記憶體內換、各斷言恰好一次）：
  1. 題目檔 TASKS＝E2E_RUN/data/eval/real_task/tasks.json（real_r6b_task_inputs.py 寫的 1 題）。
  2. plan_formal_pp_bbox.main 的「k10_v5 ∩ scenes_mk_4350 必須 244 題」兩行 → 「題目檔全部、必須 1 題」（實機場景不在 4350 內）。
  3. GG.load_sg（G-G 題目場景圖：只取名稱 id，見 plan_formal_pp_bbox.py:217）→ 讀 E2E_RUN 的 llm_label_sg_formal_world，斷言 build_meta.script＝real_r6b_task_inputs.py
     （原函式斷言正式場景圖 sha 與 build_sg_stkb_world.py，實機題目場景圖不是它產的）。
  4.（12-14 改，SPEC_R6b_session_real.md §3）oracle 換 w_oracle_pp_real.py（底座換實機位置）；規劃程序本身載入後掃描專案模組不得有底座常數 −0.4（有就 raise）。
prompt、範例、6 輪、回饋、目標判定、檢查器、oracle 一字不改。E2E_RUN＝e2e_session_real 的 run（12-14 前曾指向 real_r6b_to_simworld 輸出，已棄用）。
必須經 run_with_move_group_range.sh（LLM_RRTC_RANGE=0.2）執行；PP_BBOX_TAG＝occmalisBCEmpdp005p9_drop50。參數同 w_plan_pp（--out-root、--keys、--url）。"""
import importlib.util, json, os, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve(); EV = RUN / "data" / "eval"
if not (RUN / "real_K.json").is_file() or "REAL_BASE_WORLD" not in os.environ:   # 12-14 改：底座改在 oracle 端換（w_oracle_pp_real），不再用 M.json 模擬世界版
    raise SystemExit(f"{RUN} 不是實機 run（缺 real_K.json）或未設 REAL_BASE_WORLD")
TD = Path("/home/cho/webots_program_arm/llm_label/experiments/task_design_20261115"); sys.path.insert(0, str(TD))
F0 = TD / "plan_formal_pp_bbox.py"; s0 = F0.read_text()
old = ('    tasks = [t for t in T["tasks"] if t["scene"] in S4350]\n    if len(tasks) != 244:\n'
       '        raise RuntimeError(f"k10_v5 ∩ 4350 = {len(tasks)} 題，不是 244")\n')
if s0.count(old) != 1:
    raise SystemExit("plan_formal_pp_bbox.py 244 斷言行不符")
s0 = s0.replace(old, '    tasks = list(T["tasks"])\n    if len(tasks) != 1:\n        raise RuntimeError(f"實機題目檔 {len(tasks)} 題，不是 1")\n')
spec = importlib.util.spec_from_file_location("plan_formal_pp_bbox", F0); P = importlib.util.module_from_spec(spec)
sys.modules["plan_formal_pp_bbox"] = P; exec(compile(s0, str(F0), "exec"), P.__dict__)
P.EV = EV; P.PPSG = EV / f"llm_label_pp_sg_bbox_{P.TAG}"; P.NAMES = EV / f"llm_label_clipnames_bbox_{P.TAG}"; P.TASKS = EV / "real_task" / "tasks.json"


def load_sg_real(t, home, sha):
    p = EV / "llm_label_sg_formal_world" / t["scene"] / "scene_graph.json"
    sg, s0_ = P.PC.load(p, home)
    if sg["scene"] != t["scene"] or sg["build_meta"]["script"] != "llm_label/real_robot/real_r8_task_inputs.py":
        raise RuntimeError(f"{t['scene']}: 實機題目場景圖來源不符")
    return sg, s0_, p


P.GG.load_sg = load_sg_real
import numpy as _np   # noqa: E402
_bad = []
for _n, _m in list(sys.modules.items()):
    if not (getattr(_m, "__file__", None) or "").startswith("/home/cho/webots_program"):
        continue
    for _k, _v in list(vars(_m).items()):
        if isinstance(_v, _np.ndarray) and _v.dtype.kind == "f" and 0 < _v.size <= 64 and _np.isclose(_v, -0.4).any():
            _bad.append(f"{_n}.{_k}")
        elif isinstance(_v, (list, tuple)) and 0 < len(_v) <= 64 and all(isinstance(x, (int, float)) for x in _v) and _np.isclose(_np.array(_v, float), -0.4).any():
            _bad.append(f"{_n}.{_k}")
print(f"[w_plan_pp_real] 規劃程序底座常數掃描：{_bad}", flush=True)
if _bad:
    raise SystemExit(f"規劃程序有底座常數 {_bad}（只該在 oracle 端）")
F = TD / "plan_formal_pp_bbox_maxw1285.py"; s = F.read_text()
line = 'P.ORACLE = P.REPO / "llm_label" / "exec" / "grasp_oracle_pp_bbox_rangemax_maxw1285.py"'
if s.count(line) != 1: raise SystemExit("maxw1285 ORACLE 行不符")
s = s.replace(line, f'P.ORACLE = Path({str(Path(__file__).resolve().parent / "w_oracle_pp_real.py")!r})')
l2 = 'SRC = P.EV / "llm_label_plan_formal_pp_bbox_mpdp005_range0p2"'
if s.count(l2) != 1: raise SystemExit("maxw1285 SRC 行不符")
s = s.replace(l2, 'SRC = Path("/home/cho/webots_program_arm/data/eval/llm_label_plan_formal_pp_bbox_mpdp005_range0p2")')
exec(compile(s, str(F), "exec"), {"__name__": "__main__", "__file__": str(F)})
