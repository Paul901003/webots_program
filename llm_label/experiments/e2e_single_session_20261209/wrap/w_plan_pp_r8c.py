#!/home/cho/.pyenv/versions/llava/bin/python3
"""w_plan_pp_r8c.py — R8c 規劃（SPEC_R8c_home_return.md §1.2）。★ 新檔（2026-12-16）。w_plan_pp_r8.py 與規劃程式不改。
＝ w_plan_pp_r8.py 原樣 exec，原始碼在記憶體內換兩處（各斷言恰好一次）：
  1. oracle 換 w_oracle_pp_real_r8c.py（home／home_check＝實機拍照 HOME；新指令 go_home）。
  2. 在 w_plan_pp_r8 執行 maxw1285 主程式之前插入 _r8c_patch(P)：
     - plan_check_g17.step 包一層：每次成功的 step 記下新狀態（hold, on, moved, q, grip）。
     - P.SF2.sp_check 包一層：呼叫前把「最後狀態」設為起始狀態 s0；回傳可執行（全部步驟成功）且 oracle 是 PC.Oracle（排除 build_example_sym 的符號層範例）時，以最後狀態呼叫 oracle go_home，
       結果放 ck["check_o"]["home"]；最後狀態手上還有物體 → {ok:false, reason:"holding"}。不可執行 → 不算。
     LLM 迴圈、prompt、回饋、判定一字不改（回家路徑不影響 LLM 輪次；執行端閘門另看 home.ok）。
必須設 REAL_HOME_DEG（oracle 端讀）。其餘環境變數與參數同 w_plan_pp_r8.py。"""
import json, os, sys, time
from pathlib import Path

if "REAL_HOME_DEG" not in os.environ:
    raise SystemExit("未設 REAL_HOME_DEG")


def _r8c_patch(P):
    B = sys.modules["plan_check_g17"]
    if P.PC.check is not B.check:
        raise RuntimeError("P.PC.check 不是 plan_check_g17.check")
    step0, sp0, LAST = B.step, P.SF2.sp_check, {}

    def step_rec(state, st, oracle, N):
        r = step0(state, st, oracle, N)
        if r[0] is not None:
            LAST["s"] = r[0]
        return r

    def sp_check_home(plan, sg, s0, goals, oracle, PC, idl):
        LAST["s"] = s0
        ck = sp0(plan, sg, s0, goals, oracle, PC, idl)
        if ck["executable"] and isinstance(oracle, PC.Oracle):          # 範例檢查（build_example_sym 的 sym_oracle 函式）不算回家
            hold, on, moved, q, _g = LAST["s"]
            if hold is not None:
                h = dict(ok=False, reason="holding", hold=hold)
            else:
                t0 = time.perf_counter()
                h = oracle.proc.ask(cmd="go_home", scene=oracle.scene, present=list(range(oracle.N)), moved={str(k): v for k, v in moved},
                                    on=sorted([list(t) for t in on]), q=list(q))
                if "error" in h:
                    raise RuntimeError(f"go_home：{h['error']}")
                h["t_ask"] = round(time.perf_counter() - t0, 3)
            ck["check_o"]["home"] = h
            print(f"[w_plan_pp_r8c] 回家路徑 ok={h['ok']}" + ("" if h["ok"] else f" {({k: v for k, v in h.items() if k != 'traj'})}"), flush=True)
        return ck

    B.step, P.SF2.sp_check = step_rec, sp_check_home
    print("[w_plan_pp_r8c] 已包 plan_check_g17.step、SF2.sp_check", flush=True)


W = Path(__file__).resolve().parent / "w_plan_pp_r8.py"
s = W.read_text()
for old, new in (('/ "w_oracle_pp_real.py")', '/ "w_oracle_pp_real_r8c.py")'),
                 ('F = TD / "plan_formal_pp_bbox_maxw1285.py"; s = F.read_text()', '_r8c_patch(P)\nF = TD / "plan_formal_pp_bbox_maxw1285.py"; s = F.read_text()')):
    if s.count(old) != 1:
        raise SystemExit(f"w_plan_pp_r8.py 找不到恰好一處：{old}")
    s = s.replace(old, new)
exec(compile(s, str(W), "exec"), {"__name__": "__main__", "__file__": str(W), "_r8c_patch": _r8c_patch})
