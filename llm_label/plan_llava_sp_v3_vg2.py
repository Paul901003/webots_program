#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_sp_v3_vg2.py — 同 plan_llava_sp_v3_vg.py，唯一差別：保留已執行動作以「一組 pick＋place」為單位（使用者 2026-11-11「A」；vg 不改）。
原因：vg 試跑（data/eval/llm_label_plan_sp_p1_8b_pilot_vg，2 題）保留到失敗前一步時會停在「已 pick、未 place」，第 2–6 輪 LLM 都先去 pick 別的物體
  →「the gripper holds …」卡死。VeriGraph 的 move(obj, from, to) 一步完成，不會有手上拿著東西的中間狀態；改為只保留到最後一個完成的 place，
  每輪開始夾爪皆空，與 move 單位等價。
以下為 plan_llava_sp_v3_vg.py 原說明：
plan_llava_sp_v3_vg.py — 同 plan_llava_sp_v3_remote_fast.py，唯一差別：出錯後的修正方式改照 VeriGraph 官方程式碼
（使用者 2026-11-11「我是指修正的部分更改而已」「好」；v3_remote_fast 不改）。
依據：daniekpo/verigraph core/iterative_planner.py（逐步執行、遇錯即停）、scripts/eval_iterative_planning.py（planner.execute_steps 保留
  executed_so_far、場景圖為目前狀態、回饋含 current_graph_relations 與 executed_so_far）。
改動（其餘 HEADER、1 個範例、指令、trace、最多 6 輪、達成目標即結束、(Task: …) 回饋、模型、遠端、加速版檢查器全同 v3_remote_fast）：
  1. 保留已執行：某輪計畫在第 i 步失敗 → 前 i−1 步視為已執行（狀態＝手持、on、moved、手臂姿態、夾取資訊依序推進，用同一 Oracle 快取重放 PC.step，
     斷言無錯）；計畫全部可執行但未達目標 → 除 done() 外全部已執行。格式錯誤（未執行任何步）→ 狀態不變。
  2. 下一輪從目前狀態檢查（PC.check 的 state＝目前狀態）。
  3. prompt：第 1 輪與 v3 逐字相同；第 2 輪起在 3D Scene Graph（初始，保留以解析指令中的位置描述）之後加
     "Current Scene Graph: <目前狀態>"、"Executed so far: <已執行動作>" 與一句
     "The executed actions cannot be undone; output only the remaining actions from the current scene graph, ending with done()."
     目前狀態場景圖：ontop_of/under 依目前 on；手上物體 state＝["inside_hand"]；其他物體前後左右以質心＋移動量（moved）重算（同 G17.dir_states 規則，
     不與手上物體比）；格式同 sp_names.sg_text（名稱 id）。
  4. --only-failed-from <root>：只跑該 root（v3_remote_fast 輸出）中 correct＝False 的題。
以下為 plan_llava_sp_v3_remote_fast.py 原說明：
plan_llava_sp_v3_remote_fast.py — 同 plan_llava_sp_v3_remote.py，唯一差別：檢查器換 plan_check_g17s_fast（加速版 oracle）
（使用者 2026-11-11「加速版接上 先跑六題」；v3_remote 不改）。
以下為 plan_llava_sp_v3_remote.py 原說明：
plan_llava_sp_v3_remote.py — 同 plan_llava_sp_v3.py，唯一差別：生成改在遠端（使用者 2026-11-11「我要用遠端跑」；v3 不改）。
遠端：llm_label/remote/llava_client → SSH 通道（受限金鑰 llava_tunnel）→ $LLM_HOST RTX 5090 llava_server.py
  （generate(max_new_tokens, do_sample=False, repetition_penalty=1.0)、decode(skip_special_tokens=True).strip()，同 v3 本機設定）。
本機只載 tokenizer：算 prompt token 數做 CTX 檢查，並斷言＝遠端回傳 prompt_tokens；斷言遠端 model/quant 與本機設定相同。
--ref-root（可選）：同題 v3 本機輸出；每一輪 raw 必須逐字相同，否則 raise（試跑驗證遠端＝本機用）。
以下為 plan_llava_sp_v3.py 原說明：
plan_llava_sp_v3.py — 同 plan_llava_sp_v2.py，迭代規劃細節改照 LLM³ 官方程式碼（使用者 2026-11-11「可以」「不要保留不可重複句」；v2 不改）。
依據（2026-11-11 重新下載逐行讀）：AssassinWS/LLM-TAMP runners.py TAMPRunner.run_once、planners/llm_tamp_planner.py、configs/llm_tamp.yaml。
  1. 迴圈結束條件：達成目標才結束（runners.py `if feedback.goal_achieved: break`）；計畫全部可執行但未達目標 → 回饋末加 "(Task: <未成立的目標>)"
     （llm_tamp_planner.plan：最後一個動作成功時 feedback_text += f"(Task: {task_process_feedback})"），繼續下一輪。最多 6 輪仍照 SayPlan §5.2（重新規劃上限 5）。
     任務回饋內容：未成立的目標逐一 "<a> is not ontop_of <b>"，以 "; " 串接。
  2. 回饋只列到失敗那一步（runners.py 動作失敗即 break，feedback_list 不含之後的動作）：拿掉 "(Not executed)" 段。
  3. trace：之前最多 5 筆＋最新 1 筆（_prepare_planning_prompt：self._trace[-trace_size:] 後再接本輪 feedback_text；trace_size 5）＝最多 6 行；格式同 G8.trace_text。
  4. 拿掉不可重複句（LLM³ 無）。
  範例的失敗回饋同樣依 2. 截斷。其餘（HEADER、1 個範例、名稱 id、自然語言指令、檢查器、解析、模型與解碼）同 v2。
  評估仍記 executable（某輪計畫全部可執行）與 correct（達成目標）；迴圈以 correct 結束。
以下為 plan_llava_sp_v2.py 原說明：
plan_llava_sp_v2.py — 同 plan_llava_sp.py，唯一差別：拿掉範例與題目之間的「Now solve the new task.」（使用者 2026-11-11「拿掉Now solve the new task」；SayPlan 附錄 J 範例後直接接 Instruction；plan_llava_sp.py 不改）。
以下為 plan_llava_sp.py 原說明：
plan_llava_sp.py — SayPlan 式自然語言任務的 LLM 規劃（使用者 2026-11-11 確認規格；既有 plan_llava_* 皆不改）。
依據 SayPlan（arXiv 2307.06135，全文讀過，筆記 llm_label/experiments/plan_stkb3_geo_20261022/LITERATURE_NOTES.md 第三輪）：
  1. 指令只用自然語言，不給 ID、無目標狀態句（附錄 C、J）。題目由 sp_tasks_p1.py / sp_tasks_p2.py 產生。
  2. 場景圖節點 id＝名稱（附錄 L）：sp_names.sg_text（關係同 T2 的 plan_llava_g17.sg_json，O<k> 換名稱，無 name 欄）。
  3. 範例只有 1 個（附錄 K/L 只有 1 個範例任務）：stkb3_scene0021「Put the wood block on the tuna fish can.」＝T2 範例 3 改名稱 id：
     trace 一筆失敗（pick(wood_block) 被 tuna_fish_can 壓住）→ 正確計畫；格式同 plan_llava_g17._example（Instruction / 3D Scene Graph /
     The trace is / Plan / Planner JSON / Scene Graph Simulator: Plan Verified）；chain_of_thought＝G17.EX3_COT 的 O<k> 換名稱；
     reasoning＝原範例 1 的 reasoning 字串。開跑前以真 oracle 斷言正確計畫可執行且正確。
  4. 迭代規劃（Algorithm 1）：每輪單一 user 訊息＝HEADER＋範例＋題目＋場景圖＋trace（LLM³ 格式，最多 5 筆）；第 2 輪起加 NODUP_LINE
     （同 noenv_retry）；最多 6 輪（初次＋5 次重規劃，SayPlan Table 17 註）。
  5. 回饋只在動作不可執行時給（§3.2 verify_plan 只檢查動作）：沿用 plan_check_g17s（符號前置條件＋MoveIt oracle），O<k> 換名稱；
     拿掉「(Task: … is not ontop_of …)」目標回饋。計畫可執行即結束迴圈。
  6. 評估分兩項（§4）：可執行（Executability）、正確（Correctness：done 時所有目標 on 關係成立；SayPlan 由人判定，此處由檢查器自動判定）。
HEADER：noenv 版（試跑 3 HEADER 拿掉 environment 兩行；先斷言與試跑 3 逐字相同），再把 "O<id>" 改為 "<object id>"（共 3 處，斷言次數）。
生成：本機 4070 Ti（遠端通道已斷），LLaVA-NeXT 8B bnb 4bit nf4 compute fp16，greedy、repetition_penalty 1.0、max_new 800，
  tokenizer(add_special_tokens=True)、decode(skip_special_tokens=True).strip()（同 remote/llava_server.py）；解析 G12.parse_lenient。
輸出：data/eval/<out-root>/<scene>/plans.json（已存在則 raise；--skip-done 跳過）。
用法：ROS_DOMAIN_ID=59 llm_label/plan_llava_sp.py --tasks data/eval/llm_label_tasks_sp_p1/tasks.json --out-root llm_label_plan_sp_p1_8b
      [--types direction conj] [--per-type N] [--scenes ...] [--skip-done]
"""
import argparse
import datetime
import json
import re

import numpy as np
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "remote"))
import llava_client as LC                     # noqa: E402
import plan_llava as PL                       # noqa: E402
PL.SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"
import plan_check_g17s_fast as PC             # noqa: E402  (加速版 oracle；import plan_check_g17s 即替換 place_feedback)
import plan_llava_g17 as G17                  # noqa: E402
import plan_llava_g8 as G8                    # noqa: E402
import plan_llava_g12 as G12                  # noqa: E402
import plan_llava_geo as PG                   # noqa: E402
import plan_llava_g17s_noenv_retry as NR      # noqa: E402  (strip_env_header / NODUP_LINE / PILOT3)
import sp_names as SN                         # noqa: E402

MAX_NEW = G17.MAX_NEW
TRACE_KEEP = 5                                 # LLM³ configs/llm_tamp.yaml trace_size
NOT_EXEC_RE = re.compile(r", [a-z]+\([^()]*\)\(Not executed\)")


def trunc(fb):
    """LLM³：失敗即停，回饋不含之後的動作。"""
    out = NOT_EXEC_RE.sub("", fb)
    if "Not executed" in out:
        raise RuntimeError(f"截斷後仍含 Not executed：{fb!r}")
    return out


def trace_text(fbs):
    """LLM³ _prepare_planning_prompt：之前最多 TRACE_KEEP 筆＋本輪最新 1 筆；空 → No previous plan。"""
    keep = fbs[:-1][-TRACE_KEEP:] + fbs[-1:]
    t = "\n" + "".join(f"Plan: {f}\n" for f in keep)
    return t if t != "\n" else t + "No previous plan"


def task_feedback(plan, ck, goals, idl, sg_on0):
    """計畫全部可執行但未達目標：已執行動作逐一 (Success) ＋ (Task: …)（LLM³ llm_tamp_planner.plan）。"""
    if ck["check_o"]["fail_kind"] == "goal_not_reached":
        base = SN.o2n(ck["check_o"]["feedback"], idl)
        base = base[:base.index("(Task: ")]
    else:                                      # 第一個目標成立、其他目標未成立（多目標）
        base = ", ".join(SN.o2n(_str_o(st), idl) + "(Success)" for st in SN.plan_to_o(plan, idl)[0])
    on = SN.final_on(SN.plan_to_o(plan, idl)[0], sg_on0)
    miss = [f"{idl[a]} is not ontop_of {idl[b]}" for a, b in goals if (a, b) not in on]
    if not miss:
        raise RuntimeError("可執行且目標全成立卻要求任務回饋")
    return base + f"(Task: {'; '.join(miss)})"


def _str_o(st):
    a = st["action"]
    return f"pick({st['target']})" if a == "pick" else f"place({st['target']}, {st['destination']})" if a == "place" else f"{a}()"
GEN_KW = dict(max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0)
EX_SCENE = PG.EX_UNDER                        # stkb3_scene0021
EX_INSTR = "Put the wood block on the tuna fish can."
EX_GOAL = G17.EX3_TASK                        # (0, 1)


def header():
    p3 = json.loads(NR.PILOT3.read_text())["build_meta"]
    if G17.HEADER != p3["header"]:
        raise RuntimeError("HEADER 與試跑 3 不同")
    h = NR.strip_env_header(G17.HEADER)
    if h.count('"O<id>"') != 3:
        raise RuntimeError(f'HEADER 中 "O<id>" 出現 {h.count(chr(34) + "O<id>" + chr(34))} 次，預期 3')
    h = h.replace('"O<id>"', '"<object id>"')
    if "O<id>" in h or "environment" in h:
        raise RuntimeError("HEADER 仍含 O<id> 或 environment")
    return h


def build_example(proc, home):
    sg, s0 = PC.load(PL.SG_ROOT / EX_SCENE / "scene_graph.json", home)
    idl = SN.ids(sg)
    if [idl[k] for k in EX_GOAL] != ["wood_block", "tuna_fish_can"]:
        raise RuntimeError(f"範例場景名稱非預期：{idl}")
    nmz = lambda plan: [{k: (SN.o2n(v, idl) if k in ("target", "destination") and v != "table" else v) for k, v in st.items()} for st in plan]
    fail, good = nmz(G17.EX3_FAIL), nmz(G17.EX3_PLAN)

    def no_oracle(*a, **k):
        raise AssertionError("範例失敗計畫應在符號層被擋")
    cf = SN.sp_check(fail, sg, s0, [EX_GOAL], no_oracle, PC)
    if cf["executable"] or "is ontop_of wood_block" not in cf["feedback"]:
        raise RuntimeError(f"範例失敗計畫回饋非預期：{cf}")
    cg = SN.sp_check(good, sg, s0, [EX_GOAL], PC.Oracle(proc, EX_SCENE, len(idl)), PC)
    if not (cg["executable"] and cg["correct"]):
        raise RuntimeError(f"範例正確計畫未通過：{ {k: v for k, v in cg.items() if k != 'check_o'} }")
    ex12, _, _ = G17.build_examples()
    reasoning = json.loads(ex12[0].split("\n")[4][len("Planner: "):])["reasoning"]
    planner = {"chain_of_thought": SN.o2n(G17.EX3_COT, idl), "reasoning": reasoning, "plan": good}
    ex = "\n".join([f"Instruction: {EX_INSTR}", f"3D Scene Graph: {SN.sg_text(sg)}", "The trace is: ", f"Plan: {trunc(cf['feedback'])}",
                    "Planner: " + json.dumps(planner), "Scene Graph Simulator: Plan Verified"])
    return ex, dict(example_correct_check={k: v for k, v in cg.items() if k != "check_o"}, example_fail_feedback=cf["feedback"])


CONT_LINE = "The executed actions cannot be undone; output only the remaining actions from the current scene graph, ending with done()."


def prompt_body(hdr, ex, instr, sgt, fbs, cur=None):
    mid = "" if cur is None else f"\nCurrent Scene Graph: {cur[0]}\nExecuted so far: {cur[1]}\n{CONT_LINE}"
    body = (hdr + "\n\nExample 1:\n" + ex + f"\n\nInstruction: {instr}\n3D Scene Graph: {sgt}{mid}"
            f"\nThe trace is: {trace_text(fbs)}").rstrip("\n")
    return body


def cur_sg_text(sg, state, idl):
    """目前狀態場景圖（名稱 id）：on 依 state；手上物體 inside_hand；質心＋moved 重算前後左右（規則同 G17.dir_states，不與手上物體比）。"""
    hold, on, moved, _, _ = state
    N = len(sg["nodes"]); mv = dict(moved)
    c = [np.asarray(sg["nodes"][k]["centroid_m"], float) + np.asarray(mv.get(k, (0.0, 0.0, 0.0)), float) for k in range(N)]
    nodes = []
    for k in range(N):
        if k == hold:
            nodes.append({"id": idl[k], "state": ["inside_hand"]}); continue
        st = [f"ontop_of({idl[b]})" for b in range(N) if (k, b) in on] + [f"under({idl[z]})" for z in range(N) if (z, k) in on]
        for j in range(N):
            if j == k or j == hold:
                continue
            dx, dy = c[k][0] - c[j][0], c[k][1] - c[j][1]
            if dx > G17.DIR_THR:
                st.append(f"in_front_of({idl[j]})")
            elif dx < -G17.DIR_THR:
                st.append(f"behind({idl[j]})")
            if dy > G17.DIR_THR:
                st.append(f"left_of({idl[j]})")
            elif dy < -G17.DIR_THR:
                st.append(f"right_of({idl[j]})")
        nodes.append({"id": idl[k], "state": st})
    return json.dumps({"nodes": nodes}, separators=(", ", ": "))


def SN_str(st):
    return f"pick({st['target']})" if st["action"] == "pick" else f"place({st['target']}, {st['destination']})" if st["action"] == "place" else f"{st['action']}()"


def advance(state, plan_o, n, orc, N):
    """依序執行 plan_o 前 n 步（同 Oracle 快取），回傳新狀態；有錯 raise（這些步驟在檢查時已通過）。"""
    for st in plan_o[:n]:
        new, _, err = PC.step(state, st, orc, N)
        if err:
            raise RuntimeError(f"重放已通過步驟失敗：{st} {err}")
        state = new
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--types", nargs="+")
    ap.add_argument("--per-type", type=int, help="每類只取前 N 題（試跑）")
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--ref-root", help="v3 本機同題輸出；每輪 raw 逐字比對")
    ap.add_argument("--only-failed-from", help="只跑此 root（data/eval 下）中 correct=False 的題")
    a = ap.parse_args()
    tasks_path = REPO / a.tasks
    T = json.loads(tasks_path.read_text()); recs_in = T["records"]
    if a.types:
        recs_in = [t for t in recs_in if t["type"] in a.types]
    if a.per_type:
        c = Counter(); keep = []
        for t in recs_in:
            if c[t["type"]] < a.per_type:
                c[t["type"]] += 1; keep.append(t)
        recs_in = keep
    if a.only_failed_from:
        fail = set()
        for f in (REPO / "data" / "eval" / a.only_failed_from).glob("*/plans.json"):
            for x in json.loads(f.read_text())["tasks"]:
                if not x["correct"]:
                    fail.add((x["scene"], x["a"], x["b"], x["type"]))
        recs_in = [t for t in recs_in if (t["scene"], t["a"], t["b"], t["type"]) in fail]
        if len(recs_in) != len(fail):
            raise RuntimeError(f"失敗題對不上：{len(recs_in)} vs {len(fail)}")
    if a.scenes:
        recs_in = [t for t in recs_in if t["scene"] in set(a.scenes)]
    by_scene = OrderedDict()
    for t in recs_in:
        if t["scene"] == EX_SCENE:
            raise ValueError(f"{t['scene']} 是範例場景")
        by_scene.setdefault(t["scene"], []).append(t)
    out_root = REPO / "data" / "eval" / a.out_root
    hdr = header()
    tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
    env = LC.info()
    if env["model"] != PL.MODEL or env["quant"] != "bnb 4bit nf4, compute fp16":
        raise RuntimeError(f"遠端設定不符：{env}")
    proc = PC.OracleProc()
    try:
        home = proc.ask(cmd="home")["q"]
        ex, ex_meta = build_example(proc, home)
        print(f"共 {len(recs_in)} 題、{len(by_scene)} 場景；範例檢查通過", flush=True)
        for sc, ts in by_scene.items():
            if (out_root / sc).exists():
                if a.skip_done:
                    print(f"{sc} 已完成，跳過", flush=True); continue
                raise FileExistsError(out_root / sc)
            sg, s0 = PC.load(PL.SG_ROOT / sc / "scene_graph.json", home)
            if sg["build_meta"]["script"] != "llm_label/build_sg_stkb_world.py":
                raise RuntimeError(f"{sc} 場景圖來源不符")
            idl = SN.ids(sg); sgt = SN.sg_text(sg); N = len(idl); recs = []
            for t in ts:
                goals = [tuple(g) for g in t.get("goals", [(t["a"], t["b"])])]
                T0 = time.perf_counter(); fbs, rounds = [], []
                orc = PC.Oracle(proc, sc, N)
                state, executed = s0, []
                for r in range(PL.MAX_ROUNDS):
                    cur = None if r == 0 else (cur_sg_text(sg, state, idl), "[" + ", ".join(executed) + "]")
                    text = PL.chat([("user", prompt_body(hdr, ex, t["instruction"], sgt, fbs, cur))])
                    Lt = len(tok(text, add_special_tokens=True)["input_ids"])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} {t['instruction']} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                    Tg = time.perf_counter()
                    g = LC.generate(text, MAX_NEW); t_gen = time.perf_counter() - Tg
                    if g["prompt_tokens"] != Lt:
                        raise RuntimeError(f"遠端 prompt_tokens {g['prompt_tokens']} != 本機 {Lt}")
                    raw, n_out = g["raw"], g["out_tokens"]
                    if a.ref_root:
                        ref = [x for x in json.loads((REPO / "data" / "eval" / a.ref_root / sc / "plans.json").read_text())["tasks"]
                               if (x["a"], x["b"], x["type"]) == (t["a"], t["b"], t["type"])]
                        if len(ref) != 1 or len(ref[0]["rounds"]) <= r or ref[0]["rounds"][r]["raw"] != raw:
                            raise RuntimeError(f"{sc} {t['type']} 第 {r + 1} 輪遠端輸出與 {a.ref_root} 不同")
                    plan, lenient_used = G12.parse_lenient(raw)
                    Tc = time.perf_counter(); ck = SN.sp_check(plan, sg, state, goals, orc, PC); t_check = time.perf_counter() - Tc
                    co = ck["check_o"]
                    rounds.append(dict(lenient_json_used=lenient_used, prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= MAX_NEW,
                                       trace_in=fbs[:-1][-TRACE_KEEP:] + fbs[-1:], current_in=cur, raw=raw, plan=plan, executable=ck["executable"], correct=ck["correct"],
                                       feedback=ck["feedback"], unknown_names=ck["unknown_names"],
                                       check_o=co if co["feasible"] else G17.strip_traj(co), t_gen=t_gen, t_check=t_check))
                    print(f"{sc} [{t.get('type')}] r{r + 1} tok={Lt} out={n_out} 可執行={ck['executable']} 正確={ck['correct']} "
                          f"plan={json.dumps(plan)} fb={ck['feedback']} (gen {t_gen:.1f}s check {t_check:.1f}s)", flush=True)
                    if ck["correct"]:
                        break
                    fbs.append(task_feedback(plan, ck, goals, idl, state[1]) if ck["executable"] else trunc(ck["feedback"]))
                    rounds[-1]["feedback_out"] = fbs[-1]
                    co = ck["check_o"]; plan_o = SN.plan_to_o(plan, idl)[0]
                    n_ok = (len(plan_o) - 1 if ck["executable"] else co["fail_step"] if co["fail_kind"] in ("symbolic", "geo", "geo_place") else 0)
                    n_ok = max([k + 1 for k in range(n_ok) if plan_o[k]["action"] == "place"], default=0)   # 只保留到最後一個完成的 place
                    if n_ok:
                        state = advance(state, plan_o, n_ok, orc, N)
                        executed += [SN.o2n(SN_str(st), idl) for st in plan_o[:n_ok]]
                    rounds[-1]["executed_after"] = list(executed)
                last = rounds[-1]
                recs.append(dict(t, goals=[list(g) for g in goals], executable=any(x["executable"] for x in rounds), correct=last["correct"],
                                 first_executable=rounds[0]["executable"], first_correct=rounds[0]["correct"], n_rounds=len(rounds),
                                 final_plan=last["plan"], executed_final=executed, rounds=rounds, oracle_llm=orc.log, t_total=time.perf_counter() - T0))
                print(f"{sc} [{t.get('type')}] {t['instruction']} → 可執行={last['executable']} 正確={last['correct']}；生成 {len(rounds)} 次；"
                      f"{recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_sp_v3_vg2.py", built=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a),
                model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", env=env, remote_host="$LLM_HOST（SSH 通道，受限金鑰 llava_tunnel）", chat="plan_llava.chat（Llama-3）", decode=json.dumps(GEN_KW),
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT, lenient_json=True, header=hdr, example=ex, **ex_meta,
                replan_input="每輪單一 user 訊息 + LLM³ trace（之前 5 筆＋最新 1 筆；回饋截至失敗步；可執行未達目標加 (Task: …)）；VeriGraph 式修正：保留已執行動作（以 pick＋place 為單位，只到最後一個完成的 place）、從目前狀態接續，第 2 輪起加 Current Scene Graph／Executed so far／CONT_LINE；達成目標即結束", cont_line=CONT_LINE,
                scene_graph_text=sgt, ids=idl, tasks_file=a.tasks, tasks_meta=T["build_meta"], home_deg=home,
                checker="llm_label/plan_check_g17s_fast.py（加速版 oracle；經 sp_names.sp_check：名稱↔O<k>）",
                oracle=str(PC.ORACLE.relative_to(REPO)) + "（FCL＋nodup，ROS_DOMAIN_ID=59）",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="疊得穩不穩不檢查；不在 Webots 執行；正確性由檢查器自動判定（SayPlan 為人判定）")), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
