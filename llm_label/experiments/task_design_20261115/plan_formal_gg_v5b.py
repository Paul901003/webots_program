#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_formal_gg_v5b.py — ＝plan_formal_gg_v5.py 複本，唯一差別：可執行但未達目標時的任務回饋不寫出目標物體 id，改為固定句 (Task: the instruction is not satisfied)（使用者 2026-11-24「好」；LLM³ check_goal 的格式，但不透露 A；task_feedback_nr）。★ 新檔。
以下為 plan_formal_gg_v5.py 原說明：
plan_formal_gg_v5.py — 正式題目 k10_v5（270 題）的 G-G 規劃（SPEC_gg_pp_llm_v5.md §1；使用者 2026-11-24「先把ＧＧ跟ＰＰ跑完」）。★ 新檔。
＝plan_formal_gg_v3.py 複本（該檔不改），只改：(a) TASKS＝data/eval/llm_label_tasks_formal_k10_v5/tasks.json；
  (b) ORACLE＝llm_label/exec/grasp_oracle_gg_convex_tri_rel_top_seq_o4_dex_b.py（＝篩題 v5b，同規則）；(c) build_meta.script／spec 改為本檔／SPEC_gg_pp_llm_v5.md。
  prompt、範例、最多 6 輪、回饋、檢查器（plan_check_g17s_fast_round_official＋sp_names_formal_v2）、場景圖根目錄與 sha256 斷言全照 v3。
  (d) 範例檢查：正確計畫只要求通過符號層（新規則 oracle 下 pick(tuna_fish_can) 無 IK 解；prompt 照舊；使用者 2026-11-24 選 1），真 oracle 結果記 build_meta。
  必須經 run_with_move_group.sh 執行（LLM_LVSF 等與 move_group 參數；GRASP_LOG 為目錄）。
以下為 plan_formal_gg_v3.py 原說明：
plan_formal_gg_v3.py — 正式題目 v3（k20_v3：v2 中 1 題篩題判錯換成同格下一題）的 G-G 規劃（使用者 2026-11-19「好」）。★ 新檔。
抄自 plan_formal_gg_v2.py（不改），只改三處：(a) TASKS＝data/eval/llm_label_tasks_formal_k20_v3/tasks.json；
  (b) 加 --keys（逗號分隔 key 前綴；只跑對到的題，每個前綴須恰對到 1 題）；(c) build_meta.script 改為本檔。
  v3 與 v2 相同的 539 題沿用 llm_label_plan_formal_gg_v2 的結果，本檔只跑新題（輸出另開 root）。
以下為 plan_formal_gg_v2.py 原說明：
plan_formal_gg_v2.py — 正式題目 v2 的 G-G 規劃：場景圖文字改用 GT 場景圖 v2 方向（使用者 2026-11-17 確認）。
抄自 plan_formal_gg.py（2026-11-16 版；該檔不改），只改三處：
  (a) 題目＝data/eval/llm_label_tasks_formal_k20_v2/tasks.json（assemble_formal_v2.py）。
  (b) 題目與範例（stkb3_scene0021）的場景圖文字＝sp_names_formal_v2.sg_text_v2（讀 data/eval/llm_label_sg_gt_v2，斷言 sha256＝candidates_formal_v2 所記）。
  (c) 檢查器仍讀舊場景圖（nb/occb ← llm_label_sg_formal_world、stkb ← llm_label_sg_stkb_world；sha256 斷言＝舊 candidates 所記）；
      其節點與 on 與 v2 相同（candidates_formal_v2 已斷言），篩題也用舊場景圖。
  另加 --example-only：只做範例檢查（失敗計畫符號層被擋、正確計畫通過）後結束，不連 LLM 伺服器。
以下為 plan_formal_gg.py 原說明（題目檔、場景圖文字兩項以上面為準）：
plan_formal_gg.py — 正式題目 G-G 規劃（TASK_SPEC.md §15，使用者 2026-11-16 確認）。llm_label/plan_llava_sp_v3_lm.py 不改。
與 plan_llava_sp_v3_lm.py 相同：HEADER（header()）、範例場景與指令、迭代（最多 PL.MAX_ROUNDS=6 輪、trace 之前 5 筆＋最新 1 筆、
  回饋截至失敗步、可執行未達目標加 (Task: …)、達成目標即結束）、解碼（greedy、max_new 800、遠端伺服器）、chat 包裝、解析 G12.parse_lenient、
  CTX 檢查、prompt_tokens 斷言。函式直接 import 舊檔（V3），不複製。
不同：
  1. 場景圖 id：sp_names_formal（§12 #9）：指令提到的節點帶名稱，其他 obj1、obj2…；每題各自一份（帶名稱的節點依題而定）。
     範例（stkb3_scene0021「Put the wood block on the tuna fish can.」）帶名稱＝wood_block（A，name 型）、tuna_fish_can（B），其他用代號。
  2. 檢查器：official 鏈＝plan_check_g17s_fast_round_official＋llm_label/exec/grasp_oracle_formal.py（同篩題 screen_formal.py）。
     每題先 reset → home_check（篩題時全部通過；不通過 raise）；之後每輪 sp_names_formal.sp_check。
  3. 場景圖根目錄依組：nb/occb → llm_label_sg_formal_world，stkb → llm_label_sg_stkb_world；斷言 build_meta 與 candidates.json 記的 sha256。
  4. 題目：data/eval/llm_label_tasks_formal_k20/tasks.json；--cells、--per-cell（每格依 rank 取前 N 題）選題；預設全部 540 題。
  5. 輸出：每題一檔 data/eval/<out-root>/<scene>/<key 前 16 碼>.json（已存在 raise；--skip-done 跳過，接續用）。
     記第 1 輪完整 prompt（prompt_r1）；可執行輪記完整 check_o（含 trajectory，物理模擬讀最後一輪）。
前置：ROS_DOMAIN_ID 的 move_group 參數斷言（screen_formal.check_mg）；遠端 Qwen 伺服器經 llava_tunnel 通道 127.0.0.1:8765。
用法：plan_formal_gg.py --out-root llm_label_plan_formal_gg [--cells c1,c2 --per-cell 3] [--print-prompt] [--skip-done]
"""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time
from pathlib import Path

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "remote")); sys.path.insert(0, str(HERE))
import plan_llava_sp_v3_lm as V3              # noqa: E402  （HEADER、範例常數、trunc、trace_text、task_feedback、prompt_body）
import plan_check_g17s_fast_round_official as PC  # noqa: E402
import llava_client as LC                     # noqa: E402
import plan_llava as PL                       # noqa: E402
import plan_llava_g17 as G17                  # noqa: E402
import plan_llava_g12 as G12                  # noqa: E402
import sp_names as SN                         # noqa: E402
import sp_names_formal_v2 as SF2              # noqa: E402  （ids／named_nodes／sp_check 沿用 sp_names_formal；sg_text_v2 新）
import screen_formal as SCR                   # noqa: E402

TASKS = REPO / "data" / "eval" / "llm_label_tasks_formal_k10_v5" / "tasks.json"
CAND = REPO / "data" / "eval" / "llm_label_tasks_formal_cand" / "candidates.json"          # 舊場景圖 sha256（檢查器用）
CAND_V2 = REPO / "data" / "eval" / "llm_label_tasks_formal_cand_v2" / "candidates.json"    # v2 場景圖 sha256（文字用）
SG_V2 = REPO / "data" / "eval" / "llm_label_sg_gt_v2"


def load_sg_v2(sc, sha_v2):
    p = SG_V2 / sc / "scene_graph.json"
    if sha_v2 is not None and hashlib.sha256(p.read_bytes()).hexdigest() != sha_v2[sc]:
        raise RuntimeError(f"{sc}: v2 場景圖與出題時不同")
    return json.loads(p.read_text()), p
ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_gg_convex_tri_rel_top_seq_o4_dex_b.py"
SG_ROOT = SCR.SG_ROOT
SG_WRAP = {"nb": "llm_label/experiments/task_design_20261115/build_sg_formal.py",
           "occb": "llm_label/experiments/task_design_20261115/build_sg_formal.py", "stkb": None}
MODEL = "Qwen/Qwen2.5-14B-Instruct"
QUANT = "bnb 4bit nf4, compute fp16"
EX_SG = REPO / "data" / "eval" / "llm_label_sg_stkb_world" / V3.EX_SCENE / "scene_graph.json"


TASK_NR = "the instruction is not satisfied"


def task_feedback_nr(plan, ck, goals, idl, sg_on0):
    """＝plan_llava_sp_v3_lm.task_feedback，只把 (Task: <A> is not ontop_of <B>) 換成固定句 TASK_NR（不寫出任何 id）。"""
    if ck["check_o"]["fail_kind"] == "goal_not_reached":
        base = SN.o2n(ck["check_o"]["feedback"], idl)
        base = base[:base.index("(Task: ")]
    else:
        base = ", ".join(SN.o2n(V3._str_o(st), idl) + "(Success)" for st in SN.plan_to_o(plan, idl)[0])
    on = SN.final_on(SN.plan_to_o(plan, idl)[0], sg_on0)
    if all(g in on for g in goals):
        raise RuntimeError("可執行且目標全成立卻要求任務回饋")
    return base + f"(Task: {TASK_NR})"


def load_sg(t, home, sha):
    p = REPO / "data" / "eval" / SG_ROOT[t["group"]] / t["scene"] / "scene_graph.json"
    if hashlib.sha256(p.read_bytes()).hexdigest() != sha[t["scene"]]:
        raise RuntimeError(f"{t['scene']}: 場景圖與出題時不同")
    sg, s0 = PC.load(p, home)
    bm = sg["build_meta"]
    if sg["scene"] != t["scene"] or bm["script"] != "llm_label/build_sg_stkb_world.py" or bm.get("wrapper") != SG_WRAP[t["group"]]:
        raise RuntimeError(f"{t['scene']}: 場景圖來源不符")
    return sg, s0, p


def build_example(proc, home):
    """同 V3.build_example，id 改 sp_names_formal（帶名稱＝A、B）。"""
    sg, s0 = PC.load(EX_SG, home)
    idl = SF2.ids(sg, set(V3.EX_GOAL))
    if [idl[k] for k in V3.EX_GOAL] != ["wood_block", "tuna_fish_can"]:
        raise RuntimeError(f"範例場景名稱非預期：{idl}")
    nmz = lambda plan: [{k: (SN.o2n(v, idl) if k in ("target", "destination") and v != "table" else v) for k, v in st.items()} for st in plan]
    fail, good = nmz(G17.EX3_FAIL), nmz(G17.EX3_PLAN)

    def no_oracle(*a, **k):
        raise AssertionError("範例失敗計畫應在符號層被擋")
    cf = SF2.sp_check(fail, sg, s0, [V3.EX_GOAL], no_oracle, PC, idl)
    if cf["executable"] or "is ontop_of wood_block" not in cf["feedback"]:
        raise RuntimeError(f"範例失敗計畫回饋非預期：{cf}")
    # v5 改（使用者 2026-11-24 選 1）：新規則 oracle 下範例正確計畫第 1 步 pick(tuna_fish_can) 無 IK 解；prompt 照舊，
    # 啟動檢查改為「正確計畫通過符號層」：oracle 換成一律成功的替身（只驗前提與目標），真 oracle 結果只記錄不斷言。
    def sym_oracle(kind, *a, **k):
        z = [0.0] * 6
        if kind == "grasp":
            return dict(graspable=True, chosen=dict(grasp_point=0, prep=0, u=0, k=0, close_finger=0, q_grasp=z, q_end=z, traj=[]))
        if kind == "place":
            return dict(ok=True, new_moved=[0.0, 0.0, 0.0], q_end=z, traj=[])
        raise ValueError(kind)
    cg = SF2.sp_check(good, sg, s0, [V3.EX_GOAL], sym_oracle, PC, idl)
    if not (cg["executable"] and cg["correct"]):
        raise RuntimeError(f"範例正確計畫未通過符號層：{ {k: v for k, v in cg.items() if k != 'check_o'} }")
    proc.ask(cmd="reset")
    cg_real = SF2.sp_check(good, sg, s0, [V3.EX_GOAL], PC.Oracle(proc, V3.EX_SCENE, len(idl)), PC, idl)
    ex12, _, _ = G17.build_examples()
    reasoning = json.loads(ex12[0].split("\n")[4][len("Planner: "):])["reasoning"]
    planner = {"chain_of_thought": SN.o2n(G17.EX3_COT, idl), "reasoning": reasoning, "plan": good}
    sgv, _ = load_sg_v2(V3.EX_SCENE, None)
    if [n["name"] for n in sgv["nodes"]] != [n["name"] for n in sg["nodes"]] or sgv["on"] != sg["on"]:
        raise RuntimeError("範例場景 v2 與舊場景圖節點或 on 不同")
    ex = "\n".join([f"Instruction: {V3.EX_INSTR}", f"3D Scene Graph: {SF2.sg_text_v2(sgv, idl)}", "The trace is: ", f"Plan: {V3.trunc(cf['feedback'])}",
                    "Planner: " + json.dumps(planner), "Scene Graph Simulator: Plan Verified"])
    return ex, dict(example_ids=idl, example_correct_check_symbolic={k: v for k, v in cg.items() if k != "check_o"},
                    example_correct_check_real_oracle={k: v for k, v in cg_real.items() if k != "check_o"},
                    example_note="範例正確計畫只要求通過符號層；新規則 oracle 下不可行（記於 example_correct_check_real_oracle），prompt 照舊（使用者 2026-11-24 選 1）",
                    example_fail_feedback=cf["feedback"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--cells"); ap.add_argument("--per-cell", type=int)
    ap.add_argument("--print-prompt", action="store_true")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    ap.add_argument("--example-only", action="store_true")
    ap.add_argument("--keys")
    a = ap.parse_args()
    if a.example_only:
        SCR.check_mg()
        os.environ["ORACLE_PRELOAD"] = V3.EX_SCENE
        proc = PC.OracleProc(oracle_path=ORACLE)
        try:
            home = proc.ask(cmd="home")["q"]
            ex, ex_meta = build_example(proc, home)
            print("範例檢查通過\n" + ex, flush=True)
        finally:
            proc.close()
        return
    T = json.loads(TASKS.read_text())
    sha = json.loads(CAND.read_text())["build_meta"]["scene_graph_sha256"]
    sha_v2 = json.loads(CAND_V2.read_text())["build_meta"]["scene_graph_sha256"]
    tasks = T["tasks"]
    if a.cells:
        cs = a.cells.split(",")
        if set(cs) - {t["cell"] for t in tasks}:
            raise ValueError(f"不存在的格：{set(cs) - {t['cell'] for t in tasks}}")
        tasks = [t for t in tasks if t["cell"] in cs]
    if a.per_cell:
        tasks = [t for t in tasks if sorted(x["rank"] for x in tasks if x["cell"] == t["cell"]).index(t["rank"]) < a.per_cell]
    if a.keys:
        ks = a.keys.split(",")
        hit = {k: [t for t in tasks if t["key"].startswith(k)] for k in ks}
        if any(len(v) != 1 for v in hit.values()):
            raise ValueError(f"--keys 對到的題數不是 1：{ {k: len(v) for k, v in hit.items()} }")
        tasks = [v[0] for v in hit.values()]
    if any(t["scene"] == V3.EX_SCENE for t in tasks):
        raise ValueError("題目含範例場景")
    out_root = REPO / "data" / "eval" / a.out_root
    outp = lambda t: out_root / t["scene"] / f"{t['key'][:16]}.json"
    todo = [t for t in tasks if not (a.skip_done and outp(t).exists())]
    for t in todo:
        if outp(t).exists():
            raise FileExistsError(outp(t))
    print(f"選 {len(tasks)} 題，待跑 {len(todo)} 題", flush=True)
    pv = SCR.check_mg()
    hdr = V3.header()
    LC.URL = a.url
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    wrap = lambda body: tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)
    env = LC.info()
    if env["model"] != MODEL or env["quant"] != QUANT:
        raise RuntimeError(f"伺服器設定不符：{env}")
    os.environ["ORACLE_PRELOAD"] = ",".join(sorted({t["scene"] for t in todo} | {V3.EX_SCENE}))
    proc = PC.OracleProc(oracle_path=ORACLE)
    try:
        home = proc.ask(cmd="home")["q"]
        ex, ex_meta = build_example(proc, home)
        print("範例檢查通過", flush=True)
        if a.print_prompt:
            print("===== HEADER＋範例 =====\n" + hdr + "\n\nExample 1:\n" + ex + "\n===== 以上 =====", flush=True)
        for n_done, t in enumerate(todo):
            sc = t["scene"]
            sg, s0, sgp = load_sg(t, home, sha)
            idl = SF2.ids(sg, SF2.named_nodes(t))
            if SN.ids(sg)[t["a"]] != t["id_a"] or SN.ids(sg)[t["b"]] != t["id_b"]:
                raise RuntimeError(f"{sc}: 名稱與題目不符")
            sgv, sgvp = load_sg_v2(sc, sha_v2)
            if [n["name"] for n in sgv["nodes"]] != [n["name"] for n in sg["nodes"]] or sgv["on"] != sg["on"]:
                raise RuntimeError(f"{sc}: v2 與舊場景圖節點或 on 不同")
            sgt = SF2.sg_text_v2(sgv, idl)
            goals = [(t["a"], t["b"])]
            rs = proc.ask(cmd="reset"); hc = proc.ask(cmd="home_check", scene=sc)
            if not hc["valid"]:
                raise RuntimeError(f"{sc}: home_check 不通過（篩題時通過）")
            T0 = time.perf_counter(); fbs, rounds = [], []
            orc = PC.Oracle(proc, sc, len(idl)); prompt_r1 = None
            for r in range(PL.MAX_ROUNDS):
                body = V3.prompt_body(hdr, ex, t["instruction"], sgt, fbs)
                if r == 0:
                    prompt_r1 = body
                    if a.print_prompt:
                        print(f"===== {t['cell']}#{t['rank']} {sc} 第 1 輪題目段 =====\n" + body[len(hdr + "\n\nExample 1:\n" + ex):] + "\n===== 以上 =====", flush=True)
                text = wrap(body)
                Lt = len(tok(text, add_special_tokens=False)["input_ids"])
                if Lt + V3.MAX_NEW > PL.CTX_LIMIT:
                    raise ValueError(f"{sc} round {r + 1}: prompt {Lt} + {V3.MAX_NEW} > {PL.CTX_LIMIT}")
                Tg = time.perf_counter(); g = LC.generate(text, V3.MAX_NEW); t_gen = time.perf_counter() - Tg
                if g["prompt_tokens"] != Lt:
                    raise RuntimeError(f"遠端 prompt_tokens {g['prompt_tokens']} != 本機 {Lt}")
                raw, n_out = g["raw"], g["out_tokens"]
                plan, lenient_used = G12.parse_lenient(raw)
                Tc = time.perf_counter(); ck = SF2.sp_check(plan, sg, s0, goals, orc, PC, idl); t_check = time.perf_counter() - Tc
                co = ck["check_o"]
                rounds.append(dict(lenient_json_used=lenient_used, prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= V3.MAX_NEW,
                                   trace_in=fbs[:-1][-V3.TRACE_KEEP:] + fbs[-1:], raw=raw, plan=plan, executable=ck["executable"], correct=ck["correct"],
                                   feedback=ck["feedback"], unknown_names=ck["unknown_names"],
                                   check_o=co if co["feasible"] else G17.strip_traj(co), t_gen=t_gen, t_check=t_check))
                print(f"{sc} [{t['type']}] r{r + 1} tok={Lt} out={n_out} 可執行={ck['executable']} 正確={ck['correct']} "
                      f"plan={json.dumps(plan)} fb={ck['feedback']} (gen {t_gen:.1f}s check {t_check:.1f}s)", flush=True)
                if ck["correct"]:
                    break
                fbs.append(task_feedback_nr(plan, ck, goals, idl, s0[1]) if ck["executable"] else V3.trunc(ck["feedback"]))
                rounds[-1]["feedback_out"] = fbs[-1]
            last = rounds[-1]
            rec = dict({k: v for k, v in t.items() if k != "screen"}, ids=idl, named_nodes=sorted(SF2.named_nodes(t)), scene_graph_text=sgt,
                       goals=[list(x) for x in goals], reset=rs, home=hc,
                       executable=any(x["executable"] for x in rounds), correct=last["correct"], first_executable=rounds[0]["executable"],
                       first_correct=rounds[0]["correct"], n_rounds=len(rounds), final_plan=last["plan"], prompt_r1=prompt_r1, rounds=rounds,
                       oracle_llm=orc.log, t_total=time.perf_counter() - T0)
            outp(t).parent.mkdir(parents=True, exist_ok=True)
            outp(t).write_text(json.dumps(dict(task=rec, build_meta=dict(
                script="llm_label/experiments/task_design_20261115/plan_formal_gg_v5b.py", task_feedback="(Task: " + TASK_NR + ")", spec="llm_label/experiments/task_design_20261115/SPEC_gg_pp_llm_v5.md", built=datetime.datetime.now().isoformat(timespec="seconds"),
                args=vars(a), tasks_file=str(TASKS.relative_to(REPO)), tasks_built=T["build_meta"]["built"], model=MODEL, quant=QUANT, env=env,
                server_url=a.url, chat="tokenizer.apply_chat_template（模型內建）", decode=json.dumps(V3.GEN_KW), max_rounds=PL.MAX_ROUNDS,
                ctx_limit=PL.CTX_LIMIT, lenient_json=True, header=hdr, example=ex, **ex_meta,
                replan_input="同 plan_llava_sp_v3_lm.py（LLM³ trace 之前 5 筆＋最新 1 筆；回饋截至失敗步；可執行未達目標加 (Task: …)；達成目標即結束）",
                id_rule="sp_names_formal：B、描述錨點、type=name 時的 A 帶名稱；其他 obj1、obj2…（TASK_SPEC §12 #9）",
                checker="llm_label/plan_check_g17s_fast_round_official.py（經 sp_names_formal.sp_check）", oracle=str(ORACLE.relative_to(REPO)),
                move_group="llm_label/moveit/planning_camfix_nodup_validate_lvsf_totg_launch.py", move_group_params=pv,
                ros_domain_id=os.environ.get("ROS_DOMAIN_ID"), home_deg=home, scene_graph=str(sgp.relative_to(REPO)),
                scene_graph_meta=sg.get("build_meta"), scene_graph_text_source=str(sgvp.relative_to(REPO)),
                scene_graph_text_rule="sp_names_formal_v2.sg_text_v2（GT 場景圖 v2 方向，sg_dir_sv）",
                limits="疊得穩不穩不檢查（物理模擬另做）；正確性由檢查器自動判定")), indent=1, ensure_ascii=False))
            print(f"[{n_done + 1}/{len(todo)}] {t['cell']}#{t['rank']} {sc} [{t['type']}] → 可執行={rec['executable']} 正確={rec['correct']}；"
                  f"{len(rounds)} 輪；{rec['t_total']:.1f} s", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
