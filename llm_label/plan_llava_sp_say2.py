#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_sp_say2.py — 同 plan_llava_sp_say.py，唯一差別：輸出解析照 SayPlan 字面（使用者 2026-11-11「照論文做」；plan_llava_sp_say.py 不改）。
依據：附錄 A「the LLM is prompted to output a JSON object」、附錄 J「Ensure the response can be parsed by Python json.loads」；原文無截斷／停止字串／取第一段。
改動：plan = json.loads(整段回答) 的 "plan" 欄（整段不是單一 JSON 物件 → 無效輸出，plan=None，回饋沿用檢查器格式錯誤句）。
  原 G12.parse_lenient（找第一個 "{"、去多餘逗號）不再使用。原文未規定無效輸出的回饋內容，沿用本專案檢查器句子。
以下為 plan_llava_sp_say.py 原說明：
plan_llava_sp_say.py — 同 plan_llava_sp_v2.py，唯一差別：迭代規劃的回饋改照 SayPlan 原文（使用者 2026-11-11「改」；plan_llava_sp_v2.py 不改）。
依據 SayPlan：Algorithm 1 第 8–12 行（feedback ← verify_plan(...) 每輪覆蓋；plan ← LLM(P, G', I, feedback)）、附錄 A（重新規劃時只更新 Feedback 欄位）、
  附錄 J（prompt 末為 Instruction / 3D Scene Graph / Memory / Feedback 欄位；Memory 為語意搜尋用，此處無搜尋階段故不放）、
  附錄 L（範例：Planner 計畫 → Scene Graph Simulator (Feedback): "…" → Planner 新計畫 → Scene Graph Simulator: Plan Verified）、
  §3.3（回饋為一句話，例 "cannot pick banana"）。
改動：
  1. 每輪新開；題目段 = "Instruction: …\n3D Scene Graph: …\nFeedback: <最新一筆回饋>"（第 1 輪 Feedback 為空字串）；不放 LLM³ trace、不放上一輪計畫、
     不放不可重複句（SayPlan 無）。原文對「是否放上一輪輸出、回饋是否累加」寫法不一致，此處取 Algorithm 1／附錄 A 字面：只放最新一筆。
  2. 回饋一句話：檢查器回饋中第一個失敗步驟 → "cannot <動作> because <原因>"（無原因 → "cannot <動作>"）；格式錯誤（無失敗步驟）原句保留。
  3. 範例改 SayPlan 附錄 L 格式：Instruction / 3D Scene Graph / Feedback: (空) / Planner: 失敗計畫 / Scene Graph Simulator (Feedback): "<一句話>" /
     Planner: 正確計畫 / Scene Graph Simulator: Plan Verified。失敗計畫 chain_of_thought／reasoning 用原範例 2 句型（"the task is to … -> … -> done"／
     "I will generate a task plan using the scene graph"）；正確計畫同 v2。
  4. HEADER 拿掉 "You will be given the trace of generated plans that lead to failure."（SayPlan 附錄 J Agent Role 無此句；斷言恰 1 次）。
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
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "remote"))
import plan_llava as PL                       # noqa: E402
PL.SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_stkb_world"
import plan_check_g17s as PC                  # noqa: E402  (import 即替換 place_feedback)
import plan_llava_g17 as G17                  # noqa: E402
import plan_llava_g8 as G8                    # noqa: E402
import plan_llava_g12 as G12                  # noqa: E402
import plan_llava_geo as PG                   # noqa: E402
import plan_llava_g17s_noenv_retry as NR      # noqa: E402  (strip_env_header / NODUP_LINE / PILOT3)
import sp_names as SN                         # noqa: E402

MAX_NEW = G17.MAX_NEW
TRACE_SENT = " You will be given the trace of generated plans that lead to failure."
FAIL_RE = re.compile(r"([a-z]+\([^()]*\))\(Failed(?: because ([^()]*))?\)")


def parse_strict(raw):
    """SayPlan 附錄 J：整段回答以 json.loads 解析；不是單一 JSON 物件或無 plan → None。"""
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return d.get("plan") if isinstance(d, dict) else None


def one_line(fb):
    """檢查器回饋（已換名稱）→ SayPlan 式一句話。"""
    m = FAIL_RE.search(fb)
    if m is None:
        if "(Failed" in fb:
            raise RuntimeError(f"無法解析失敗步驟：{fb!r}")
        return fb                                   # 格式錯誤：原句
    return f"cannot {m.group(1)} because {m.group(2)}" if m.group(2) else f"cannot {m.group(1)}"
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
    d2 = json.loads(ex12[1].split("\n")[4][len("Planner: "):])
    p_fail = {"chain_of_thought": f"the task is to put {idl[EX_GOAL[0]]} on {idl[EX_GOAL[1]]} -> pick {idl[EX_GOAL[0]]} and place it on "
                                  f"{idl[EX_GOAL[1]]} -> {idl[EX_GOAL[0]]} is ontop_of {idl[EX_GOAL[1]]} -> done",
              "reasoning": d2["reasoning"], "plan": fail}
    ex = "\n".join([f"Instruction: {EX_INSTR}", f"3D Scene Graph: {SN.sg_text(sg)}", "Feedback: ", "Planner: " + json.dumps(p_fail),
                    f"Scene Graph Simulator (Feedback): \"{one_line(cf['feedback'])}\"",
                    "Planner: " + json.dumps(planner), "Scene Graph Simulator: Plan Verified"])
    return ex, dict(example_correct_check={k: v for k, v in cg.items() if k != "check_o"}, example_fail_feedback=cf["feedback"])


def prompt_body(hdr, ex, instr, sgt, fbs):
    return hdr + "\n\nExample 1:\n" + ex + f"\n\nInstruction: {instr}\n3D Scene Graph: {sgt}\nFeedback: {fbs[-1] if fbs else ''}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--types", nargs="+")
    ap.add_argument("--per-type", type=int, help="每類只取前 N 題（試跑）")
    ap.add_argument("--scenes", nargs="+")
    ap.add_argument("--skip-done", action="store_true")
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
    if a.scenes:
        recs_in = [t for t in recs_in if t["scene"] in set(a.scenes)]
    by_scene = OrderedDict()
    for t in recs_in:
        if t["scene"] == EX_SCENE:
            raise ValueError(f"{t['scene']} 是範例場景")
        by_scene.setdefault(t["scene"], []).append(t)
    out_root = REPO / "data" / "eval" / a.out_root
    hdr = header()
    if hdr.count(TRACE_SENT) != 1:
        raise RuntimeError("HEADER trace 句不是恰 1 次")
    hdr = hdr.replace(TRACE_SENT, "")
    tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
    qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = LlavaNextForConditionalGeneration.from_pretrained(PL.MODEL, local_files_only=True, quantization_config=qc, device_map="cuda:0").eval()
    import transformers, bitsandbytes  # noqa: E401
    env = dict(torch=torch.__version__, transformers=transformers.__version__, bitsandbytes=bitsandbytes.__version__, gpu=torch.cuda.get_device_name(0))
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
                for r in range(PL.MAX_ROUNDS):
                    text = PL.chat([("user", prompt_body(hdr, ex, t["instruction"], sgt, fbs))])
                    inp = tok(text, return_tensors="pt", add_special_tokens=True).to("cuda:0")
                    Lt = int(inp["input_ids"].shape[1])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} {t['instruction']} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                    Tg = time.perf_counter()
                    with torch.inference_mode():
                        g = model.generate(**inp, **GEN_KW)
                    t_gen = time.perf_counter() - Tg
                    raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip(); n_out = int(g.shape[1] - Lt)
                    plan, lenient_used = parse_strict(raw), False
                    Tc = time.perf_counter(); ck = SN.sp_check(plan, sg, s0, goals, orc, PC); t_check = time.perf_counter() - Tc
                    co = ck["check_o"]
                    rounds.append(dict(lenient_json_used=lenient_used, prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= MAX_NEW,
                                       feedback_in=fbs[-1] if fbs else "", raw=raw, plan=plan, executable=ck["executable"], correct=ck["correct"],
                                       feedback=ck["feedback"], unknown_names=ck["unknown_names"],
                                       check_o=co if co["feasible"] else G17.strip_traj(co), t_gen=t_gen, t_check=t_check))
                    print(f"{sc} [{t.get('type')}] r{r + 1} tok={Lt} out={n_out} 可執行={ck['executable']} 正確={ck['correct']} "
                          f"plan={json.dumps(plan)} fb={ck['feedback']} (gen {t_gen:.1f}s check {t_check:.1f}s)", flush=True)
                    if ck["executable"]:
                        break
                    fbs.append(one_line(ck["feedback"]))
                last = rounds[-1]
                recs.append(dict(t, goals=[list(g) for g in goals], executable=last["executable"], correct=last["correct"],
                                 first_executable=rounds[0]["executable"], first_correct=rounds[0]["correct"], n_rounds=len(rounds),
                                 final_plan=last["plan"], rounds=rounds, oracle_llm=orc.log, t_total=time.perf_counter() - T0))
                print(f"{sc} [{t.get('type')}] {t['instruction']} → 可執行={last['executable']} 正確={last['correct']}；生成 {len(rounds)} 次；"
                      f"{recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_sp_say2.py", built=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a),
                model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", env=env, chat="plan_llava.chat（Llama-3）", decode=json.dumps(GEN_KW),
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT, lenient_json=False, parse="json.loads(整段回答)（SayPlan 附錄 J）", header=hdr, example=ex, **ex_meta,
                replan_input="每輪新開；Feedback 欄位只放最新一筆一句話回饋（SayPlan Algorithm 1／附錄 A）；無上一輪計畫、無不可重複句；可執行即結束",
                scene_graph_text=sgt, ids=idl, tasks_file=a.tasks, tasks_meta=T["build_meta"], home_deg=home,
                checker="llm_label/plan_check_g17s.py（經 sp_names.sp_check：名稱↔O<k>、無目標回饋）",
                oracle=str(PC.ORACLE.relative_to(REPO)) + "（FCL＋nodup，ROS_DOMAIN_ID=59）",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="疊得穩不穩不檢查；不在 Webots 執行；正確性由檢查器自動判定（SayPlan 為人判定）")), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
