#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_g17.py — g17：T2「Put A on B」的 LLM 規劃（使用者 2026-11-08 確認 g17 規格；plan_llava_g12.py 不改）。

以 g12（plan_llava_g12：SayPlan 式 prompt、LLM³ trace 最多 5 筆、最多 6 輪、--lenient-json、greedy、8B LLaVA 4-bit）為底，prompt 改動：
  1. pick 定義：拿掉自動放下句 "If the gripper holds another object, it is first put on a free spot of the table."
     → "Only possible if the gripper holds nothing."（使用者定案第 5 點：照 PlanBench "only ... if my hand is empty"）
  2. place 定義：place(<object>, <destination>)，destination＝"table" 或物體 ID；加前置條件句（同 pick 寫法）。
  3. plan 欄格式：destination "table" | "O<id>"。
  4. 規則句：targets → targets and destinations。
  5. 指令：T2 句（t2_tasks_g17.py）。
  6. 場景圖加前後左右（定案第 13 點）：in_front_of / behind / left_of / right_of；前方＝世界 +x、右邊＝世界 −y；
     比兩物體 scene_graph centroid_m，差 < DIR_THR 0.03 m 不產生；HEADER Environment State 各加一行定義；
     2 個範例的 3D Scene Graph 也加（範例其他內容、environment_before/after 不變——environment 只記 ontop_of/under/inside_hand）。
  範例：沿用 g12 的 2 個拿取範例（定案第 3 點）；--example-t2 時加範例 3（T2：stkb3_scene0021 Put O0 on O1，A 壓在 B 下；
    試跑 2 次 LLM 不照 "O1 is ontop_of O0" 回饋後，使用者 2026-11-08 決定加；原 Put O2(hammer) on O0 因 hammer 不可夾不能用）。
檢查器：plan_check_g17（oracle exec/grasp_oracle_g17.py，FCL＋nodup move_group，ROS_DOMAIN_ID=59）。
每題另跑參考解（t2_tasks_g17 ref_plan）的檢查結果存在 ref_check（第二種分母用；不影響 LLM）。
輸出：data/eval/<out-root>/<scene>/plans.json（已存在則 raise）；通過的計畫附 trajectory（每步軌跡段，執行時照用）。
用法：ROS_DOMAIN_ID=59 llm_label/plan_llava_g17.py stkb3_scene0004 [更多場景] --out-root llm_label_plan_stkb_g17_8b --lenient-json [--show-prompt]
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g17 as PC                   # noqa: E402
import plan_llava as PL                       # noqa: E402
import plan_llava_g8 as G8                    # noqa: E402  (trace_text / TRACE_SIZE)
import plan_llava_g12 as G12                  # noqa: E402  (HEADER / build_examples / parse_lenient：g12 定義，不改)
import plan_llava_geo as PG                   # noqa: E402  (EX_UNDER / MAX_NEW)

MAX_NEW = PG.MAX_NEW
TASKS = REPO / "data" / "eval" / "llm_label_tasks_t2_g17" / "tasks.json"
DIR_THR = 0.03


def _rep(s, old, new):
    if s.count(old) != 1:
        raise RuntimeError(f"g12 HEADER 結構非預期：{old!r}")
    return s.replace(old, new)


H = G12.HEADER
H = _rep(H, " If the gripper holds another object, it is first put on a free spot of the table.", " Only possible if the gripper holds nothing.")
H = _rep(H, 'place(<object>, "table"): Put the grasped <object> on a free spot of the table.\n',
         'place(<object>, <destination>): Put the grasped <object> on <destination>, which is "table" (a free spot of the table) or an object ID. '
         'Only possible if no object is ontop_of <destination>. The motion planner must also find a collision-free placement; '
         'if another object is in the way, the simulator will report it.\n')
H = _rep(H, "inside_hand: Object is currently being grasped by the robot\n",
         "inside_hand: Object is currently being grasped by the robot\n"
         "in_front_of(<object>): Object is in front of <object>\n"
         "behind(<object>): Object is behind <object>\n"
         "left_of(<object>): Object is to the left of <object>\n"
         "right_of(<object>): Object is to the right of <object>\n")
H = _rep(H, '{"action": "place", "target": "O<id>", "destination": "table"}', '{"action": "place", "target": "O<id>", "destination": "table" | "O<id>"}')
H = _rep(H, "Only object IDs listed in the 3D Scene Graph will be used as targets.", "Only object IDs listed in the 3D Scene Graph will be used as targets and destinations.")
HEADER = H


def dir_states(sg, i):
    """前方＝世界 +x、右邊＝世界 −y（使用者 2026-11-08）；GT_RELATIONS_SPEC §3 的死區規則。"""
    ci = sg["nodes"][i]["centroid_m"]; out = []
    for j, n in enumerate(sg["nodes"]):
        if j == i:
            continue
        dx, dy = ci[0] - n["centroid_m"][0], ci[1] - n["centroid_m"][1]
        if dx > DIR_THR:
            out.append(f"in_front_of(O{j})")
        elif dx < -DIR_THR:
            out.append(f"behind(O{j})")
        if dy > DIR_THR:
            out.append(f"left_of(O{j})")
        elif dy < -DIR_THR:
            out.append(f"right_of(O{j})")
    return out


def sg_json(sg):
    N = len(sg["nodes"])
    nodes = [{"id": f"O{n['id']}", "name": PL.gt_noun(n["name"]),
              "state": [f"ontop_of(O{b})" for b in range(N) if sg["on"][n["id"]][b]]
                       + [f"under(O{z})" for z in range(N) if sg["on"][z][n["id"]]] + dir_states(sg, n["id"])} for n in sg["nodes"]]
    return json.dumps({"nodes": nodes}, separators=(", ", ": "))


def build_examples():
    ex12, ex_src, _ = G12.build_examples()
    sg, _ = PC.PC.load_sg(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json")
    old, new = f"3D Scene Graph: {G12.G7.sg_json(sg)}\n", f"3D Scene Graph: {sg_json(sg)}\n"
    ex = []
    for e in ex12:
        if e.count(old) != 1:
            raise ValueError("g12 範例場景圖不是恰好 1 次")
        ex.append(e.replace(old, new))
    return ex, ex_src, ex12


EX3_TASK = (0, 1)        # stkb3_scene0021：Put O0 (wood block) on O1 (tuna fish can)；使用者 2026-11-08 確認
EX3_FAIL = [{"action": "pick", "target": "O0"}, {"action": "place", "target": "O0", "destination": "O1"}, {"action": "done"}]
EX3_PLAN = [{"action": "pick", "target": "O1"}, {"action": "place", "target": "O1", "destination": "table"},
            {"action": "pick", "target": "O0"}, {"action": "place", "target": "O0", "destination": "O1"}, {"action": "done"}]
EX3_COT = "the feedback says O1 is ontop_of O0 -> pick O1 and place it on the table first -> then pick O0 and place it on O1 -> O0 is ontop_of O1 -> done"


def _example(instr, sg, trace_lines, planner):
    return "\n".join([f"Instruction: {instr}", f"3D Scene Graph: {sg_json(sg)}", "The trace is: "] + trace_lines
                     + ["Planner: " + json.dumps(planner), "Scene Graph Simulator: Plan Verified"])


def build_example3(ex):
    """範例 3（T2，A 壓在 B 下）：格式同範例 1；回饋句由 plan_check_g17 符號層產生（不呼叫 oracle）；正確計畫由呼叫端以真 oracle 驗證。"""
    sg, s0 = PC.load(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json", [0.0] * 6)
    d1 = json.loads(ex[0].split("\n")[4][len("Planner: "):])
    if _example(ex[0].split("\n")[0][len("Instruction: "):], sg, [ex[0].split("\n")[3]], d1) != ex[0]:
        raise RuntimeError("範例 1 無法用同一格式重建，範例 3 格式不可信")

    def no_oracle(*a, **k):
        raise AssertionError("範例 3 失敗計畫應在符號層被擋")
    fb = PC.check(EX3_FAIL, sg, s0, EX3_TASK, no_oracle)["feedback"]
    a, b = EX3_TASK; N = len(sg["nodes"])
    on0 = {(x, y) for x in range(N) for y in range(N) if sg["on"][x][y]}
    on1 = (on0 - {(1, 0)}) | {(0, 1)}
    instr = f"Put O{a} ({PL.gt_noun(sg['nodes'][a]['name'])}) on O{b} ({PL.gt_noun(sg['nodes'][b]['name'])}). The task is done when O{a} is ontop_of O{b}."
    planner = {"chain_of_thought": EX3_COT, "reasoning": d1["reasoning"], "plan": EX3_PLAN,
               "environment_before": G12.env(sg, on0, []), "environment_after": G12.env(sg, on1, [])}
    return _example(instr, sg, [f"Plan: {fb}"], planner)


def prompt_body(ex, task, sg, fbs):
    return (HEADER + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(ex))
            + f"\n\nNow solve the new task.\nInstruction: {task}\n3D Scene Graph: {sg_json(sg)}\nThe trace is: {G8.trace_text(fbs)}").rstrip("\n")


def strip_traj(ck):
    return {k: v for k, v in ck.items() if k != "trajectory"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--out-root", default="llm_label_plan_stkb_g17_8b")
    ap.add_argument("--lenient-json", action="store_true")
    ap.add_argument("--example-t2", action="store_true", help="加範例 3（T2：Put O0 on O1，stkb3_scene0021；使用者 2026-11-08）；開跑前以真 oracle 驗證正確計畫")
    a = ap.parse_args()
    out_root = REPO / "data" / "eval" / a.out_root
    T = json.loads(TASKS.read_text())
    for sc in a.scenes:
        if sc == PG.EX_UNDER:
            raise ValueError(f"{sc} 是範例場景，不可當測試題")
        if not any(t["scene"] == sc for t in T["tasks"]):
            raise ValueError(f"{sc} 沒有 T2 題目")
        if not a.show_prompt and (out_root / sc).exists():
            raise FileExistsError(f"{out_root / sc} 已存在，不覆蓋")
    tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
    wrap = lambda txt: PL.chat([("user", txt)])
    gen_kw = dict(max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0)
    ex, ex_src, ex12 = build_examples()
    if a.example_t2:
        ex = ex + [build_example3(ex)]
    if a.show_prompt:
        for sc in a.scenes:
            sg, _ = PC.PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            for t in [t for t in T["tasks"] if t["scene"] == sc][:1]:
                print(f"===== {sc} O{t['a']}→O{t['b']} 第一輪 prompt（chat 包裝後）=====\n{wrap(prompt_body(ex, t['instruction'], sg, []))}\n===== end =====")
        return
    proc = PC.OracleProc()
    try:
        home = proc.ask(cmd="home")["q"]
        ex3_check = None
        if a.example_t2:
            sgx, sx = PC.load(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json", home)
            ex3_check = strip_traj(PC.check(EX3_PLAN, sgx, sx, EX3_TASK, PC.Oracle(proc, PG.EX_UNDER, len(sgx["nodes"]))))
            if not ex3_check["feasible"]:
                raise RuntimeError(f"範例 3 正確計畫未通過 g17 檢查器：{ex3_check}")
            print("範例 3 正確計畫：g17 檢查器通過", flush=True)
        t0 = time.perf_counter()
        qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        model = LlavaNextForConditionalGeneration.from_pretrained(PL.MODEL, local_files_only=True, quantization_config=qc, device_map="cuda:0").eval()
        t_model_load = time.perf_counter() - t0
        for sc in a.scenes:
            sg, s0 = PC.load(PL.SG_ROOT / sc / "scene_graph.json", home)
            N = len(sg["nodes"]); recs = []
            for t in [t for t in T["tasks"] if t["scene"] == sc]:
                T0 = time.perf_counter(); goal = (t["a"], t["b"])
                Tr = time.perf_counter()
                ref = PC.check(t["ref_plan"], sg, s0, goal, PC.Oracle(proc, sc, N))
                t_ref = time.perf_counter() - Tr
                print(f"{sc} O{t['a']}→O{t['b']} 參考解 feasible={ref['feasible']} kind={ref['fail_kind']} fb={ref['feedback']} ({t_ref:.1f}s)", flush=True)
                fbs, rounds = [], []
                orc = PC.Oracle(proc, sc, N)
                for r in range(PL.MAX_ROUNDS):
                    inp = tok(wrap(prompt_body(ex, t["instruction"], sg, fbs)), return_tensors="pt", add_special_tokens=True).to("cuda:0")
                    Lt = int(inp["input_ids"].shape[1])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} task {goal} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                    Tg = time.perf_counter()
                    with torch.inference_mode():
                        g = model.generate(**inp, **gen_kw)
                    t_gen = time.perf_counter() - Tg
                    n_out = int(g.shape[1] - Lt)
                    raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip()
                    plan, lenient_used = G12.parse_lenient(raw) if a.lenient_json else (PL.parse(raw), False)
                    Tc = time.perf_counter()
                    ck = PC.check(plan, sg, s0, goal, orc)
                    t_check = time.perf_counter() - Tc
                    rounds.append(dict(lenient_json_used=lenient_used, prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= MAX_NEW,
                                       trace_in=list(fbs[-G8.TRACE_SIZE:]), raw=raw, plan=plan,
                                       check=ck if ck["feasible"] else strip_traj(ck), t_gen=t_gen, t_check=t_check))
                    print(f"{sc} O{t['a']}→O{t['b']} r{r + 1} tok={Lt} out={n_out} feasible={ck['feasible']} kind={ck['fail_kind']} "
                          f"plan={json.dumps(plan)} fb={ck['feedback']} (check {t_check:.1f}s)", flush=True)
                    if ck["feasible"]:
                        break
                    fbs.append(ck["feedback"])
                last = rounds[-1]["check"]
                recs.append(dict(t, result="規劃成功" if last["feasible"] else "規劃失敗（6 輪皆不可行）", final_plan=rounds[-1]["plan"],
                                 final_feedback=last["feedback"], first_feasible=rounds[0]["check"]["feasible"], feasible=last["feasible"],
                                 n_rounds=len(rounds), rounds=rounds, oracle_llm=orc.log, ref_check=strip_traj(ref), t_ref=t_ref,
                                 t_total=time.perf_counter() - T0))
                print(f"{sc} O{t['a']}→O{t['b']}：{recs[-1]['result']}；生成 {len(rounds)} 次；t_total {recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_g17.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                lenient_json=a.lenient_json, model=PL.MODEL, chat="plan_llava.chat（Llama-3）", quant="bnb 4bit nf4, compute fp16",
                decode=json.dumps(gen_kw), text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT, t_model_load=t_model_load,
                prompt_basis="g12（plan_llava_g12）＋6 處改動（見 docstring）", replan_input=f"每輪單一 user 訊息 + LLM³ trace（最多 {G8.TRACE_SIZE} 筆回饋）",
                header=HEADER, examples=ex, example_t2=a.example_t2, example3_check=ex3_check, examples_g12=ex12, examples_source=str(ex_src.relative_to(REPO)), dir_thr=DIR_THR,
                dir_convention="in_front_of: Δx>+thr；behind: Δx<−thr；left_of: Δy>+thr；right_of: Δy<−thr（世界座標、centroid_m）",
                scene_graph_text=sg_json(sg), tasks_file=str(TASKS.relative_to(REPO)), tasks_meta=T["build_meta"], home_deg=home,
                checker="llm_label/plan_check_g17.py", oracle="llm_label/exec/grasp_oracle_g17.py（grasp_g17；faithful_v2；FCL＋nodup，ROS_DOMAIN_ID=59）",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="疊得穩不穩不檢查；不在 Webots 執行（執行另用 live_demo_g17 照 trajectory）",
                transformers=__import__("transformers").__version__)), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
