#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_g8.py — g8：同 plan_llava_g7（under + 回饋無提示），唯一變因：重新規劃的輸入改 LLM³ 式 trace。

使用者 2026-10-28 確認（「先用 LLM³」「都照建議」）：
  g5–g7：多輪對話，每輪把 LLM 原文（assistant，含 chain_of_thought）+ 回饋（user）接在後面（plan_llava.py 2026-10-11 我設計的流程，RESULT 差異表 D2）。
  g8：每輪重新組成單一一則 user 訊息（照 LLM³，AssassinWS/LLM-TAMP planners/llm_tamp_planner.py _prepare_planning_prompt
      與 prompts/planners/from_scratch.txt）：
      ... 3D Scene Graph: {...}\nThe trace is: \nPlan: <第 1 輪回饋>\nPlan: <第 2 輪回饋>...
      無歷史時 "The trace is: \nNo previous plan"。trace 只放之前每輪的回饋句（我們的回饋本身就是「計畫逐動作 + 結果」），
      不放 LLM 的推理（LLM³ 的 Reason 行為註解掉）。最多 5 筆（LLM³ trace_size: 5；6 輪上限下不會截斷）。
      與 LLM³ 的差異：格式 / JSON / done 位置錯誤（LLM³ 為重問不留紀錄）也照樣以回饋句作一行 Plan 放入 trace，6 輪計數不變。
      訊息結尾的換行去掉（rstrip）。
  跟著變：HEADER 首行（Agent Role）後加 LLM³ 範本首句 "You will be given the trace of generated plans that lead to failure."；
    範例 1 改成「第 2 輪的樣子」：拿掉第一次 naive Planner 與 Feedback 行，改為 trace 一行 Plan: <原回饋句>，接 Planner 正解與 Plan Verified；
    範例 2 在場景圖後加 "The trace is: \nNo previous plan"。範例 1 第二次 Planner 的 chain_of_thought 不改。
  不變：基底 g7（under 狀態；plan_check_g6 回饋無提示）、輸出格式、模型/解碼/最多 6 輪、幾何檢查。
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_g8/<scene>/plans.json（--out-root 可改）
用法：ROS_DOMAIN_ID=58 llm_label/plan_llava_g8.py stkb3_scene0013 [--out-root llm_label_plan_stkb4_g8] [--show-prompt]
  --show-prompt 另可加 --show-trace "<回饋1>" "<回饋2>" … 印出帶 trace 的輸入（一致性檢查用）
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
import plan_check_g6 as PC                    # noqa: E402
import plan_llava as PL                       # noqa: E402  (chat / parse / gt_noun / 模型設定)
import plan_llava_geo as PG                   # noqa: E402  (TASK_TMPL / EX_UNDER / MAX_NEW)
import plan_llava_g7 as G7                    # noqa: E402  (HEADER / sg_json / build_examples：g7 定義，不改)

MAX_NEW = PG.MAX_NEW
TASK_TMPL = PG.TASK_TMPL
TRACE_SIZE = 5
ROLE_END = "that a robot arm with a two-finger gripper can follow to solve a given instruction.\n"
TRACE_SENT = "You will be given the trace of generated plans that lead to failure.\n"
if G7.HEADER.count(ROLE_END) != 1:
    raise RuntimeError("HEADER 找不到 Agent Role 句尾")
HEADER = G7.HEADER.replace(ROLE_END, ROLE_END[:-1] + " " + TRACE_SENT)


def trace_text(fbs):
    """LLM³ _prepare_planning_prompt：'\\n' + 每筆 'Plan: x\\n'；空 → '\\nNo previous plan'。"""
    t = "\n" + "".join(f"Plan: {f}\n" for f in fbs[-TRACE_SIZE:])
    return t if t != "\n" else t + "No previous plan"


def prompt_body(ex, task, sg, fbs):
    return (HEADER + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(ex))
            + f"\n\nNow solve the new task.\nInstruction: {task}\n3D Scene Graph: {G7.sg_json(sg)}\nThe trace is: {trace_text(fbs)}").rstrip("\n")


def build_examples():
    ex7, ex_src, fb6, _, sg_new = G7.build_examples()
    sgl = f"3D Scene Graph: {sg_new}\n"
    e1, e2 = ex7
    fb_line = f"Scene Graph Simulator (Feedback): {json.dumps(json.loads(fb6.split(': ', 1)[1]))}\n"
    i_sg, i_fb = e1.find(sgl), e1.find(fb_line)
    if e1.count(sgl) != 1 or e1.count(fb_line) != 1 or e1.count("\nPlanner: ") != 2:
        raise ValueError("範例 1 結構非預期")
    fb = json.loads(fb6.split(": ", 1)[1])
    new1 = e1[:i_sg + len(sgl)] + f"The trace is: {trace_text([fb])}".rstrip("\n") + "\n" + e1[i_fb + len(fb_line):]
    if e2.count(sgl) != 1:
        raise ValueError("範例 2 結構非預期")
    new2 = e2.replace(sgl, sgl + f"The trace is: {trace_text([])}\n")
    if new1.count("\nPlanner: ") != 1 or "Scene Graph Simulator (Feedback)" in new1 or new1.count("Plan: pick(O0)(Failed") != 1:
        raise ValueError(f"範例 1 改寫核對失敗：{new1}")
    return [new1, new2], ex_src, ex7


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--show-trace", nargs="*", default=[])
    ap.add_argument("--out-root", default="llm_label_plan_stkb3_g8")
    a = ap.parse_args()
    out_root = REPO / "data" / "eval" / a.out_root
    for sc in a.scenes:
        if sc == PG.EX_UNDER:
            raise ValueError(f"{sc} 是範例場景，不可當測試題")
        if not (PL.SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(PL.SG_ROOT / sc / "scene_graph.json")
        if not a.show_prompt and (out_root / sc).exists():
            raise FileExistsError(f"{out_root / sc} 已存在，不覆蓋")
    ex, ex_src, ex7 = build_examples()
    print(f"範例讀自 {ex_src.relative_to(REPO)}（經 g6/g7 替換後改寫為 trace 格式）", flush=True)
    if a.show_prompt:
        for sc in a.scenes:
            sg, _ = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            for n in sg["nodes"]:
                task = TASK_TMPL.format(i=n["id"], noun=PL.gt_noun(n["name"]))
                print(f"===== {sc} O{n['id']} prompt（trace {len(a.show_trace)} 筆，chat 包裝後）=====\n"
                      f"{PL.chat([('user', prompt_body(ex, task, sg, a.show_trace))])}\n===== end =====", flush=True)
        return
    proc = PC.OracleProc()
    try:
        t0 = time.perf_counter()
        hp = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True)
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        model = LlavaNextForConditionalGeneration.from_pretrained(
            PL.MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
        tok = hp.tokenizer
        t_model_load = time.perf_counter() - t0
        for sc in a.scenes:
            sg, s0 = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            recs = []
            for n in sg["nodes"]:
                t = n["id"]; T0 = time.perf_counter()
                task = TASK_TMPL.format(i=t, noun=PL.gt_noun(n["name"]))
                fbs, rounds = [], []
                orc = PC.Oracle(proc, sc)
                for r in range(PL.MAX_ROUNDS):
                    inp = tok(PL.chat([("user", prompt_body(ex, task, sg, fbs))]), return_tensors="pt").to("cuda:0")
                    Lt = int(inp["input_ids"].shape[1])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} O{t} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                    Tg = time.perf_counter()
                    with torch.inference_mode():
                        g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
                    t_gen = time.perf_counter() - Tg
                    n_out = int(g.shape[1] - Lt)
                    raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip()
                    plan = PL.parse(raw)
                    Tc = time.perf_counter()
                    ck = PC.check(plan, sg, s0, t, orc)
                    t_check = time.perf_counter() - Tc
                    rounds.append(dict(prompt_tokens=Lt, out_tokens=n_out, trace_in=list(fbs[-TRACE_SIZE:]), raw=raw, plan=plan,
                                       check=ck, t_gen=t_gen, t_check=t_check))
                    print(f"{sc} O{t} r{r + 1} tok={Lt} out={n_out} feasible={ck['feasible']} kind={ck['fail_kind']} "
                          f"plan={json.dumps(plan)} fb={ck['feedback']}", flush=True)
                    if ck["feasible"] or ck["infeasible_declared"]:
                        break
                    fbs.append(ck["feedback"])
                last = rounds[-1]["check"]
                result = "規劃成功" if last["feasible"] else ("LLM 回答無法完成" if last["infeasible_declared"] else "規劃失敗（6 輪皆不可行）")
                recs.append(dict(target=t, gt_name=n["name"], task=task, result=result, final_plan=rounds[-1]["plan"],
                                 final_feedback=last["feedback"], first_feasible=rounds[0]["check"]["feasible"],
                                 feasible=last["feasible"], infeasible_declared=last["infeasible_declared"],
                                 n_rounds=len(rounds), rounds=rounds, oracle_llm=orc.log, n_checks_llm=orc.n_checks(),
                                 t_total=time.perf_counter() - T0))
                print(f"{sc} O{t}：{result}；生成 {len(rounds)} 次；t_total {recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_g8.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
                prompt_basis="g7（plan_llava_g7, commit 99a9c5a）；唯一變因：重新規劃輸入改 LLM³ 式 trace（每輪單一 user 訊息，trace 只放回饋句，不放 LLM 推理）",
                replan_input=f"single user message per round; 'The trace is: ' + last {TRACE_SIZE} feedback strings as 'Plan: ...' lines (LLM³ _prepare_planning_prompt)",
                header=HEADER, task_template=TASK_TMPL, examples=ex, examples_g7=ex7, examples_source=str(ex_src.relative_to(REPO)),
                scene_graph_text=G7.sg_json(sg), checker="llm_label/plan_check_g6.py",
                oracle="llm_label/exec/grasp_oracle_llm3.py（grasp_llm3：⓪ 太寬/可夾高度 → ① IK → ② 終點碰撞 → ③ RRTConnect 10 s×10 + 笛卡兒）",
                t_model_load=t_model_load, timing="time.perf_counter 秒；t_check 含 oracle/MoveIt；oracle 紀錄另含 t_plan_joint / t_cartesian",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="place 後物體自 MoveIt 場景移除；每次 pick 的 RRT 從 HOME 起；不在 Webots 執行",
                transformers=__import__("transformers").__version__)), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
