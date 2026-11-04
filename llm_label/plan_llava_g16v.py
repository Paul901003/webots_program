#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_g16v.py — g16v：照 VeriGraph（Ekpo et al., ICRA 2026）程式庫的迭代規劃寫法改寫規劃層（使用者 2026-11-04 確認）。

依據（已讀原文）：verigraph/prompts/planning/iterative_plan_prompt_v3.txt（prompt 章節與措辭）、
  verigraph/scripts/eval_iterative_planning.py（迴圈：多輪對話累加；每輪回饋 JSON；連續違規 error_threshold=5 停；<PLAN_COMPLETED> 停）、
  config.yaml（num_steps_per_call=3、error_threshold=5）。zero-shot，不給範例（同 VeriGraph）。
與 VeriGraph 不同（使用者 2026-11-04 確認）：
  動作 pick(obj) / place(obj, dest)（dest＝table 或物體），而非 move(obj, from, to)（任務目標是「拿在手上」）；
  pick 另經 MoveIt 抓取檢查（grasp_oracle_g12，同 g12）；place 到物體只做符號檢查（限制，見 plan_check_g16v）；
  目標寫成關係 (O_x, inside_hand)；總 LLM 呼叫上限 MAX_CALLS=20（VeriGraph 無）；prompt 超過 CTX_LIMIT → 記 ctx_exceeded 並判失敗（不截斷）。
  場景圖為關係三元組（on / inside_hand；無 under）。
成功＝迴圈結束時目前狀態目標在手上（同 VeriGraph 迴圈後比對目標圖）。
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_g16v/<scene>/plans.json（--out-root 可改）
用法：ROS_DOMAIN_ID=58 llm_label/plan_llava_g16v.py stkb3_scene0004 [--model ...] [--out-root ...] [--show-prompt]
"""
import argparse
import datetime
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoProcessor, AutoTokenizer, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g11 as PC                   # noqa: E402  (OracleProc / load_sg)
import plan_check_g16v as CK                  # noqa: E402
import plan_llava as PL                       # noqa: E402  (MODEL / chat / gt_noun / SG_ROOT / CTX_LIMIT)

ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_g12.py"
TASK_TMPL = "Pick up O{i} ({noun}). The task is done when O{i} is held in the gripper."
NUM_STEPS, ERROR_THRESHOLD, MAX_CALLS, MAX_NEW = 3, 5, 20, 800
STOP = "<PLAN_COMPLETED>"
ACT_RE = re.compile(r"<begin_action_sequence>(.*?)<end_action_sequence>", re.S)
CMD_RE = re.compile(r"\w+\([^)]*\)")

PROMPT = """Given the initial scene graph and the goal relations of a tabletop scene, generate a sequence of actions for a robot arm with a two-finger gripper to change the initial scene so that the goal relations hold. Actions are defined by specific preconditions and result in changes adhering to defined postconditions.

If a precondition is not met, choose an action that will lead to the precondition being met. After the precondition is met, you can then predict the action that depended on that precondition.

### Scene Graph Representation
The scene graph is represented as nodes and relations
- Nodes: objects in the scene, written as <id>: <name>
- Relations: relationships represented as tuples
  - (obj, on, sup): 'obj' is located on 'sup', where 'sup' is another object or the table
  - (obj, inside_hand): 'obj' is currently being grasped by the robot

### Actions
pick(obj):
Grasp the object 'obj' and lift it. This action modifies the graph by deleting the existing relation (obj, on, X) and creating the relation (obj, inside_hand).
- Preconditions:
  1. 'obj' must not be supporting other objects. That is there does not exist a relation like (some_other_obj, on, obj) in the current working graph. It is not possible to pick objects together.
  2. If 'obj' is currently supporting one or more objects, that is there exist one or more relations like (other_obj, on, obj), then those objects must be moved first.
  3. The motion planner must find a collision-free grasp for 'obj'; if it cannot, the simulator reports the reason.
  4. If the gripper is holding another object, that object is first put on a free spot of the table (its relation becomes (held_obj, on, table)).
- Postconditions:
  1. 'obj' is grasped. That is there is now a relation (obj, inside_hand)
  2. 'obj' is no longer on X

place(obj, dest):
Put the grasped object 'obj' on 'dest', where 'dest' is the table or another object. Placing on the table uses a free spot of the table.
- Preconditions:
  1. 'obj' must be grasped, that is (obj, inside_hand) is in the current working graph.
  2. If 'dest' is an object, 'dest' must not be 'obj' and must not be supporting other objects.
- Postconditions:
  1. 'obj' is on 'dest'. That is there is now a relation (obj, on, dest)
  2. 'obj' is no longer inside_hand

### Your Task
Given the provided initial graph and goal relations, determine the sequence of actions needed to make the goal relations hold. Note the importance of the order of actions. You will work with a graph simulator that executes your action sequences and provides feedback to help you correct yourself or continue with the next set of actions depending on the feedback. At each iteration you should provide at most <NUM_STEPS_HERE> actions. The simulator will run your actions and let you know if they succeeded along with the current scene graph. The current scene graph starts at the initial scene graph and changes as actions are executed on the scene to reflect the new object relations.

If any of the actions failed, the feedback will contain the action that failed and the failure reason. The failure reason is given as an enum which is explained in the "Failure Codes" section. In this case, carefully review the current graph and the goal relations and make corrections to your output. If you output more than one step, those that can be executed will be executed. Execution stops on the first error. If the actions were successfully executed then you can output at most <NUM_STEPS_HERE> more steps. We'll continue this iteration until you complete the task in which case your next response would be an empty list of actions (i.e nothing between <begin_action_sequence> and <end_action_sequence>) and the stop token (defined in the Stop Token section) following. After you output the stop token the simulator will compare the current graph to the goal relations to see if they hold.

Note that you do not always have to output <NUM_STEPS_HERE> actions. If the task can be completed in fewer steps, then output only the required steps. If the task is complete then your next response should have the stop token immediately following the empty set of actions.

If the simulator gives you a negative feedback, carefully examine the initial scene graph, goal relations and current graph relations again to figure out what you did wrong. Output your evaluation in the scratch pad section (specified in the Output Format section) and then provide the next set of actions. If you noticed that an action that was previously executed was not a good decision, you can output another action to reverse that step. Remember to always keep an eye on the goal relations since that's what we want the current graph to get to.

### Simulator Feedback:
The simulator feedback is a json object with properties described below
"goal_graph_relations": this is the goal relations that you want to hold. It's given here for a reminder.
"current_graph_relations": an array of the current state of the relations in the working graph (current scene graph)
"last_provided_steps": an array of the last action sequence you provided
"failed_at_step": None if all your previous action sequence was executed successfully, otherwise the step that failed and stopped execution.
"failure_reason": the reason the step failed (one or more failure codes separated by ';'),
"executed_so_far": all the actions that have been successfully executed so far

### Failure Codes
STILL_HAS_CHILDREN: you tried to pick an object that is still supporting other objects
NOT_HOLDING: you tried to place an object that is not inside_hand
DEST_HAS_CHILDREN: you tried to place an object on another object that is still supporting other objects
INVALID_DEST: you tried to place an object on itself
UNKNOWN_OBJECT: you referred to an object id that does not exist in the scene graph
UNSUPPORTED_ACTION: you used an action other than pick and place
INVALID_NUMBER_OF_ARGUMENTS: the action has the wrong number of arguments or wrong format
NO_FREE_SPOT: there is no free spot on the table to put the object
GRASP_NO_IK: no IK solution exists for the grasping pose
GRASP_IN_COLLISION(objects): the grasping pose is in collision with the listed objects
GRASP_NO_PATH: no collision-free trajectory is found for the grasp
TOO_WIDE: the object is wider than the gripper opening
NO_GRASP_HEIGHT_TABLE: no grasp height keeps the fingers above the table
NO_GRASP_HEIGHT_SUPPORT: no grasp height keeps the fingers above the supporting object
GRASP_FAILED: the grasp failed for another reason

### Stop Token
<PLAN_COMPLETED>

### Scene Graphs:
<GRAPHS_HERE>

### Output Format:
Your output format should look like the content between the ----. It's important to wrap the action sequence between <begin_action_sequence> and <end_action_sequence> because I'll be using a regular expression to extract the action sequence. Do not number actions and use lower case for actions and parameters.

If no more actions are needed, still include <begin_action_sequence> and <end_action_sequence> in your response but there should be nothing in between them.

Add the stop token (defined in the Stop Token section) after <end_action_sequence> when you believe the task is complete.

-----
<begin_scratch_pad>
Differences: Outline the difference in object relations between goal_graph_relations and current_graph_relations from the simulator feedback. Explain what actions to take to fix the disparity

Other notes:
Your analysis, explanations etc. go here
<end_scratch_pad>

Next Action Sequence:
<begin_action_sequence>
pick(o_a)
place(o_a, table)
place(o_b, o_c)
<end_action_sequence>
[Stop token goes here if you're done, else leave empty]
----

### Important Considerations:
1. If a precondition is not met, identify and execute actions that will satisfy this precondition.
2. An object cannot be picked if another object is on it. If necessary, move the top object to another location first.
3. After moving objects, ensure the goal relations hold.
4. Consider the order of actions carefully. Even though you have the right actions, if you send them in the wrong order with respect to pre and post conditions then the plan will not work.
5. At every interval, compare the current graph relations to the goal relations and note the differences in the scratch pad section. Knowing the relations that are different will help you know what actions to propose next."""


def graphs_text(sg, st, task, target):
    nodes = "\n".join(f"O{n['id']}: {PL.gt_noun(n['name'])}" for n in sg["nodes"])
    return (f"Instruction: {task}\n\nInitial Graph\nNodes:\n{nodes}\nRelations:\n" + "\n".join(st.relations())
            + f"\n\nGoal Relations\n(O{target}, inside_hand)")


def parse(raw):
    """VeriGraph get_action_sequence 寫法：取 <begin_action_sequence>…<end_action_sequence> 間的指令；是否有 stop token。"""
    m = ACT_RE.search(raw)
    steps = CMD_RE.findall(m.group(1).lower()) if m else None
    return steps, STOP in raw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--out-root", default="llm_label_plan_stkb3_g16v")
    ap.add_argument("--model", default=PL.MODEL)
    ap.add_argument("--show-prompt", action="store_true")
    a = ap.parse_args()
    llava = a.model == PL.MODEL
    out_root = REPO / "data" / "eval" / a.out_root
    for sc in a.scenes:
        if not (PL.SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(PL.SG_ROOT / sc / "scene_graph.json")
        if not a.show_prompt and (out_root / sc).exists():
            raise FileExistsError(f"{out_root / sc} 已存在，不覆蓋")
    if llava:
        tok = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True).tokenizer
        wrap = lambda msgs: PL.chat([(m["role"], m["content"]) for m in msgs])
    else:
        tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
        wrap = lambda msgs: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    base = PROMPT.replace("<NUM_STEPS_HERE>", str(NUM_STEPS))
    if a.show_prompt:
        for sc in a.scenes:
            sg, _ = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            for n in sg["nodes"]:
                task = TASK_TMPL.format(i=n["id"], noun=PL.gt_noun(n["name"]))
                p = base.replace("<GRAPHS_HERE>", graphs_text(sg, CK.State(sg), task, n["id"]))
                print(f"===== {sc} O{n['id']} 第一輪 prompt（chat 包裝後）=====\n{wrap([{'role': 'user', 'content': p}])}\n===== end =====", flush=True)
        return
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    gen_kw = dict(max_new_tokens=MAX_NEW, do_sample=False, repetition_penalty=1.0)
    proc = PC.OracleProc(ORACLE)
    try:
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        t0 = time.perf_counter()
        if llava:
            model = LlavaNextForConditionalGeneration.from_pretrained(PL.MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(a.model, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
        t_load = time.perf_counter() - t0
        for sc in a.scenes:
            sg, _ = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            recs = []
            for n in sg["nodes"]:
                t = n["id"]; T0 = time.perf_counter()
                task = TASK_TMPL.format(i=t, noun=PL.gt_noun(n["name"]))
                ck = CK.Checker(proc, sc, sg)
                msgs = [{"role": "user", "content": base.replace("<GRAPHS_HERE>", graphs_text(sg, ck.st, task, t))}]
                calls, error_count, executed, stop_reason = [], 0, [], None
                while True:
                    inp = tok(wrap(msgs), return_tensors="pt", add_special_tokens=llava).to("cuda:0")
                    Lt = int(inp["input_ids"].shape[1])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        stop_reason = "ctx_exceeded"; break
                    Tg = time.perf_counter()
                    with torch.inference_mode():
                        g = model.generate(**inp, **gen_kw)
                    t_gen = time.perf_counter() - Tg
                    raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip()
                    steps, end = parse(raw)
                    if steps is None:
                        new, failed, why = [], None, "INVALID_NUMBER_OF_ARGUMENTS"
                    else:
                        new, failed, why = ck.execute(steps)
                    executed += new
                    error_count = error_count + 1 if why else 0
                    calls.append(dict(prompt_tokens=Lt, out_tokens=int(g.shape[1] - Lt), raw=raw, steps=steps, end=end,
                                      newly_executed=new, failed_at_step=failed, failure_reason=why, error_count=error_count,
                                      relations_after=ck.st.relations(), t_gen=t_gen))
                    print(f"{sc} O{t} call{len(calls)} tok={Lt} steps={steps} end={end} new={new} fail={failed} why={why} err={error_count}", flush=True)
                    if end:
                        stop_reason = "stop_token"; break
                    if error_count >= ERROR_THRESHOLD:
                        stop_reason = "error_threshold"; break
                    if len(calls) >= MAX_CALLS:
                        stop_reason = "max_calls"; break
                    fb = {"goal_graph_relations": [f"(O{t}, inside_hand)"], "current_graph_relations": ck.st.relations(),
                          "last_provided_steps": steps, "failed_at_step": failed, "failure_reason": why, "executed_so_far": executed}
                    msgs += [{"role": "assistant", "content": raw}, {"role": "user", "content": json.dumps(fb, indent=4)}]
                ok = ck.st.hold == t
                recs.append(dict(target=t, gt_name=n["name"], task=task, result="規劃成功" if ok else "規劃失敗",
                                 stop_reason=stop_reason, n_calls=len(calls), executed=executed, final_relations=ck.st.relations(),
                                 calls=calls, oracle_log=ck.log, t_total=time.perf_counter() - T0))
                print(f"{sc} O{t}：{recs[-1]['result']}；{stop_reason}；呼叫 {len(calls)} 次；{recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_g16v.py", checker="llm_label/plan_check_g16v.py", commit=commit,
                built=datetime.datetime.now().isoformat(timespec="seconds"), model=a.model,
                chat=("plan_llava.chat（Llama-3，多輪）" if llava else "tokenizer.apply_chat_template（多輪）"),
                quant="bnb 4bit nf4, compute fp16", decode=json.dumps(gen_kw),
                generation_config_effective={k: getattr(model.generation_config, k, None) for k in ("repetition_penalty", "do_sample", "temperature", "top_p", "top_k")},
                basis="VeriGraph 程式庫 iterative_plan_prompt_v3.txt / eval_iterative_planning.py（HEAD，2026-11-04 下載）",
                num_steps=NUM_STEPS, error_threshold=ERROR_THRESHOLD, max_calls=MAX_CALLS, ctx_limit=PL.CTX_LIMIT, max_new=MAX_NEW,
                prompt=base, oracle=str(ORACLE.relative_to(REPO)), scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)),
                t_model_load=t_load, limits="place 到物體只做符號檢查且自幾何場景移除；place 手臂運動不檢查；不在 Webots 執行",
                transformers=__import__("transformers").__version__)), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
