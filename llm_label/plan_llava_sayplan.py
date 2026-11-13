#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_sayplan.py — SayPlan 式 prompt（附錄 J 結構 + 附錄 K/L 式完整範例）讓 LLaVA-NeXT 8B（純文字）一次輸出計畫

依據：SayPlan（Rana et al., CoRL 2023, arXiv 2307.06135v2）附錄 J（Input Prompt Structure）與附錄 L
（Iterative Replanning 範例）。本檔是「依其結構改寫」，非逐字複製；差異：
  - 不放 Environment API 的 expand_node/contract_node（SayPlan 用於大型場景圖語意搜尋；本場景 3 節點不需要）
  - 不放 mode/command 欄位（同上，只有 planning 模式）；輸出 = {chain_of_thought, reasoning, plan}
  - Environment Functions = pick(object, view) / place(object, "table") / done()（使用者定案動作集 + SayPlan 的 done）
使用者 2026-10-12 同意的規格：一次輸出整份計畫；目標直接給 GT 節點；Environment State 保留每視角左右/前後；
  範例 2 個，取自測試題以外的場景，範例計畫由 BFS（plan_check_sayplan.optimal_plan）產生，不手寫：
    範例 1 = stkb3_scene0021 被壓目標：先給 naive 計畫 [pick(目標), done] → 真實檢查器回饋 → 最短計畫 → Plan Verified
    範例 2 = stkb3_scene0022 未被壓且 12 視角皆不被擋的目標：最短計畫 → Plan Verified
  範例的 chain_of_thought / reasoning 是本檔固定模板句（自訂，依 GT 關係填入物體 ID）。
檢查器：plan_check_sayplan（done 須在最後、done 時拿著目標且在預備點；pick/place 規則同 plan_check_prim）。
回饋輪：assistant 上一輪原文 + user「Scene Graph Simulator (Feedback): <回饋>」（同範例格式），最多 6 次生成。
解碼：greedy，max_new_tokens=MAX_NEW=800（輸出含 chain_of_thought 較長）；prompt+MAX_NEW > 8192 → raise。

輸入：data/eval/llm_label_sg_perview/<scene>/scene_graph.json（測試場景 + 範例場景 0021/0022）
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_sayplan/<scene>/plans.json
用法：llm_label/plan_llava_sayplan.py stkb3_scene0001
變體（2026-10-12 加，預設行為不變；每個變體是相對預設的單一變因，使用者指示兩項分開跑）：
  --ex2-view   範例 2 改用 EX_VIEW 場景（stkb3_scene0023）中「未被壓、views[0] 被擋、其他視角可抓」的目標，
               BFS 最短計畫因此使用 views[0] 以外的視角（示範換視角）；chain_of_thought 模板改為點出被擋視角。
  --json-hint  JSON 解析失敗且輸出含 `\_` 時，回饋改為明確指出 `\_` 不是合法 JSON 跳脫（只改回饋文字，解析器不放寬）。
  --unblocked-views  場景圖每個節點加欄位 "unblocked_views"（初始場景中沒有任何物體擋住它的視角清單），
               Environment State 加一行定義；範例與測試題同樣加（使用者 2026-10-12 選項 2）。
  --out-root   輸出 root 名（預設 llm_label_plan_stkb3_sayplan）
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_prim as PCP                 # noqa: E402
import plan_check_sayplan as PC               # noqa: E402
import plan_llava as PL                       # noqa: E402  (chat / gt_noun / 模型設定)

OUT_ROOT_DEFAULT = "llm_label_plan_stkb3_sayplan"
MAX_NEW = 800
EX_UNDER = "stkb3_scene0021"
EX_FREE = "stkb3_scene0022"
EX_VIEW = "stkb3_scene0023"
JSON_HINT = ('output is not valid JSON: "\\_" is not a valid JSON escape; '
             'write view names with plain underscores, e.g. view_el30_az135')
TASK_TMPL = ("Pick up O{i} ({noun}). The task is done when O{i} is held in the gripper "
             "and lifted to 0.35 m above the table.")

HEADER = """Agent Role: You are an excellent graph planning agent. Given a graph representation of a tabletop scene observed from 12 camera views, you can use this graph to generate a step-by-step task plan that a robot arm with a two-finger gripper can follow to solve a given instruction.
Environment Functions:
pick(<object>, <view>): Approach <object> as seen from camera view <view> and grasp it. It runs: move 0.35 m above the object -> open gripper -> descend to the object -> close gripper -> lift back above the object. Only possible if the gripper holds nothing, no object is ontop_of <object>, and no object blocks <object> in <view>.
place(<object>, "table"): Put the grasped <object> on a free spot of the table. It runs: move above the spot -> descend -> open gripper -> lift.
done(): Call when the task is completed.
Environment State:
ontop_of(<object>): Object is located on <object>
inside_hand: Object is currently being grasped by the robot
blocks(<object>) in <view>: Object blocks <object> as seen from <view>
left_of(<object>) / right_of(<object>) in <view>: Object is left / right of <object> as seen from <view>
in_front_of(<object>) / behind(<object>) in <view>: Object is in front of / behind <object> as seen from <view>
Output Response Format:
{"chain_of_thought": break your problem down into a series of intermediate reasoning steps,
 "reasoning": justify the plan,
 "plan": [{"action": "pick", "target": "O<id>", "view": "<view name>"} | {"action": "place", "target": "O<id>", "destination": "table"} | {"action": "done"}, ...]}
Ensure the response can be parsed by Python json.loads."""


UNBLK_STATE = "unblocked_views: Views in which no object blocks this object (in the initial scene)"


def sg_json(sg, unblocked=False):
    """文字化場景圖（SayPlan：Text-serialised JSON description of a 3D scene graph）。"""
    N = len(sg["nodes"])
    nodes = []
    for n in sg["nodes"]:
        a = n["id"]
        st = [f"ontop_of(O{b})" for b in range(N) if sg["on"][a][b]]
        per = {}
        for v in sg["views"]:
            r = [f"blocks(O{b})" for b in range(N) if sg["blocks_access"][v][a][b]]
            r += [f"{'left_of' if sg['left_right'][v][a][b] == 1 else 'right_of'}(O{b})"
                  for b in range(N) if sg["left_right"][v][a][b]]
            r += [f"{'in_front_of' if sg['front_back'][v][a][b] == 1 else 'behind'}(O{b})"
                  for b in range(N) if sg["front_back"][v][a][b]]
            if r:
                per[v] = r
        node = {"id": f"O{a}", "name": PL.gt_noun(n["name"]), "state": st}
        if unblocked:
            node["unblocked_views"] = [v for v in sg["views"]
                                       if not any(sg["blocks_access"][v][z][a] for z in range(N))]
        node["per_view"] = per
        nodes.append(node)
    return json.dumps({"nodes": nodes, "views": sg["views"]}, separators=(", ", ": "))


def planner(cot, reason, plan):
    return json.dumps({"chain_of_thought": cot, "reasoning": reason, "plan": plan})


def examples(ex2_view=False, unblocked=False):
    out = []
    # 範例 1：被壓目標（naive → 回饋 → 最短計畫）
    sg, s0 = PCP.load_sg(PL.SG_ROOT / EX_UNDER / "scene_graph.json")
    N = len(sg["nodes"])
    under = [x for x in range(N) if any(sg["on"][z][x] for z in range(N))]
    if len(under) != 1:
        raise ValueError(f"{EX_UNDER}: 被壓節點數 {len(under)} != 1")
    t = under[0]
    tops = [z for z in range(N) if sg["on"][z][t]]
    naive = [dict(action="pick", target=f"O{t}", view=sg["views"][0]), dict(action="done")]
    fb = PC.check(naive, sg, s0, t)
    if fb["feasible"]:
        raise ValueError("範例 1 naive 計畫竟可行")
    opt = PC.optimal_plan(sg, s0, t)
    noun = PL.gt_noun(sg["nodes"][t]["name"])
    tz = ", ".join(f"O{z}" for z in tops)
    out.append("\n".join([
        f"Instruction: {TASK_TMPL.format(i=t, noun=noun)}",
        f"3D Scene Graph: {sg_json(sg, unblocked)}",
        "Planner: " + planner(
            f"the task is to pick up O{t} -> pick O{t} from a view where nothing blocks it -> "
            f"O{t} is held above the table -> done",
            "I will generate a task plan using the scene graph", naive),
        f"Scene Graph Simulator (Feedback): \"{fb['feedback']}\"",
        "Planner: " + planner(
            f"the feedback says {tz} is ontop_of O{t} -> pick {tz} and place it on the table first -> "
            f"then pick O{t} from a view where nothing blocks it -> O{t} is held above the table -> done",
            "I will generate a task plan using the scene graph and the feedback from the simulator", opt),
        "Scene Graph Simulator: Plan Verified"]))
    if ex2_view:
        # 範例 2（--ex2-view）：未被壓、views[0] 被擋、其他視角可抓 → 最短計畫用別的視角
        sg, s0 = PCP.load_sg(PL.SG_ROOT / EX_VIEW / "scene_graph.json")
        N, v0 = len(sg["nodes"]), sg["views"][0]
        cand = [x for x in range(N) if not any(sg["on"][z][x] for z in range(N))
                and any(sg["blocks_access"][v0][z][x] for z in range(N))
                and not all(any(sg["blocks_access"][v][z][x] for z in range(N)) for v in sg["views"])]
        if not cand:
            raise ValueError(f"{EX_VIEW}: 無符合 ex2-view 條件的節點")
        t = cand[0]
        bl = ", ".join(f"O{z}" for z in range(N) if sg["blocks_access"][v0][z][t])
        opt = PC.optimal_plan(sg, s0, t)
        if opt[0]["view"] == v0:
            raise ValueError("ex2-view 範例最短計畫仍用 views[0]")
        out.append("\n".join([
            f"Instruction: {TASK_TMPL.format(i=t, noun=PL.gt_noun(sg['nodes'][t]['name']))}",
            f"3D Scene Graph: {sg_json(sg, unblocked)}",
            "Planner: " + planner(
                f"the task is to pick up O{t} -> nothing is ontop_of O{t} -> {bl} blocks O{t} in {v0} -> "
                f"choose a view where nothing blocks O{t}: {opt[0]['view']} -> pick O{t} from {opt[0]['view']} -> "
                f"O{t} is held above the table -> done",
                "I will generate a task plan using the scene graph", opt),
            "Scene Graph Simulator: Plan Verified"]))
        return out
    # 範例 2：未被壓、12 視角皆不被擋
    sg, s0 = PCP.load_sg(PL.SG_ROOT / EX_FREE / "scene_graph.json")
    N = len(sg["nodes"])
    free = [x for x in range(N) if not any(sg["on"][z][x] for z in range(N))
            and not any(sg["blocks_access"][v][z][x] for v in sg["views"] for z in range(N))]
    if not free:
        raise ValueError(f"{EX_FREE}: 無未被壓且不被擋的節點")
    t = free[0]
    opt = PC.optimal_plan(sg, s0, t)
    out.append("\n".join([
        f"Instruction: {TASK_TMPL.format(i=t, noun=PL.gt_noun(sg['nodes'][t]['name']))}",
        f"3D Scene Graph: {sg_json(sg, unblocked)}",
        "Planner: " + planner(
            f"the task is to pick up O{t} -> nothing is ontop_of O{t} -> pick O{t} from a view where nothing "
            f"blocks it -> O{t} is held above the table -> done",
            "I will generate a task plan using the scene graph", opt),
        "Scene Graph Simulator: Plan Verified"]))
    return out


def build_prompt(sg, t, ex2_view=False, unblocked=False):
    ex = examples(ex2_view, unblocked)
    header = HEADER.replace("Output Response Format:", UNBLK_STATE + "\nOutput Response Format:") if unblocked else HEADER
    task = TASK_TMPL.format(i=t, noun=PL.gt_noun(sg["nodes"][t]["name"]))
    body = (header + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(ex))
            + f"\n\nNow solve the new task.\nInstruction: {task}\n3D Scene Graph: {sg_json(sg, unblocked)}")
    return body, task


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--ex2-view", action="store_true")
    ap.add_argument("--json-hint", action="store_true")
    ap.add_argument("--unblocked-views", action="store_true")
    ap.add_argument("--out-root", default=OUT_ROOT_DEFAULT)
    a = ap.parse_args()
    OUT_ROOT = REPO / "data" / "eval" / a.out_root
    for sc in a.scenes:
        if sc in (EX_UNDER, EX_FREE, EX_VIEW):
            raise ValueError(f"{sc} 是範例場景，不可當測試題")
        if not (PL.SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(PL.SG_ROOT / sc / "scene_graph.json")
        if (OUT_ROOT / sc).exists():
            raise FileExistsError(f"{OUT_ROOT / sc} 已存在，不覆蓋")
    proc = AutoProcessor.from_pretrained(PL.MODEL, local_files_only=True)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        PL.MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
    tok = proc.tokenizer

    for sc in a.scenes:
        sg, s0 = PCP.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
        recs = []
        for n in sg["nodes"]:
            t = n["id"]
            body, task = build_prompt(sg, t, a.ex2_view, a.unblocked_views)
            turns = [("user", body)]
            rounds = []
            for r in range(PL.MAX_ROUNDS):
                inp = tok(PL.chat(turns), return_tensors="pt").to("cuda:0")
                Lt = int(inp["input_ids"].shape[1])
                if Lt + MAX_NEW > PL.CTX_LIMIT:
                    raise ValueError(f"{sc} O{t} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                with torch.inference_mode():
                    g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
                n_out = int(g.shape[1] - Lt)
                raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip()
                plan = PL.parse(raw)
                ck = PC.check(plan, sg, s0, t)
                if a.json_hint and plan is None and "\\_" in raw:
                    ck["feedback"] = JSON_HINT
                rounds.append(dict(prompt_tokens=Lt, out_tokens=n_out, raw=raw, plan=plan, check=ck))
                print(f"{sc} O{t} r{r + 1} tok={Lt} out={n_out} feasible={ck['feasible']} plan={json.dumps(plan)} "
                      f"fb={ck['feedback']}", flush=True)
                if ck["feasible"]:
                    break
                turns += [("assistant", raw), ("user", f"Scene Graph Simulator (Feedback): \"{ck['feedback']}\"")]
            oh, op = PCP.optimal_len(sg, s0, t)
            recs.append(dict(target=t, gt_name=n["name"], task=task, optimal_len=oh, optimal_prim=op,
                             first_feasible=rounds[0]["check"]["feasible"], feasible=rounds[-1]["check"]["feasible"],
                             n_rounds=len(rounds), rounds=rounds))
        (OUT_ROOT / sc).mkdir(parents=True)
        res = dict(scene=sc, tasks=recs, build_meta=dict(
            script="llm_label/plan_llava_sayplan.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
            text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
            prompt_basis="SayPlan arXiv 2307.06135v2 App. J/L structure (adapted, not verbatim)",
            header=HEADER, example_scenes=[EX_UNDER, EX_VIEW if a.ex2_view else EX_FREE], examples=examples(a.ex2_view, a.unblocked_views), unblocked_views=a.unblocked_views,
            ex2_view=a.ex2_view, json_hint=a.json_hint, json_hint_text=JSON_HINT if a.json_hint else None,
            task_template=TASK_TMPL + " (本實驗自訂模板；目標直接給 GT 節點)",
            checker="llm_label/plan_check_sayplan.py (+ plan_check_prim.py)",
            scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)),
            scene_graph_meta=sg["build_meta"], transformers=__import__("transformers").__version__))
        (OUT_ROOT / sc / "plans.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
