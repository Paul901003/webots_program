#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_geo.py — SayPlan 式 prompt 讓 LLaVA-NeXT 8B（純文字）一次輸出計畫；檢查器在 pick 時才呼叫 MoveIt（按需驗證）

使用者 2026-10-22 確認（規格二修訂版）：
  第一輪只給感知層資訊：節點（O<i> + GT 名詞）與 ontop_of；不給 blocks_access、每視角關係、姿態座標。
  Environment State 保留 inside_hand 定義（同基準與 SayPlan App. J；使用者 2026-10-22 確認）；場景圖不更新（同 SayPlan 重新規劃階段），
    初始無物體 inside_hand ＝ 夾爪空（檢查器初始 hold=None）。
  動作 pick(<object>) / place(<object>, "table") / done()，前置條件寫在動作說明（第一輪就給，沿用基準）。
  檢查器 = plan_check_geo（pick 時呼叫 grasp oracle＝grasp_gen_v3 規則，場景＝在場物體）。
  無解：規劃前對目標跑 oracle(目標, 只剩目標) → 不可夾則回覆「無法完成規劃」，不呼叫 LLM。
沿用 plan_llava_sayplan.py（HEAD 版本，不 import；工作區該檔有本對話前就存在的未提交修改，不動）：
  模型 / 4bit / greedy / MAX_NEW 800 / 最多 6 輪 / 回饋格式（assistant 原文 + user「Scene Graph Simulator (Feedback): "..."」）/
  範例 1 做法（stkb3_scene0021 被壓目標：naive [pick, done] → 真實回饋 → BFS 最短計畫；chain_of_thought 為固定模板句）。
範例 2（使用者 2026-10-22 決定加回，場景同範例 1）：stkb3_scene0021 中依編號第一個「未被壓且 BFS 最短計畫為 [pick, done]」的目標
  → 最短計畫 → Plan Verified（無回饋輪）。基準範例 2 用 0022；0022 三物體在 grasp_gen_v3 規則下皆不可夾，故改用 0021
  （SayPlan App. K/L 亦為同一場景）。兩範例共用同一個 Oracle 快取。
  前一版（只放範例 1）為 commit 23468f3，輸出 llm_label_plan_stkb3_geo（不覆蓋）。
與基準不同（多變因）：範例 2 場景（0021 vs 0022）、動作集（無視角）、場景圖內容（只有 ontop_of）、可夾性來源（MoveIt oracle）、
  任務句改為「The task is done when O<i> is held in the gripper.」（基準句的「lifted to 0.35 m」是舊展開的預備點高度，不再成立）。
限制：place 後物體自 MoveIt 場景移除（假設放到不擋路處）；不在 Webots 執行。
輸入：data/eval/llm_label_sg_perview/<scene>/scene_graph.json（只用 nodes、on、centroid）；GT 網格/擺位（oracle 內）
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_geo_ex2_plain_g2/<scene>/plans.json
g2（使用者 2026-10-22 確認）：只換夾取規則（oracle 開 --entry-hull、--clear-support）；prompt/範例/LLM 同 commit a905e5d。
  範例文字須與 PREV_ROOT 任一 plans.json 的 build_meta.examples 相同，否則 raise。
  新增計時（time.perf_counter，秒）：每題 t_unsolvable、t_bfs、每輪 t_gen / t_check、t_total；整次 t_examples、t_model_load。
（前一版說明）
HEADER 末加「Write plain text, not Markdown: never put a backslash before an underscore.」（使用者 2026-10-22 確認；
  兩範例版 commit 1ae2736 的輸出 llm_label_plan_stkb3_geo_ex2 18/18 輪寫成 `\_` 致 JSON 失敗；SayPlan 與基準皆無此句）。
需求：shell 已 source ROS2、ROS_DOMAIN_ID=58（Bullet + camfix move_group 已啟動）。
用法：ROS_DOMAIN_ID=58 llm_label/plan_llava_geo.py stkb3_scene0001
      --show-prompt：只印各題第一輪完整 prompt（含 chat 包裝）後結束；不載模型、不寫檔（仍需 MoveIt 產生範例）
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
import plan_check_geo as PC                   # noqa: E402
import plan_llava as PL                       # noqa: E402  (chat / parse / gt_noun / 模型設定)

OUT_ROOT = REPO / "data" / "eval" / "llm_label_plan_stkb3_geo_ex2_plain_g2"
PREV_ROOT = REPO / "data" / "eval" / "llm_label_plan_stkb3_geo_ex2_plain"   # 範例一致性檢查用（commit a905e5d 的輸出）
MAX_NEW = 800
EX_UNDER = "stkb3_scene0021"
EX_FREE = "stkb3_scene0021"                    # 範例 2 與範例 1 同場景（不同目標）
TASK_TMPL = "Pick up O{i} ({noun}). The task is done when O{i} is held in the gripper."

HEADER = """Agent Role: You are an excellent graph planning agent. Given a graph representation of a tabletop scene, you can use this graph to generate a step-by-step task plan that a robot arm with a two-finger gripper can follow to solve a given instruction.
Environment Functions:
pick(<object>): Grasp <object> and lift it. Only possible if the gripper holds nothing and no object is ontop_of <object>. The motion planner must also find a collision-free grasp; if another object is in the way, the simulator will report it.
place(<object>, "table"): Put the grasped <object> on a free spot of the table.
done(): Call when the task is completed.
Environment State:
ontop_of(<object>): Object is located on <object>
inside_hand: Object is currently being grasped by the robot
Output Response Format:
{"chain_of_thought": break your problem down into a series of intermediate reasoning steps,
 "reasoning": justify the plan,
 "plan": [{"action": "pick", "target": "O<id>"} | {"action": "place", "target": "O<id>", "destination": "table"} | {"action": "done"}, ...]}
Ensure the response can be parsed by Python json.loads.
Write plain text, not Markdown: never put a backslash before an underscore."""


def sg_json(sg):
    N = len(sg["nodes"])
    nodes = [{"id": f"O{n['id']}", "name": PL.gt_noun(n["name"]),
              "state": [f"ontop_of(O{b})" for b in range(N) if sg["on"][n["id"]][b]]} for n in sg["nodes"]]
    return json.dumps({"nodes": nodes}, separators=(", ", ": "))


def planner(cot, reason, plan):
    return json.dumps({"chain_of_thought": cot, "reasoning": reason, "plan": plan})


def examples(proc):
    out, logs = [], {}
    sg, s0 = PC.load_sg(PL.SG_ROOT / EX_UNDER / "scene_graph.json")
    N = len(sg["nodes"])
    under = [x for x in range(N) if any(sg["on"][z][x] for z in range(N))]
    if len(under) != 1:
        raise ValueError(f"{EX_UNDER}: 被壓節點數 {len(under)} != 1")
    t = under[0]
    tops = [z for z in range(N) if sg["on"][z][t]]
    orc = PC.Oracle(proc, EX_UNDER)
    naive = [dict(action="pick", target=f"O{t}"), dict(action="done")]
    fb = PC.check(naive, sg, s0, t, orc)
    if fb["feasible"]:
        raise ValueError("範例 1 naive 計畫竟可行")
    opt = PC.optimal_plan(sg, s0, t, orc)
    if opt is None:
        raise ValueError(f"範例 1（{EX_UNDER} O{t}）BFS 無解")
    tz = ", ".join(f"O{z}" for z in tops)
    out.append("\n".join([
        f"Instruction: {TASK_TMPL.format(i=t, noun=PL.gt_noun(sg['nodes'][t]['name']))}",
        f"3D Scene Graph: {sg_json(sg)}",
        "Planner: " + planner(f"the task is to pick up O{t} -> pick O{t} -> O{t} is held -> done",
                              "I will generate a task plan using the scene graph", naive),
        f"Scene Graph Simulator (Feedback): \"{fb['feedback']}\"",
        "Planner: " + planner(f"the feedback says {tz} is ontop_of O{t} -> pick {tz} and place it on the table first -> "
                              f"then pick O{t} -> O{t} is held -> done",
                              "I will generate a task plan using the scene graph and the feedback from the simulator", opt),
        "Scene Graph Simulator: Plan Verified"]))
    if EX_FREE != EX_UNDER:
        raise ValueError("範例 2 預期與範例 1 同場景（共用 sg / Oracle）")
    t2, opt2 = None, None
    for x in range(N):
        if any(sg["on"][z][x] for z in range(N)):
            continue
        p = PC.optimal_plan(sg, s0, x, orc)
        if p is not None and len(p) == 2:
            t2, opt2 = x, p; break
    if t2 is None:
        raise ValueError(f"{EX_FREE}: 無未被壓且最短計畫為 [pick, done] 的節點")
    out.append("\n".join([
        f"Instruction: {TASK_TMPL.format(i=t2, noun=PL.gt_noun(sg['nodes'][t2]['name']))}",
        f"3D Scene Graph: {sg_json(sg)}",
        "Planner: " + planner(f"the task is to pick up O{t2} -> nothing is ontop_of O{t2} -> pick O{t2} -> O{t2} is held -> done",
                              "I will generate a task plan using the scene graph", opt2),
        "Scene Graph Simulator: Plan Verified"]))
    logs[EX_UNDER] = orc.log
    return out, logs


def prompt_body(ex, task, sg):
    return (HEADER + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(ex))
            + f"\n\nNow solve the new task.\nInstruction: {task}\n3D Scene Graph: {sg_json(sg)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--show-prompt", action="store_true")
    a = ap.parse_args()
    for sc in a.scenes:
        if sc == EX_UNDER:
            raise ValueError(f"{sc} 是範例場景，不可當測試題")
        if not (PL.SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(PL.SG_ROOT / sc / "scene_graph.json")
        if not a.show_prompt and (OUT_ROOT / sc).exists():
            raise FileExistsError(f"{OUT_ROOT / sc} 已存在，不覆蓋")
    proc = PC.OracleProc()
    try:
        t0 = time.perf_counter()
        ex, ex_logs = examples(proc)
        t_examples = time.perf_counter() - t0
        prev = sorted(PREV_ROOT.glob("*/plans.json"))
        if not prev:
            raise FileNotFoundError(f"{PREV_ROOT}/*/plans.json 0 筆（範例一致性檢查需要）")
        if ex != json.loads(prev[0].read_text())["build_meta"]["examples"]:
            raise ValueError(f"範例文字與 {prev[0]} 不同（夾取規則改變了範例）")
        print(f"範例與 {prev[0].relative_to(REPO)} 一致；產生耗時 {t_examples:.1f} s", flush=True)
        print(f"範例產生完成：oracle 呼叫 {sum(len(v) for v in ex_logs.values())}、"
              f"MoveIt 檢查 {sum(r['n_checks'] for v in ex_logs.values() for r in v)}", flush=True)
        if a.show_prompt:
            for sc in a.scenes:
                sg, _ = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
                for n in sg["nodes"]:
                    task = TASK_TMPL.format(i=n["id"], noun=PL.gt_noun(n["name"]))
                    print(f"===== {sc} O{n['id']} 第一輪 prompt（chat 包裝後）=====\n{PL.chat([('user', prompt_body(ex, task, sg))])}"
                          f"\n===== end =====", flush=True)
            return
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
                ref = PC.Oracle(proc, sc)                         # 無解判定 + BFS（參考用）
                uns = PC.unsolvable(t, ref); t_uns = time.perf_counter() - T0
                if uns:
                    recs.append(dict(target=t, gt_name=n["name"], task=task, unsolvable=True, result="無法完成規劃",
                                     oracle_ref=ref.log, n_checks_ref=ref.n_checks(),
                                     t_unsolvable=t_uns, t_bfs=0.0, t_total=time.perf_counter() - T0))
                    print(f"{sc} O{t}：只剩目標仍不可夾 → 無法完成規劃（{t_uns:.1f} s）", flush=True); continue
                T1 = time.perf_counter()
                opt = PC.optimal_plan(sg, s0, t, ref); t_bfs = time.perf_counter() - T1
                turns, rounds = [("user", prompt_body(ex, task, sg))], []
                orc = PC.Oracle(proc, sc)                         # LLM 計畫檢查觸發的呼叫（另計）
                for r in range(PL.MAX_ROUNDS):
                    inp = tok(PL.chat(turns), return_tensors="pt").to("cuda:0")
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
                    rounds.append(dict(prompt_tokens=Lt, out_tokens=n_out, raw=raw, plan=plan, check=ck, t_gen=t_gen, t_check=t_check))
                    print(f"{sc} O{t} r{r + 1} tok={Lt} out={n_out} feasible={ck['feasible']} plan={json.dumps(plan)} "
                          f"fb={ck['feedback']}", flush=True)
                    if ck["feasible"]:
                        break
                    turns += [("assistant", raw), ("user", f"Scene Graph Simulator (Feedback): \"{ck['feedback']}\"")]
                recs.append(dict(target=t, gt_name=n["name"], task=task, unsolvable=False,
                                 optimal_len=None if opt is None else len(opt) - 1, optimal_plan=opt,
                                 first_feasible=rounds[0]["check"]["feasible"], feasible=rounds[-1]["check"]["feasible"],
                                 n_rounds=len(rounds), rounds=rounds, oracle_llm=orc.log, n_checks_llm=orc.n_checks(),
                                 oracle_ref=ref.log, n_checks_ref=ref.n_checks(),
                                 t_unsolvable=t_uns, t_bfs=t_bfs, t_total=time.perf_counter() - T0))
                print(f"{sc} O{t}：t_unsolvable {t_uns:.1f} s、t_bfs {t_bfs:.1f} s、t_total {recs[-1]['t_total']:.1f} s", flush=True)
            (OUT_ROOT / sc).mkdir(parents=True)
            (OUT_ROOT / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_geo.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
                prompt_basis="plan_llava_sayplan.py（HEAD）結構；SayPlan arXiv 2307.06135v2 App. J/L（adapted）",
                header=HEADER, task_template=TASK_TMPL, example_scenes=[EX_UNDER, EX_FREE], examples=ex, example_oracle=ex_logs,
                checker="llm_label/plan_check_geo.py", oracle="llm_label/exec/grasp_oracle.py（grasp_gen_v3 --closing-allow-target --closing-raise-support --entry-hull --clear-support 規則）",
                t_examples=t_examples, t_model_load=t_model_load, timing="time.perf_counter 秒；t_check 含 oracle/MoveIt",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="place 後物體自 MoveIt 場景移除；不在 Webots 執行",
                transformers=__import__("transformers").__version__)), indent=1, ensure_ascii=False))
            print(f"寫入 {OUT_ROOT / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
