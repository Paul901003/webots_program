#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_g7.py — g7：同 plan_llava_g6，唯一變因：場景圖在下面的物體加 under(O<z>) 狀態。

使用者 2026-10-28 確認：
  名稱 under；HEADER Environment State 加一行 "under(<object>): Object is located under <object>"（接在 ontop_of 之後）。
  產生規則：under(O<z>) ⟺ GT on[z][x] = 1（同 ontop_of 的同一個矩陣，寫在另一端；多個壓著者全列）。
  SayPlan 原文與 plan/plan_check_schema.md 皆無 under/below，是我們自訂的狀態（不帶新資訊，只是 on 的反向）。
  基底 g6（clear 違規回饋不附解法提示；plan_check_g6）。
  跟著變：兩個範例的場景圖（stkb3_scene0021）以新 sg_json 重產並替換（替換前核對舊字串＝plan_llava_geo.sg_json 輸出、各範例 1 次）。
  不變：檢查器（不讀 under）、範例其餘文字、Task 回饋、幾何檢查、模型/解碼/輪數/對話累積方式。
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_g7/<scene>/plans.json（--out-root 可改）
需求：shell 已 source ROS2、ROS_DOMAIN_ID=58（Bullet + camfix move_group 已啟動）。
用法：ROS_DOMAIN_ID=58 llm_label/plan_llava_g7.py stkb3_scene0013 [--out-root llm_label_plan_stkb4_g7] [--show-prompt]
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
import plan_llava_geo as PG                   # noqa: E402  (sg_json / TASK_TMPL / EX_UNDER / MAX_NEW)
import plan_llava_g6 as G6                    # noqa: E402  (HEADER / build_examples：g6 定義，不改)

MAX_NEW = PG.MAX_NEW
TASK_TMPL = PG.TASK_TMPL
ONTOP_DEF = "ontop_of(<object>): Object is located on <object>\n"
UNDER_DEF = "under(<object>): Object is located under <object>\n"
if G6.HEADER.count(ONTOP_DEF) != 1:
    raise RuntimeError("HEADER 找不到 ontop_of 定義行")
HEADER = G6.HEADER.replace(ONTOP_DEF, ONTOP_DEF + UNDER_DEF)


def sg_json(sg):
    """同 plan_llava_geo.sg_json，另加 under(O<z>)（on[z][x]=1 的 z）。state 內順序：ontop_of 在前、under 在後。"""
    N = len(sg["nodes"])
    nodes = [{"id": f"O{n['id']}", "name": PL.gt_noun(n["name"]),
              "state": [f"ontop_of(O{b})" for b in range(N) if sg["on"][n["id"]][b]]
                       + [f"under(O{z})" for z in range(N) if sg["on"][z][n["id"]]]} for n in sg["nodes"]]
    return json.dumps({"nodes": nodes}, separators=(", ", ": "))


def prompt_body(ex, task, sg):
    return (HEADER + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(ex))
            + f"\n\nNow solve the new task.\nInstruction: {task}\n3D Scene Graph: {sg_json(sg)}")


def build_examples():
    ex6, ex_src, fb6, fb5 = G6.build_examples()
    sg, _ = PC.load_sg(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json")
    old, new = PG.sg_json(sg), sg_json(sg)
    if old == new or "under(" not in new:
        raise ValueError(f"範例場景圖未產生 under：{new}")
    ex = []
    for e in ex6:
        if e.count(old) != 1:
            raise ValueError("範例找不到舊場景圖字串（或不只 1 次）")
        ex.append(e.replace(old, new))
    return ex, ex_src, fb6, old, new


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--out-root", default="llm_label_plan_stkb3_g7")
    a = ap.parse_args()
    out_root = REPO / "data" / "eval" / a.out_root
    for sc in a.scenes:
        if sc == PG.EX_UNDER:
            raise ValueError(f"{sc} 是範例場景，不可當測試題")
        if not (PL.SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(PL.SG_ROOT / sc / "scene_graph.json")
        if not a.show_prompt and (out_root / sc).exists():
            raise FileExistsError(f"{out_root / sc} 已存在，不覆蓋")
    ex, ex_src, fb6, sg_old, sg_new = build_examples()
    print(f"範例讀自 {ex_src.relative_to(REPO)}；範例場景圖 g6 → g7：{sg_old} → {sg_new}", flush=True)
    if a.show_prompt:
        for sc in a.scenes:
            sg, _ = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            for n in sg["nodes"]:
                task = TASK_TMPL.format(i=n["id"], noun=PL.gt_noun(n["name"]))
                print(f"===== {sc} O{n['id']} 第一輪 prompt（chat 包裝後）=====\n{PL.chat([('user', prompt_body(ex, task, sg))])}"
                      f"\n===== end =====", flush=True)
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
                turns, rounds = [("user", prompt_body(ex, task, sg))], []
                orc = PC.Oracle(proc, sc)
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
                    print(f"{sc} O{t} r{r + 1} tok={Lt} out={n_out} feasible={ck['feasible']} kind={ck['fail_kind']} "
                          f"plan={json.dumps(plan)} fb={ck['feedback']}", flush=True)
                    if ck["feasible"] or ck["infeasible_declared"]:
                        break
                    turns += [("assistant", raw), ("user", f"Scene Graph Simulator (Feedback): \"{ck['feedback']}\"")]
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
                script="llm_label/plan_llava_g7.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
                prompt_basis="g6（plan_llava_g6, commit 250f87a）；唯一變因：場景圖在下面的物體加 under(O<z>)（使用者 2026-10-28）",
                header=HEADER, task_template=TASK_TMPL, examples=ex, examples_source=str(ex_src.relative_to(REPO)),
                example1_feedback=fb6, example_scene_graph=sg_new, example_scene_graph_g6=sg_old,
                scene_graph_text=sg_json(sg), checker="llm_label/plan_check_g6.py",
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
