#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_llm3.py — g5：SayPlan 式迴圈（同 plan_llava_geo g4）＋ LLM³ 式幾何回饋（plan_check_llm3 / grasp_oracle_llm3）

使用者 2026-10-27 確認（g5 規格）：
  沿用 g4（commit e12d7b6）：prompt 結構、兩個範例（stkb3_scene0021）、三句「只能」規定、場景圖（O<i> + 名詞 + ontop_of）、
    greedy、MAX_NEW 800、最多 6 次生成、回饋接續方式（assistant 原文 + user「Scene Graph Simulator (Feedback): "..."」）。
  改動（與 g4 的差異，共三項）：
    1. pick 幾何檢查改 LLM³ 關卡順序（grasp_llm3：⓪ 太寬/找不到可夾高度 → ① IK → ② 終點姿態碰撞 → ③ RRTConnect＋笛卡兒下探/合爪/抬起）。
    2. 回饋改 LLM³ 式「每個動作附結果」：<動作>(Success | Failed because … | Failed | Not executed)，逗號串接；
       幾何失敗只回饋「終點碰到其他物體 O_z」與「找不到無碰撞路徑」，其餘類別只記錄（plan_check_llm3）。
    3. 新動作 infeasible()（LLM 回答無法完成 → 該題記失敗；不加範例）；範例 1 的回饋句以新檢查器對同一 naive 計畫重新產生。
  範例其餘文字讀自 g2 輸出（同 g4），只替換範例 1 的回饋句，替換前後皆核對。
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_llm3/<scene>/plans.json（--out-root 可改）
需求：shell 已 source ROS2、ROS_DOMAIN_ID=58（Bullet + camfix move_group 已啟動）。
用法：ROS_DOMAIN_ID=58 llm_label/plan_llava_llm3.py stkb3_scene0001 [--out-root llm_label_plan_stkb4_llm3] [--show-prompt]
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
import plan_check_llm3 as PC                  # noqa: E402
import plan_llava as PL                       # noqa: E402  (chat / parse / gt_noun / 模型設定)
import plan_llava_geo as PG                   # noqa: E402  (HEADER / sg_json / TASK_TMPL / PREV_ROOT / EX_*：g4 定義，不改)

MAX_NEW = PG.MAX_NEW
TASK_TMPL = PG.TASK_TMPL
OLD_FB = ('Scene Graph Simulator (Feedback): "step 1: pick(O0) fails: violates clear(O0) because on(O1,O0); '
          'pick O1 and place it on the table first"')

HEADER = (PG.HEADER
          .replace('done(): Call when the task is completed.\n',
                   'done(): Call when the task is completed.\ninfeasible(): Call when the task cannot be completed.\n')
          .replace('| {"action": "done"}, ...]}', '| {"action": "done"}, ...] or [{"action": "infeasible"}]}')
          .replace('Only the actions pick, place and done will be used.', 'Only the actions pick, place, done and infeasible will be used.'))
for _a, _b in (("infeasible(): Call when the task cannot be completed.", 1), ('[{"action": "infeasible"}]', 1),
               ("Only the actions pick, place, done and infeasible will be used.", 1)):
    if HEADER.count(_a) != _b:
        raise RuntimeError(f"HEADER 替換失敗：{_a!r}")


class _NoOracle:
    def __call__(self, *a):
        raise RuntimeError("範例 1 的 naive 計畫不應走到幾何檢查")


def build_examples():
    prev = sorted(PG.PREV_ROOT.glob("*/plans.json"))
    if len(prev) != 20:
        raise FileNotFoundError(f"{PG.PREV_ROOT}/*/plans.json {len(prev)} 筆 != 20（範例文字來源）")
    exs = [json.loads(f.read_text())["build_meta"]["examples"] for f in prev]
    if any(e != exs[0] for e in exs):
        raise ValueError(f"{PG.PREV_ROOT} 各場景的範例文字不一致")
    ex = list(exs[0])
    sg, s0 = PC.load_sg(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json")
    ck = PC.check([dict(action="pick", target="O0"), dict(action="done")], sg, s0, 0, _NoOracle())
    if ck["feasible"] or ck["fail_kind"] != "symbolic":
        raise ValueError(f"範例 1 naive 計畫檢查結果非預期：{ck}")
    new_fb = f'Scene Graph Simulator (Feedback): "{ck["feedback"]}"'
    if ex[0].count(OLD_FB) != 1:
        raise ValueError("範例 1 找不到舊回饋句（範例來源改變？）")
    ex[0] = ex[0].replace(OLD_FB, new_fb)
    return ex, prev[0], new_fb


def prompt_body(ex, task, sg):
    return (HEADER + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(ex))
            + f"\n\nNow solve the new task.\nInstruction: {task}\n3D Scene Graph: {PG.sg_json(sg)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--out-root", default="llm_label_plan_stkb3_llm3")
    a = ap.parse_args()
    out_root = REPO / "data" / "eval" / a.out_root
    for sc in a.scenes:
        if sc == PG.EX_UNDER:
            raise ValueError(f"{sc} 是範例場景，不可當測試題")
        if not (PL.SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(PL.SG_ROOT / sc / "scene_graph.json")
        if not a.show_prompt and (out_root / sc).exists():
            raise FileExistsError(f"{out_root / sc} 已存在，不覆蓋")
    ex, ex_src, new_fb = build_examples()
    print(f"範例讀自 {ex_src.relative_to(REPO)}；範例 1 回饋句改為：{new_fb}", flush=True)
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
                script="llm_label/plan_llava_llm3.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
                prompt_basis="g4（plan_llava_geo, commit e12d7b6）+ infeasible()；回饋格式 LLM³（AssassinWS/LLM-TAMP llm_tamp_planner）",
                header=HEADER, task_template=TASK_TMPL, examples=ex, examples_source=str(ex_src.relative_to(REPO)),
                example1_feedback=new_fb, checker="llm_label/plan_check_llm3.py",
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
