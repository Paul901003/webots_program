#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_prim.py — LLaVA-NeXT 8B（純文字）一次輸出 pick/place 計畫 → 固定模板展開基本動作 → 符號檢查回饋 replan

用途（2026-10-12，arm-ros2-capture 第 B 步，動作集改版；使用者定案）：
  動作集限定 {pick, place}；LLM 只決定順序/目標/視角，基本動作由 plan_check_prim.expand 固定展開：
    pick(X, V)      → move_above(X, V) → open → descend(X, V) → close → lift（預備點 = 重心正上方離桌 0.35 m）
    place(X, table) → move_above(table) → descend(table) → open → lift
  任務：拿起 X，成功 = 結束時拿著 X 且末端在 X 預備點。目標直接給 GT 節點。
  先只跑一個場景（使用者指示）。
與 plan_llava.py 共用：scene_text（場景文字：節點 GT 名詞、on、每視角 blocks/左右/前後）、chat、parse、模型/解碼/輪數設定。
不同：SYSTEM（動作集與展開說明）、任務句含目標狀態、檢查器 = plan_check_prim。

輸入：data/eval/llm_label_sg_perview/<scene>/scene_graph.json
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_prim/<scene>/plans.json
  每題：target、task、optimal_len（高階步）、optimal_prim、rounds[{prompt_tokens, raw, plan, check(含 prims)}]、
        first_feasible、feasible、n_rounds；build_meta。
用法：llm_label/plan_llava_prim.py stkb3_scene0001
變體（2026-10-12 加，預設行為不變）：
  --fmt-noexample  輸出格式段改為 FMT_NOEXAMPLE（只給 {"plan": [<step>, ...]} + 每種 step 的欄位，
                   不示範 pick→place 順序），唯一變因；輸出寫到 --out-root。
  例：llm_label/plan_llava_prim.py --fmt-noexample --out-root llm_label_plan_stkb3_prim_noex stkb3_scene0001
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
import plan_check_prim as PC                  # noqa: E402
import plan_llava as PL                       # noqa: E402  (scene_text / chat / parse / 模型設定)

OUT_ROOT_DEFAULT = "llm_label_plan_stkb3_prim"
TASK_TMPL = ("Pick up O{i} ({noun}). The task is done when O{i} is held in the gripper "
             "and lifted to 0.35 m above the table.")

SYSTEM = """You control a robot arm with a two-finger gripper. Objects are on a table and are observed from 12 camera views.
Plan the full sequence of high-level actions to complete the task, in one answer.

Allowed actions: pick, place (no other actions).
- pick(target, view): approach the target from the chosen view and grasp it. It runs:
  move above the target (0.35 m above the table) -> open gripper -> descend to the target -> close gripper -> lift back above the target.
  Requires: the gripper holds nothing; no object is on the target; no object blocks the target in the chosen view.
  After picking, the object no longer supports or blocks anything.
- place(target, "table"): put the held target on a free spot of the table. It runs:
  move above the spot -> descend -> open gripper -> lift.

Answer only with JSON:
{"plan": [{"action": "pick", "target": "O<id>", "view": "<view name>"}, {"action": "place", "target": "O<id>", "destination": "table"}]}"""
FMT_EXAMPLE = SYSTEM.split("Answer only with JSON:")[1]
FMT_NOEXAMPLE = """
{"plan": [<step>, <step>, ...]}
where each <step> is exactly one of:
  pick step:  {"action": "pick", "target": "O<id>", "view": "<view name>"}
  place step: {"action": "place", "target": "O<id>", "destination": "table"}
Use as many steps as the task needs, in execution order."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--fmt-noexample", action="store_true")
    ap.add_argument("--out-root", default=OUT_ROOT_DEFAULT)
    a = ap.parse_args()
    OUT_ROOT = REPO / "data" / "eval" / a.out_root
    system = SYSTEM.replace(FMT_EXAMPLE, FMT_NOEXAMPLE) if a.fmt_noexample else SYSTEM
    for sc in a.scenes:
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
        sg, s0 = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
        stext = PL.scene_text(sg)
        recs = []
        for n in sg["nodes"]:
            t = n["id"]
            task = TASK_TMPL.format(i=t, noun=PL.gt_noun(n["name"]))
            turns = [("user", f"{system}\n\n{stext}\n\nTask: {task}")]
            rounds = []
            for r in range(PL.MAX_ROUNDS):
                inp = tok(PL.chat(turns), return_tensors="pt").to("cuda:0")
                Lt = int(inp["input_ids"].shape[1])
                if Lt + PL.MAX_NEW > PL.CTX_LIMIT:
                    raise ValueError(f"{sc} O{t} round {r + 1}: prompt {Lt} + {PL.MAX_NEW} > {PL.CTX_LIMIT}")
                with torch.inference_mode():
                    g = model.generate(**inp, max_new_tokens=PL.MAX_NEW, do_sample=False)
                raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip()
                plan = PL.parse(raw)
                ck = PC.check(plan, sg, s0, t)
                rounds.append(dict(prompt_tokens=Lt, raw=raw, plan=plan, check=ck))
                print(f"{sc} O{t} r{r + 1} tok={Lt} feasible={ck['feasible']} plan={json.dumps(plan)} "
                      f"fb={ck['feedback']}", flush=True)
                if ck["feasible"]:
                    break
                turns += [("assistant", raw),
                          ("user", f"The plan is infeasible: {ck['feedback']}. "
                                   "Output a corrected complete plan for the same task, as JSON only.")]
            oh, op = PC.optimal_len(sg, s0, t)
            recs.append(dict(target=t, gt_name=n["name"], task=task, optimal_len=oh, optimal_prim=op,
                             first_feasible=rounds[0]["check"]["feasible"], feasible=rounds[-1]["check"]["feasible"],
                             n_rounds=len(rounds), rounds=rounds))
        (OUT_ROOT / sc).mkdir(parents=True)
        res = dict(scene=sc, tasks=recs, build_meta=dict(
            script="llm_label/plan_llava_prim.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={PL.MAX_NEW}",
            text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
            task_template=TASK_TMPL + " (本實驗自訂模板；目標直接給 GT 節點)", system=system, fmt_noexample=a.fmt_noexample,
            checker="llm_label/plan_check_prim.py", prep_z_m=PC.PREP_Z, ws_center=PC.WS_CENTER, ws_r=PC.WS_R,
            scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)),
            scene_graph_meta=sg["build_meta"], transformers=__import__("transformers").__version__))
        (OUT_ROOT / sc / "plans.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
