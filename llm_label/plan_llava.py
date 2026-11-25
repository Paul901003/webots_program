#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava.py — LLaVA-NeXT 8B（純文字）依每視角場景圖一次輸出完整計畫 + 符號檢查回饋 replan

用途（2026-10-11，arm-ros2-capture 題目第 B 步；對應 plan/pipeline_and_experiments.md Stage 6 規劃層回饋）。
使用者定案：一次輸出全部計畫；每一步 = 動作 + 目標 + 視角（+ 目的地）；目標直接給 GT 節點；
           prompt 放 on、每視角 blocks_access、左右、前後。

輸入：data/eval/llm_label_sg_perview/<scene>/scene_graph.json（build_perview_sg.py，世界 xy 方向定義）
任務：每個節點一題「Pick up O<i> (<GT 名詞>).」（本實驗自訂模板），GT 名詞 = objects_full 去第一個 '_' 前、'_'→空格。
流程（每題）：第 1 輪 = 場景 + 任務 → 生成 → 解析 JSON → plan_check.check。
  不可行 → 把上一輪輸出（assistant）+ 回饋（user）接在對話後再生成；最多 MAX_ROUNDS=6 次生成（初次 + replan 5 次）。
  prompt token + MAX_NEW > CTX_LIMIT(8192) → raise（不截斷）。JSON 解析失敗屬模型輸出 → 記錄並回饋，不 raise。
最短計畫：plan_check.optimal_len（同規則 BFS，原子步數）。
解碼：greedy，max_new_tokens=MAX_NEW。

輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3/<scene>/plans.json
  每題：target、gt_name、optimal_len、rounds[{prompt_tokens, raw, plan, check}]、first_feasible、feasible、n_rounds；build_meta。
用法：llm_label/plan_llava.py stkb3_scene0001 [...]
變體（2026-10-11 加，預設行為不變）：
  --goal  在任務句後加目標狀態句 GOAL_TMPL（「The task is done when O<i> is held in the gripper.」），
          唯一變因；輸出改寫到 --out-root（預設仍 llm_label_plan_stkb3）。
  例：llm_label/plan_llava.py --goal --out-root llm_label_plan_stkb3_goal stkb3_scene0001 ...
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
import plan_check as PC                       # noqa: E402

SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_perview"
OUT_ROOT_DEFAULT = "llm_label_plan_stkb3"
MODEL = "llava-hf/llama3-llava-next-8b-hf"
MAX_NEW = 400
MAX_ROUNDS = 6
CTX_LIMIT = 8192
TASK_TMPL = "Pick up O{i} ({noun})."
GOAL_TMPL = " The task is done when O{i} is held in the gripper."

SYSTEM = """You control a robot arm with a two-finger gripper. Objects are on a table and are observed from 12 camera views.
Plan the full sequence of actions to complete the task, in one answer.

Actions (every step must choose one view):
- grasp: pick up the target object, approaching it as seen from the chosen view.
  Requires: the gripper is empty; no object is on the target; no object blocks the target in the chosen view.
  After grasping, the object no longer supports or blocks anything.
- place: put the held target object down on the table (destination must be "table").
- remove: grasp the target object and place it on the table (= grasp + place).

Answer only with JSON:
{"plan": [{"action": "grasp|place|remove", "target": "O<id>", "view": "<view name>", "destination": "table (place/remove only)"}]}"""


def gt_noun(full):
    return full.split("_", 1)[-1].replace("_", " ")


def scene_text(sg):
    N = len(sg["nodes"])
    L = ["Objects:"] + [f"- O{n['id']}: {gt_noun(n['name'])}" for n in sg["nodes"]]
    on = [f"O{a} is on O{b}" for a in range(N) for b in range(N) if sg["on"][a][b]]
    L += ["", "Support (all views): " + ("; ".join(on) if on else "none")]
    L += ["", "Per-view relations (left/right and front/back are as seen from that view):"]
    for v in sg["views"]:
        bl = [f"O{a} blocks O{b}" for a in range(N) for b in range(N) if sg["blocks_access"][v][a][b]]
        lr = [f"O{a} is {'left of' if sg['left_right'][v][a][b] == 1 else 'right of'} O{b}"
              for a in range(N) for b in range(a + 1, N) if sg["left_right"][v][a][b]]
        fb = [f"O{a} is {'in front of' if sg['front_back'][v][a][b] == 1 else 'behind'} O{b}"
              for a in range(N) for b in range(a + 1, N) if sg["front_back"][v][a][b]]
        L.append(f"- {v}: blocks: {'; '.join(bl) or 'none'} | left/right: {'; '.join(lr) or 'none'} "
                 f"| front/back: {'; '.join(fb) or 'none'}")
    return "\n".join(L)


def chat(turns):
    s = ""
    for role, txt in turns:
        s += f"<|start_header_id|>{role}<|end_header_id|>\n\n{txt}<|eot_id|>"
    return s + "<|start_header_id|>assistant<|end_header_id|>\n\n"


def parse(txt):
    i = txt.find("{")
    if i < 0:
        return None
    try:
        j, _ = json.JSONDecoder().raw_decode(txt[i:])
    except json.JSONDecodeError:
        return None
    return j.get("plan") if isinstance(j, dict) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--goal", action="store_true")
    ap.add_argument("--out-root", default=OUT_ROOT_DEFAULT)
    a = ap.parse_args()
    OUT_ROOT = REPO / "data" / "eval" / a.out_root
    tmpl = TASK_TMPL + (GOAL_TMPL if a.goal else "")
    for sc in a.scenes:
        if not (SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(SG_ROOT / sc / "scene_graph.json")
        if (OUT_ROOT / sc).exists():
            raise FileExistsError(f"{OUT_ROOT / sc} 已存在，不覆蓋")
    proc = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        MODEL, local_files_only=True, quantization_config=q, device_map="cuda:0").eval()
    tok = proc.tokenizer

    for sc in a.scenes:
        sg, s0 = PC.load_sg(SG_ROOT / sc / "scene_graph.json")
        stext = scene_text(sg)
        recs = []
        for n in sg["nodes"]:
            t = n["id"]
            task = tmpl.format(i=t, noun=gt_noun(n["name"]))
            turns = [("user", f"{SYSTEM}\n\n{stext}\n\nTask: {task}")]
            rounds = []
            for r in range(MAX_ROUNDS):
                inp = tok(chat(turns), return_tensors="pt").to("cuda:0")
                L = int(inp["input_ids"].shape[1])
                if L + MAX_NEW > CTX_LIMIT:
                    raise ValueError(f"{sc} O{t} round {r + 1}: prompt {L} + {MAX_NEW} > {CTX_LIMIT}")
                with torch.inference_mode():
                    g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
                raw = tok.decode(g[0, L:], skip_special_tokens=True).strip()
                plan = parse(raw)
                ck = PC.check(plan, sg, s0, t)
                rounds.append(dict(prompt_tokens=L, raw=raw, plan=plan, check=ck))
                print(f"{sc} O{t} r{r + 1} tok={L} feasible={ck['feasible']} fb={ck['feedback']}", flush=True)
                if ck["feasible"]:
                    break
                turns += [("assistant", raw),
                          ("user", f"The plan is infeasible: {ck['feedback']}. "
                                   "Output a corrected complete plan for the same task, as JSON only.")]
            recs.append(dict(target=t, gt_name=n["name"], task=task, optimal_len=PC.optimal_len(sg, s0, t),
                             first_feasible=rounds[0]["check"]["feasible"], feasible=rounds[-1]["check"]["feasible"],
                             n_rounds=len(rounds), rounds=rounds))
        (OUT_ROOT / sc).mkdir(parents=True)
        res = dict(scene=sc, tasks=recs, build_meta=dict(
            script="llm_label/plan_llava.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            model=MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"greedy, max_new_tokens={MAX_NEW}",
            text_only=True, max_rounds=MAX_ROUNDS, ctx_limit=CTX_LIMIT,
            task_template=tmpl + " (本實驗自訂模板；目標直接給 GT 節點)", goal_sentence=a.goal, system=SYSTEM,
            checker="llm_label/plan_check.py", scene_graph=str((SG_ROOT / sc / "scene_graph.json").relative_to(REPO)),
            scene_graph_meta=sg["build_meta"], transformers=__import__("transformers").__version__))
        (OUT_ROOT / sc / "plans.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
