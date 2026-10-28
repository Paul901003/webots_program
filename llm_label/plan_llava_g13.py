#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_llava_g13.py — g13：同 plan_llava_g12，唯一變因：第 2–6 輪改溫度 1 取樣（照 Stechly et al. ICLR 2025, arXiv 2402.08115 §「sampling」：
「The LLM (at t = 1) is asked the same question over and over until the verifier certifies it」；Blocksworld 標準 40% → 取樣 k=15 68%、k=25 72%）。

使用者 2026-10-28 確認：
  第 1 輪 greedy（同 g12）；第 2–6 輪 do_sample=True, temperature=1.0, top_p=1.0, top_k=0（明確關掉 top_k，避免截斷成前 k 名；
    模型 generation_config 無取樣預設，transformers 5.17 預設皆 None）。
  種子：每題每輪 seed = (zlib.crc32(f"{scene}_O{t}_s{seed_base}") + 輪次) mod 2^32，generate 前 torch.manual_seed(seed)；
    每輪實際 seed 寫入 rounds[].seed。--seed-base 0 / 1 兩組。
  與 Stechly 差異：我們保留 trace（回饋照附），他們的 sampling 不給回饋；我們最多 6 輪，他們 k=15/25。
  不變：其餘全部同 g12。
輸出（新 root，<scene> 已存在則 raise）：data/eval/llm_label_plan_stkb3_g13s<seed_base>/<scene>/plans.json（--out-root 可改）
用法：ROS_DOMAIN_ID=58 llm_label/plan_llava_g13.py --seed-base 0 stkb3_scene0013 [--out-root ...] [--targets 3] [--show-prompt]
  --targets：只跑指定節點（可重現性檢查用）。--omit-topk：取樣參數不寫 top_k（檢查 top_k=0 是否有影響用）。
"""
import argparse
import zlib
import datetime
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoProcessor, BitsAndBytesConfig, LlavaNextForConditionalGeneration

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_check_g11 as PC                   # noqa: E402
import plan_llava as PL                       # noqa: E402
import plan_llava_geo as PG                   # noqa: E402
import plan_llava_g7 as G7                    # noqa: E402  (sg_json：含 under)
import plan_llava_g8 as G8                    # noqa: E402  (trace_text / TRACE_SIZE)
import plan_llava_g9 as G9                    # noqa: E402  (raw_obj)
import plan_llava_g11 as G11                  # noqa: E402  (HEADER / literal_sim / _grab / build_examples：g11 定義，不改)

MAX_NEW = PG.MAX_NEW
SAMPLE = dict(do_sample=True, temperature=1.0, top_p=1.0, top_k=0)
TASK_TMPL = PG.TASK_TMPL
ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_g12.py"
ONTOP_DEF = "ontop_of(<object>): Object is located on <object>\n"
UNDER_DEF = "under(<object>): Object is located under <object>\n"
if G11.HEADER.count(ONTOP_DEF) != 1 or UNDER_DEF in G11.HEADER:
    raise RuntimeError("g11 HEADER 結構非預期")
HEADER = G11.HEADER.replace(ONTOP_DEF, ONTOP_DEF + UNDER_DEF)
literal_sim, _grab = G11.literal_sim, G11._grab


def env(sg, on, hand):
    return {"nodes": [{"id": f"O{n['id']}", "name": PL.gt_noun(n["name"]),
                       "state": [f"ontop_of(O{b})" for (a, b) in sorted(on) if a == n["id"]]
                                + [f"under(O{a})" for (a, b) in sorted(on) if b == n["id"]]
                                + (["inside_hand"] if n["id"] in hand else [])} for n in sg["nodes"]]}


def initial(sg):
    N = len(sg["nodes"])
    return env(sg, {(a, b) for a in range(N) for b in range(N) if sg["on"][a][b]}, [])


def _rels(e):
    if not isinstance(e, dict) or not isinstance(e.get("nodes"), list):
        return None
    hand, ont, und = set(), set(), set()
    for nd in e["nodes"]:
        if not isinstance(nd, dict) or not isinstance(nd.get("state"), list):
            return None
        for s in nd["state"]:
            if s == "inside_hand":
                hand.add(nd.get("id"))
            elif isinstance(s, str) and s.startswith("ontop_of("):
                ont.add((nd.get("id"), s[9:-1]))
            elif isinstance(s, str) and s.startswith("under("):
                und.add((nd.get("id"), s[6:-1]))
    return hand, ont, und


def env_diag(raw, plan, sg):
    if G9.raw_obj(raw) is None or not isinstance(plan, list):
        return dict(parsed=False)
    on, hand = literal_sim(plan, sg)
    sim, ini = _rels(env(sg, on, hand)), _rels(initial(sg))
    la, lb = _rels(_grab(raw, "environment_after")), _rels(_grab(raw, "environment_before"))
    r = dict(parsed=True, after_ok=la is not None, before_ok=lb is not None, sim_hand=sorted(f"O{h}" for h in hand))
    if la is not None:
        r.update(llm_hand=sorted(la[0]), hand_match=la[0] == sim[0], ontop_match=la[1] == sim[1], under_match=la[2] == sim[2],
                 n_hand_llm=len(la[0]))
    if lb is not None:
        r.update(before_match=lb == ini)
    return r


def build_examples():
    ex11, ex_src, _ = G11.build_examples()
    sg, _ = PC.load_sg(PL.SG_ROOT / PG.EX_UNDER / "scene_graph.json")
    old_sg, new_sg = f"3D Scene Graph: {PG.sg_json(sg)}\n", f"3D Scene Graph: {G7.sg_json(sg)}\n"
    ex = []
    for e in ex11:
        if e.count(old_sg) != 1:
            raise ValueError("g11 範例場景圖不是恰好 1 次")
        out = []
        for ln in e.replace(old_sg, new_sg).split("\n"):
            if ln.startswith("Planner: "):
                d = json.loads(ln[9:])
                keep = {k: v for k, v in d.items() if k not in ("environment_before", "environment_after")}
                if json.dumps(dict(keep, environment_before=d["environment_before"], environment_after=d["environment_after"])) != ln[9:]:
                    raise ValueError("範例 Planner 行無法逐字重建")
                on, hand = literal_sim(d["plan"], sg)
                ln = "Planner: " + json.dumps(dict(keep, environment_before=initial(sg), environment_after=env(sg, on, hand)))
            out.append(ln)
        ex.append("\n".join(out))
    return ex, ex_src, ex11


def prompt_body(ex, task, sg, fbs):
    return (HEADER + "\n\n" + "\n\n".join(f"Example {k + 1}:\n{e}" for k, e in enumerate(ex))
            + f"\n\nNow solve the new task.\nInstruction: {task}\n3D Scene Graph: {G7.sg_json(sg)}\nThe trace is: {G8.trace_text(fbs)}").rstrip("\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--show-prompt", action="store_true")
    ap.add_argument("--out-root")
    ap.add_argument("--seed-base", type=int, required=True)
    ap.add_argument("--targets", type=int, nargs="*")
    ap.add_argument("--omit-topk", action="store_true", help="取樣參數不寫 top_k（檢查 top_k=0 是否有影響用）")
    a = ap.parse_args()
    smp = {k: v for k, v in SAMPLE.items() if not (a.omit_topk and k == "top_k")}
    out_root = REPO / "data" / "eval" / (a.out_root or f"llm_label_plan_stkb3_g13s{a.seed_base}")
    for sc in a.scenes:
        if sc == PG.EX_UNDER:
            raise ValueError(f"{sc} 是範例場景，不可當測試題")
        if not (PL.SG_ROOT / sc / "scene_graph.json").is_file():
            raise FileNotFoundError(PL.SG_ROOT / sc / "scene_graph.json")
        if not a.show_prompt and (out_root / sc).exists():
            raise FileExistsError(f"{out_root / sc} 已存在，不覆蓋")
    ex, ex_src, ex11 = build_examples()
    print(f"範例讀自 {ex_src.relative_to(REPO)}（g11 範例加回 under、重算 environment）", flush=True)
    if a.show_prompt:
        for sc in a.scenes:
            sg, _ = PC.load_sg(PL.SG_ROOT / sc / "scene_graph.json")
            for n in sg["nodes"]:
                task = TASK_TMPL.format(i=n["id"], noun=PL.gt_noun(n["name"]))
                print(f"===== {sc} O{n['id']} 第一輪 prompt（chat 包裝後）=====\n{PL.chat([('user', prompt_body(ex, task, sg, []))])}"
                      f"\n===== end =====", flush=True)
        return
    proc = PC.OracleProc(ORACLE)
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
                if a.targets is not None and n["id"] not in a.targets:
                    continue
                t = n["id"]; T0 = time.perf_counter()
                task = TASK_TMPL.format(i=t, noun=PL.gt_noun(n["name"]))
                fbs, rounds = [], []
                orc = PC.Oracle(proc, sc, len(sg["nodes"]))
                for r in range(PL.MAX_ROUNDS):
                    inp = tok(PL.chat([("user", prompt_body(ex, task, sg, fbs))]), return_tensors="pt").to("cuda:0")
                    Lt = int(inp["input_ids"].shape[1])
                    if Lt + MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} O{t} round {r + 1}: prompt {Lt} + {MAX_NEW} > {PL.CTX_LIMIT}")
                    seed = None
                    Tg = time.perf_counter()
                    with torch.inference_mode():
                        if r == 0:
                            g = model.generate(**inp, max_new_tokens=MAX_NEW, do_sample=False)
                        else:
                            seed = (zlib.crc32(f"{sc}_O{t}_s{a.seed_base}".encode()) + r) % 2 ** 32
                            torch.manual_seed(seed)
                            g = model.generate(**inp, max_new_tokens=MAX_NEW, **smp)
                    t_gen = time.perf_counter() - Tg
                    n_out = int(g.shape[1] - Lt)
                    raw = tok.decode(g[0, Lt:], skip_special_tokens=True).strip()
                    plan = PL.parse(raw)
                    Tc = time.perf_counter()
                    ck = PC.check(plan, sg, s0, t, orc)
                    t_check = time.perf_counter() - Tc
                    dg = env_diag(raw, plan, sg)
                    rounds.append(dict(seed=seed, decode="greedy" if r == 0 else "sample", prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= MAX_NEW, trace_in=list(fbs[-G8.TRACE_SIZE:]),
                                       raw=raw, plan=plan, check=ck, env_diag=dg, t_gen=t_gen, t_check=t_check))
                    print(f"{sc} O{t} r{r + 1} tok={Lt} out={n_out} feasible={ck['feasible']} kind={ck['fail_kind']} "
                          f"plan={json.dumps(plan)} fb={ck['feedback']}", flush=True)
                    if ck["feasible"]:
                        break
                    fbs.append(ck["feedback"])
                last = rounds[-1]["check"]
                result = "規劃成功" if last["feasible"] else "規劃失敗（6 輪皆不可行）"
                recs.append(dict(target=t, gt_name=n["name"], task=task, result=result, final_plan=rounds[-1]["plan"],
                                 final_feedback=last["feedback"], first_feasible=rounds[0]["check"]["feasible"],
                                 feasible=last["feasible"], infeasible_declared=False,
                                 n_rounds=len(rounds), rounds=rounds, oracle_llm=orc.log, n_checks_llm=orc.n_checks(),
                                 t_total=time.perf_counter() - T0))
                print(f"{sc} O{t}：{result}；生成 {len(rounds)} 次；t_total {recs[-1]['t_total']:.1f} s", flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_llava_g13.py", seed_base=a.seed_base, built=datetime.datetime.now().isoformat(timespec="seconds"),
                model=PL.MODEL, quant="bnb 4bit nf4, compute fp16", decode=f"第 1 輪 greedy；第 2–6 輪 {smp}；max_new_tokens={MAX_NEW}",
                text_only=True, max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT,
                prompt_basis="g12（plan_llava_g12, commit 06c1c96）；唯一變因：第 2–6 輪溫度 1 取樣（Stechly et al. 2025；使用者 2026-10-28）",
                replan_input=f"每輪單一 user 訊息 + LLM³ trace（最多 {G8.TRACE_SIZE} 筆回饋）",
                header=HEADER, task_template=TASK_TMPL, examples=ex, examples_g11=ex11, examples_source=str(ex_src.relative_to(REPO)),
                scene_graph_text=G7.sg_json(sg), checker="llm_label/plan_check_g11.py（oracle 傳 g12）",
                oracle="llm_label/exec/grasp_oracle_g12.py（grasp_llm3 不改；moved/on 套用；spot：2 cm 網格、放下後重心在工作空間球（(0.35,0,0)、r 0.35 m）內者中取與其他物體凸包最小距離最大者，需 ≥ 2 cm）",
                env_diag="只記錄不回饋；literal_sim 照字面推演（自動放下；見 docstring）",
                t_model_load=t_model_load, timing="time.perf_counter 秒；t_check 含 oracle/MoveIt",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="place 的手臂運動不檢查；每次 pick 的 RRT 從 HOME 起；不在 Webots 執行",
                transformers=__import__("transformers").__version__)), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
