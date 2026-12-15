#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_formal_pp_bbox.py — ＝plan_formal_pp_v5c.py 複本（SPEC_pp_llm_bbox.md §2，使用者 2026-11-30「好」「a」）。★ 新檔。只改：
  PPSG＝llm_label_pp_sg_bbox_<TAG>、NAMES＝llm_label_clipnames_bbox_<TAG>（TAG＝環境變數 PP_BBOX_TAG，必填；oracle 子程序同一環境變數）；
  ORACLE＝…_seq_down_exact_bbox.py；場景圖來源斷言＝pp_bbox_build.py；題目＝k10_v5 中場景在 scenes_mk_4350 的 244 題（斷言 244）；
  輸出 build_meta 的 script／spec 改本檔。prompt、範例、6 輪、回饋、目標判定、檢查器一字不改。
以下為 plan_formal_pp_v5c.py 原說明：
plan_formal_pp_v5c.py — ＝plan_formal_pp_v5b.py 複本，改：P-P 完全不用 gt_map（使用者 2026-11-24「好」）。★ 新檔。
  目標＝從預測決定（goal_pred）：B＝CLIP 對到 B 名詞的節點；name 型 A＝CLIP 對到 A 名詞的節點；support／direction／conj／neg 的 A＝
  describe_v2.resolve 同一公式套在預測場景圖上（錨點換成 CLIP 對到錨點名詞的節點），恰 1 個才成立。
  目標成立 → 同前（correct 即停）。目標不成立（0 個或多個）→ goal_status 照實記，檢查器只判可不可執行，第一個可執行的計畫即停（成敗只看物理）。
  目標不成立且可執行的那一輪保留完整 check_o（含 trajectory，物理要用；檢查器以 (B, B) 當替身目標，只判可執行性）。
  拿掉 instance_missing（不再用 gt_map 提早判失敗）。gt_map 只留在輸出供事後各段檢查（不參與判定）。
以下為 plan_formal_pp_v5b.py 原說明：
plan_formal_pp_v5b.py — ＝plan_formal_pp_v5.py 複本，唯一差別：任務回饋改用 plan_formal_gg_v5b.task_feedback_nr（不寫出目標物體 id；使用者 2026-11-24「好」）。★ 新檔。
以下為 plan_formal_pp_v5.py 原說明：
plan_formal_pp_v5.py — 正式題目 k10_v5（270 題）的 P-P 規劃（SPEC_gg_pp_llm_v5.md §2b；使用者 2026-11-24「先把ＧＧ跟ＰＰ跑完」）。★ 新檔。
以 plan_formal_gg_v5 為底（prompt HEADER、範例文字、最多 6 輪、回饋、解碼、chat 包裝、解析全部 import 同一套函式，不複製），只換三處：
  1. 場景圖文字＝預測場景圖 llm_label_pp_sg_c4 的 on、front_back、left_right，轉成與 sg_text_v2 一字同格式（states_ordered 邏輯照抄，
     只拿掉「必須是 GT v2」的來源斷言；改斷言來源＝pp_scene_graph.py／pp_scene_graph_v5.py）。
  2. 帶名稱的節點＝llm_label_clipnames_v5 的 CLIP 對齊結果：名詞 k（named_nodes 的 GT 節點）對到的預測節點 p 用 G-G 同一個名稱 id
     （sp_names.ids(GT 場景圖)[k]）；其他預測節點依編號 obj1、obj2…（同 sp_names_formal.ids 的合法性斷言）。
  3. 檢查器＝plan_check_g17s_fast_round_official（sp_names_formal.sp_check）＋P-P oracle
     llm_label/exec/grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact_v5.py＋預測場景圖。
目標（檢查器的 correct 與 LLM 停止條件）＝(gt_map[A], gt_map[B])：預測場景圖 gt_map 的代表群節點（TASK_SPEC §7 第 4 項，只供判定）。
  A 或 B 的 gt_map＝None → 記 instance_missing、不呼叫 LLM（照實算失敗）。
  ⚠ 已知限制：可執行但未達目標時，回饋 (Task: X is not ontop_of Y) 的 X、Y 是 gt_map 節點的 id——同 G-G 的回饋規則，但在 P-P 會透露代表群是哪個節點。
範例：與 G-G v5 相同文字（範例場景 stkb3_scene0021 沒有 P-P 形狀，只做符號層檢查；斷言範例文字＝G-G v5 小測 build_meta 的 example）。
輸出：每題 data/eval/<out-root>/<scene>/<key 前 16 碼>.json（已存在 raise；--skip-done 接續）。必須經 run_with_move_group.sh 執行。
"""
import argparse
import datetime
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import describe_v2 as D2        # noqa: E402
import plan_formal_gg_v5b as GG  # noqa: E402  （V3、PC、LC、PL、G17、G12、SN、SF2、SCR、MODEL、QUANT、EX_SG、load_sg_v2 …）

V3, PC, LC, PL, G17, G12, SN, SF2, SCR = GG.V3, GG.PC, GG.LC, GG.PL, GG.G17, GG.G12, GG.SN, GG.SF2, GG.SCR
REPO = GG.REPO
EV = REPO / "data" / "eval"
TASKS = EV / "llm_label_tasks_formal_k10_v5" / "tasks.json"
TAG = os.environ["PP_BBOX_TAG"]
if TAG not in ("occmalisBCEp9_drop50", "occmalisBCEs1p9_drop50", "occmalisBCEs2p9_drop50", "occmalisBCEmpdp005p9_drop50"):
    raise RuntimeError(f"PP_BBOX_TAG 不合法：{TAG}")
PPSG = EV / f"llm_label_pp_sg_bbox_{TAG}"
NAMES = EV / f"llm_label_clipnames_bbox_{TAG}"
ORACLE = REPO / "llm_label" / "exec" / "grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix4_rel_top_seq_down_exact_bbox.py"
SCENES_4350 = Path("/home/cho/webots_program/srp/stage5_gnn/scenes_mk_4350.txt")
GG_REF = EV / "llm_label_plan_formal_gg_v5_sub9"      # 範例文字對照
PP_SRC = {"llm_label/experiments/task_design_20261115/pp_bbox_build.py"}
DIR_ORDER = SF2.DIR_ORDER


def states_ordered_pp(sg):
    """＝sp_names_formal_v2.states_ordered（拿掉 GT v2 來源斷言）。"""
    if sg["build_meta"]["script"] not in PP_SRC:
        raise RuntimeError(f"{sg['scene']}: 不是 P-P 場景圖（{sg['build_meta']['script']}）")
    N = len(sg["nodes"]); on = sg["on"]; out = {}
    for i in range(N):
        s = [f"ontop_of(O{b})" for b in range(N) if on[i][b]] + [f"under(O{z})" for z in range(N) if on[z][i]]
        for j in range(N):
            if j != i:
                s += [f"{r}(O{j})" for m, v, r in DIR_ORDER if sg[m][i][j] == v]
        out[i] = s
    return out


def sg_text_pp(sg, idl):
    S = states_ordered_pp(sg)
    if len(idl) != len(S):
        raise RuntimeError(f"{sg['scene']}: id 數 {len(idl)} != 節點數 {len(S)}")
    nodes = [{"id": idl[k], "state": [SN.o2n(s, idl) for s in S[k]]} for k in range(len(idl))]
    return json.dumps({"nodes": nodes}, separators=(", ", ": "))


def ids_pp(gsg, psg, t, nm):
    """CLIP 對到的預測節點用 G-G 名稱 id；其他 obj1…。nm＝names.json 該題紀錄。"""
    base = SN.ids(gsg); named = SF2.named_nodes(t)
    items = {x["gt_index"]: x for x in nm["items"]}
    if set(items) != set(named):
        raise RuntimeError(f"{t['scene']}: CLIP 名詞 {sorted(items)} ≠ named_nodes {sorted(named)}")
    p2n = {}
    for k, x in items.items():
        if x["node"] is None or x["node"] in p2n:
            raise RuntimeError(f"{t['scene']}: CLIP 指派不合法 {nm['items']}")
        p2n[x["node"]] = base[k]
    out, j = [], 0
    for p in range(len(psg["nodes"])):
        if p in p2n:
            if re.fullmatch(r"obj\d+", p2n[p]):
                raise RuntimeError("名稱 id 形如代號")
            out.append(p2n[p])
        else:
            j += 1; out.append(f"obj{j}")
    if len(set(out)) != len(out) or "table" in out:
        raise RuntimeError(f"{t['scene']} id 不合法：{out}")
    return out, {str(p): n for p, n in p2n.items()}


def build_example_sym(home):
    """＝plan_formal_gg_v5.build_example 的符號層部分（不連 oracle）；回傳範例文字。"""
    sg, s0 = PC.load(GG.EX_SG, home)
    idl = SF2.ids(sg, set(V3.EX_GOAL))
    nmz = lambda plan: [{k: (SN.o2n(v, idl) if k in ("target", "destination") and v != "table" else v) for k, v in st.items()} for st in plan]
    fail, good = nmz(G17.EX3_FAIL), nmz(G17.EX3_PLAN)

    def no_oracle(*a, **k):
        raise AssertionError("範例失敗計畫應在符號層被擋")

    def sym_oracle(kind, *a, **k):
        z = [0.0] * 6
        if kind == "grasp":
            return dict(graspable=True, chosen=dict(grasp_point=0, prep=0, u=0, k=0, close_finger=0, q_grasp=z, q_end=z, traj=[]))
        return dict(ok=True, new_moved=[0.0, 0.0, 0.0], q_end=z, traj=[])
    cf = SF2.sp_check(fail, sg, s0, [V3.EX_GOAL], no_oracle, PC, idl)
    cg = SF2.sp_check(good, sg, s0, [V3.EX_GOAL], sym_oracle, PC, idl)
    if cf["executable"] or not (cg["executable"] and cg["correct"]):
        raise RuntimeError("範例符號層檢查不符")
    ex12, _, _ = G17.build_examples()
    reasoning = json.loads(ex12[0].split("\n")[4][len("Planner: "):])["reasoning"]
    planner = {"chain_of_thought": SN.o2n(G17.EX3_COT, idl), "reasoning": reasoning, "plan": good}
    sgv, _ = GG.load_sg_v2(V3.EX_SCENE, None)
    ex = "\n".join([f"Instruction: {V3.EX_INSTR}", f"3D Scene Graph: {SF2.sg_text_v2(sgv, idl)}", "The trace is: ", f"Plan: {V3.trunc(cf['feedback'])}",
                    "Planner: " + json.dumps(planner), "Scene Graph Simulator: Plan Verified"])
    ref = json.loads(next(GG_REF.glob("*/*.json")).read_text())["build_meta"]
    if ex != ref["example"] or V3.header() != ref["header"]:
        raise RuntimeError("範例或 header 與 G-G v5 不同")
    return ex


def goal_pred(t, psg, nm):
    """預測世界的目標 (A, B)；回傳 (goal 或 None, 狀態說明)。不用 gt_map。"""
    node = {x["gt_index"]: x["node"] for x in nm["items"]}
    b = node[t["b"]]
    if t["type"] == "name":
        return (node[t["a"]], b), "name：CLIP"
    d = t["desc"]; N = len(psg["nodes"]); on = psg["on"]
    anc = [node[x] for x in (d["anchor"] if isinstance(d["anchor"], list) else [d["anchor"]])]

    def rel(i, r, x):
        if r == "ontop_of":
            return bool(on[i][x])
        if r == "under":
            return bool(on[x][i])
        m, v = D2.DIR_CODE[r]
        return psg[m][i][x] == v
    ty = t["type"]
    if ty in ("support", "direction"):
        c = {i for i in range(N) if i != anc[0] and rel(i, d["rel"], anc[0])}
    elif ty == "conj":
        c = {i for i in range(N) if all(rel(i, r, x) for r, x in zip(d["rel"], anc))}
    elif ty == "neg":
        c = {i for i in range(N) if i != anc[0] and not rel(i, d["rel"], anc[0])}
    else:
        raise ValueError(ty)
    if len(c) != 1:
        return None, f"{ty}：預測場景圖上符合描述的節點 {sorted(c)}（需恰 1 個）"
    return (next(iter(c)), b), f"{ty}：預測場景圖解析"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--cells"); ap.add_argument("--per-cell", type=int)
    ap.add_argument("--print-prompt", action="store_true")
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("--url", default="http://127.0.0.1:8765")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    T = json.loads(TASKS.read_text())
    sha = json.loads(GG.CAND.read_text())["build_meta"]["scene_graph_sha256"]
    S4350 = set(SCENES_4350.read_text().split())
    tasks = [t for t in T["tasks"] if t["scene"] in S4350]
    if len(tasks) != 244:
        raise RuntimeError(f"k10_v5 ∩ 4350 = {len(tasks)} 題，不是 244")
    if a.cells:
        cs = a.cells.split(",")
        if set(cs) - {t["cell"] for t in tasks}:
            raise ValueError(f"不存在的格：{set(cs) - {t['cell'] for t in tasks}}")
        tasks = [t for t in tasks if t["cell"] in cs]
    if a.per_cell:
        tasks = [t for t in tasks if sorted(x["rank"] for x in tasks if x["cell"] == t["cell"]).index(t["rank"]) < a.per_cell]
    out_root = EV / a.out_root
    outp = lambda t: out_root / t["scene"] / f"{t['key'][:16]}.json"
    todo = [t for t in tasks if not (a.skip_done and outp(t).exists())]
    for t in todo:
        if outp(t).exists():
            raise FileExistsError(outp(t))
    print(f"選 {len(tasks)} 題，待跑 {len(todo)} 題", flush=True)
    pv = SCR.check_mg()
    hdr = V3.header()
    LC.URL = a.url
    tok = AutoTokenizer.from_pretrained(GG.MODEL, local_files_only=True)
    wrap = lambda body: tok.apply_chat_template([{"role": "user", "content": body}], tokenize=False, add_generation_prompt=True)
    env = LC.info()
    if env["model"] != GG.MODEL or env["quant"] != GG.QUANT:
        raise RuntimeError(f"伺服器設定不符：{env}")
    names = {}
    for t in todo:
        if t["scene"] not in names:
            names[t["scene"]] = {x["key"]: x for x in json.loads((NAMES / t["scene"] / "names.json").read_text())["tasks"]}
    os.environ["ORACLE_PRELOAD"] = ",".join(sorted({t["scene"] for t in todo}))
    proc = PC.OracleProc(oracle_path=ORACLE)
    try:
        home = proc.ask(cmd="home")["q"]
        ex = build_example_sym(home)
        print("範例檢查通過（符號層；文字＝G-G v5）", flush=True)
        for n_done, t in enumerate(todo):
            sc = t["scene"]
            gsg, _, gsgp = GG.load_sg(t, home, sha)                      # G-G 場景圖（只取名稱 id 與 GT 名稱）
            if SN.ids(gsg)[t["a"]] != t["id_a"] or SN.ids(gsg)[t["b"]] != t["id_b"]:
                raise RuntimeError(f"{sc}: 名稱與題目不符")
            psgp = PPSG / sc / "scene_graph.json"
            psg, s0 = PC.load(psgp, home)
            nm = names[sc][t["key"]]
            idl, p2n = ids_pp(gsg, psg, t, nm)
            sgt = sg_text_pp(psg, idl)
            gname = [n["name"] for n in gsg["nodes"]]
            goal, gstat = goal_pred(t, psg, nm)
            base = dict({k: v for k, v in t.items() if k not in ("screen", "phys")}, ids=idl, clip_named=p2n, clip_items=nm["items"],
                        scene_graph_text=sgt, goal_pred=None if goal is None else list(goal), goal_status=gstat,
                        gt_map_for_attribution=[psg["gt_map"][gname[t["a"]]], psg["gt_map"][gname[t["b"]]]])
            if True:
                goals = [goal] if goal is not None else [(nm_b := {x["gt_index"]: x["node"] for x in nm["items"]}[t["b"]], nm_b)]
                rs = proc.ask(cmd="reset"); hc = proc.ask(cmd="home_check", scene=sc)
                if not hc["valid"]:
                    raise RuntimeError(f"{sc}: home_check 不通過")
                T0 = time.perf_counter(); fbs, rounds = [], []
                orc = PC.Oracle(proc, sc, len(idl)); prompt_r1 = None
                for r in range(PL.MAX_ROUNDS):
                    body = V3.prompt_body(hdr, ex, t["instruction"], sgt, fbs)
                    if r == 0:
                        prompt_r1 = body
                        if a.print_prompt:
                            print(f"===== {t['cell']}#{t['rank']} {sc} 第 1 輪題目段 =====\n" + body[len(hdr + "\n\nExample 1:\n" + ex):] + "\n===== 以上 =====", flush=True)
                    text = wrap(body)
                    Lt = len(tok(text, add_special_tokens=False)["input_ids"])
                    if Lt + V3.MAX_NEW > PL.CTX_LIMIT:
                        raise ValueError(f"{sc} round {r + 1}: prompt {Lt} + {V3.MAX_NEW} > {PL.CTX_LIMIT}")
                    Tg = time.perf_counter(); g = LC.generate(text, V3.MAX_NEW); t_gen = time.perf_counter() - Tg
                    if g["prompt_tokens"] != Lt:
                        raise RuntimeError(f"遠端 prompt_tokens {g['prompt_tokens']} != 本機 {Lt}")
                    raw, n_out = g["raw"], g["out_tokens"]
                    plan, lenient_used = G12.parse_lenient(raw)
                    Tc = time.perf_counter(); ck = SF2.sp_check(plan, psg, s0, goals, orc, PC, idl); t_check = time.perf_counter() - Tc
                    co = ck["check_o"]
                    rounds.append(dict(lenient_json_used=lenient_used, prompt_tokens=Lt, out_tokens=n_out, hit_max_new=n_out >= V3.MAX_NEW,
                                       trace_in=fbs[:-1][-V3.TRACE_KEEP:] + fbs[-1:], raw=raw, plan=plan, executable=ck["executable"], correct=ck["correct"],
                                       feedback=ck["feedback"], unknown_names=ck["unknown_names"],
                                       check_o=co if (co["feasible"] or (goal is None and ck["executable"])) else G17.strip_traj(co), t_gen=t_gen, t_check=t_check))
                    print(f"{sc} [{t['type']}] r{r + 1} tok={Lt} out={n_out} 可執行={ck['executable']} 正確={ck['correct']} "
                          f"plan={json.dumps(plan)} fb={ck['feedback']} (gen {t_gen:.1f}s check {t_check:.1f}s)", flush=True)
                    if ck["correct"] or (goal is None and ck["executable"]):
                        break
                    fbs.append(GG.task_feedback_nr(plan, ck, goals, idl, s0[1]) if ck["executable"] else V3.trunc(ck["feedback"]))
                    rounds[-1]["feedback_out"] = fbs[-1]
                last = rounds[-1]
                rec = dict(base, stage="planned" if goal is not None else "planned_goal_unresolved", goals=None if goal is None else [list(goal)], reset=rs, home=hc,
                           executable=any(x["executable"] for x in rounds), correct=last["correct"], first_executable=rounds[0]["executable"],
                           first_correct=rounds[0]["correct"], n_rounds=len(rounds), final_plan=last["plan"], prompt_r1=prompt_r1, rounds=rounds,
                           oracle_llm=orc.log, t_total=time.perf_counter() - T0)
            outp(t).parent.mkdir(parents=True, exist_ok=True)
            outp(t).write_text(json.dumps(dict(task=rec, build_meta=dict(
                script="llm_label/experiments/task_design_20261115/plan_formal_pp_bbox.py", task_feedback="(Task: " + GG.TASK_NR + ")", spec="llm_label/experiments/task_design_20261115/SPEC_pp_llm_bbox.md", pp_bbox_tag=TAG, base_script="plan_formal_pp_v5c.py",
                built=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a), tasks_file=str(TASKS.relative_to(REPO)),
                tasks_built=T["build_meta"]["built"], model=GG.MODEL, quant=GG.QUANT, env=env, server_url=a.url, decode=json.dumps(V3.GEN_KW),
                max_rounds=PL.MAX_ROUNDS, ctx_limit=PL.CTX_LIMIT, lenient_json=True, header=hdr, example=ex,
                scene_graph=str(psgp.relative_to(REPO)), scene_graph_meta=psg.get("build_meta"), names=str((NAMES / sc / "names.json").relative_to(REPO)),
                gt_scene_graph_for_ids=str(gsgp.relative_to(REPO)), checker="llm_label/plan_check_g17s_fast_round_official.py（經 sp_names_formal.sp_check）",
                oracle=str(ORACLE.relative_to(REPO)), move_group_params=pv, ros_domain_id=os.environ.get("ROS_DOMAIN_ID"), home_deg=home,
                goal_rule="goal_pred：B、name 型 A＝CLIP；描述型 A＝describe_v2.resolve 公式套預測場景圖（錨點＝CLIP）；不成立 → 第一個可執行計畫即停；不用 gt_map",
                limits="回饋 (Task: …) 透露 gt_map 節點 id（同 G-G 回饋規則）；疊得穩不穩不檢查（物理另做）")), indent=1, ensure_ascii=False))
            print(f"[{n_done + 1}/{len(todo)}] {t['cell']}#{t['rank']} {sc} [{t['type']}] → {rec['stage']} 可執行={rec['executable']} 正確={rec['correct']}；"
                  f"{rec['n_rounds']} 輪", flush=True)
    finally:
        proc.close()


if __name__ == "__main__":
    main()
