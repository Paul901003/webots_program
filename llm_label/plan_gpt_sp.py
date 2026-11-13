#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_gpt_sp.py — SayPlan 式自然語言任務，改用 GPT-4o（GitHub Models 免費額度）試跑（使用者 2026-11-11「先試跑gpt」）。
與 plan_llava_sp.py 唯一差別＝生成端：
  - prompt 文字逐字相同（plan_llava_sp.header / build_example / prompt_body；HEADER＋1 個範例＋題目＋場景圖＋trace＋第 2 輪起 NODUP_LINE），
    以單一 user 訊息送出，不加 Llama-3 chat 包裝。
  - API：GitHub Models chat completions，model=openai/gpt-4o，temperature 0，max_tokens 800；回傳的 model 欄與 usage 逐輪記錄。
    429 依 Retry-After 等待（≤120 s）重試，最多 3 次，否則 raise。
  - token 只從 ~/.config/gh_models_token 讀取，不印出、不寫入輸出。
題目選取、檢查器（sp_names.sp_check：名稱↔O<k>、只回饋不可執行、可執行即結束）、最多 6 輪、解析（G12.parse_lenient）、評估（可執行／正確）
  全同 plan_llava_sp.py。
傳到外部的內容：只有 prompt 文字（場景圖文字、指令、回饋），沒有影像。
輸出：data/eval/<out-root>/<scene>/plans.json（已存在則 raise）。
用法：ROS_DOMAIN_ID=59 llm_label/plan_gpt_sp.py --tasks data/eval/llm_label_tasks_sp_p1/tasks.json --out-root llm_label_plan_sp_p1_gpt4o_pilot \
        --types direction conj neg --per-type 2
"""
import argparse
import datetime
import json
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, OrderedDict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "llm_label"))
import plan_llava_sp as SP                    # noqa: E402  (header / build_example / prompt_body；import 不載模型)
from plan_llava_sp import PL, PC, G8, G12, G17, NR, SN, EX_SCENE   # noqa: E402

URL = "https://models.github.ai/inference/chat/completions"
MODEL = "openai/gpt-4o"
MAX_NEW = 800
TOKEN_FILE = Path.home() / ".config" / "gh_models_token"


def call(token, text):
    body = json.dumps(dict(model=MODEL, messages=[{"role": "user", "content": text}], temperature=0, max_tokens=MAX_NEW)).encode()
    req = urllib.request.Request(URL, data=body, method="POST", headers={
        "Authorization": f"Bearer {token}", "Content-Type": "application/json", "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            msg = e.read().decode(errors="replace")[:300]
            if e.code == 429 and attempt < 3:
                w = min(int(e.headers.get("Retry-After", "60") or 60), 120)
                print(f"  429 限流，等待 {w} s（第 {attempt + 1} 次）：{msg}", flush=True); time.sleep(w); continue
            raise RuntimeError(f"HTTP {e.code}：{msg}") from None
    raise RuntimeError("重試用盡")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--types", nargs="+")
    ap.add_argument("--per-type", type=int)
    a = ap.parse_args()
    if not TOKEN_FILE.is_file() or (TOKEN_FILE.stat().st_mode & 0o077):
        raise RuntimeError(f"{TOKEN_FILE} 不存在或權限不是 600")
    token = TOKEN_FILE.read_text().strip()
    T = json.loads((REPO / a.tasks).read_text()); recs_in = T["records"]
    if a.types:
        recs_in = [t for t in recs_in if t["type"] in a.types]
    if a.per_type:
        c = Counter(); keep = []
        for t in recs_in:
            if c[t["type"]] < a.per_type:
                c[t["type"]] += 1; keep.append(t)
        recs_in = keep
    by_scene = OrderedDict()
    for t in recs_in:
        if t["scene"] == EX_SCENE:
            raise ValueError(f"{t['scene']} 是範例場景")
        by_scene.setdefault(t["scene"], []).append(t)
    out_root = REPO / "data" / "eval" / a.out_root
    for sc in by_scene:
        if (out_root / sc).exists():
            raise FileExistsError(out_root / sc)
    hdr = SP.header()
    proc = PC.OracleProc(); n_call = 0
    try:
        home = proc.ask(cmd="home")["q"]
        ex, ex_meta = SP.build_example(proc, home)
        print(f"共 {len(recs_in)} 題、{len(by_scene)} 場景；範例檢查通過", flush=True)
        for sc, ts in by_scene.items():
            sg, s0 = PC.load(PL.SG_ROOT / sc / "scene_graph.json", home)
            if sg["build_meta"]["script"] != "llm_label/build_sg_stkb_world.py":
                raise RuntimeError(f"{sc} 場景圖來源不符")
            idl = SN.ids(sg); sgt = SN.sg_text(sg); N = len(idl); recs = []
            for t in ts:
                goals = [tuple(g) for g in t.get("goals", [(t["a"], t["b"])])]
                T0 = time.perf_counter(); fbs, rounds = [], []
                orc = PC.Oracle(proc, sc, N)
                for r in range(PL.MAX_ROUNDS):
                    text = SP.prompt_body(hdr, ex, t["instruction"], sgt, fbs)
                    Tg = time.perf_counter(); resp = call(token, text); t_gen = time.perf_counter() - Tg; n_call += 1
                    ch = resp["choices"][0]; raw = (ch["message"]["content"] or "").strip()
                    plan, lenient_used = G12.parse_lenient(raw)
                    Tc = time.perf_counter(); ck = SN.sp_check(plan, sg, s0, goals, orc, PC); t_check = time.perf_counter() - Tc
                    co = ck["check_o"]
                    rounds.append(dict(lenient_json_used=lenient_used, api_model=resp.get("model"), usage=resp.get("usage"),
                                       finish_reason=ch.get("finish_reason"), trace_in=list(fbs[-G8.TRACE_SIZE:]), raw=raw, plan=plan,
                                       executable=ck["executable"], correct=ck["correct"], feedback=ck["feedback"],
                                       unknown_names=ck["unknown_names"], check_o=co if co["feasible"] else G17.strip_traj(co),
                                       t_gen=t_gen, t_check=t_check))
                    print(f"{sc} [{t.get('type')}] r{r + 1} model={resp.get('model')} usage={resp.get('usage', {}).get('prompt_tokens')}/"
                          f"{resp.get('usage', {}).get('completion_tokens')} 可執行={ck['executable']} 正確={ck['correct']} "
                          f"plan={json.dumps(plan)} fb={ck['feedback']} (gen {t_gen:.1f}s check {t_check:.1f}s)", flush=True)
                    if ck["executable"]:
                        break
                    fbs.append(ck["feedback"])
                last = rounds[-1]
                recs.append(dict(t, goals=[list(g) for g in goals], executable=last["executable"], correct=last["correct"],
                                 first_executable=rounds[0]["executable"], first_correct=rounds[0]["correct"], n_rounds=len(rounds),
                                 final_plan=last["plan"], rounds=rounds, oracle_llm=orc.log, t_total=time.perf_counter() - T0))
                print(f"{sc} [{t.get('type')}] {t['instruction']} → 可執行={last['executable']} 正確={last['correct']}；生成 {len(rounds)} 次",
                      flush=True)
            (out_root / sc).mkdir(parents=True)
            (out_root / sc / "plans.json").write_text(json.dumps(dict(scene=sc, tasks=recs, build_meta=dict(
                script="llm_label/plan_gpt_sp.py", built=datetime.datetime.now().isoformat(timespec="seconds"), args=vars(a),
                api=URL, model_requested=MODEL, decode=dict(temperature=0, max_tokens=MAX_NEW), message="單一 user 訊息（無 system、無 Llama 包裝）",
                max_rounds=PL.MAX_ROUNDS, lenient_json=True, header=hdr, example=ex, **ex_meta, nodup_line=NR.NODUP_LINE,
                replan_input=f"每輪單一 user 訊息 + LLM³ trace（最多 {G8.TRACE_SIZE} 筆回饋）；可執行即結束",
                scene_graph_text=sgt, ids=idl, tasks_file=a.tasks, tasks_meta=T["build_meta"], home_deg=home,
                checker="llm_label/plan_check_g17s.py（經 sp_names.sp_check：名稱↔O<k>、無目標回饋）",
                oracle=str(PC.ORACLE.relative_to(REPO)) + "（FCL＋nodup，ROS_DOMAIN_ID=59）",
                scene_graph=str((PL.SG_ROOT / sc / "scene_graph.json").relative_to(REPO)), scene_graph_meta=sg.get("build_meta"),
                limits="疊得穩不穩不檢查；不在 Webots 執行；正確性由檢查器自動判定（SayPlan 為人判定）")), indent=1, ensure_ascii=False))
            print(f"寫入 {out_root / sc / 'plans.json'}", flush=True)
    finally:
        proc.close()
    print(f"API 呼叫 {n_call} 次")


if __name__ == "__main__":
    main()
