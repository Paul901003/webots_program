#!/home/cho/.pyenv/versions/llava/bin/python3
"""w_plan_pp_r8d.py — R8d 規劃（SPEC_R8c_home_return.md §7.3）。★ 新檔（2026-12-16）。w_plan_pp_r8c.py、w_plan_pp_r8.py 與規劃程式不改。
＝ w_plan_pp_r8c.py 原樣 exec，原始碼在記憶體內換三處（各斷言恰好一次）：
  1. oracle 換 w_oracle_pp_real_r8d.py（啟動時不預載場景；新指令 load_scene）。
  2. 在 _r8c_patch(P) 之後、maxw1285 主程式之前插入 _r8d_hook(P)（預熱＋等 go）：
     a. tokenizer 先載（P.GG.MODEL, local_files_only=True），AutoTokenizer.from_pretrained 對同參數回傳這一份（main 內的呼叫拿到同一物件）。
     b. 先啟動 oracle 子程序（ORACLE_PRELOAD 清空 → import 鏈、夾爪標定、READY）。P.PC.OracleProc 換成工廠：main 呼叫時斷言 oracle 路徑相同，
        依 main 設的 ORACLE_PRELOAD 對每個場景送 load_scene（＝原預載同一函式），回傳這個已啟動的程序；其 close 延到常駐結束。
     c. 等 GO_FLAG 旗標（同 wait_go.sh：ABORT → rc 3）。
  3. main 結束後（規劃紀錄已寫）：寫 E2E_RUN/plan_main_done.json，不結束，常駐處理回家請求：
     E2E_RUN/home_req/<id>.req.json {q_deg} → oracle go_home（present＝空：使用者已人工清場，不放任何物體）→ <id>.plan.json；
     E2E_RUN/session_stop 出現即關 oracle、結束（run_with_move_group 再關 move_group）。
prompt、範例、6 輪、回饋、判定、檢查器、oracle 規則一字不改。環境變數：同 w_plan_pp_r8c，另 GO_FLAG（旗標檔）。"""
import json, os, sys, time
from pathlib import Path

T0 = time.time()
RUN = Path(os.environ["E2E_RUN"]).resolve(); GO = Path(os.environ["GO_FLAG"])
ORACLE = Path(__file__).resolve().parent / "w_oracle_pp_real_r8d.py"
ST = {}


def log(msg):
    print(f"[w_plan_pp_r8d] +{time.time() - T0:.2f}s {msg}", flush=True)


def _r8d_hook(P):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(P.GG.MODEL, local_files_only=True)
    fp0 = AutoTokenizer.from_pretrained

    def fp(name, **k):
        if name == P.GG.MODEL and k == {"local_files_only": True}:
            return tok
        return fp0(name, **k)
    AutoTokenizer.from_pretrained = fp
    log("tokenizer 已載")
    os.environ["ORACLE_PRELOAD"] = ""
    proc = P.PC.OracleProc(oracle_path=ORACLE); close0 = proc.close; proc.close = lambda: log("main 要求關 oracle → 延到常駐結束")
    ST.update(proc=proc, close0=close0)
    log("oracle 已就緒（未載入場景）")
    OP0 = P.PC.OracleProc

    def factory(oracle_path):
        if Path(oracle_path).resolve() != ORACLE:
            raise RuntimeError(f"main 要的 oracle {oracle_path} 不是預先啟動的 {ORACLE}")
        for sc in filter(None, os.environ.get("ORACLE_PRELOAD", "").split(",")):
            r = proc.ask(cmd="load_scene", scene=sc); ST.setdefault("scenes", []).append(sc)
            log(f"load_scene {sc}：{r['n_nodes']} 節點、{r['t']} s")
        if not ST.get("scenes"):
            raise RuntimeError("main 沒設 ORACLE_PRELOAD")
        P.PC.OracleProc = OP0
        return proc
    P.PC.OracleProc = factory
    log("預熱完成，等 GO")
    while not GO.exists():
        time.sleep(0.05)
    if "ABORT" in GO.read_text():
        log("收到 ABORT"); close0(); sys.exit(3)
    log("收到 GO")


def resident():
    proc = ST["proc"]; sc = ST["scenes"][0]; qd = RUN / "home_req"; qd.mkdir(exist_ok=True); done = set()
    log(f"常駐：回家請求目錄 {qd}")
    try:
        while not (RUN / "session_stop").exists():
            for f in sorted(qd.glob("*.req.json")):
                if f.name in done:
                    continue
                done.add(f.name); req = json.loads(f.read_text()); t0 = time.perf_counter()
                try:
                    r = proc.ask(cmd="go_home", scene=sc, present=[], moved={}, on=[], q=[float(v) for v in req["q_deg"]])
                except Exception as e:   # noqa: BLE001
                    r = dict(ok=False, error=f"{type(e).__name__}: {e}")
                r.update(t_req=round(time.perf_counter() - t0, 3), objects="無（present 空）", script="w_plan_pp_r8d.resident")
                out = f.with_name(f.name.replace(".req.json", ".plan.json")); tmp = out.with_suffix(".tmp")
                tmp.write_text(json.dumps(r)); tmp.rename(out)
                log(f"回家請求 {f.name}：ok={r.get('ok')} {r['t_req']} s")
            time.sleep(0.05)
    finally:
        ST["close0"](); log("oracle 已關，結束")


W = Path(__file__).resolve().parent / "w_plan_pp_r8c.py"
s = W.read_text()
for old, new in (("'/ \"w_oracle_pp_real_r8c.py\")'", "'/ \"w_oracle_pp_real_r8d.py\")'"),
                 ("'_r8c_patch(P)\\nF = TD", "'_r8c_patch(P); _r8d_hook(P)\\nF = TD"),
                 ('"_r8c_patch": _r8c_patch})', '"_r8c_patch": _r8c_patch, "_r8d_hook": _r8d_hook})')):
    if s.count(old) != 1:
        raise SystemExit(f"w_plan_pp_r8c.py 找不到恰好一處：{old}")
    s = s.replace(old, new)
g = {"__name__": "__main__", "__file__": str(W), "_r8d_hook": _r8d_hook}
try:
    exec(compile(s, str(W), "exec"), g)
except BaseException as e:
    (RUN / "plan_main_done.json").write_text(json.dumps(dict(rc=1, error=repr(e))))
    if "close0" in ST:
        ST["close0"]()
    raise
(RUN / "plan_main_done.json").write_text(json.dumps(dict(rc=0, scenes=ST.get("scenes"), t=round(time.time() - T0, 2))))
log("main 結束（規劃紀錄已寫）")
resident()
