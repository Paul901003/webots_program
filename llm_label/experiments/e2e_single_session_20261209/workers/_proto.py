"""_proto.py — 常駐程序共用的一行一 JSON 協定（★ 新檔 2026-12-09，SPEC_stage4_runtime_flow.md 二）。只用標準庫（三個環境共用）。
啟動：init() 載入 → 回 {"ready":true,"load_sec":…,"gpu":…}；之後每行一個指令 {"cmd":…}，回 {"ok":true,"sec":…,…} 或 {"ok":false,"error":traceback}。
原程式的 print 全導到 stderr（log），stdout 只留協定。{"cmd":"quit"} 結束。"""
import json, os, sys, time, traceback


def serve(init, handlers, gpu=None):
    proto = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1); sys.stdout = os.fdopen(1, "w", buffering=1)

    def send(d):
        proto.write(json.dumps(d, ensure_ascii=False) + "\n"); proto.flush()
    t0 = time.time()
    try:
        st = init()
    except BaseException:
        send(dict(ready=False, error=traceback.format_exc())); raise
    send(dict(ready=True, load_sec=round(time.time() - t0, 3), gpu=gpu() if gpu else None, pid=os.getpid()))
    for line in sys.stdin:
        d = json.loads(line)
        if d["cmd"] == "quit":
            send(dict(ok=True, bye=True)); break
        t = time.time(); t_start = t
        try:
            r = handlers[d["cmd"]](st, d) or {}
            send(dict(ok=True, cmd=d["cmd"], id=d.get("id"), t_start=t_start, sec=round(time.time() - t, 3), gpu=gpu() if gpu else None, **r))
        except BaseException:
            send(dict(ok=False, cmd=d["cmd"], id=d.get("id"), error=traceback.format_exc()))


def torch_gpu():
    import torch
    return dict(alloc_mib=round(torch.cuda.memory_allocated() / 2**20, 1), peak_mib=round(torch.cuda.max_memory_allocated() / 2**20, 1),
                reserved_mib=round(torch.cuda.memory_reserved() / 2**20, 1))
