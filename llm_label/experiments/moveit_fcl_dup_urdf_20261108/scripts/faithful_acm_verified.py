"""faithful_acm_verified.py — 【已證實無效，僅供重現 RESULT §10.1】faithful.Server 加上「設完 ACM 立刻讀回確認」。
規則設完當下都在、約 0.26 s 後才被 MoveIt 合併時刪掉，所以立即讀回永遠通過（12/12 重試 0 次仍遺失）。正式修法見 faithful_v2.py。
原放在 llm_label/exec/（未曾 commit，2026-11-08 移到這裡）。acm_verify_test.py / acm_loss_time.py import 這支。"""
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F

READER = Path("/home/cho/webots_program_arm/llm_label/exec/acm_reader.py")
TABLE = "table_link"
RETRY_WAIT = 0.5
MAX_RETRY = 3


class VerifiedServer(F.Server):
    def __init__(self, verbose=True):
        super().__init__()
        self.r = subprocess.Popen(["/usr/bin/python3.12", str(READER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        line = self.r.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"acm_reader 未就緒：{line!r}")
        self.verbose = verbose
        self.acm_log = []

    def read_acm(self):
        self.r.stdin.write("get\n"); self.r.stdin.flush()
        d = json.loads(self.r.stdout.readline())
        if "error" in d:
            raise RuntimeError(d["error"])
        return d

    def missing(self, extra):
        d = self.read_acm(); N = d["names"]; idx = {x: i for i, x in enumerate(N)}
        need = {tuple(p) for p in extra} | {(TABLE, o) for o in d["world"] if o.startswith("O") and o[1:].isdigit()}
        miss = []
        for a, b in sorted(need):
            for x, y in ((a, b), (b, a)):
                if x not in idx or y not in idx or not d["enabled"][idx[x]][idx[y]]:
                    miss.append((x, y))
        return need, miss

    def acm(self, extra=()):
        extra = [tuple(p) for p in extra]
        hist = []
        for k in range(MAX_RETRY + 1):
            if k:
                time.sleep(RETRY_WAIT)
            super().acm(extra)
            need, miss = self.missing(extra)
            hist.append(miss)
            if not miss:
                break
        rec = dict(extra=extra, n_need=len(need), retries=len(hist) - 1, missing_each=hist)
        self.acm_log.append(rec)
        if self.verbose:
            print(f"[ACM] 要求 {len(need)} 對（extra {len(extra)}），重試 {rec['retries']} 次"
                  + ("" if rec["retries"] == 0 else f"，各次缺漏 {hist}"), file=sys.stderr, flush=True)
        if hist[-1]:
            raise RuntimeError(f"ACM 寫入後讀回仍缺 {hist[-1]}（已重試 {MAX_RETRY} 次）")

    def close(self):
        self.r.stdin.close(); self.r.wait(timeout=10)
        super().close()
