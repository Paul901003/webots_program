#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_totg_c6.py — 驗證 C 類 6 題（ValidateSolution 擋下 RRT 路徑）是否因 TOTG path_tolerance（削圓角偏離已檢查路徑）。
（使用者 2026-11-14「好」）⚠ 題目設計不夠嚴謹，暫時驗證。規則不改。
做法：取 recheck_qwen_box3cm_prep_v2.json 中這 6 題 oracle_log 最後一筆（失敗的 place 請求），用同一個 oracle
  （exec/grasp_oracle_g17h_lazy_mm2_sgw_fast_box3.py）在行程內重播，每題前 reset。連到哪個 move_group 由 ROS_DOMAIN_ID 決定：
  59＝path_tolerance 0.1（預設，對照）；60＝planning_camfix_nodup_validate_totg_launch.py、LLM_TOTG_PATH_TOL=0.01。
  執行前讀回 /move_group 的 ompl.totg.path_tolerance 寫進輸出（--expect-tol 不符則 raise）。
輸出：同資料夾 diag_totg_c6_<tag>.json（已存在則 raise）：每題 ok、gate、各 RRT 嘗試（ok、error_code、planning_time）、成功時 RRT 段點數與時長。
"""
import argparse
import io
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "recheck_qwen_box3cm_prep_v2.json"
C6 = ["stkb4_scene0364#0", "stkb4_scene0364#2", "stkb4_scene0389#2", "stkb5_scene0157#0", "stkb5_scene0157#1", "stkb5_scene0157#2"]
ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--expect-tol", type=float, required=True)
A = ap.parse_args()
OUT = HERE / f"diag_totg_c6_{A.tag}.json"
if OUT.exists():
    raise RuntimeError(f"{OUT} 已存在")
tol = subprocess.run(["ros2", "param", "get", "/move_group", "ompl.totg.path_tolerance"], capture_output=True, text=True).stdout.strip()
if f"{A.expect_tol}" not in tol:
    raise RuntimeError(f"move_group path_tolerance 讀回 {tol!r}，預期 {A.expect_tol}")
rows = {f'{r["scene"]}#{r["task_index"]}': r for r in json.loads(SRC.read_text())["rows"]}
ROWS = [rows[k] for k in C6]
if any(r["correct"] for r in ROWS):
    raise RuntimeError("C6 中有題目原本是 correct")
os.environ["ORACLE_PRELOAD"] = ",".join(sorted({r["scene"] for r in ROWS}))
sys.path.insert(0, str(HERE.parents[1] / "exec"))
import grasp_oracle_g17h_lazy_mm2_sgw_fast_box3 as OB3  # noqa: E402
import grasp_oracle_g17c as O17c                        # noqa: E402


def lines():
    for R in ROWS:
        yield json.dumps(dict(cmd="reset")) + "\n"
        e = R["oracle_log"][-1]
        if e["cmd"] != "place":
            raise RuntimeError(f"{R['scene']} 最後請求不是 place")
        yield json.dumps({k: e[k] for k in ("cmd", "scene", "target", "present", "moved", "on", "q", "grip", "dest") if k in e}) + "\n"


class Tap(io.TextIOBase):
    def __init__(self):
        self.buf, self.out = "", []

    def write(self, s):
        self.buf += s
        while "\n" in self.buf:
            ln, self.buf = self.buf.split("\n", 1)
            if ln.strip() and ln.strip() != "READY":
                r = json.loads(ln)
                if "removed" not in r:
                    self.out.append(r)
        return len(s)


def main():
    tap = Tap(); real = sys.stdout
    sys.stdin = OB3._Stdin(lines()); sys.stdout = tap
    try:
        O17c.main()
    finally:
        sys.stdout = real
    if len(tap.out) != len(ROWS):
        raise RuntimeError(f"回應數 {len(tap.out)} != {len(ROWS)}")
    res = []
    for k, r in zip(C6, tap.out):
        if "error" in r:
            raise RuntimeError(f"{k}：{r['error']}")
        rrt = [s for s in r.get("traj", []) if s["kind"] == "rrt"]
        res.append(dict(task=k, ok=r["ok"], gate=r["gate"], plan_attempts=r.get("plan_attempts"),
                        rrt_n_points=[len(s["points"]) for s in rrt], rrt_duration=[s["times"][-1] for s in rrt]))
        print(f"{k} ok={r['ok']} gate={r['gate']} RRT嘗試={[[ (t['ok'], t['error_code'], round(t['planning_time'],3)) for t in c] for c in r.get('plan_attempts', [])]} "
              f"RRT點數={res[-1]['rrt_n_points']} 時長={res[-1]['rrt_duration']}", flush=True)
    OUT.write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, src=SRC.name, ros_domain=os.environ.get("ROS_DOMAIN_ID"),
                                                   path_tolerance_readback=tol, note="題目設計不夠嚴謹，暫時驗證"), rows=res), ensure_ascii=False))


if __name__ == "__main__":
    main()
