#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""live_demo_g17.py — 照 g17 檢查器存下的軌跡執行一題（RViz＋Webots），不重新規劃（使用者 2026-11-08 確認 g17 規格）。

讀 data/eval/<root>/<scene>/plans.json 中目標 (A, B) 那一題；最後一輪 feasible 的 check.trajectory：每步的段
  rrt / cartesian（關節點，送 RViz /display_planned_path 與 Webots line）、gripper（finger_to > 0 → Webots close，否則 open）。
印出每輪 prompt 對應的 LLM 回應與檢查回饋摘要（完整 prompt 在 plans.json build_meta.header＋examples）。
RViz 顯示不畫附著物體（軌跡本身與 MoveIt 檢查時相同）。
限制：Webots 是物理模擬，MoveIt 檢查通過不保證 Webots 夾得住/放得穩。
用法：llm_label/exec/live_demo_g17.py stkb3_scene0015 2 0 [--root llm_label_plan_stkb_g17_8b_pilot] [--no-webots] [--no-rviz]
"""
import argparse
import json
import socket
import subprocess
from pathlib import Path

import live_demo as LD                         # Link（RViz 子行程 / Webots TCP）

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene"); ap.add_argument("a", type=int); ap.add_argument("b", type=int)
    ap.add_argument("--root", default="llm_label_plan_stkb_g17_8b")
    ap.add_argument("--no-webots", action="store_true"); ap.add_argument("--no-rviz", action="store_true")
    ap.add_argument("--port", type=int, default=5577)
    a = ap.parse_args()
    P = json.loads((REPO / "data" / "eval" / a.root / a.scene / "plans.json").read_text())
    t = next(t for t in P["tasks"] if t["a"] == a.a and t["b"] == a.b)
    print(f"題目：{t['instruction']}（起始狀況 {t['condition']}）", flush=True)
    for i, r in enumerate(t["rounds"]):
        print(f"\n--- 第 {i + 1} 輪 LLM 回應 ---\n{r['raw']}\n--- 檢查：feasible={r['check']['feasible']} 回饋：{r['check']['feedback']}", flush=True)
    last = t["rounds"][-1]["check"]
    if not last["feasible"]:
        print("\n6 輪皆不可行，不執行", flush=True); return
    webots = rviz = None
    try:
        if not a.no_webots:
            webots = LD.Link(sock=socket.create_connection(("127.0.0.1", a.port), timeout=None))
            h = webots.ask(cmd="hello")
            if h["scene"] != a.scene:
                raise RuntimeError(f"Webots 開的是 {h['scene']}，不是 {a.scene}")
            print(f"Webots 物體初始位置 {h['objects']}", flush=True)
        if not a.no_rviz:
            p = subprocess.Popen([str(HERE / "rviz_traj_pub.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
            if p.stdout.readline().strip() != "READY":
                raise RuntimeError("rviz_traj_pub 未就緒")
            rviz = LD.Link(proc=p)
        for st in last["trajectory"]:
            print(f"\n動作 {st['action']}", flush=True)
            for s in st["segments"]:
                if s["kind"] == "gripper":
                    state = "close" if s["finger_to"] > 0 else "open"
                    print(f"  ▶ 夾爪 {state}（finger {s['finger_from']:.3f} → {s['finger_to']:.3f}）", flush=True)
                    if webots:
                        print(f"    Webots：物體 {webots.ask(cmd='gripper', label=st['action'], state=state)['objects']}", flush=True)
                    continue
                print(f"  ▶ {s['kind']} {len(s['points'])} 點", flush=True)
                if rviz:
                    rviz.ask(points=s["points"], times=s.get("times"), finger=s.get("finger", 0.0), attached=[])
                if webots:
                    w = webots.ask(cmd="line", label=st["action"], qs=s["points"][1:] or s["points"])
                    print(f"    Webots：到位={w['ok']} 最大關節誤差 {w['max_err_deg']}°；物體 {w['objects']}", flush=True)
        if webots:
            h1 = webots.ask(cmd="hello")
            print(f"\nWebots 物體位移（終−初，m）：{ {k: [round(b - c, 4) for c, b in zip(h['objects'][k], h1['objects'][k])] for k in h['objects']} }", flush=True)
    finally:
        for L in (rviz, webots):
            if L:
                L.close()


if __name__ == "__main__":
    main()
