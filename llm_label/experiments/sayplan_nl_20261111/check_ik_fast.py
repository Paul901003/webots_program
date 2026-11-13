#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""check_ik_fast.py — 規格 B 驗證 1、2：解析 IK（exec/ik_ur5e_webots.py）對照 Webots FK 與原數值 IK（使用者 2026-11-11「開始」）。
驗證 1（不需 MoveIt）：關節範圍內隨機 10,000 組（rng seed 0）→ FK 得 T → 解析 IK；斷言原角度在解中（各軸差 < 1e-6 度），
  且每個解代回 FK 位置誤差 < 1e-9 m、旋轉矩陣元素誤差 < 1e-9。
驗證 2（需 MoveIt，ROS_DOMAIN_ID=59）：重放 v3 試跑 28 個 oracle 請求（同 profile_oracle.py），把 C.ik_all 包一層：
  照舊回傳原數值 IK（ik_all_fixed）結果（流程與 gate 不變，並斷言與紀錄相同），同時算解析 IK，逐次比對：
  ① 數值解是否全在解析解中（各軸 < 0.01 度）② 解析多出的解（數值漏掉）③ 排序後第一個解是否相同；記兩者耗時。
輸出：stdout 摘要；同資料夾 check_ik_fast.json（逐次比對）。
"""
import glob
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label" / "exec"))
import ik_ur5e_webots as IK              # noqa: E402

G = IK.G
lo, hi = G._joint_bounds_rad()
rng = np.random.default_rng(0)
worst_p = worst_r = worst_q = 0.0; miss = 0; nsol = []
T0 = time.perf_counter()
for _ in range(10000):
    q = lo + rng.random(6) * (hi - lo)
    T = G.webots_tool_slot_transform_world(list(q))
    S = [q_ for q_, ex in IK.solve(T) if ex]
    nsol.append(len(S))
    if not S:
        miss += 1; continue
    d = min(max(abs(math.degrees(a - b)) for a, b in zip(s, q)) for s in S)
    worst_q = max(worst_q, d)
    if d >= 1e-6:
        miss += 1
    for s in S:
        Ts = G.webots_tool_slot_transform_world(list(s))
        worst_p = max(worst_p, float(np.abs(Ts[:3, 3] - T[:3, 3]).max())); worst_r = max(worst_r, float(np.abs(Ts[:3, :3] - T[:3, :3]).max()))
t1 = time.perf_counter() - T0
print(f"驗證1：10000 組；原角度未出現 {miss}；原角度最大差 {worst_q:.2e} 度；解 FK 位置誤差最大 {worst_p:.2e} m、旋轉 {worst_r:.2e}；"
      f"每組解數分布 {dict(zip(*np.unique(nsol, return_counts=True)))}；奇異略過 {IK.SINGULAR[0]}；耗時 {t1:.1f}s（含 FK 驗算）")
if miss or worst_p > 1e-9 or worst_r > 1e-9:
    raise SystemExit("驗證1 未通過")
if len(sys.argv) > 1 and sys.argv[1] == "--only1":
    raise SystemExit(0)

import grasp_oracle_g17h_lazy_mm2_sgw  # noqa: E402,F401
import grasp_oracle_g17c as O17c        # noqa: E402
import faithful as F                    # noqa: E402
import faithful_v2 as F2                # noqa: E402
import grasp_g17 as G17                 # noqa: E402
import grasp_gen_v3 as GG3              # noqa: E402
import grasp_oracle_g11 as O11          # noqa: E402

C = G17.C
num = C.ik_all                           # ik_all_fixed（數值）
rec = []


def both(T_t, q_prev):
    t0 = time.perf_counter(); a = num(T_t, q_prev); tn = time.perf_counter() - t0
    t0 = time.perf_counter(); b = IK.ik_all(T_t, q_prev); ta = time.perf_counter() - t0
    inb = [any(max(abs(x - y) for x, y in zip(s, o)) < 0.01 for o in b) for s in a]
    extra = [o for o in b if not any(max(abs(x - y) for x, y in zip(s, o)) < 0.01 for s in a)]
    rec.append(dict(n_num=len(a), n_ana=len(b), num_all_in_ana=all(inb), n_num_missing=inb.count(False), n_extra=len(extra),
                    first_same=(len(a) == 0 and len(b) == 0) or (bool(a) and bool(b) and max(abs(x - y) for x, y in zip(a[0], b[0])) < 0.01),
                    t_num=tn, t_ana=ta, num=a, ana=b, q_prev=list(q_prev)))
    return a


C.ik_all = both
reqs = []
for f in sorted(glob.glob(str(REPO / "data/eval/llm_label_plan_sp_p1_8b_pilot_v3/*/plans.json"))):
    for t in json.loads(Path(f).read_text())["tasks"]:
        reqs += t["oracle_llm"]
Sv = F2.Server(); Gr = G17.Gripper(Sv); cache = {}
try:
    for d in reqs:
        sc, x = d["scene"], int(d["target"]); present = sorted(set(map(int, d["present"])))
        moved = {int(k): v for k, v in d["moved"].items()}; on = {(int(a), int(b)) for a, b in d["on"]}
        if sc not in cache:
            sg, meshes, _ = GG3.load_scene(sc); cache[sc] = (sg, meshes)
        sg, meshes = cache[sc]
        sg2, m2 = O11.apply(sg, meshes, moved, on)
        objs = {i: F.obj_msg(f"O{i}", m2[i], C.BASE) for i in m2}
        if d["cmd"] == "grasp":
            res = G17.grasp(Sv, Gr, x, present, sg2, m2, objs, d["q"])
        elif d["dest"] == "table":
            res = O17c.place_slot(Sv, x, present, sg2, m2, objs, moved, d["q"], d["grip"])
        else:
            j = int(d["dest"]); res = G17.place(Sv, x, present, m2, objs, d["q"], d["grip"], G17.dd_on(m2, sg2, x, j))
        if res.get("graspable", res.get("ok")) != d.get("graspable", d.get("ok")) or res.get("gate") != d.get("gate"):
            raise RuntimeError(f"重放結果與紀錄不同：{sc} {d['cmd']} O{x}")
finally:
    Sv.close()
n = len(rec)
print(f"驗證2：IK 呼叫 {n} 次；數值解全在解析解中 {sum(r['num_all_in_ana'] for r in rec)}/{n}（漏的數值解共 {sum(r['n_num_missing'] for r in rec)}）；"
      f"解析多出解的呼叫 {sum(r['n_extra'] > 0 for r in rec)}/{n}（多出共 {sum(r['n_extra'] for r in rec)} 解）；排序第一解相同 {sum(r['first_same'] for r in rec)}/{n}；"
      f"耗時 數值 {sum(r['t_num'] for r in rec):.2f}s vs 解析 {sum(r['t_ana'] for r in rec):.3f}s；退回數值 IK {IK.FALLBACK[0]} 次")
(Path(__file__).with_suffix(".json")).write_text(json.dumps(rec, indent=1, default=lambda v: v.item() if hasattr(v, "item") else str(v)))
import stage1b_cartesian as B           # noqa: E402
for k, r in enumerate(rec):
    if r["n_num_missing"] or not r["first_same"]:
        print(f"[呼叫 {k}] 數值 {len(r['num'])} 解、解析 {len(r['ana'])} 解；q_prev={np.round(r['q_prev'], 2).tolist()}")
        for s in r["num"]:
            near = min(r["ana"], key=lambda o: max(abs(x - y) for x, y in zip(s, o))) if r["ana"] else None
            dd = max(abs(x - y) for x, y in zip(s, near)) if near else None
            print(f"   數值解 {np.round(s, 3).tolist()}  最近解析解差 {dd}")
        for s in r["ana"]:
            print(f"   解析解 {np.round(s, 3).tolist()}")
