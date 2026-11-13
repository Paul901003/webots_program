#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""check_sweep_fast.py — 規格 B 驗證 3：grasp_g17f.sweep_t 新舊 _dot/_cross 逐位元比對（使用者 2026-11-11「開始」）。
重放 v3 試跑 28 個 oracle 請求（加速版 oracle），把 Ff.sweep_t 包一層：每次以原 _dot/_cross 與加速版各算一次，斷言結果完全相等（==，含 inf），
回傳原版結果（流程不變）；並斷言每個請求的可行判定與 gate 與紀錄相同。需 move_group（ROS_DOMAIN_ID=59）。
"""
import glob, json, sys, time
from pathlib import Path
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label" / "exec"))
import grasp_oracle_g17h_lazy_mm2_sgw_fast as OF   # noqa: E402
import grasp_oracle_g17c as O17c, faithful as F, faithful_v2 as F2, grasp_g17 as G17, grasp_gen_v3 as GG3, grasp_oracle_g11 as O11  # noqa: E402,E401
import grasp_g17f as Ff                              # noqa: E402
orig = Ff.sweep_t; n = [0, 0.0, 0.0]


def both(*a):
    Ff._dot, Ff._cross = OF._dot0, OF._cross0
    t0 = time.perf_counter(); r0 = orig(*a); n[1] += time.perf_counter() - t0
    Ff._dot, Ff._cross = OF._dot_fast, OF._cross_fast
    t0 = time.perf_counter(); r1 = orig(*a); n[2] += time.perf_counter() - t0
    if not (r0 == r1):
        raise RuntimeError(f"sweep_t 不相等：{r0!r} vs {r1!r}")
    n[0] += 1
    return r0


Ff.sweep_t = both
reqs = []
for f in sorted(glob.glob(str(REPO / "data/eval/llm_label_plan_sp_p1_8b_pilot_v3/*/plans.json"))):
    for t in json.loads(Path(f).read_text())["tasks"]:
        reqs += t["oracle_llm"]
S = F2.Server(); Gr = G17.Gripper(S); C = G17.C; cache = {}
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
            res = G17.grasp(S, Gr, x, present, sg2, m2, objs, d["q"])
        elif d["dest"] == "table":
            res = O17c.place_slot(S, x, present, sg2, m2, objs, moved, d["q"], d["grip"])
        else:
            j = int(d["dest"]); res = G17.place(S, x, present, m2, objs, d["q"], d["grip"], G17.dd_on(m2, sg2, x, j))
        if res.get("graspable", res.get("ok")) != d.get("graspable", d.get("ok")) or res.get("gate") != d.get("gate"):
            raise RuntimeError(f"重放結果與紀錄不同：{sc} {d['cmd']} O{x}")
finally:
    S.close()
print(f"驗證3：sweep_t {n[0]} 次全部逐位元相等；耗時 原版 {n[1]:.2f}s vs 加速版 {n[2]:.2f}s；28 請求可行判定與 gate 皆同紀錄")
