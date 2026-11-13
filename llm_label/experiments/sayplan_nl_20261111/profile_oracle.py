#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""profile_oracle.py — 檢查（oracle）時間分段量測（使用者 2026-11-11「把檢查加速」；只量時間，不改任何結果、不寫任何 oracle 檔）。
請求來源：data/eval/llm_label_plan_sp_p1_8b_pilot_v3/*/plans.json 的 oracle_llm（v3 試跑 6 題實際送出的 grasp/place 請求，原樣重放）。
執行方式：import grasp_oracle_g17h_lazy_mm2_sgw（套用與正式 oracle 相同的 patch），請求處理照 grasp_oracle_g17c.main 同一段程式碼
  （load_scene → O11.apply → obj_msg → G17.grasp / place_slot / G17.place），外包 cProfile；場景快取同 main（每場景載一次）。
一致性：每個請求重放結果的 graspable/ok 與 gate 必須與紀錄相同，否則 raise（確認量到的是同一件事）。
輸出：stdout 依累計時間排序的函式表；同資料夾 profile_oracle.prof（--fast：加速版 oracle，存 profile_oracle.fast.prof）。需 move_group（ROS_DOMAIN_ID=59）。
"""
import cProfile
import glob
import json
import pstats
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label" / "exec"))
FAST = "--fast" in sys.argv
if FAST:
    import grasp_oracle_g17h_lazy_mm2_sgw_fast  # noqa: E402,F401  （加速版：解析 IK 等）
else:
    import grasp_oracle_g17h_lazy_mm2_sgw  # noqa: E402,F401  (import 即套用 g17h_lazy_mm2 + sgw)
import grasp_oracle_g17c as O17c        # noqa: E402
import faithful as F                    # noqa: E402
import faithful_v2 as F2                # noqa: E402
import grasp_g17 as G17                 # noqa: E402
import grasp_gen_v3 as GG3              # noqa: E402
import grasp_oracle_g11 as O11          # noqa: E402
import numpy as np                      # noqa: E402

reqs = []
for f in sorted(glob.glob(str(REPO / "data/eval/llm_label_plan_sp_p1_8b_pilot_v3/*/plans.json"))):
    for t in json.loads(Path(f).read_text())["tasks"]:
        reqs += t["oracle_llm"]
print(f"重放請求 {len(reqs)}（grasp {sum(r['cmd'] == 'grasp' for r in reqs)}、place {sum(r['cmd'] == 'place' for r in reqs)}）", flush=True)

S = F2.Server(); Gr = G17.Gripper(S); C = G17.C; cache = {}
prof = cProfile.Profile(); per = []
try:
    for d in reqs:
        T0 = time.perf_counter()
        prof.enable()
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
            res = O17c.place_slot(S, x, present, sg2, m2, objs, moved, d["q"], json.loads(d["grip"]) if isinstance(d["grip"], str) else d["grip"])
        else:
            j = int(d["dest"]); dd = G17.dd_on(m2, sg2, x, j)
            res = G17.place(S, x, present, m2, objs, d["q"], json.loads(d["grip"]) if isinstance(d["grip"], str) else d["grip"], dd)
        prof.disable()
        dt = time.perf_counter() - T0
        k_new = res.get("graspable", res.get("ok")); k_old = d.get("graspable", d.get("ok"))
        if k_new != k_old or res.get("gate") != d.get("gate"):
            raise RuntimeError(f"重放結果與紀錄不同：{sc} {d['cmd']} O{x} 新 {k_new}/{res.get('gate')} 舊 {k_old}/{d.get('gate')}")
        per.append((d["cmd"], sc, x, dt))
finally:
    S.close()
print("每請求時間（重放）：")
for c, sc, x, dt in per:
    print(f"  {c:5s} {sc} O{x} {dt:.2f}s")
print(f"合計 {sum(p[3] for p in per):.1f}s")
prof.dump_stats(str(Path(__file__).with_suffix(".fast.prof" if FAST else ".prof")))
st = pstats.Stats(prof); st.sort_stats("cumulative").print_stats(45)
st.sort_stats("tottime").print_stats(25)
