#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17f_pose_check.py — g17f 第一步驗證（使用者 2026-11-09 確認）：只算夾取姿態（grasp_g17f.poses，純計算），不做手臂/路徑。
對象：data/eval/llm_label_g17e_lost_diag/replay.json 中 g17e 卡在 pick 的 44 題（g17c 可行）。狀態用該步請求的 moved/on/present。
① 比對：g17c 同一步選中的夾法（axis, θ, h, sign）在 g17f 算出的深度/合爪角 vs g17c。
② 驗算封閉式最深深度（fcl 獨立檢查，合爪 0…min(指墊碰 bbox 側面角, fc) 每 0.005 rad，與計算同範圍）：深度改淺者，s−0.5 mm 須不碰 bbox、s+0.5 mm 須碰。
③ 全部候選的關卡統計。只讀、只印；用法：ROS_DOMAIN_ID=59 本檔（需 move_group 提供 FK）。
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label" / "exec"))
import faithful_v2 as F2                       # noqa: E402
import grasp_g17 as G17                        # noqa: E402
import grasp_g17e as E                         # noqa: E402
import grasp_g17f as Ff                        # noqa: E402
import grasp_gen_v3 as GG3                     # noqa: E402
import grasp_oracle_g11 as O11                 # noqa: E402
import grasp_oracle_g17b as _O17b              # noqa: E402,F401


def verify(H, x, cd, mesh):
    """② 對改淺的候選：s∓0.5 mm 的 fcl 檢查。回傳 (淺側不碰, 深側碰)。"""
    u = np.asarray(cd["u"], float); a = np.asarray(cd["a"], float); k = x["sign"] * a
    bbo = Ff.box_obj(E.BBox(mesh)); fc = x["close_finger"] if x["gate"] is None else None
    if fc is None or not x["depth_limited"]:
        return None
    bb = E.BBox(mesh); Dl = H.Gr.shift(fc, u, a)
    ia = int(np.argmax(np.abs(bb.ax[:2] @ a))); sk = float(np.sign(bb.ax[ia] @ k))
    out = []
    for ds in (-5e-4, 5e-4):
        g = x["P"]["e"] + (x["depth"] + ds - Dl) * u + np.array([0, 0, x["delta"]])
        ga = float(bb.ax[ia] @ g)                                       # 與計算相同：bbox 只檢查到指墊碰 bbox 側面的角度
        bp, bm = sorted([sk * (bb.hi[ia] - ga), sk * (bb.lo[ia] - ga)], reverse=True)
        angb = H.pf.angle(bp, bm); fcb = 0.0 if angb is None else angb[0]
        out.append(any(Ff.hit(H.geoms, Ff.HAND, H.world(g, u, k, f), bbo) for f in Ff.fgrid_f(min(fcb, fc))))
    return (not out[0], out[1])


R = json.loads((REPO / "data/eval/llm_label_g17e_lost_diag/replay.json").read_text())["tasks"]
S = F2.Server(); Gr = G17.Gripper(S)
gates, ver = Counter(), Counter()
try:
    for k, r in R.items():
        fs = r["e"]["fail_step"]; L = r["e"]["log"][fs]
        if L["cmd"] != "grasp":
            continue
        ch = r["c"]["log"][fs]["chosen"]
        sg, meshes, _ = GG3.load_scene(r["scene"])
        sg2, m2 = O11.apply(sg, meshes, {int(a): v for a, v in L["moved"].items()}, {(int(a), int(b)) for a, b in L["on"]})
        xx = int(L["target"])
        good, allr, aux = Ff.poses(S, Gr, xx, sorted(map(int, L["present"])), sg2, m2)
        for x in allr:
            gates["skipped" if "skipped" in x else (x["gate"] or "ok")] += 1
            if "skipped" not in x and "P" in x and x.get("gate") is None:
                v = verify(aux["H"], x, x["cd"], m2[xx])
                if v is not None:
                    ver[v] += 1
        hit = [x for x in allr if "skipped" not in x and (x["axis"], x["theta"], x["h_sign"], x["sign"]) == (ch["axis"], ch["theta"], ch["h_sign"], ch["sign"])]
        if len(hit) != 1:
            raise RuntimeError(f"{k}: 找不到 g17c 選中候選（{len(hit)}）")
        x = hit[0]
        print(k, sg2["nodes"][xx]["name"][4:], f"{ch['axis']} θ{int(ch['theta'])} s{ch['sign']:+d}", x["gate"] or "ok",
              f"s0={x.get('depth_plan', np.nan) * 1e3:.1f}", f"s={x.get('depth', np.nan) * 1e3:.1f}", f"g17c={ch['depth'] * 1e3:.1f}",
              f"fc={x.get('close_finger', np.nan):.3f}", f"g17c_fc={ch['close_finger']:.3f}", f"pad={x.get('contact_links')}",
              f"it={x.get('iters')}", f"合格={len(good)}", sep="\t", flush=True)
finally:
    S.close()
print("\n③ 全部候選×±a 關卡：", dict(gates))
print("② 驗算（淺0.5mm不碰, 深0.5mm碰）：", {str(k): v for k, v in ver.items()})
