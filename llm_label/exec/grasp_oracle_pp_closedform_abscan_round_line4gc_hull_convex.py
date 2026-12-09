#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex.py — SPEC_grasp_convex_integrate.md（使用者 2026-11-22「好」）。★ 新檔；hull 版不改。
＝hull 版，唯一差別：夾取深度改由 grasp_convex_grasp.search 決定（取代 first_free 合爪後退、first_free 非指墊後退、line4 逐 1 mm 回掃）。
  1 伸入極限：同 hull 版 A（grasp_hull_ca.first_contact，全開夾爪 vs 目標＋其他＋支撐 hull、桌 R_CLEAR）；關卡 approach_start_collision／no_contact 不變。
  2–4：search(合爪 70 凸塊 × 其他／支撐 merge_boxes 方塊＋桌, 目標方塊, d_reach→S_BACK)。關卡名同 hull 版。
  回傳前重驗（不過 raise）：合爪合併剛體 free_at(其他＋支撐 hull＋桌) 不碰；_E_G 兩側都碰、first 為 None。
輸出欄位同 hull 版；g_backoff＝"convex"；convex＝跳躍紀錄與秒數。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull as HU   # noqa: E402
import grasp_hull_sweep as HS                                        # noqa: E402
import grasp_convex_grasp as CG                                      # noqa: E402

CFA, CA, LA, S1, GLA, Ff, OFF = HU.CFA, HU.CA, HU.LA, HU.S1, HU.GLA, HU.Ff, HU.OFF
CF = CFA.CF
_BOX = {}


def boxes(sc, z):
    if (sc, z) not in _BOX:
        _BOX[(sc, z)] = [(lo, hi) for _, lo, hi in HS.boxes_of(HU.shapes(sc)[int(z)])]
    o = HU.off(z)
    return [(lo + o, hi + o) for lo, hi in _BOX[(sc, z)]]


def geometry_convex(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl, C0, tm):
    ta = time.perf_counter()
    c = np.asarray(c, float); w = -np.asarray(u, float); oth = [z for z in present if z != x]
    T0 = S1.tcp_frame(c, u, k) @ H.Gr.X; Wb0 = T0 @ C0["relB"]
    hb = OFF.hand_body(T0, 0.0, Ff.GRIP_ALL)
    tm["A_mode"] = "hull_ca"; tm["B_mode"] = "convex"
    A = CA.first_contact(hb, w, HU.obs([x] + oth, GLA.R_CLEAR), CFA.S_BACK, CFA.A_LOW); tm["steps_A"] = A["it"]
    if A["d"] is None:
        return dict(gate="no_contact")
    if A["it"] == 0:
        return dict(gate="approach_start_collision", objs=[A["by"]])
    d_c, by_c = A["d"], A["by"]
    tm["t_A"] = time.perf_counter() - ta
    sc = HU.CUR["scene"]
    close = CG._pieces_world([m for L in CFA.MOVE for _, _, m in C0["pieces"][L]], Wb0)
    ob = [(lo, hi, 0.0, f"O{z}") for z in oth for lo, hi in boxes(sc, z)]
    _, tlo, thi = GLA.TABLE_BOX
    ob.append((tlo, thi, float(GLA.R_CLEAR), "table"))
    tb = [(lo, hi, 0.0, f"O{x}") for lo, hi in boxes(sc, x)]
    res = CG.search(H, C0, CF, CFA, Ff, c, u, k, d_c, float(CFA.S_BACK), close, ob, tb, mesh, hull_obj, sl, Wb0)
    tm["t_convex"] = res["t"]; tm["n_jumps"] = len(res["jumps"])
    cv = dict(jumps=[dict(j, d_from=float(j["d_from"]), d_to=None if j["d_to"] is None else float(j["d_to"])) for j in res["jumps"]],
              n_pairs_c2=res["n_pairs_c2"], steps_c2=res["steps_c2"], t=round(res["t"], 4))
    base = dict(d_contact=d_c, contact_by=by_c, convex=cv)
    if res["d_c2"] is not None:
        base.update(d_backoff=res["d_c2"], backoff_by=res["by_c2"])
    first = res["jumps"][0]["link"] if res["jumps"] else None
    g = res["gate"]
    if g == "close_backoff_exceeded":
        return dict(base, gate=g, objs=[] if res["by_c2"] is None else [res["by_c2"]], g_steps=len(res["jumps"]), g_first_hit=first)
    if g == "nonpad_backoff_exceeded":
        return dict(base, gate=g, g_steps=len(res["jumps"]), g_first_hit=first)
    if g == "no_contact_angle":
        return dict(base, gate=g, d_final=res["d"], g_steps=len(res["jumps"]), g_first_hit=first)
    if g is not None:
        raise RuntimeError(f"未知關卡 {g}")
    d = res["d"]; P = CFA._moved(C0["all"], Wb0)
    ok2 = CA.free_at(P, w, HU.obs(oth, GLA.R_CLEAR), d)[0]
    gp, fq, f2 = CFA._E_G(H, c, w, u, k, d, mesh, hull_obj, sl, C0["relB"], {}, C0)
    if not (ok2 and np.isfinite(fq[1]) and np.isfinite(fq[-1]) and f2 is None):
        raise RuntimeError(f"重驗沒過：d={d} 條件2 {ok2} fq {fq} first {f2}")
    return dict(base, d_final=d, g_steps=len(res["jumps"]), g_first_hit=first, grasp_point=gp, f_plus=fq[1], f_minus=fq[-1],
                q_c=min(fq[1], fq[-1]), gate=None, between_finger=None, g_backoff="convex")


CFA._geometry_cf = geometry_convex
if CFA.geometry_cf.__globals__["_geometry_cf"] is not geometry_convex:
    raise RuntimeError("替換失敗")

if __name__ == "__main__":
    sys.stdin = LA.OFF._Stdin(sys.stdin)
    LA.OFF.O17c.main()
