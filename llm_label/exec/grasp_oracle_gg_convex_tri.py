#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_gg_convex_tri.py — G-G（GT 網格＋GT 場景圖）用新規則的 oracle（使用者 2026-11-23「算完對的話直接跑gg」）。★ 新檔；舊檔不改。
＝grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex_fix3.py（P-P 凸塊配對版，540 題已跑），換三處：
  1 場景：GT（grasp_oracle_formal 的 load_scene_routed：nb/occb→llm_label_sg_formal_world、stkb→llm_label_sg_stkb_world；網格＝GT YCB 網格擺位）
     ——把 grasp_oracle_formal 註冊成 sys.modules["grasp_oracle_pp"]，讓 P-P 鏈（grasp_oracle_pp_lazyapproach 的 `import grasp_oracle_pp as PP`）改接 GT；
     斷言 LA.PP 是 grasp_oracle_formal。
  2 形狀：hull 版用體素形狀的地方（A 伸入、重驗、預備點／退出距離）改用 GT 網格（grasp_gt_mesh_ca.MeshShape；「在裡面」用 winding number），
     間距同 P-P（物體 0、桌 R_CLEAR 5 mm／預備點桌 3 cm）。
  3 夾取深度：凸塊配對的物體方塊 → GT 網格三角形（grasp_convex_grasp_tri.search；桌子仍方塊）。重驗同 P-P（不過 raise）。
其餘（候選、排序、E／G 判定、IK、MoveIt＝faithful_v5_hull_fix〔網格不放大〕、放置規則、3 cm RRT 等）與 P-P 凸塊配對版相同。
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_formal as FORMAL       # noqa: E402  （GT 場景路由＋official 鏈預載）
if "grasp_oracle_pp" in sys.modules:
    raise RuntimeError("grasp_oracle_pp 已被載入（P-P 場景），不可混用")
sys.modules["grasp_oracle_pp"] = FORMAL
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull_convex as BASEMOD   # noqa: E402
import grasp_oracle_pp_closedform_abscan_round_line4gc_hull as HU                # noqa: E402
import grasp_convex_grasp_tri as CGT       # noqa: E402
import grasp_gt_mesh_ca as GM              # noqa: E402
import grasp_tri_pairs_v3 as TP2           # noqa: E402
import faithful_v2 as F2                   # noqa: E402
import faithful_v5_hull as F5H             # noqa: E402
import faithful_v5_hull_fix as F5X         # noqa: E402
import grasp_gen_v3 as GG3                 # noqa: E402

LA = HU.LA
if LA.PP is not FORMAL:
    raise RuntimeError("P-P 鏈沒有接到 GT 場景")
if F2.Server is not F5H.Server:
    raise RuntimeError("替換前 F2.Server 不是 v5 hull")
F2.Server = F5X.Server
GM.patch()
CA, CFA, S1, GLA, Ff, OFF = HU.CA, HU.CFA, HU.S1, HU.GLA, HU.Ff, HU.OFF
CF = CFA.CF
_SH, _TRI = {}, {}


def gt_shapes(sc):
    if sc not in _SH:
        sg, meshes = HU._load0(sc)[:2]
        if sg.get("build_meta", {}).get("wrapper") not in FORMAL.WRAP.values():
            raise RuntimeError(f"{sc}: 不是 GT 場景圖")
        _SH[sc] = {int(i): GM.MeshShape(m.vertices, m.faces, f"O{i}") for i, m in meshes.items()}
    return _SH[sc]


HU.shapes = gt_shapes


def tri(sc, z):
    o = HU.off(z); key = (sc, int(z), tuple(np.round(o, 12)))
    if key not in _TRI:
        S = gt_shapes(sc)[int(z)]
        _TRI[key] = TP2.TriMesh(S.V + o, S.F)
    return _TRI[key]


def geometry_tri(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl, C0, tm):
    ta = time.perf_counter()
    c = np.asarray(c, float); w = -np.asarray(u, float); oth = [z for z in present if z != x]
    T0 = S1.tcp_frame(c, u, k) @ H.Gr.X; Wb0 = T0 @ C0["relB"]
    hb = OFF.hand_body(T0, 0.0, Ff.GRIP_ALL)
    tm["A_mode"] = "gt_mesh_ca"; tm["B_mode"] = "convex_tri"
    A = CA.first_contact(hb, w, HU.obs([x] + oth, GLA.R_CLEAR), CFA.S_BACK, CFA.A_LOW); tm["steps_A"] = A["it"]
    if A["d"] is None:
        return dict(gate="no_contact")
    if A["it"] == 0:
        return dict(gate="approach_start_collision", objs=[A["by"]])
    d_c, by_c = A["d"], A["by"]
    tm["t_A"] = time.perf_counter() - ta
    sc = HU.CUR["scene"]
    close = CGT._pieces_world([m for L in CFA.MOVE for _, _, m in C0["pieces"][L]], Wb0)
    om = [(f"O{z}", tri(sc, z)) for z in oth]
    _, tlo, thi = GLA.TABLE_BOX
    tb = [(tlo, thi, float(GLA.R_CLEAR), "table")]
    res = CGT.search(H, C0, CF, CFA, Ff, c, u, k, d_c, float(CFA.S_BACK), close, om, tb, [(f"O{x}", tri(sc, x))], mesh, hull_obj, sl, Wb0)
    tm["t_convex"] = res["t"]; tm["n_jumps"] = len(res["jumps"])
    cv = dict(jumps=[dict(j, d_from=float(j["d_from"]), d_to=None if j["d_to"] is None else float(j["d_to"])) for j in res["jumps"]],
              n_pairs_c2=res["n_pairs_c2"], steps_c2=res["steps_c2"], graze_c2=res["graze_c2"], t=round(res["t"], 4))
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
                q_c=min(fq[1], fq[-1]), gate=None, between_finger=None, g_backoff="convex_tri")


CFA._geometry_cf = geometry_tri
if CFA.geometry_cf.__globals__["_geometry_cf"] is not geometry_tri:
    raise RuntimeError("替換失敗")
if BASEMOD.geometry_convex is geometry_tri:
    raise RuntimeError("不該發生")

if __name__ == "__main__":
    sys.stdin = LA.OFF._Stdin(sys.stdin)
    LA.OFF.O17c.main()
