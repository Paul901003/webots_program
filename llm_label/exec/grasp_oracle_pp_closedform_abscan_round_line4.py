#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line4.py — 試驗版規則（使用者 2026-11-21「好」）：＝grasp_oracle_pp_closedform_abscan_round_line3.py，
唯一差別：G 不合格時的後退停點。★ 新檔；grasp_closedform_approach.py、line3 不改（替換 CFA._geometry_cf 外包一層）。
G 的目的：每根手指先碰 hull 的是指墊。現行（§4 b）退到「非指墊 0→0.7 整段碰不到目標外框方塊」＝d_g（足夠但不必要，過度後退；
  G-G 診斷 9 筆：逐格合格處比 d_g 少退 62–68 mm，closedform/timing/gg_gbackdiag/log/gback_*.json）。
line4：先照原樣算出 d_g（原函式不動），再從 d_b＋1 mm 起每 1 mm（跳過 A、B 精確禁止區間，同原 G 後退用的 Iall）做現行 _E_G（E、G fast）：
  第一個「兩指墊都碰 hull、且非指墊／不動部位不先碰」＝合格 → 停在那裡（覆寫 d_final、grasp_point、f±、q_c、gate＝None）。
  上限：d_g 存在 → 掃到 d_g 之前（d_g 本身由原流程判定，結果不變）；d_g 不存在（nonpad_backoff_exceeded）→ 掃到 S_BACK。
  都不合格 → 原結果不變。比真正最小合格深度最多多退 1 mm（逐格，同 A、B）。
計時欄：t_Gscan（逐格總秒）、n_Gscan（判定格數）、d_g_b（原 d_g）。"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line3 as L3   # noqa: E402
import grasp_closedform_approach as CFA                     # noqa: E402

LA = L3.LA
GLA, PD, Ff, S1, OFF = CFA.GLA, CFA.PD, CFA.Ff, CFA.S1, CFA.OFF
_g0 = CFA._geometry_cf
STEP = CFA.SCAN_STEP


def geometry_line4(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl, C0, tm):
    r = _g0(S, H, x, present, supports, c, u, k, mesh, hull_obj, sl, C0, tm)
    if r.get("g_steps") != 1 or "d_backoff" not in r:
        return r
    t0 = time.perf_counter()
    oid = f"O{x}"; w = -np.asarray(u, float)
    T0 = S1.tcp_frame(c, u, k) @ H.Gr.X; Wb0 = T0 @ C0["relB"]
    tgt = [(oid, OFF.box_w(S, oid), 0.0)]
    sup = [(f"O{z}", OFF.box_w(S, f"O{z}"), GLA.R_CLEAR) for z in supports]
    oth = [(f"O{z}", OFF.box_w(S, f"O{z}"), GLA.R_) for z in present if z != x and z not in supports]
    tab = [("table", GLA.TABLE_BOX, GLA.R_CLEAR)]
    hb = OFF.hand_body(T0, 0.0, Ff.GRIP_ALL)
    Io, _ = GLA._I(hb, w, tgt + sup + oth + tab); Ip, _ = GLA._I(CFA._moved(C0["all"], Wb0), w, sup + oth + tab)
    Iall = np.concatenate([Io, Ip])
    d_b, d_g = r["d_backoff"], r.get("d_final")
    hi = d_g - 1e-12 if (d_g is not None and r.get("gate") != "nonpad_backoff_exceeded") else CFA.S_BACK
    d, n, hit = d_b + STEP, 0, None
    while d < hi:
        if not (len(Iall) and ((Iall[:, 0] < d) & (d < Iall[:, 1])).any()):
            n += 1; tmx = {}
            g, fq, first = CFA._E_G(H, c, w, u, k, d, mesh, hull_obj, sl, C0["relB"], tmx, C0)
            if np.isfinite(fq[1]) and np.isfinite(fq[-1]) and first is None:
                hit = (d, g, fq); break
        d += STEP
    tm["t_Gscan"] = time.perf_counter() - t0; tm["n_Gscan"] = n; tm["d_g_b"] = d_g
    r["timing_line4"] = dict(t_Gscan=round(tm["t_Gscan"], 4), n_Gscan=n, d_g_b=d_g)
    if hit is None:
        return r
    d, g, fq = hit
    keep = {k_: r[k_] for k_ in ("d_contact", "contact_by", "d_backoff", "backoff_by") if k_ in r}
    return dict(keep, d_final=d, g_steps=1, g_first_hit=r.get("g_first_hit"), grasp_point=g, f_plus=fq[1], f_minus=fq[-1],
                q_c=min(fq[1], fq[-1]), gate=None, between_finger=None, g_backoff="scan", d_g_b=d_g, timing_line4=r["timing_line4"])


CFA._geometry_cf = geometry_line4
if CFA.geometry_cf.__globals__["_geometry_cf"] is not geometry_line4 or LA._cart2 is not L3.cart_line3:
    raise RuntimeError("替換失敗")

if __name__ == "__main__":
    sys.stdin = LA.OFF._Stdin(sys.stdin)
    LA.OFF.O17c.main()
