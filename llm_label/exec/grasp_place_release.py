#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_place_release.py — 放開高度＝夾取時夾爪離桌面的高度（SPEC_place_release_height.md，使用者 2026-11-23「是」）。★ 新檔；舊檔不改。
place3(S, x, present, meshes, objs_all, q0, grip, dd)：dd＝呼叫端給的落地位移（g17c.place_slot：最低點貼桌＋0.1 mm；dd_on：最低點貼 j 最高點＋0.1 mm）。
  放開位移 dd_release＝dd＋(0, 0, h)，h＝max(0, meshes[x] 最低點 z)（桌面頂＝z 0：TABLE_C＝BASE−0.05、半高 0.05、BASE z＝0；patch 時斷言）。
  → 放桌上：dd_release_z＝0.1 mm（夾爪高度同夾取時）；放 j 上：＝j 最高點＋0.1 mm。所有放置檢查（q_c 與 0.7 等）都在 dd_release 做（呼叫原 place2）。
  呼叫端（grasp_oracle_g17c.main）的 new_moved＝prev＋dd（落地）不變：規劃不模擬掉落，假設垂直落下不轉（待驗證假設）。
  回傳多記 dd_rest、dd_release、h_drop。
2026-11-23 寫成後、尚未用於任何結果前改（使用者：「你就不知道最低點啊」）：放開 z 直接照規則算、不經 x 最低點——
  dd_release_z＝目的地表面高＋PLACE_OFFSET（桌＝0；物體 j＝meshes[j] 最高點；目的地由 box 版 _DEST["b"] 取得）。
  （舊寫法 dd＋max(0, x 最低點) 在 x 最低點 ≥ 0 時數學上相同，但經過 x 最低點。）h_drop＝dd_release_z − dd_z 只是記錄（P-P 用 hull，僅供參考）。
patch()：把 grasp_oracle_g17h_lazy_mm2_sgw_fast_box._place0（＝grasp_oracle_pp_lazyapproach.place2）換成 place3；必須在 P-P／G-G oracle 模組載入後呼叫。
"""
import numpy as np

_P2 = None


def place3(S, x, present, meshes, objs_all, q0, grip, dd):
    import grasp_oracle_g17h_lazy_mm2_sgw_fast_box as OB
    import grasp_g17 as G17
    dd = np.asarray(dd, float)
    b = OB._DEST.get("b")
    if OB._DEST.get("x") != x or OB._DEST.get("src") not in ("slot", "dd_on") or (b is None) != (OB._DEST["src"] == "slot"):
        raise RuntimeError(f"放置目的地不明：{OB._DEST}")
    top = 0.0 if b is None else float(meshes[int(b[1:])].vertices[:, 2].max())
    z_rule = top + G17.PLACE_OFFSET
    dr = np.array([dd[0], dd[1], max(z_rule, float(dd[2]))])   # 不低於落地位置（x 網格最低點略低於原支撐面時，照規則會壓進目的地）
    h = float(dr[2] - dd[2])
    r = _P2(S, x, present, meshes, objs_all, q0, grip, dr)
    r.update(dd_rest=dd.tolist(), dd_release=dr.tolist(), h_drop=h, release_clipped=bool(z_rule < dd[2]))
    return r


def patch():
    global _P2
    import grasp_oracle_g17h_lazy_mm2_sgw_fast_box as OB
    import grasp_oracle_pp_lazyapproach as LA
    import grasp_lazy_approach as GLA
    if OB._place0 is not LA.place2:
        raise RuntimeError(f"OB._place0 不是 pp_lazyapproach.place2：{OB._place0}")
    _, lo, hi = GLA.TABLE_BOX
    if abs(float(hi[2])) > 1e-12:
        raise RuntimeError(f"桌面頂 z＝{hi[2]} ≠ 0")
    _P2 = LA.place2
    OB._place0 = place3
    if OB.place_box.__globals__["_place0"] is not place3:
        raise RuntimeError("place3 替換失敗")
