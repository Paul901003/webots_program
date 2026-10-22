#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_gen_v3.py — 幾何夾取候選（同 grasp_gen.py 的候選規則），碰撞檢查改為「MoveIt 場景忠實呈現」版

使用者 2026-10-21 確認（規格三，含追加的合爪過程檢查）：
  候選產生、夾取點、開爪桌面淨空、預備點、直線段、排序：全部沿用 grasp_gen.py（import 其函式，不改）。
  MoveIt 場景（moveit_faithful_server.py；物體 = GT 網格，Bullet 會轉凸包）：
    預備點、下探直線（finger 0）：場景含全部物體（**含目標**）；ACM = 基準 + table_link ↔ 各物體。夾爪 ↔ 目標不允許接觸。
    合爪過程：在夾取點姿態 q_g，finger 從 CLOSE_STEP(0.05) 起每 0.05 rad 到合爪角 fc（不含），再加 fc：
      中間角度：同上 ACM（夾爪 ↔ 目標、夾爪 ↔ 桌面都不允許）；fc：另允許夾爪全部連桿 ↔ 目標。
      合爪角 fc = faithful.close_angle（MoveIt FK 二分，指墊淨寬 = 開爪指墊 z 範圍內物體沿夾取軸的最大截面寬）。
    抬起直線（下探反向，finger = fc）：目標從 world 移除、附著於 tool0（touch_links = 夾爪全部連桿），
      ACM 另允許 目標 ↔ table_link、目標 ↔ 支撐它的物體（scene_graph on[目標][Z]=1）。
  上抬規則（使用者確認）：若任一 IK 解是因「合爪過程中夾爪碰桌面」被拒，夾取點 z 上抬 D_STEP(5 mm) 重試整個候選，
    上限同 grasp_gen（開爪指墊最低點 ≤ 物體頂面 − MIN_OVERLAP）。
  blockers（幾何版 blocks_access 用，同 grasp_gen 定義）：物體沒有可行候選時，被拒紀錄的接觸中出現的「目標以外的場景物體」。
輸出：data/eval/llm_label_geo_stkb3/<scene>/grasp_cands_<tag>.json（已存在則 raise）
需求：move_group 已啟動（建議 ROS_DOMAIN_ID=58 Bullet + camfix）、shell 已 source ROS2。
用法：ROS_DOMAIN_ID=58 llm_label/exec/grasp_gen_v3.py stkb3_scene0001 --tag v3_faithful
變體（2026-10-22 使用者定案「夾東西當然要碰到目標物」）：--closing-allow-target → 合爪全程允許夾爪↔目標接觸
  （桌面、其他物體仍不允許）。第一次執行（v3_faithful）的規則會拒絕 Webots 已實際夾起的 O1 候選（見 RESULT）。
  ROS_DOMAIN_ID=58 llm_label/exec/grasp_gen_v3.py stkb3_scene0001 --tag v3_faithful_c1 --closing-allow-target
變體（2026-10-22 使用者定案）：--closing-raise-support → 合爪過程夾爪碰「支撐物」（on[目標][Z]=1）也比照碰桌面上抬 5 mm 重試
  （上限同：開爪指墊最低點 ≤ 物體頂面 − MIN_OVERLAP）。例：0021 鮪魚罐疊在木塊上，指墊合爪時碰木塊。
變體（2026-10-22 使用者定案）：--entry-hull → 夾取點的入射點改對「目標網格的凸包」打射線（stage1d_shortside.entry_point 不改）。
  原因（已量測）：杯口朝上的空心杯，射線從杯口穿入、第一個交點是杯子內底（0022 065-j：入射 z 0.048、杯口 0.116），
  夾取點落到杯底附近，杯身高出指墊頂約 4 cm，全開時該高度兩內指節間隙只剩 0.075 m < 杯徑 → 下探撞內指節。
  凸包＝物體整體外形，且與 Bullet 碰撞檢查對 world 物體用的形狀一致。
變體（2026-10-22 使用者定案「不碰到支撐物的才該進入選項」）：--clear-support → 產生候選時指墊最低點須 ≥
  max(桌面 0, 各支撐物（在場且 on[目標][Z]=1）網格最高點) + TABLE_CLEAR；原本只對桌面。
  原因（已量測）：0006 果凍盒（z 0.041–0.071）在插板（頂 0.041）上，夾取點 0.055、指墊 0.020–0.090 伸入插板 → 下探 22 筆全撞 O0。
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen as GG                         # noqa: E402

S1, B, C, D, G = GG.S1, GG.B, GG.C, GG.D, GG.G
CLOSE_STEP = 0.05
CLOSING_ALLOW_TARGET = False      # --closing-allow-target 設為 True
CLOSING_RAISE_SUPPORT = False     # --closing-raise-support 設為 True
ENTRY_HULL = False                # --entry-hull 設為 True
CLEAR_SUPPORT = False             # --clear-support 設為 True


def load_scene(scene):
    sg, _ = GG.PCP.load_sg(S1.SG_ROOT / scene / "scene_graph.json")
    meshes, names = F.scene_meshes(scene)
    return sg, meshes, names


def touches(contacts, a, b):
    return any(a in (c1, c2) and b in (c1, c2) for c1, c2, _ in contacts)


def has_support_gripper(contacts, supports):
    """合爪過程夾爪 ↔ 支撐物（scene_graph on[目標][Z]=1）接觸。"""
    ids = {f"O{z}" for z in supports}
    return any((c1 in ids or c2 in ids) and (c1 in F.GRIPPER_LINKS or c2 in F.GRIPPER_LINKS) for c1, c2, _ in contacts)


def has_table_gripper(contacts):
    return any(("table_link" in (c1, c2)) and (c1 in F.GRIPPER_LINKS or c2 in F.GRIPPER_LINKS) for c1, c2, _ in contacts)


def try_ik(S, x, oid, mesh_x, meshes, supports, g, u, k, q, objs_all):
    """單一 IK 解的完整檢查；回傳 (ok, 紀錄)。結束時場景恢復為全部物體、基準 ACM。"""
    r = S.check([dict(q=q, finger=0.0)])[0]
    if not r["valid"]:
        return False, dict(stage="prep_moveit", contacts=r["contacts"][:6])
    p_pre = g - B.APPROACH_D * u
    qs, err = C.line_qs(p_pre, g, u, k, q)
    if err:
        return False, dict(stage="line_ik", err=err)
    rs = S.check([dict(q=qq, finger=0.0) for qq in qs[1:]])
    bad = [i for i, v in enumerate(rs) if not v["valid"]]
    if bad:
        return False, dict(stage="line_moveit", first_bad_seg=bad[0] + 1, contacts=rs[bad[0]]["contacts"][:6])
    q_g = qs[-1]
    z_lo, z_hi = F.pad_z_range(g, u, k, GG.OPEN_HALF, GG.PAD_BOX)
    width, ws = F.grasp_width(mesh_x, k, z_lo, min(z_hi, float(mesh_x.vertices[:, 2].max())))
    fc, gc = F.close_angle(S, q_g, width)
    mids = [float(f) for f in np.arange(CLOSE_STEP, fc, CLOSE_STEP)]
    if CLOSING_ALLOW_TARGET:
        S.acm([(l, oid) for l in F.GRIPPER_LINKS])
    rm = S.check([dict(q=q_g, finger=f) for f in mids])
    S.acm()
    bad = [i for i, v in enumerate(rm) if not v["valid"]]
    if bad:
        return False, dict(stage="closing_moveit", finger=mids[bad[0]], close=fc, width=width,
                           table=has_table_gripper(rm[bad[0]]["contacts"]),
                           support=has_support_gripper(rm[bad[0]]["contacts"], supports), contacts=rm[bad[0]]["contacts"][:6])
    S.acm([(l, oid) for l in F.GRIPPER_LINKS])
    rf = S.check([dict(q=q_g, finger=fc)])[0]
    S.acm()
    if not rf["valid"]:
        return False, dict(stage="closed_moveit", close=fc, width=width, table=has_table_gripper(rf["contacts"]),
                           support=has_support_gripper(rf["contacts"], supports),
                           contacts=rf["contacts"][:6])
    att = F.attached(S, oid, mesh_x, C.BASE, q_g, fc)
    S.scene([], [oid])
    S.acm([(oid, "table_link")] + [(oid, f"O{z}") for z in supports])
    try:
        rl = S.check([dict(q=qq, finger=fc, attached=[att]) for qq in qs[::-1][1:]])
    finally:
        S.scene([objs_all[x]], []); S.acm()
    bad = [i for i, v in enumerate(rl) if not v["valid"]]
    if bad:
        return False, dict(stage="lift_moveit", first_bad_seg=bad[0] + 1, close=fc, contacts=rl[bad[0]]["contacts"][:6])
    return True, dict(q_prep=q, descend_qs=qs, lift_qs=qs[::-1], close_finger=fc, close_gap=gc, grasp_width=width,
                      grasp_width_slices=ws, n_closing_checks=len(mids) + 1)


def eval_cand(S, x, oid, cand, c, mesh_x, meshes, supports, objs_all):
    u, a = cand["u"], cand["a"]
    e = D.entry_point(mesh_x.convex_hull if ENTRY_HULL else mesh_x, c, u)
    depth = float(min(GG.PAD_HALF, np.linalg.norm(c - e)))
    g0 = e + depth * u
    top = float(mesh_x.vertices[:, 2].max())
    floor = max([0.0] + [float(meshes[z].vertices[:, 2].max()) for z in supports]) if CLEAR_SUPPORT else 0.0
    dlt = 0.0
    while GG.pad_min_z(g0 + np.array([0, 0, dlt]), u, a) < floor + GG.TABLE_CLEAR:
        dlt += GG.D_STEP
    rejected_all = []
    while True:
        if GG.pad_min_z(g0 + np.array([0, 0, dlt]), u, a) > top - GG.MIN_OVERLAP:
            return dict(ok=False, reason="table_clearance_unreachable", delta=dlt, rejected=rejected_all[:20],
                        n_rejected=len(rejected_all))
        g = g0 + np.array([0, 0, dlt]); p_pre = g - B.APPROACH_D * u
        rejected, retry = [], False
        for sgn in (1, -1):
            k = sgn * a
            for q in C.ik_all(S1.tcp_frame(p_pre, u, k), S1.HOME_DEG):
                T_cam = G.webots_camera_transform_world(list(np.radians(q)))
                if T_cam[2, 3] <= p_pre[2]:
                    rejected.append(dict(stage="camera_down", sign=sgn, delta=dlt)); continue
                ok, rec = try_ik(S, x, oid, mesh_x, meshes, supports, g, u, k, q, objs_all)
                rec.update(sign=sgn, delta=dlt)
                if ok:
                    return dict(ok=True, close_axis=k.tolist(), grasp_point=g.tolist(), prep=p_pre.tolist(),
                                entry=e.tolist(), depth=depth, n_rejected=len(rejected_all) + len(rejected),
                                rejected=(rejected_all + rejected)[:20], **rec)
                rejected.append(rec)
                retry |= rec["stage"] in ("closing_moveit", "closed_moveit") and (
                    rec.get("table", False) or (CLOSING_RAISE_SUPPORT and rec.get("support", False)))
        rejected_all += rejected
        if not retry:
            return dict(ok=False, reason="no_valid_ik" if not rejected_all else "all_rejected", grasp_point=g.tolist(),
                        prep=p_pre.tolist(), delta=dlt, rejected=rejected_all[:20], n_rejected=len(rejected_all))
        dlt += GG.D_STEP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--closing-allow-target", action="store_true",
                    help="合爪中途也允許夾爪↔目標接觸（使用者 2026-10-22 定案；預設 False = 第一次執行的規則）")
    ap.add_argument("--closing-raise-support", action="store_true",
                    help="合爪過程夾爪碰支撐物也比照碰桌面上抬夾取點（使用者 2026-10-22 定案；預設 False）")
    ap.add_argument("--entry-hull", action="store_true",
                    help="入射點改對目標網格凸包打射線（使用者 2026-10-22 定案；預設 False）")
    ap.add_argument("--clear-support", action="store_true",
                    help="候選指墊最低點須高於支撐物頂面 + TABLE_CLEAR（使用者 2026-10-22 定案；預設 False）")
    a = ap.parse_args()                        # 2026-10-22 修正：原本在 --closing-raise-support 定義前就 parse（CLI 傳該旗標會報錯）
    global CLOSING_ALLOW_TARGET, CLOSING_RAISE_SUPPORT, ENTRY_HULL, CLEAR_SUPPORT
    CLOSING_ALLOW_TARGET = a.closing_allow_target
    CLOSING_RAISE_SUPPORT = a.closing_raise_support
    ENTRY_HULL = a.entry_hull
    CLEAR_SUPPORT = a.clear_support
    out = GG.OUT_ROOT / a.scene / f"grasp_cands_{a.tag}.json"
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    sg, meshes, names = load_scene(a.scene)
    N = len(names); ids = [f"O{i}" for i in range(N)]
    objs_all = {i: F.obj_msg(f"O{i}", meshes[i], C.BASE) for i in range(N)}
    mv = GG.moveit_info(); mv.pop("allow_table_objects", None)
    print("MoveIt:", mv, flush=True)
    S = F.Server(); result = {}
    try:
        w = S.scene(list(objs_all.values()), ids); S.acm()
        if [x for x in w if x.startswith("O")] != ids:
            raise RuntimeError(f"world 物體清單不符：{w}")
        for x in range(N):
            oid = f"O{x}"
            supports = [z for z in range(N) if sg["on"][x][z]]
            c = np.array(sg["nodes"][x]["centroid_m"])
            cands, ext = GG.candidates(meshes[x], c)
            evals, chosen = [], None
            for cd in cands:
                if "skipped" in cd:
                    evals.append(dict(axis=cd["axis"], width=cd["width"], skipped=cd["skipped"])); continue
                r = eval_cand(S, x, oid, cd, c, meshes[x], meshes, supports, objs_all)
                rec = dict(axis=cd["axis"], width=cd["width"], theta=cd["theta"], h_sign=cd["h_sign"], approach=cd["u"].tolist(),
                           **{k_: v for k_, v in r.items() if k_ not in ("descend_qs", "lift_qs")})
                evals.append(rec)
                print(f"  {oid} {names[x]} axis={cd['axis']} θ={cd['theta']:.0f} h={cd['h_sign']:+d}: ok={r['ok']} "
                      f"{r.get('reason', '')} rej={r.get('n_rejected', 0)} δ={r.get('delta', 0):.3f}"
                      + (f" fc={r['close_finger']:.3f}" if r["ok"] else ""), flush=True)
                if r["ok"]:
                    chosen = dict(rec, descend_qs=r["descend_qs"], lift_qs=r["lift_qs"]); break
            blockers, self_tab = set(), 0
            if chosen is None:
                for ev in evals:
                    for rj in ev.get("rejected", []):
                        for c1, c2, _ in rj.get("contacts", []):
                            idset = {b for b in (c1, c2) if b.startswith("O") and b[1:].isdigit() and b != oid}
                            blockers |= idset
                            self_tab += int(not idset)
            result[oid] = dict(name=names[x], obb_xy_extents=ext, supports=[f"O{z}" for z in supports], n_candidates=len(cands),
                               evals=evals, chosen=chosen, blockers=sorted(blockers), n_contacts_other=self_tab)
            print(f"{oid} {names[x]}: {'選中 ' + chosen['axis'] + ' θ=' + str(chosen['theta']) if chosen else '無可行候選'}"
                  f"；blockers={sorted(blockers)}", flush=True)
        S.scene([], ids); S.acm()
    finally:
        n_checks = S.n_checks
        S.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(scene=a.scene, objects=result, build_meta=dict(
        script="llm_label/exec/grasp_gen_v3.py", server="llm_label/exec/moveit_faithful_server.py",
        built=datetime.datetime.now().isoformat(timespec="seconds"), moveit=mv, n_validity_checks=n_checks,
        candidate_rules="同 grasp_gen.py", max_w=GG.MAX_W, thetas=GG.THETAS, pad_half=GG.PAD_HALF, pad_box=GG.PAD_BOX,
        open_half=GG.OPEN_HALF, table_clear=GG.TABLE_CLEAR, min_overlap=GG.MIN_OVERLAP, d_step=GG.D_STEP,
        approach_d=B.APPROACH_D, close_step=CLOSE_STEP, closing_allow_target=CLOSING_ALLOW_TARGET,
        closing_raise_support=CLOSING_RAISE_SUPPORT, entry_hull=ENTRY_HULL, clear_support=CLEAR_SUPPORT, slice_n=F.SLICE_N, bisect_tol=F.BISECT_TOL,
        objects="GT 網格（annotations actual 擺位）；Bullet 對 world 網格轉凸包、附著網格原樣",
        acm="基準(move_group 啟動時,去 O*) + table_link↔各物體；合爪角另允許夾爪連桿↔目標；抬起另允許目標↔table、目標↔支撐物",
        lift="目標附著 tool0、finger=合爪角、touch_links=夾爪全部連桿",
        scene_state="initial (annotations actual)")), indent=1, ensure_ascii=False))
    print(f"寫入 {out}；MoveIt 檢查 {n_checks} 次")


if __name__ == "__main__":
    main()
