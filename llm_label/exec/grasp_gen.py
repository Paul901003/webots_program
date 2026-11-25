#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_gen.py — 幾何夾取候選產生與篩選（不依視角），並由候選結果推出幾何版 blocks_access

使用者 2026-10-21 確認的規格（計畫不帶視角；夾取姿態由幾何規則產生；碰撞檢查用 MoveIt，無候選通過則停下回報）：
  候選（每個物體，依目前場景狀態）：
    夾取軸 a ∈ {水平 OBB 短邊, 長邊}，物體沿 a 寬度 ≤ MAX_W(0.12 m；Robotiq 2F-140 開口 0.14 m 留 2 cm）。
    接近方向 u = cosθ·h − sinθ·ẑ，h = 與 a 垂直的水平單位向量（正負兩個），θ ∈ {90°, 75°, 60°, 45°}（90° = 正上方；去重）。
    閉合軸 k = a（水平，兩指水平）；k 的正負兩個都試，只接受「相機中心 z > TCP z」（相機朝上；用 Webots 鏈 FK 算）。
    夾取點：入口點 e = 從質心沿 −u 離開網格表面的點；g = e + min(PAD_HALF 0.035, |c−e|)·u（指墊後緣貼表面）。
    桌面淨空：開爪時兩片指墊方塊（0.03×0.07×0.0075，中心 = TCP ± OPEN_HALF·k）8 角點最低 z ≥ TABLE_CLEAR(0.005)，
      不足則 g 每 5 mm 上抬；上限（2026-10-21 使用者修正，原為「TCP ≤ 物體頂面 − 0.01 m」）＝
      「指墊與物體在 z 上至少重疊 MIN_OVERLAP(0.01 m)」：開爪指墊 8 角點最低 z ≤ 物體頂面 − MIN_OVERLAP。
    預備點 = g − 0.1·u；下探/抬起 = 1 cm 一段直線（stage1c_moveit.line_qs，單段關節跳 ≤ 10°）。
    IK / MoveIt：stage1c_moveit.ik_all（多種子）+ /check_state_validity（group ur5e_arm）檢查預備點與直線每段；
      場景 = 除了目標物體與手上物體以外的物體 AABB。
  排序：短邊優先 → θ 大（越接近正上方）優先 → 與前一關節距離小優先；取第一個全通過者。
  幾何版 blocks_access(Z, X)：X 沒有任何全通過的候選時，被拒候選的 MoveIt 接觸中出現的「場景物體 Z」記為 Z 擋住 X
    （只收集接觸對中包含物體 id 的；純手臂/夾爪/桌面接觸不算阻擋，另記為 self_or_table）。
輸出：data/eval/llm_label_geo_stkb3/<scene>/grasp_cands.json（已存在則 raise）——每物體：所有候選與拒絕原因、選中候選、blockers。
需求：planning_bridge_launch 已啟動、shell 已 source ROS2。
用法：llm_label/exec/grasp_gen.py stkb3_scene0001 [--tag v2]（--tag 時輸出 grasp_cands_<tag>.json）
"""
import argparse
import datetime
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1_poses_ik as S1                  # noqa: E402
import stage1b_cartesian as B                 # noqa: E402
import stage1c_moveit as C                    # noqa: E402
import stage1d_shortside as D                 # noqa: E402

G, EM, PCP, REPO = S1.G, S1.EM, S1.PCP, S1.REPO
OUT_ROOT = REPO / "data" / "eval" / "llm_label_geo_stkb3"
MAX_W = 0.12
THETAS = (90.0, 75.0, 60.0, 45.0)
PAD_HALF = 0.035
PAD_BOX = (0.03, 0.07, 0.0075)           # proto INNER_FINGER_PAD_BO（寬、沿手指長、厚）
OPEN_HALF = 0.07                         # 開爪兩指墊中心離 TCP 約半開口（2F-140 開口 0.14 m）【近似】
TABLE_CLEAR = 0.005
MIN_OVERLAP = 0.01
D_STEP = 0.005


def pad_min_z(g, u, k):
    """開爪時兩片指墊方塊 8 角點的最低 z。指墊長邊沿 u（手指方向），厚度沿 k，寬度沿 u×k。"""
    w = np.cross(u, k); w /= np.linalg.norm(w)
    zs = []
    for side in (1, -1):
        ctr = g + side * OPEN_HALF * k
        for su in (-0.5, 0.5):
            for sw in (-0.5, 0.5):
                for sk in (-0.5, 0.5):
                    p = ctr + su * PAD_BOX[1] * u + sw * PAD_BOX[0] * w + sk * PAD_BOX[2] * k
                    zs.append(p[2])
    return float(min(zs))


def candidates(mesh_x, c):
    s, ext = S1.short_axis_xy(mesh_x)
    l = np.array([-s[1], s[0], 0.0])
    out = []
    for an, a in (("short", s), ("long", l)):
        w = float(np.ptp(mesh_x.vertices @ a))
        if w > MAX_W:
            out.append(dict(axis=an, width=w, skipped="width > MAX_W")); continue
        h0 = np.array([-a[1], a[0], 0.0]); h0 /= np.linalg.norm(h0)
        seen = []
        for th in THETAS:
            for hs in (1, -1):
                t = math.radians(th)
                u = math.cos(t) * hs * h0 - math.sin(t) * np.array([0, 0, 1.0])
                u /= np.linalg.norm(u)
                if any(np.allclose(u, v, atol=1e-6) for v in seen):
                    continue
                seen.append(u)
                out.append(dict(axis=an, width=w, theta=th, h_sign=hs, u=u, a=a))
    return out, ext


def eval_cand(V, cand, c, mesh_x, q_prev, log):
    u, a = cand["u"], cand["a"]
    e = D.entry_point(mesh_x, c, u)
    depth = float(min(PAD_HALF, np.linalg.norm(c - e)))
    g0 = e + depth * u
    top = float(mesh_x.vertices[:, 2].max())
    dlt = 0.0
    while pad_min_z(g0 + np.array([0, 0, dlt]), u, a) < TABLE_CLEAR:
        dlt += D_STEP
        if pad_min_z(g0 + np.array([0, 0, dlt]), u, a) > top - MIN_OVERLAP:
            return dict(ok=False, reason="table_clearance_unreachable", delta=dlt)
    g = g0 + np.array([0, 0, dlt]); p_pre = g - B.APPROACH_D * u
    rejected = []
    for sgn in (1, -1):
        k = sgn * a
        for q in C.ik_all(S1.tcp_frame(p_pre, u, k), q_prev):
            T_cam = G.webots_camera_transform_world(list(np.radians(q)))
            if T_cam[2, 3] <= p_pre[2]:
                rejected.append(dict(stage="camera_down", sign=sgn)); continue
            r = V.check([q])[0]
            if not r["valid"]:
                rejected.append(dict(stage="prep_moveit", sign=sgn, contacts=r["contacts"][:6])); continue
            qs, err = C.line_qs(p_pre, g, u, k, q)
            if err:
                rejected.append(dict(stage="line_ik", sign=sgn, err=err)); continue
            rs = V.check(qs[1:])
            bad = [i for i, x in enumerate(rs) if not x["valid"]]
            if bad:
                rejected.append(dict(stage="line_moveit", sign=sgn, first_bad_seg=bad[0] + 1,
                                     contacts=rs[bad[0]]["contacts"][:6])); continue
            return dict(ok=True, sign=sgn, close_axis=k.tolist(), q_prep=q, descend_qs=qs, lift_qs=qs[::-1],
                        grasp_point=g.tolist(), prep=p_pre.tolist(), entry=e.tolist(), depth=depth, delta=dlt,
                        n_rejected=len(rejected), rejected=rejected[:20])
    return dict(ok=False, reason="no_valid_ik" if not rejected else "all_rejected", grasp_point=g.tolist(),
                prep=p_pre.tolist(), delta=dlt, rejected=rejected[:20], n_rejected=len(rejected))


def moveit_info():
    """記錄所連 move_group 的設定（provenance）：ROS_DOMAIN_ID、collision_detector、URDF 是否為 arm worktree 相機修正版。"""
    def get(name):
        r = subprocess.run(["ros2", "param", "get", "/move_group", name, "--hide-type"], capture_output=True, text=True, timeout=30)
        return r.stdout.strip() if r.returncode == 0 else None
    cd = get("collision_detector")
    desc = get("robot_description") or ""
    return dict(ros_domain_id=os.environ.get("ROS_DOMAIN_ID", "0"),
                allow_table_objects=os.environ.get("LLM_ALLOW_TABLE_OBJECTS") == "1",
                collision_detector=cd if cd and "not set" not in cd else "FCL（參數未設定＝MoveIt 預設）",
                urdf="llm_label/moveit/ur5e_2f140_camfix.urdf.xacro" if "arm worktree 修正" in desc else "其他（非 camfix）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    out = OUT_ROOT / a.scene / (f"grasp_cands_{a.tag}.json" if a.tag else "grasp_cands.json")
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    sg, _ = PCP.load_sg(S1.SG_ROOT / a.scene / "scene_graph.json")
    names = [n["name"] for n in sg["nodes"]]; N = len(names)
    ann = json.loads((S1.label_dir(a.scene) / "actual" / "annotations.json").read_text())
    objs = {o["name"]: o for o in ann["images"][0]["objects"]}
    mesh = {}
    for i, nm in enumerate(names):
        m = EM.load_mesh(nm); o = objs[nm]
        R = EM.aa_to_mat(o.get("rotation_axis_angle", [0, 1, 0, 0])[:3], o.get("rotation_axis_angle", [0, 1, 0, 0])[3])
        mesh[i] = trimesh.Trimesh((m.vertices - EM.ycb_center(nm)) @ R.T + np.asarray(o["position_m"], float),
                                  m.faces, process=False)

    def scene_objs(exclude):
        res = []
        for i in range(N):
            if i in exclude:
                continue
            lo, hi = mesh[i].vertices.min(0), mesh[i].vertices.max(0)
            res.append(dict(id=f"O{i}", size=(hi - lo).tolist(), position=((lo + hi) / 2 - C.BASE).tolist()))
        return res

    mv_info = moveit_info()
    print("MoveIt:", mv_info, flush=True)
    V = C.Validity()
    result = {}
    try:
        for x in range(N):
            c = np.array(sg["nodes"][x]["centroid_m"])
            V.scene(scene_objs({x}), [f"O{i}" for i in range(N)])
            cands, ext = candidates(mesh[x], c)
            log, chosen, evals = [], None, []
            for cd in cands:
                if "skipped" in cd:
                    evals.append(dict(axis=cd["axis"], width=cd["width"], skipped=cd["skipped"])); continue
                r = eval_cand(V, cd, c, mesh[x], S1.HOME_DEG, log)
                rec = dict(axis=cd["axis"], width=cd["width"], theta=cd["theta"], h_sign=cd["h_sign"],
                           approach=cd["u"].tolist(), **{k_: v for k_, v in r.items() if k_ not in ("descend_qs", "lift_qs")})
                evals.append(rec)
                print(f"  O{x} {names[x]} axis={cd['axis']} θ={cd['theta']:.0f} h={cd['h_sign']:+d}: ok={r['ok']} "
                      f"{r.get('reason', '')} rej={r.get('n_rejected', 0)} δ={r.get('delta', 0):.3f}", flush=True)
                if r["ok"]:
                    chosen = dict(rec, descend_qs=r["descend_qs"], lift_qs=r["lift_qs"]); break
            blockers, self_tab = set(), 0
            if chosen is None:
                for ev in evals:
                    for rj in ev.get("rejected", []):
                        for c1, c2, _ in rj.get("contacts", []):
                            ids = {b for b in (c1, c2) if b.startswith("O") and b[1:].isdigit()}
                            blockers |= ids
                            self_tab += int(not ids)
            result[f"O{x}"] = dict(name=names[x], obb_xy_extents=ext, n_candidates=len(cands), evals=evals,
                                   chosen=chosen, blockers=sorted(blockers), n_contacts_self_or_table=self_tab)
            print(f"O{x} {names[x]}: {'選中 ' + chosen['axis'] + ' θ=' + str(chosen['theta']) if chosen else '無可行候選'}"
                  f"；blockers={sorted(blockers)}", flush=True)
    finally:
        n_checks = V.n_checks
        V.close()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(scene=a.scene, objects=result, build_meta=dict(
        script="llm_label/exec/grasp_gen.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        max_w=MAX_W, thetas=THETAS, pad_half=PAD_HALF, pad_box=PAD_BOX, open_half=OPEN_HALF,
        open_half_status="近似（未量測 Webots 開爪指墊位置）", table_clear=TABLE_CLEAR, min_overlap=MIN_OVERLAP, d_step=D_STEP,
        approach_d=B.APPROACH_D, validity="MoveIt /check_state_validity group ur5e_arm", n_validity_checks=n_checks,
        camera_up="Webots chain camera z > prep TCP z", d_tcp=S1.D_TCP,
        scene_state="initial (annotations actual)", moveit=mv_info)), indent=1, ensure_ascii=False))
    print(f"寫入 {out}；MoveIt 檢查 {n_checks} 次")


if __name__ == "__main__":
    main()
