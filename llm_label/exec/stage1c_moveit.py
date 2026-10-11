#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""stage1c_moveit.py — 執行第 1 階段第三版：IK 候選逐一交 MoveIt 狀態檢查（含夾爪/相機/桌面/場景物體），夾取點上抬避桌

使用者 2026-10-12 決定（stage2 診斷：stage1b 的 6 個位姿在 MoveIt 模型中夾爪與前臂/上臂自碰撞、pick(O0) 手指穿桌）：
  (1) 每個位姿收集多種子 IK 的所有可行解（位置 ≤ 5 mm、接近軸/閉合軸 ≤ 2°，兩個閉合軸正負號），依與前一關節距離排序，
      逐一用 MoveIt /check_state_validity（group ur5e_arm）檢查；直線（1 cm 一段、種子 = 前一段、單段關節跳 ≤ 10°）的
      每一段也全部檢查；全通過才採用。lift 直線 = descend 直線的反向（同一組關節點，倒序）。
  (2a) 夾取點上抬：夾取點 g = 質心 + (0, 0, δ)，δ 從 0 起每 DELTA_STEP(5 mm) 增加到 物體頂面 − 質心 − 0.01 m 為止，
      取第一個（最小）能讓「預備點 + 整條下探直線」全部通過 MoveIt 檢查的 δ（即剛好不碰桌面且無自碰撞）。
      放置時保持抓取姿態：釋放點 TCP = (L.x, L.y, h + PLACE_CLEAR + δ)，h = 質心 z − 網格最低點 z。
  其餘沿用 stage1b：預備點 = g + 0.1 m·a（a = 指向視角 V 相機）、閉合軸、放置保持抓取姿態、落點依「離其他物體最遠」排序取第一個
      全部通過者（本版上限 MAX_L_TRY = 100 名）。
  MoveIt 場景（base frame 軸對齊 AABB 盒，GT 網格擺位）：每步先 REMOVE 全部 O*，再 ADD「非被抓目標、非手上物體」的物體
      （已放下者用新位置）。⚠ 被抓目標本身與手上物體不放入場景（AABB 會包住手指造成假碰撞；手上物體 bridge 不支援附著）→ 其碰撞不檢查。
      夾爪手指關節取 move_group 預設值（不區分開/合）。
  步驟之間的關節空間移動仍由第 2 階段（stage2_moveit.py）規劃。
輸出：data/eval/llm_label_exec_stkb3/<scene>/O<t>/stage1c.json（已存在則 raise）
需求：已啟動 planning_bridge_launch、shell 已 source ROS2（本程式以子行程啟動 moveit_validity_server.py）。
用法：llm_label/exec/stage1c_moveit.py stkb3_scene0001 0
"""
import argparse
import datetime
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1_poses_ik as S1                  # noqa: E402
import stage1b_cartesian as B                 # noqa: E402

G, EM, PCP, REPO = S1.G, S1.EM, S1.PCP, S1.REPO
BASE = np.array([-0.4, 0.0, 0.0])
DELTA_STEP = 0.005
MAX_L_TRY = 100
SERVER = Path(__file__).resolve().parent / "moveit_validity_server.py"


class Validity:
    def __init__(self):
        self.p = subprocess.Popen(["/usr/bin/python3.12", str(SERVER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1)
        line = self.p.stdout.readline().strip()
        if line != "READY":
            raise RuntimeError(f"validity server 未就緒：{line!r}")
        self.n_checks = 0

    def _rpc(self, d):
        self.p.stdin.write(json.dumps(d) + "\n"); self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def scene(self, objects, remove):
        if not self._rpc(dict(cmd="scene", objects=objects, remove=remove))["ok"]:
            raise RuntimeError("ApplyPlanningScene 失敗")

    def check(self, qs):
        self.n_checks += len(qs)
        return self._rpc(dict(cmd="check", joints_deg=[list(map(float, q)) for q in qs]))["results"]

    def close(self):
        self.p.stdin.close(); self.p.wait(timeout=10)


def ik_all(T_t, q_prev):
    """多種子 IK，回傳所有通過容許誤差的解（去重 1°），依與 q_prev 的距離排序。"""
    lo, hi = G._joint_bounds_rad()
    def res(q):
        T = G.webots_tool_slot_transform_world(list(q))
        return np.concatenate([(T[:3, 3] - T_t[:3, 3]) * 10.0, (T[:3, :3] - T_t[:3, :3]).ravel() * 0.5])
    sols = []
    for s in G._webots_ik_seeds() + [np.radians(q_prev)]:
        r = least_squares(res, s, bounds=(lo, hi), max_nfev=400)
        q = list(np.degrees(r.x))
        pe, ae, ce = B.errs(q, T_t)
        if pe <= S1.POS_TOL and ae <= S1.ANG_TOL and ce <= S1.ANG_TOL:
            if not any(np.max(np.abs(np.array(q) - np.array(o))) < 1.0 for o in sols):
                sols.append(q)
    return sorted(sols, key=lambda q: float(np.linalg.norm(np.array(q) - np.array(q_prev))))


def line_qs(p0, p1, u, k, q0):
    """p0→p1 直線切段 local IK；回傳 (關節點 list 含起點, 失敗原因或 None)。"""
    n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / B.STEP)))
    qs, q = [list(q0)], list(q0)
    for i in range(1, n + 1):
        T_t = S1.tcp_frame(p0 + (p1 - p0) * i / n, u, k)
        qn = B.local_ik(T_t, q)
        pe, ae, ce = B.errs(qn, T_t)
        if pe > S1.POS_TOL or ae > S1.ANG_TOL or ce > S1.ANG_TOL:
            return qs, f"seg{i} IK err pos={pe:.4f} ang={ae:.2f} close={ce:.2f}"
        if np.max(np.abs(np.array(qn) - np.array(q))) > B.MAX_JUMP_DEG:
            return qs, f"seg{i} jump {np.max(np.abs(np.array(qn) - np.array(q))):.1f}°"
        qs.append(qn); q = qn
    return qs, None


def try_pose_line(V, p_pre, p_obj, u, k, q_prev, log):
    """預備點候選（兩正負號 × 多解）逐一：MoveIt 檢查預備點 → 下探直線 IK → 整條直線 MoveIt 檢查。"""
    cands = []
    for sgn in (1, -1):
        for q in ik_all(S1.tcp_frame(p_pre, u, sgn * k), q_prev):
            cands.append((float(np.linalg.norm(np.array(q) - np.array(q_prev))), sgn, q))
    cands.sort(key=lambda c: c[0])
    n_ik = len(cands)
    for ci, (_, sgn, q) in enumerate(cands):
        r = V.check([q])[0]
        if not r["valid"]:
            log.append(dict(cand=ci, stage="prep", contacts=r["contacts"][:4])); continue
        qs, err = line_qs(p_pre, p_obj, u, sgn * k, q)
        if err:
            log.append(dict(cand=ci, stage="line_ik", err=err)); continue
        rs = V.check(qs[1:])
        bad = [i for i, x in enumerate(rs) if not x["valid"]]
        if bad:
            log.append(dict(cand=ci, stage="line_moveit", first_bad_seg=bad[0] + 1, n_bad=len(bad),
                            contacts=rs[bad[0]]["contacts"][:4])); continue
        return dict(ok=True, n_ik_cands=n_ik, cand_used=ci, close_sign=sgn, q_prep=q, descend_qs=qs,
                    lift_qs=qs[::-1], max_jump_deg=float(max(np.max(np.abs(np.array(b) - np.array(a)))
                                                            for a, b in zip(qs, qs[1:]))))
    return dict(ok=False, n_ik_cands=n_ik)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene"); ap.add_argument("target", type=int)
    a = ap.parse_args()
    out = S1.OUT_ROOT / a.scene / f"O{a.target}" / "stage1c.json"
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    sg, _ = PCP.load_sg(S1.SG_ROOT / a.scene / "scene_graph.json")
    names = [n["name"] for n in sg["nodes"]]; N = len(names)
    pos = {i: np.array(n["centroid_m"], float) for i, n in enumerate(sg["nodes"])}
    task = [t for t in json.loads((S1.PLAN_ROOT / a.scene / "plans.json").read_text())["tasks"] if t["target"] == a.target][0]
    if not task["feasible"]:
        raise ValueError("規劃結果不可行")
    plan = task["rounds"][-1]["plan"]
    ann = json.loads((S1.label_dir(a.scene) / "actual" / "annotations.json").read_text())
    cam = {Path(i["file_name"]).stem: np.array(i["camera_pos_m"], float) for i in ann["images"]}
    objs = {o["name"]: o for o in ann["images"][0]["objects"]}
    mesh = {}
    for i, nm in enumerate(names):
        m = EM.load_mesh(nm); o = objs[nm]
        R = EM.aa_to_mat(o.get("rotation_axis_angle", [0, 1, 0, 0])[:3], o.get("rotation_axis_angle", [0, 1, 0, 0])[3])
        mesh[i] = trimesh.Trimesh((m.vertices - EM.ycb_center(nm)) @ R.T + np.asarray(o["position_m"], float),
                                  m.faces, process=False)
    shift = {i: np.zeros(3) for i in range(N)}

    def scene_objs(exclude):
        res = []
        for i in range(N):
            if i in exclude:
                continue
            lo, hi = mesh[i].vertices.min(0) + shift[i], mesh[i].vertices.max(0) + shift[i]
            res.append(dict(id=f"O{i}", size=(hi - lo).tolist(), position=((lo + hi) / 2 - BASE).tolist()))
        return res

    V = Validity()
    q_prev, held, steps, all_ok = list(S1.HOME_DEG), {}, [], True
    try:
        for hi_, st in enumerate(plan):
            if st["action"] == "done":
                continue
            x = int(st["target"][1:]); rec = dict(action=st); log = []
            if st["action"] == "pick":
                V.scene(scene_objs({x}), [f"O{i}" for i in range(N)])
                c = pos[x]; aa = S1.unit(cam[st["view"]] - c); u = -aa
                s, ext = S1.short_axis_xy(mesh[x])
                k = S1.unit(s - np.dot(s, u) * u)
                top = float(mesh[x].vertices[:, 2].max() + shift[x][2])
                deltas = np.arange(0.0, max(0.0, top - c[2] - 0.01) + 1e-9, DELTA_STEP)
                res = None
                for dlt in deltas:
                    g = c + np.array([0, 0, dlt]); p_pre = g + B.APPROACH_D * aa
                    res = try_pose_line(V, p_pre, g, u, k, q_prev, log)
                    print(f"  pick(O{x}) δ={dlt:.3f}: ok={res['ok']} IK候選={res['n_ik_cands']}", flush=True)
                    if res["ok"]:
                        break
                rec["info"] = dict(view=st["view"], centroid=c.tolist(), approach_dir=u.tolist(), close_axis=k.tolist(),
                                   delta=float(dlt), n_delta_tried=int(np.searchsorted(deltas, dlt) + 1),
                                   delta_max=float(deltas[-1]), grasp_point=g.tolist(), prep=p_pre.tolist(),
                                   obb_xy_extents=ext)
                held[x] = dict(aa=aa, u=u, k=k, h=float(c[2] - (mesh[x].vertices[:, 2].min() + shift[x][2])), delta=float(dlt))
            else:
                hd = held[x]; u, k, aa = hd["u"], hd["k"], hd["aa"]
                V.scene(scene_objs({x}), [f"O{i}" for i in range(N)])
                others = [pos[j][:2] for j in pos if j != x]
                xs = np.arange(S1.WS_C[0] - S1.WS_R, S1.WS_C[0] + S1.WS_R + 1e-9, S1.GRID)
                ys = np.arange(S1.WS_C[1] - S1.WS_R, S1.WS_C[1] + S1.WS_R + 1e-9, S1.GRID)
                gx, gy = np.meshgrid(xs, ys); P = np.stack([gx.ravel(), gy.ravel()], 1)
                P = P[np.linalg.norm(P - S1.WS_C, axis=1) <= S1.WS_R]
                dmin = np.min(np.stack([np.linalg.norm(P - o, axis=1) for o in others]), axis=0)
                order = np.argsort(-dmin); res = None
                for r_, idx in enumerate(order[:MAX_L_TRY]):
                    L = P[idx]
                    p_obj = np.array([L[0], L[1], hd["h"] + S1.PLACE_CLEAR + hd["delta"]]); p_pre = p_obj + B.APPROACH_D * aa
                    res = try_pose_line(V, p_pre, p_obj, u, k, q_prev, log)
                    if res["ok"]:
                        break
                print(f"  place(O{x}) 試 {r_ + 1} 名落點 ok={res['ok']}", flush=True)
                rec["info"] = dict(L=L.tolist(), L_rank=int(r_), min_dist_to_others=float(dmin[idx]),
                                   min_dist_best_unconstrained=float(dmin.max()), release_tcp=p_obj.tolist(),
                                   prep=p_pre.tolist(), approach_dir=u.tolist(), keep_grasp_orientation=True)
                if res["ok"]:
                    shift[x] = p_obj - hd["delta"] * np.array([0, 0, 1.0]) - pos[x]
                    pos[x] = pos[x] + shift[x]
            rec["result"] = res; rec["rejected_log"] = log[:200]; rec["n_rejected"] = len(log)
            steps.append(rec)
            if not res["ok"]:
                all_ok = False
                print(f"step{hi_ + 1} {st['action']}(O{x}) 失敗；被拒候選 {len(log)}", flush=True)
                break
            print(f"step{hi_ + 1} {st['action']}(O{x}) 通過：候選 #{res['cand_used']}/{res['n_ik_cands']}，"
                  f"直線 {len(res['descend_qs']) - 1} 段，最大跳 {res['max_jump_deg']:.2f}°", flush=True)
            q_prev = res["lift_qs"][-1]
    finally:
        n_checks = V.n_checks
        V.close()
    out.write_text(json.dumps(dict(scene=a.scene, target=a.target, plan=plan, steps=steps, all_ok=all_ok,
                                   build_meta=dict(script="llm_label/exec/stage1c_moveit.py",
                                                   built=datetime.datetime.now().isoformat(timespec="seconds"),
                                                   validity="MoveIt /check_state_validity group ur5e_arm",
                                                   n_validity_checks=n_checks, delta_step=DELTA_STEP,
                                                   max_l_try=MAX_L_TRY, approach_d=B.APPROACH_D, step=B.STEP,
                                                   max_jump_deg=B.MAX_JUMP_DEG, d_tcp=S1.D_TCP, d_tcp_status="待驗證",
                                                   scene_objects="AABB boxes excl. grasp target & held object")),
                              indent=1, ensure_ascii=False))
    print("all_ok:", all_ok, "MoveIt 檢查次數:", n_checks)


if __name__ == "__main__":
    main()
