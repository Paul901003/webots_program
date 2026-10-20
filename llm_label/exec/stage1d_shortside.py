#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""stage1d_shortside.py — 執行第 1 階段第四版：接近方向轉到與短邊垂直、夾短邊、夾取深度由指墊長度決定，MoveIt 檢查，並匯出 Webots 軌跡

使用者 2026-10-20 決定（Webots 實測 stage1b 軌跡「夾取方向錯、夾爪不夠開、沒夾到」；數據：O1 依舊規則閉合方向與短邊
夾角餘弦 0.635，物體沿閉合方向寬 0.143 m > Robotiq 2F-140 開口 0.14 m）：
  (C) 接近方向 u_C = normalize(u − (u·s)s)，u = 由視角 V 相機指向物體（質心）的單位向量，s = 物體水平 OBB 短邊方向；
      |u − (u·s)s| < 0.1 → raise。閉合方向 k = s（兩指夾短邊兩側）。
  夾取深度：入口點 e = 從質心沿 −u_C 方向離開物體網格表面的點（射線自 c − 1 m·u_C 沿 +u_C 的第一個交點）；
      夾取點 g = e + min(PAD_HALF(0.035 m), |c − e|)·u_C（指墊碰撞體長 0.07 m：proto Robotiq2f140Gripper INNER_FINGER_PAD_BO
      Box 0.03×0.07×0.0075 → 指墊後緣貼物體表面）。手指會碰桌面等 → MoveIt 擋；擋則 g 每 5 mm 上抬（同 stage1c）。
  預備點 = g − 0.1 m·u_C。放置保持抓取姿態：釋放 TCP z = (g.z − 物體網格最低點 z) + PLACE_CLEAR；
      已放下物體在場景中的位移 = 釋放 TCP − 抓取時 g。
  其餘同 stage1c（多種子 IK、MoveIt /check_state_validity 檢查預備點與直線每段、落點依離其他物體距離排序取第一個可行、
      場景不放被抓目標與手上物體、TCP 偏移 D_TCP = 0.176962 m【待驗證】）。
輸出（已存在則 raise）：
  data/eval/llm_label_exec_stkb3/<scene>/O<t>/stage1d.json
  全部通過時同目錄 traj_webots_d.json（事件格式同 export_traj.py，供 controllers/llm_label_traj_viewer 用 TRAJ_FILE 指定）
需求：已啟動 planning_bridge_launch、shell 已 source ROS2。
用法：llm_label/exec/stage1d_shortside.py stkb3_scene0001 0
變體（2026-10-20 加，預設行為不變）：
  --axes short,long  夾取軸候選依序嘗試：short = 水平 OBB 短邊、long = 長邊（使用者決定：短邊不可達時改夾長邊）；
                     每個軸要求物體沿該軸寬度 ≤ MAX_GRASP_W(0.12 m，開口 0.14 m 留 2 cm）才嘗試；
                     接近方向 = 視線扣掉該軸分量、閉合 = 該軸；每個軸內同樣做 δ 上抬搜尋，第一個全通過者採用。
  --tag e            輸出改為 stage1<tag>.json / traj_webots_<tag>.json（預設 d）
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1_poses_ik as S1                  # noqa: E402
import stage1b_cartesian as B                 # noqa: E402
import stage1c_moveit as C                    # noqa: E402

EM, PCP, REPO = S1.EM, S1.PCP, S1.REPO
PAD_HALF = 0.035
MAX_GRASP_W = 0.12
MIN_PROJ = 0.1


def entry_point(mesh, c, u):
    origin = c - 1.0 * u
    locs, _, _ = mesh.ray.intersects_location([origin], [u], multiple_hits=True)
    if len(locs) == 0:
        raise ValueError("沿接近方向的射線未交到物體網格")
    return locs[int(np.argmin(np.linalg.norm(locs - origin, axis=1)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene"); ap.add_argument("target", type=int)
    ap.add_argument("--axes", default="short")
    ap.add_argument("--tag", default="d")
    a = ap.parse_args()
    axes_order = a.axes.split(",")
    if not set(axes_order) <= {"short", "long"}:
        raise ValueError(f"--axes 只能是 short/long：{a.axes}")
    d1 = S1.OUT_ROOT / a.scene / f"O{a.target}"
    out, out_traj = d1 / f"stage1{a.tag}.json", d1 / f"traj_webots_{a.tag}.json"
    for f in (out, out_traj):
        if f.exists():
            raise FileExistsError(f"{f} 已存在，不覆蓋")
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
            res.append(dict(id=f"O{i}", size=(hi - lo).tolist(), position=((lo + hi) / 2 - C.BASE).tolist()))
        return res

    V = C.Validity()
    q_prev, held, steps, all_ok, events = list(S1.HOME_DEG), {}, [], True, []
    try:
        for hi_, st in enumerate(plan):
            if st["action"] == "done":
                continue
            x = int(st["target"][1:]); rec = dict(action=st); log = []
            tag = f"{st['action']}(O{x})"
            V.scene(scene_objs({x}), [f"O{i}" for i in range(N)])
            if st["action"] == "pick":
                c = pos[x]
                s, ext = S1.short_axis_xy(mesh[x])
                u0 = -S1.unit(cam[st["view"]] - c)
                axis_try, res = [], None
                for an in axes_order:
                    ax = s if an == "short" else np.array([-s[1], s[0], 0.0])
                    w = float(np.ptp(mesh[x].vertices @ ax))
                    if (an == "short" and len(axes_order) > 1 or an == "long") and w > MAX_GRASP_W:
                        axis_try.append(dict(axis=an, width=w, skipped="width > MAX_GRASP_W")); continue
                    uc = u0 - np.dot(u0, ax) * ax
                    if np.linalg.norm(uc) < MIN_PROJ:
                        raise ValueError(f"{tag}: 視線與{an}軸近乎平行，|u−(u·a)a|={np.linalg.norm(uc):.3f}")
                    u = uc / np.linalg.norm(uc); k = ax; aa = -u
                    e = entry_point(mesh[x], c, u)
                    depth = float(min(PAD_HALF, np.linalg.norm(c - e)))
                    g0 = e + depth * u
                    top = float(mesh[x].vertices[:, 2].max())
                    deltas = np.arange(0.0, max(0.0, top - g0[2] - 0.01) + 1e-9, C.DELTA_STEP)
                    for dlt in deltas:
                        g = g0 + np.array([0, 0, dlt]); p_pre = g + B.APPROACH_D * aa
                        res = C.try_pose_line(V, p_pre, g, u, k, q_prev, log)
                        print(f"  {tag} 軸={an} δ={dlt:.3f}: ok={res['ok']} IK候選={res['n_ik_cands']}", flush=True)
                        if res["ok"]:
                            break
                    axis_try.append(dict(axis=an, width=w, ok=res["ok"], n_delta=int(np.searchsorted(deltas, dlt) + 1)))
                    if res["ok"]:
                        break
                if res is None:
                    raise ValueError(f"{tag}: 沒有任何夾取軸可嘗試 {axis_try}")
                rec["info"] = dict(view=st["view"], centroid=c.tolist(), short_axis=s.tolist(), obb_xy_extents=ext,
                                   axis_tries=axis_try, grasp_axis=axis_try[-1]["axis"],
                                   view_dir=u0.tolist(), approach_dir=u.tolist(),
                                   deviation_deg=float(np.degrees(np.arccos(np.clip(np.dot(u0, u), -1, 1)))),
                                   close_axis=k.tolist(), entry_point=e.tolist(), depth=depth, delta=float(dlt),
                                   grasp_point=g.tolist(), prep=p_pre.tolist(),
                                   width_along_close=float(np.ptp(mesh[x].vertices @ k)))
                held[x] = dict(aa=aa, u=u, k=k, g=g.copy(), h=float(g[2] - mesh[x].vertices[:, 2].min()))
            else:
                hd = held[x]; u, k, aa = hd["u"], hd["k"], hd["aa"]
                others = [pos[j][:2] for j in pos if j != x]
                xs = np.arange(S1.WS_C[0] - S1.WS_R, S1.WS_C[0] + S1.WS_R + 1e-9, S1.GRID)
                ys = np.arange(S1.WS_C[1] - S1.WS_R, S1.WS_C[1] + S1.WS_R + 1e-9, S1.GRID)
                gx, gy = np.meshgrid(xs, ys); P = np.stack([gx.ravel(), gy.ravel()], 1)
                P = P[np.linalg.norm(P - S1.WS_C, axis=1) <= S1.WS_R]
                dmin = np.min(np.stack([np.linalg.norm(P - o, axis=1) for o in others]), axis=0)
                order = np.argsort(-dmin); res = None
                for r_, idx in enumerate(order[:C.MAX_L_TRY]):
                    L = P[idx]
                    p_obj = np.array([L[0], L[1], hd["h"] + S1.PLACE_CLEAR]); p_pre = p_obj + B.APPROACH_D * aa
                    res = C.try_pose_line(V, p_pre, p_obj, u, k, q_prev, log)
                    if res["ok"]:
                        break
                print(f"  {tag} 試 {r_ + 1} 名落點 ok={res['ok']}", flush=True)
                rec["info"] = dict(L=L.tolist(), L_rank=int(r_), min_dist_to_others=float(dmin[idx]),
                                   release_tcp=p_obj.tolist(), prep=p_pre.tolist(), approach_dir=u.tolist(),
                                   keep_grasp_orientation=True)
                if res["ok"]:
                    shift[x] = shift[x] + (p_obj - hd["g"])
                    pos[x] = pos[x] + (p_obj - hd["g"])
            rec["result"] = res; rec["rejected_log"] = log[:200]; rec["n_rejected"] = len(log)
            steps.append(rec)
            if not res["ok"]:
                all_ok = False
                print(f"step{hi_ + 1} {tag} 失敗；被拒候選 {len(log)}", flush=True)
                break
            print(f"step{hi_ + 1} {tag} 通過：候選 #{res['cand_used']}/{res['n_ik_cands']}，直線 "
                  f"{len(res['descend_qs']) - 1} 段，最大跳 {res['max_jump_deg']:.2f}°", flush=True)
            qs = res["descend_qs"]
            events.append(dict(type="move", label=f"{tag} 移到預備點", q=res["q_prep"]))
            if st["action"] == "pick":
                events += [dict(type="gripper", label=f"{tag} 打開夾爪", state="open"),
                           dict(type="line", label=f"{tag} 直線下探", qs=qs[1:]),
                           dict(type="gripper", label=f"{tag} 合起夾爪", state="close"),
                           dict(type="line", label=f"{tag} 直線抬回預備點", qs=res["lift_qs"][1:])]
            else:
                events += [dict(type="line", label=f"{tag} 直線下探到放置點", qs=qs[1:]),
                           dict(type="gripper", label=f"{tag} 打開夾爪放下", state="open"),
                           dict(type="line", label=f"{tag} 直線抬回", qs=res["lift_qs"][1:])]
            q_prev = res["lift_qs"][-1]
    finally:
        n_checks = V.n_checks
        V.close()
    meta = dict(script="llm_label/exec/stage1d_shortside.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                approach="u_C = normalize(u - (u·a)a), close k = a; a tried in order " + a.axes, max_grasp_w=MAX_GRASP_W, pad_half=PAD_HALF,
                validity="MoveIt /check_state_validity group ur5e_arm", n_validity_checks=n_checks,
                approach_d=B.APPROACH_D, delta_step=C.DELTA_STEP, d_tcp=S1.D_TCP, d_tcp_status="待驗證",
                plan_source=str((S1.PLAN_ROOT / a.scene / "plans.json").relative_to(REPO)))
    out.write_text(json.dumps(dict(scene=a.scene, target=a.target, plan=plan, steps=steps, all_ok=all_ok,
                                   build_meta=meta), indent=1, ensure_ascii=False))
    if all_ok:
        out_traj.write_text(json.dumps(dict(scene=a.scene, target=a.target, events=events,
                                            build_meta=dict(meta, source=str(out.relative_to(REPO)),
                                                            move="joint-space direct (not MoveIt-planned)",
                                                            collision_checked="poses+lines by MoveIt state validity; "
                                                                              "transit moves not checked")),
                                       indent=1, ensure_ascii=False))
        print(f"寫入 {out_traj}，事件 {len(events)} 個")
    print("all_ok:", all_ok, "MoveIt 檢查次數:", n_checks)


if __name__ == "__main__":
    main()
