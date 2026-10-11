#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""stage1b_cartesian.py — 執行第 1 階段（修訂）：預備點沿視線退 0.1 m、直線下探/抬起切小段逐段 IK、放置保持抓取姿態

使用者 2026-10-12 修訂（取代 stage1_poses_ik.py 的 1/2/4 項；stage1_poses_ik.py 保留不改，其結果見 exec_stage1 RESULT）：
  (1b) 預備點 = 質心 + APPROACH_D(0.1 m)·a，a = normalize(相機位置(V) − 質心)；接近軸 u = −a。
  (2b) descend / lift 為笛卡兒直線：預備點 ↔ 質心以 STEP(0.01 m) 切段，逐段 IK，種子 = 前一段解（保持同一解分支）；
       每段任一關節變化 > MAX_JUMP_DEG(10°) 或位置/角度超出容許 → 該直線判「不可連續」。
  (3)  放置保持抓取時的夾爪姿態（物體在手中不轉動），只平移：
       釋放點 TCP = (L.x, L.y, h + PLACE_CLEAR)，h = 抓取時「質心 z − 物體網格最低點 z」；
       above(L) = 釋放點 + APPROACH_D·a（沿抓取時的接近軸退回）；descend(L) / lift 同 (2b) 切段。
  不變（同 stage1_poses_ik.py）：質心 / 閉合軸（水平 OBB 短邊投影 ⟂ 接近軸）/ 落點 L 演算法 / TCP→toolSlot 掛載 / D_TCP【待驗證】/
       可達判定（位置 ≤ 5 mm、接近軸與閉合軸角度 ≤ 2°）/ capsule 檢查（僅參考，看不到夾爪與相機）。
  (4') 落點 L（使用者 2026-10-12 確認修訂）：依「離其他物體水平質心最遠」排序，逐一檢查，取第一個
       「預備點 IK 可達 + 下探直線可連續 + 抬起直線可連續」者；檢查上限 MAX_L_TRY 名，超過仍無解 → 該步失敗並記錄。
  預備點本身（每次 pick/place 的第一個位姿）用多種子 IK，取與前一個已知關節（起點 = REFERENCE_DEG）距離最小的解；
  步驟之間的移動（例：lift 結束 → 下一個 above）為關節空間移動，交給第 2 階段 MoveIt，不在此檢查。
輸出：data/eval/llm_label_exec_stkb3/<scene>/O<t>/stage1b.json（檔案已存在則 raise）
用法：llm_label/exec/stage1b_cartesian.py stkb3_scene0001 0
"""
import argparse
import datetime
import json
import math
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy.optimize import least_squares

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stage1_poses_ik as S1                  # noqa: E402  (共用：G/EM/PCP、tcp_frame、ik、short_axis_xy、常數)

G, EM, PCP = S1.G, S1.EM, S1.PCP
REPO = S1.REPO
APPROACH_D = 0.10
STEP = 0.01
MAX_JUMP_DEG = 10.0
MAX_L_TRY = 300


def errs(q, T_t):
    T = G.webots_tool_slot_transform_world(list(np.radians(q)))
    pe = float(np.linalg.norm(T[:3, 3] - T_t[:3, 3]))
    ae = math.degrees(math.acos(float(np.clip(np.dot(T[:3, 1], T_t[:3, 1]), -1, 1))))
    ce = math.degrees(math.acos(float(np.clip(abs(np.dot(T[:3, 0], T_t[:3, 0])), -1, 1))))
    return pe, ae, ce


def local_ik(T_t, q_seed_deg):
    lo, hi = G._joint_bounds_rad()
    def res(q):
        T = G.webots_tool_slot_transform_world(list(q))
        return np.concatenate([(T[:3, 3] - T_t[:3, 3]) * 10.0, (T[:3, :3] - T_t[:3, :3]).ravel() * 0.5])
    r = least_squares(res, np.clip(np.radians(q_seed_deg), lo, hi), bounds=(lo, hi), max_nfev=400)
    return list(np.degrees(r.x))


def line(p0, p1, u, k, q0):
    """p0→p1 直線切段，逐段 local IK（種子=前一段）；回傳 dict(ok, n_seg, max_jump_deg, max_pos_err, q_end, fail)。"""
    n = max(1, int(math.ceil(np.linalg.norm(p1 - p0) / STEP)))
    q, mj, mp = list(q0), 0.0, 0.0
    for i in range(1, n + 1):
        p = p0 + (p1 - p0) * i / n
        T_t = S1.tcp_frame(p, u, k)
        qn = local_ik(T_t, q)
        pe, ae, ce = errs(qn, T_t)
        jump = float(np.max(np.abs(np.array(qn) - np.array(q))))
        mj, mp = max(mj, jump), max(mp, pe)
        if pe > S1.POS_TOL or ae > S1.ANG_TOL or ce > S1.ANG_TOL or jump > MAX_JUMP_DEG:
            return dict(ok=False, n_seg=n, fail_seg=i, fail_tcp=p.tolist(), pos_err=pe, ang_err=ae, close_err=ce,
                        jump_deg=jump, max_jump_deg=mj, max_pos_err=mp, q_end=None)
        q = qn
    return dict(ok=True, n_seg=n, max_jump_deg=mj, max_pos_err=mp, q_end=q,
                collision_free_capsule_end=bool(G.is_collision_free(list(np.radians(q)))))


def try_seg(p_pre, p_obj, u, k, q_prev):
    """預備點多種子 IK（兩閉合軸正負號取近者）→ 下探直線 → 抬起直線。回傳 (ok, rec)。"""
    best = None
    for sgn in (1, -1):
        r = S1.ik(S1.tcp_frame(p_pre, u, sgn * k), q_prev)
        if r and (best is None or r[0] < best[0]):
            best = (r[0], r[1], r[2], sgn)
    if best is None:
        return False, dict(prep_ik=dict(reachable=False))
    _, q_pre, pe, sgn = best; kk = sgn * k
    rec = dict(prep_ik=dict(reachable=True, joint_deg=q_pre, pos_err_m=pe, close_sign=sgn,
                            jump_from_prev_deg=float(np.max(np.abs(np.array(q_pre) - np.array(q_prev)))),
                            collision_free_capsule=bool(G.is_collision_free(list(np.radians(q_pre))))))
    rec["descend_line"] = down = line(p_pre, p_obj, u, kk, q_pre)
    if not down["ok"]:
        return False, rec
    rec["lift_line"] = up = line(p_obj, p_pre, u, kk, down["q_end"])
    return up["ok"], rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene"); ap.add_argument("target", type=int)
    a = ap.parse_args()
    out = S1.OUT_ROOT / a.scene / f"O{a.target}" / "stage1b.json"
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")

    sg, _ = PCP.load_sg(S1.SG_ROOT / a.scene / "scene_graph.json")
    names = [n["name"] for n in sg["nodes"]]
    pos = {i: np.array(n["centroid_m"], float) for i, n in enumerate(sg["nodes"])}
    task = [t for t in json.loads((S1.PLAN_ROOT / a.scene / "plans.json").read_text())["tasks"] if t["target"] == a.target][0]
    if not task["feasible"]:
        raise ValueError(f"{a.scene} O{a.target} 規劃結果不可行，不執行")
    plan = task["rounds"][-1]["plan"]
    ann = json.loads((S1.label_dir(a.scene) / "actual" / "annotations.json").read_text())
    cam = {Path(i["file_name"]).stem: np.array(i["camera_pos_m"], float) for i in ann["images"]}
    objs = {o["name"]: o for o in ann["images"][0]["objects"]}
    if set(objs) != set(names):
        raise ValueError("annotations 物體與節點不符")
    mesh = {}
    for i, nm in enumerate(names):
        m = EM.load_mesh(nm); o = objs[nm]
        R = EM.aa_to_mat(o.get("rotation_axis_angle", [0, 1, 0, 0])[:3], o.get("rotation_axis_angle", [0, 1, 0, 0])[3])
        mesh[i] = trimesh.Trimesh((m.vertices - EM.ycb_center(nm)) @ R.T + np.asarray(o["position_m"], float),
                                  m.faces, process=False)

    q_prev, held, steps = list(S1.HOME_DEG), {}, []
    for hi_, st in enumerate(plan):
        if st["action"] == "done":
            continue
        x = int(st["target"][1:])
        rec = dict(action=st)
        if st["action"] == "pick":
            c = pos[x]; aa = S1.unit(cam[st["view"]] - c); u = -aa
            s, ext = S1.short_axis_xy(mesh[x])
            k = s - np.dot(s, u) * u
            if np.linalg.norm(k) < 0.2:
                raise ValueError(f"O{x} 閉合軸無定義")
            k = S1.unit(k)
            p_pre, p_obj = c + APPROACH_D * aa, c
            held[x] = dict(aa=aa, u=u, k=k, h=float(c[2] - mesh[x].vertices[:, 2].min()))
            rec["info"] = dict(view=st["view"], centroid=c.tolist(), approach_dir=u.tolist(), prep=p_pre.tolist(),
                               obb_xy_extents=ext, close_axis=k.tolist())
        else:
            hd = held[x]; u, k, aa = hd["u"], hd["k"], hd["aa"]
            others = [pos[j][:2] for j in pos if j != x]
            xs = np.arange(S1.WS_C[0] - S1.WS_R, S1.WS_C[0] + S1.WS_R + 1e-9, S1.GRID)
            ys = np.arange(S1.WS_C[1] - S1.WS_R, S1.WS_C[1] + S1.WS_R + 1e-9, S1.GRID)
            gx, gy = np.meshgrid(xs, ys); P = np.stack([gx.ravel(), gy.ravel()], 1)
            P = P[np.linalg.norm(P - S1.WS_C, axis=1) <= S1.WS_R]
            dmin = np.min(np.stack([np.linalg.norm(P - o, axis=1) for o in others]), axis=0)
            order = np.argsort(-dmin)
            ok, tried = False, 0
            for idx in order[:MAX_L_TRY]:
                tried += 1
                L = P[idx]
                p_obj = np.array([L[0], L[1], hd["h"] + S1.PLACE_CLEAR]); p_pre = p_obj + APPROACH_D * aa
                ok, seg = try_seg(p_pre, p_obj, u, k, q_prev)
                if ok:
                    break
            rec["info"] = dict(L=L.tolist(), L_rank=tried - 1, n_L_tried=tried, n_L_candidates=int(len(P)),
                               min_dist_to_others=float(dmin[idx]), min_dist_best_unconstrained=float(dmin.max()),
                               release_tcp=p_obj.tolist(), prep=p_pre.tolist(), approach_dir=u.tolist(),
                               keep_grasp_orientation=True)
            rec.update(seg)
            if not ok:
                print(f"step{hi_ + 1} place(O{x}) 前 {tried} 名落點皆不可行", flush=True)
                steps.append(rec); break
            pos[x] = p_obj.copy()
        if st["action"] == "pick":
            ok, seg = try_seg(p_pre, p_obj, u, k, q_prev)
            rec.update(seg)
            if not ok:
                print(f"step{hi_ + 1} pick(O{x}) 失敗：{ {kk_: vv for kk_, vv in seg.items()} }", flush=True)
                steps.append(rec); break
        print(f"step{hi_ + 1} {st['action']}(O{x}) 預備點 {np.round(p_pre, 3).tolist()} "
              f"q={np.round(rec['prep_ik']['joint_deg'], 1).tolist()} | 下探 {rec['descend_line']['n_seg']} 段 最大跳 "
              f"{rec['descend_line']['max_jump_deg']:.2f}° | 抬起最大跳 {rec['lift_line']['max_jump_deg']:.2f}° | "
              f"末端 capsule={rec['descend_line']['collision_free_capsule_end']}"
              + (f" | L={np.round(L, 2).tolist()} rank={rec['info']['L_rank']}" if st['action'] == 'place' else ''), flush=True)
        q_prev = rec["lift_line"]["q_end"]
        steps.append(rec)

    ok = all(s.get("prep_ik", {}).get("reachable") and s.get("descend_line", {}).get("ok") and s.get("lift_line", {}).get("ok")
             for s in steps) and len(steps) == sum(1 for s in plan if s["action"] != "done")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(scene=a.scene, target=a.target, plan=plan, steps=steps, all_ok=ok,
                                   build_meta=dict(script="llm_label/exec/stage1b_cartesian.py",
                                                   built=datetime.datetime.now().isoformat(timespec="seconds"),
                                                   approach_d=APPROACH_D, step=STEP, max_jump_deg=MAX_JUMP_DEG, max_l_try=MAX_L_TRY,
                                                   l_rule="rank by dist-to-others desc, first feasible (prep IK + descend/lift lines)",
                                                   shared_from="llm_label/exec/stage1_poses_ik.py",
                                                   d_tcp=S1.D_TCP, d_tcp_status="待驗證",
                                                   plan_source=str((S1.PLAN_ROOT / a.scene / "plans.json").relative_to(REPO)))),
                              indent=1, ensure_ascii=False))
    print("全部直線可連續執行:", ok)


if __name__ == "__main__":
    main()
