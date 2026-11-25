#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""stage1_poses_ik.py — 執行第 1 階段：把通過符號檢查的計畫展開成每個基本動作的 TCP 目標位姿，逐一求 IK，回報可達性

使用者 2026-10-12 確認的執行規格（stkb3_scene0001「拿起 O0」先做）：
  計畫：取自 data/eval/llm_label_plan_stkb3_sayplan_unblk/<scene>/plans.json 中該目標最終可行計畫（含 done）。
  1 預備點（pick）：a = normalize(相機位置(V) − 質心)，相機位置 = labels actual/annotations.json camera_pos_m；
      預備點 = 質心 + t·a，t 使 z = PREP_Z(0.35 m)；夾爪接近軸 = −a（沿視角 V 視線方向接近）。
  2 descend：沿 −a 直線到 TCP = 質心（質心 = scene_graph.json centroid_m，GT 實心佔據質心）。
  3 夾取方向：GT 網格（ycb google_16k，annotations actual objects 的 position/rotation 擺位，同 eval_mesh）
      水平投影 2D 最小外接矩形的短邊方向 s；閉合軸 k = s 投影到 ⟂(−a) 平面再正規化（兩指從短邊兩側、過質心）。
  4 place(X, table)：落點 L = 工作空間桌面圓盤（圓心 (0.35,0)、r=0.35）內 1 cm 格點中，離「其他物體」水平質心最遠者；
      夾爪垂直朝下（place 無視角），閉合軸 = 抓取時 k 的水平投影；
      descend(L) 的 TCP z = 抓取時「質心 − 網格最低點」+ PLACE_CLEAR(0.005 m)；above(L) = 同 xy、z = PREP_Z。
      ⚠ 已知問題（待使用者決定）：抓取為傾斜接近、放置為垂直朝下 → 手中物體會被轉動，上述放置高度假設物體姿態不變。
  5 IK：Webots toolSlot 鏈（generate_candidate_viewpoints.webots_tool_slot_transform_world；DH 解析鏈與之不等價，
      已數值驗證相對轉換隨關節角變動）做數值 IK（scipy least_squares，多種子），關節極限 = config.JOINT_LIMITS_DEG。
      TCP 位姿 → toolSlot 位姿：夾爪掛載 toolSlot → Ry(π/2) → Rx(−π/2)（world 檔），夾爪 +z（手指方向）= toolSlot +y、
      夾爪 y（手指開合方向）= toolSlot ∓x；TCP 在 toolSlot +y 方向 D_TCP = 0.176962 m
      （取自 controllers/ur5e_controller/ur5e_controller.py FLANGE_TO_TCP_TRANSLATION_M 的註解「兩內指墊中點」【待驗證：
      該值的參考 frame 未經數值核對，第 3 階段在 Webots 讀指墊實際位置驗證】）。閉合軸正負號（夾爪對稱）兩者都試，取可解者。
      可達 = 位置誤差 ≤ 5 mm 且接近軸角度誤差 ≤ 2°；另報 is_collision_free（capsule 自碰撞 + 桌面；⚠ 看不到夾爪與相機）。
      連續步驟取與前一步關節距離最小的解（第一步取與 home 最近）。
輸出（新 root，已存在則 raise）：data/eval/llm_label_exec_stkb3/<scene>/O<t>/stage1_ik.json（含 build_meta）
用法：llm_label/exec/stage1_poses_ik.py stkb3_scene0001 0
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

REPO = Path(__file__).resolve().parents[2]
MAIN_KIN = Path("/home/cho/webots_program/controllers/ur5e_controller/my_ur_kinematics")  # arm worktree 此 submodule 為空；唯讀匯入主線
sys.path.insert(0, str(MAIN_KIN))
sys.path.insert(0, str(REPO / "controllers" / "ycb_supervisor_capture"))
sys.path.insert(0, str(REPO / "srp" / "io"))
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
sys.path.insert(0, str(REPO / "llm_label"))
import generate_candidate_viewpoints as G     # noqa: E402
import eval_mesh as EM                        # noqa: E402
import plan_check_prim as PCP                 # noqa: E402
from labels import label_dir                  # noqa: E402

SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_perview"
PLAN_ROOT = REPO / "data" / "eval" / "llm_label_plan_stkb3_sayplan_unblk"
OUT_ROOT = REPO / "data" / "eval" / "llm_label_exec_stkb3"
PREP_Z = 0.35
WS_C, WS_R = np.array([0.35, 0.0]), 0.35
GRID = 0.01
PLACE_CLEAR = 0.005
D_TCP = 0.176962
POS_TOL, ANG_TOL = 0.005, 2.0
HOME_DEG = G.REFERENCE_DEG


def unit(v):
    n = np.linalg.norm(v)
    if n < 1e-9:
        raise ValueError(f"零向量 {v}")
    return v / n


def short_axis_xy(mesh_w):
    """水平投影 2D 最小外接矩形短邊方向（單位向量，z=0）。"""
    T2, ext = trimesh.bounds.oriented_bounds_2D(mesh_w.vertices[:, :2])
    R = np.linalg.inv(T2)[:2, :2]                 # 矩形軸在世界 xy 的方向（欄）
    ax = R[:, int(np.argmin(ext))]
    return np.array([ax[0], ax[1], 0.0]) / np.linalg.norm(ax), [float(x) for x in ext]


def tcp_frame(p, u, k):
    """TCP 位姿 → toolSlot 4×4（世界）：toolSlot +y = u（接近軸），+x = k（閉合軸），z = x × y。"""
    y = unit(u); x = unit(k - np.dot(k, y) * y); z = np.cross(x, y)
    T = np.eye(4); T[:3, 0], T[:3, 1], T[:3, 2] = x, y, z
    T[:3, 3] = p - D_TCP * y
    return T


def ik(T_target, q_prev):
    lo, hi = G._joint_bounds_rad()
    def res(q):
        T = G.webots_tool_slot_transform_world(list(q))
        return np.concatenate([(T[:3, 3] - T_target[:3, 3]) * 10.0,          # 1 mm ≈ 0.01
                               (T[:3, :3] - T_target[:3, :3]).ravel() * 0.5])
    seeds = G._webots_ik_seeds() + [np.radians(q_prev)]
    sols = []
    for s in seeds:
        r = least_squares(res, s, bounds=(lo, hi), max_nfev=400)
        T = G.webots_tool_slot_transform_world(list(r.x))
        pe = float(np.linalg.norm(T[:3, 3] - T_target[:3, 3]))
        ae = math.degrees(math.acos(float(np.clip(np.dot(T[:3, 1], T_target[:3, 1]), -1, 1))))
        ce = math.degrees(math.acos(float(np.clip(abs(np.dot(T[:3, 0], T_target[:3, 0])), -1, 1))))
        if pe <= POS_TOL and ae <= ANG_TOL and ce <= ANG_TOL:
            sols.append((float(np.linalg.norm(np.degrees(r.x) - np.array(q_prev))), list(np.degrees(r.x)), pe, ae, ce))
    if not sols:
        return None
    sols.sort(key=lambda s: s[0])
    return sols[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene"); ap.add_argument("target", type=int)
    a = ap.parse_args()
    out = OUT_ROOT / a.scene / f"O{a.target}"
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")

    sg, s0 = PCP.load_sg(SG_ROOT / a.scene / "scene_graph.json")
    names = [n["name"] for n in sg["nodes"]]
    cen = {i: np.array(n["centroid_m"], float) for i, n in enumerate(sg["nodes"])}
    task = [t for t in json.loads((PLAN_ROOT / a.scene / "plans.json").read_text())["tasks"] if t["target"] == a.target][0]
    if not task["feasible"]:
        raise ValueError(f"{a.scene} O{a.target} 規劃結果不可行，不執行")
    plan = task["rounds"][-1]["plan"]
    ann = json.loads((label_dir(a.scene) / "actual" / "annotations.json").read_text())
    cam = {Path(i["file_name"]).stem: np.array(i["camera_pos_m"], float) for i in ann["images"]}
    objs = {o["name"]: o for o in ann["images"][0]["objects"]}
    if set(objs) != set(names):
        raise ValueError(f"annotations 物體 {sorted(objs)} != 節點 {sorted(names)}")
    mesh = {}
    for i, nm in enumerate(names):
        m = EM.load_mesh(nm)
        if m is None:
            raise FileNotFoundError(f"缺網格 {nm}")
        o = objs[nm]
        R = EM.aa_to_mat(o.get("rotation_axis_angle", [0, 1, 0, 0])[:3], o.get("rotation_axis_angle", [0, 1, 0, 0])[3])
        mesh[i] = trimesh.Trimesh((m.vertices - EM.ycb_center(nm)) @ R.T + np.asarray(o["position_m"], float),
                                  m.faces, process=False)

    pos = dict(cen)                                 # 物體目前質心（place 後更新）
    steps, q_prev, held_k, held_h = [], list(HOME_DEG), {}, {}
    for hi_, st in enumerate(plan):
        if st["action"] == "done":
            continue
        x = int(st["target"][1:])
        if st["action"] == "pick":
            v = st["view"]; c = pos[x]
            aa = unit(cam[v] - c)
            if aa[2] <= 0:
                raise ValueError(f"{v} 相機不在物體上方")
            p = c + (PREP_Z - c[2]) / aa[2] * aa
            u = -aa
            s, ext = short_axis_xy(mesh[x])
            k = s - np.dot(s, u) * u
            if np.linalg.norm(k) < 0.2:
                raise ValueError(f"O{x} 短邊軸與接近軸近乎平行，閉合軸無定義")
            k = unit(k); held_k[x] = s; held_h[x] = float(c[2] - mesh[x].vertices[:, 2].min())
            targets = [("move_above", p, u, k), ("open", None, None, None), ("descend", c, u, k),
                       ("close", None, None, None), ("lift", p, u, k)]
            info = dict(view=v, centroid=c.tolist(), approach_dir=u.tolist(), prep=p.tolist(),
                        prep_horiz_dist_from_centroid=float(np.linalg.norm((p - c)[:2])),
                        short_axis_xy=s.tolist(), obb_xy_extents=ext, close_axis=k.tolist())
        else:
            others = [pos[j][:2] for j in pos if j != x]
            xs = np.arange(WS_C[0] - WS_R, WS_C[0] + WS_R + 1e-9, GRID)
            ys = np.arange(WS_C[1] - WS_R, WS_C[1] + WS_R + 1e-9, GRID)
            gx, gy = np.meshgrid(xs, ys); P = np.stack([gx.ravel(), gy.ravel()], 1)
            P = P[np.linalg.norm(P - WS_C, axis=1) <= WS_R]
            dmin = np.min(np.stack([np.linalg.norm(P - o, axis=1) for o in others]), axis=0)
            L = P[int(np.argmax(dmin))]
            u = np.array([0.0, 0.0, -1.0]); k = unit(held_k[x])
            pL = np.array([L[0], L[1], held_h[x] + PLACE_CLEAR]); pA = np.array([L[0], L[1], PREP_Z])
            targets = [("move_above(table)", pA, u, k), ("descend(table)", pL, u, k),
                       ("open", None, None, None), ("lift", pA, u, k)]
            info = dict(L=L.tolist(), min_dist_to_others=float(dmin.max()), place_tcp=pL.tolist())
            pos[x] = np.array([L[0], L[1], held_h[x] + PLACE_CLEAR])
        prim = []
        for name, p, u, k in targets:
            if p is None:
                prim.append(dict(prim=name, gripper_only=True)); continue
            best = None
            for sgn in (1, -1):
                r = ik(tcp_frame(p, u, sgn * k), q_prev)
                if r and (best is None or r[0] < best[0]):
                    best = r
            if best is None:
                prim.append(dict(prim=name, tcp=p.tolist(), approach=u.tolist(), reachable=False))
                print(f"step{hi_ + 1} {st['action']}(O{x}) {name}: 不可達 tcp={np.round(p, 3).tolist()}", flush=True)
                continue
            _, q, pe, ae, ce = best
            cf = bool(G.is_collision_free([math.radians(v_) for v_ in q]))
            prim.append(dict(prim=name, tcp=p.tolist(), approach=u.tolist(), reachable=True, joint_deg=q,
                             pos_err_m=pe, approach_err_deg=ae, close_axis_err_deg=ce, collision_free_capsule=cf))
            print(f"step{hi_ + 1} {st['action']}(O{x}) {name}: 可達 tcp={np.round(p, 3).tolist()} "
                  f"q={np.round(q, 1).tolist()} pos_err={pe * 1000:.1f}mm capsule_free={cf}", flush=True)
            q_prev = q
        steps.append(dict(action=st, info=info, prims=prim))

    out.mkdir(parents=True)
    n_tot = sum(1 for s in steps for p in s["prims"] if not p.get("gripper_only"))
    n_ok = sum(1 for s in steps for p in s["prims"] if p.get("reachable"))
    res = dict(scene=a.scene, target=a.target, plan=plan, steps=steps, n_pose=n_tot, n_reachable=n_ok,
               build_meta=dict(script="llm_label/exec/stage1_poses_ik.py",
                               built=datetime.datetime.now().isoformat(timespec="seconds"),
                               plan_source=str((PLAN_ROOT / a.scene / "plans.json").relative_to(REPO)),
                               scene_graph=str((SG_ROOT / a.scene / "scene_graph.json").relative_to(REPO)),
                               prep_z=PREP_Z, ws_center=WS_C.tolist(), ws_r=WS_R, grid=GRID, place_clear=PLACE_CLEAR,
                               d_tcp=D_TCP, d_tcp_status="待驗證(第3階段 Webots 讀指墊位置)", pos_tol=POS_TOL,
                               ang_tol_deg=ANG_TOL, ik="Webots toolSlot chain, least_squares multi-seed",
                               world_mounts=G.WBT_MOUNTS["source"] + " " + str(G.WBT_MOUNTS["world_path"]),
                               kinematics_import=str(MAIN_KIN)))
    (out / "stage1_ik.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(f"可達位姿 {n_ok}/{n_tot}")


if __name__ == "__main__":
    main()
