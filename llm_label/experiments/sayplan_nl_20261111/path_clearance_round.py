#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""path_clearance_round.py — 同 path_clearance_diag_src.py（幾何、允許接觸、被夾物剛性跟隨全部相同），只改三處（使用者 2026-11-15「跑吧」：
  量圓角版新路徑實際離真實網格多近）：
  1. dd（放置位移）改讀 --traj-src 該列自己的 oracle_log（ok 的 place，依序）；不讀 plans.json 的 oracle_llm（舊 oracle 的放置位置可能不同）。
  2. 細分間隔 --dense-deg 必給（相鄰兩點各關節差 ≤ 此值）；輸出記 dense_deg。
  3. 計畫字串仍須與 plans.json 相同（同一題）。
⚠ 題目設計不夠嚴謹，暫時驗證。距離＝python-fcl 最短距離，對象＝GT 真實網格（faithful.scene_meshes），非 MoveIt 的方塊。
⚠ 相鄰軌跡點間以關節空間線性內插近似；控制器實際內插方式不同（待驗證假設：差異可忽略）。
〔原說明〕path_clearance_diag.py — Qwen 正確計畫的 MoveIt 路徑「離其他物體最近多遠」（2026-11-13 使用者「好」）。
問題：Webots 物理執行時有物體每次都被撞倒（plan_exec_phys*.json），但 MoveIt 規劃時已做碰撞檢查。
  已讀程式碼：MoveIt 只在取樣點做「有／無碰撞」判定、無最小距離（未設 padding）；直線段每 1 cm 一點，
  RRT 每 0.144 rad（ompl longest_valid_segment_fraction 0.005 × 關節空間對角線 28.79 rad）一點。
做法（不改任何規劃結果）：
  幾何＝MoveIt 用的同一套：機器人連桿＝URDF（llm_label/moveit/ur5e_2f140_camfix_nodup.urdf.xacro 展開）collision 網格／box，
    連桿位姿＝MoveIt FK（faithful_v2 server，需 move_group，ROS_DOMAIN_ID=59）；物體＝exec/faithful.scene_meshes（GT 網格、annotations 位姿），
    MoveIt 座標＝Webots 世界 − BASE（stage1c_moveit.BASE）。
  場景狀態逐步更新：place 後該物體平移＝oracle_llm 中 ok 的 place 的 dd 累加（dd 相對該次夾取前位置；同 plan_check_g17 的 moved）。
  被夾物：pick 的抬起段、place 的 rrt／下放段，物體隨 tool0 剛性移動（夾取時 tool0 位姿為基準，同 MoveIt attach）。
  允許的接觸（同 grasp_g17 的 ACM，不計入）：pick 下探與合爪時夾爪↔目標物；pick 抬起時 被夾物↔桌面、被夾物↔其原本支撐物；
    被夾物↔夾爪（touch_links）。桌面（table_link）不計。
  每段路徑在關節空間線性細分，相鄰兩點各軸差 ≤ DENSE_DEG（0.5°，我的選擇）。每點算機器人各連桿與被夾物 到 其他每個物體 的最短距離（python-fcl）。
輸出：同資料夾 path_clearance_diag.json（每題每段：原取樣點最短距離、細分後最短距離、最近的一對、發生位置）；stdout 表。
用法：ROS_DOMAIN_ID=59 path_clearance_diag.py stkb3_scene0132:0 stkb6_scene0529:0 ...
"""
import json
import subprocess
import sys
from pathlib import Path

import fcl
import numpy as np
import trimesh
import xml.etree.ElementTree as ET

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label" / "exec"))
import faithful as F  # noqa: E402
import faithful_v2 as F2  # noqa: E402
import stage1c_moveit as C  # noqa: E402
import grasp_oracle_g17h_lazy_mm2_sgw_fast  # noqa: E402,F401  （同正式 oracle：SG_ROOT 改為 llm_label_sg_stkb_world）

PLAN_ROOT = REPO / "data" / "eval" / "llm_label_plan_sp_p1_qwen14b_v3_remote"
XACRO = REPO / "llm_label" / "moveit" / "ur5e_2f140_camfix_nodup.urdf.xacro"
DENSE_DEG = None


def rpy_mat(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def pkg_path(url):
    pkg, rel = url[len("package://"):].split("/", 1)
    share = subprocess.run(["bash", "-c", f"source /opt/ros/jazzy/setup.bash >/dev/null 2>&1; source /home/cho/webots_program/ros2_ws/install/setup.bash >/dev/null 2>&1; ros2 pkg prefix --share {pkg}"],
                           capture_output=True, text=True).stdout.strip()
    if not share:
        raise RuntimeError(f"找不到套件 {pkg}")
    return str(Path(share) / rel)


def robot_geoms():
    xml = subprocess.run(["bash", "-c", f"source /opt/ros/jazzy/setup.bash >/dev/null 2>&1; source /home/cho/webots_program/ros2_ws/install/setup.bash >/dev/null 2>&1; xacro {XACRO}"],
                         capture_output=True, text=True, check=True).stdout
    out = {}
    for l in ET.fromstring(xml).findall("link"):
        n = l.get("name")
        if n == "table_link":
            continue
        for c in l.findall("collision"):
            g = c.find("geometry")[0]; o = c.find("origin")
            T = np.eye(4)
            if o is not None:
                T[:3, :3] = rpy_mat(*map(float, o.get("rpy", "0 0 0").split())); T[:3, 3] = list(map(float, o.get("xyz", "0 0 0").split()))
            if g.tag == "mesh":
                m = trimesh.load(pkg_path(g.get("filename")), force="mesh")
                if g.get("scale"):
                    m.apply_scale(list(map(float, g.get("scale").split())))
            elif g.tag == "box":
                m = trimesh.creation.box(extents=list(map(float, g.get("size").split())))
            else:
                raise RuntimeError(f"未處理的幾何 {g.tag}")
            m.apply_transform(T); out.setdefault(n, []).append(m)
    return {n: trimesh.util.concatenate(ms) for n, ms in out.items()}


def bvh(m):
    b = fcl.BVHModel(); b.beginModel(len(m.vertices), len(m.faces)); b.addSubModel(np.asarray(m.vertices, float), np.asarray(m.faces, int)); b.endModel(); return b


def tf(T):
    return fcl.Transform(T[:3, :3], T[:3, 3])


def pose_T(p):
    T = np.eye(4); T[:3, :3] = F.quat_to_mat(p[3:]); T[:3, 3] = p[:3]; return T


def densify(points):
    P = [np.array(points[0], float)]
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.array(a, float), np.array(b, float); n = max(1, int(np.ceil(np.max(np.abs(b - a)) / DENSE_DEG)))
        P += [a + (b - a) * k / n for k in range(1, n + 1)]
    orig = [0]; acc = 0
    for a, b in zip(points[:-1], points[1:]):
        acc += max(1, int(np.ceil(np.max(np.abs(np.array(b, float) - np.array(a, float))) / DENSE_DEG))); orig.append(acc)
    return P, set(orig)


def main():
    av = sys.argv[1:]
    i = av.index("--traj-src"); SRC = av[i + 1]; del av[i:i + 2]
    i = av.index("--out"); OUTF = HERE / av[i + 1]; del av[i:i + 2]
    global DENSE_DEG
    i = av.index("--dense-deg"); DENSE_DEG = float(av[i + 1]); del av[i:i + 2]
    if OUTF.exists():
        raise RuntimeError(f"{OUTF} 已存在")
    R = {(r["scene"], r["task_index"]): r for r in json.loads((HERE / SRC).read_text())["rows"]}
    tasks = [(s, int(i)) for s, i in (x.split(":") for x in av)]
    RG = robot_geoms(); links = sorted(RG); RB = {n: bvh(m) for n, m in RG.items()}
    S = F2.Server(); out = []
    try:
        for sc, ti in tasks:
            t = json.loads((PLAN_ROOT / sc / "plans.json").read_text())["tasks"][ti]
            r_ = R[(sc, ti)]
            if not r_["correct"] or r_["final_plan"] != t["final_plan"]:
                raise RuntimeError(f"{sc}#{ti}：recheck 不可行或計畫不同")
            traj = r_["trajectory"]
            oks = [o for o in r_["oracle_log"] if o["cmd"] == "place" and o.get("ok")]
            if len(oks) != sum(1 for s in traj if s["action"].startswith("place")):
                raise RuntimeError(f"{sc}#{ti}：oracle place 紀錄數與計畫不符，無法對應 dd")
            M, names = F.scene_meshes(sc)
            base = np.asarray(C.BASE, float)
            V0 = {i: np.asarray(M[i].vertices, float) - base for i in M}          # MoveIt 座標
            off = {i: np.zeros(3) for i in M}
            sg = json.loads((REPO / "data" / "eval" / "llm_label_sg_stkb_world" / sc / "scene_graph.json").read_text())
            on = {(i, j) for i in range(len(names)) for j in range(len(names)) if sg["on"][i][j]}
            OB = {i: bvh(trimesh.Trimesh(V0[i], M[i].faces, process=False)) for i in M}
            pi = 0; rec = dict(scene=sc, task_index=ti, plan=[s["action"] for s in traj], segments=[])
            for st in traj:
                x = int(st["action"].split("(O")[1].split(")")[0].split(",")[0]); is_pick = st["action"].startswith("pick")
                supports = {j for (i, j) in on if i == x}
                held = None; q_grasp = None
                for gi, g in enumerate(st["segments"]):
                    if g["kind"] == "gripper":
                        continue
                    phase = ("pick_rrt", "pick_down", None, "pick_up")[gi] if is_pick else ("place_rrt", "place_down", None, "place_retreat")[gi]
                    if phase in ("pick_up", "place_rrt", "place_down"):
                        if held is None:
                            qg = st["segments"][1]["points"][-1] if is_pick else None
                            if is_pick:
                                q_grasp = qg; fcg = g["finger"]
                            else:
                                q_grasp, fcg = HELD[x]
                            Tg = pose_T(S.fk(q_grasp, fcg, ["tool0"])["tool0"])
                            held = (np.linalg.inv(Tg), V0[x] + off[x], M[x].faces)
                    else:
                        held = None
                    P, orig = densify(g["points"])
                    fin = float(g.get("finger", 0.0))
                    best = dict(d=np.inf); best_o = dict(d=np.inf)
                    for k, q in enumerate(P):
                        poses = S.fk(list(q), fin, links + ["tool0"])
                        for i in M:
                            if held is not None and i == x:
                                continue
                            To = np.eye(4); To[:3, 3] = off[i]
                            for ln in links:
                                if ln in F.GRIPPER_LINKS and i == x and phase in ("pick_down",):
                                    continue
                                r = fcl.DistanceResult(); fcl.distance(fcl.CollisionObject(RB[ln], tf(pose_T(poses[ln]))), fcl.CollisionObject(OB[i], tf(To)), fcl.DistanceRequest(), r)
                                if r.min_distance < best["d"]:
                                    best = dict(d=float(r.min_distance), a=ln, b=names[i], k=k, frac=round(k / max(1, len(P) - 1), 3))
                                if k in orig and r.min_distance < best_o["d"]:
                                    best_o = dict(d=float(r.min_distance), a=ln, b=names[i], k=k)
                            if held is not None and not (phase == "pick_up" and i in supports):
                                Tinv, Vh, Fh = held; Tt = pose_T(poses["tool0"]) @ Tinv
                                hb = fcl.BVHModel(); hb.beginModel(len(Vh), len(Fh)); hb.addSubModel(Vh, np.asarray(Fh, int)); hb.endModel()
                                r = fcl.DistanceResult(); fcl.distance(fcl.CollisionObject(hb, tf(Tt)), fcl.CollisionObject(OB[i], tf(To)), fcl.DistanceRequest(), r)
                                if r.min_distance < best["d"]:
                                    best = dict(d=float(r.min_distance), a="held:" + names[x], b=names[i], k=k, frac=round(k / max(1, len(P) - 1), 3))
                                if k in orig and r.min_distance < best_o["d"]:
                                    best_o = dict(d=float(r.min_distance), a="held:" + names[x], b=names[i], k=k)
                    rec["segments"].append(dict(step=st["action"], phase=phase, n_orig=len(g["points"]), n_dense=len(P),
                                                min_dense_mm=round(best["d"] * 1000, 2), pair_dense=[best.get("a"), best.get("b")], frac=best.get("frac"),
                                                min_orig_mm=round(best_o["d"] * 1000, 2), pair_orig=[best_o.get("a"), best_o.get("b")]))
                    print(f"{sc}#{ti} {st['action']:18s} {phase:13s} 原點 {len(g['points']):3d}→細分 {len(P):4d}  最近 原取樣 {best_o['d']*1000:7.2f} mm "
                          f"/ 細分 {best['d']*1000:7.2f} mm（{best.get('a')} ↔ {best.get('b')}，段內 {best.get('frac')}）", flush=True)
                if is_pick:
                    HELD[x] = (q_grasp, st["segments"][3]["finger"])
                else:
                    off[x] = off[x] + np.array(oks[pi]["dd"]); pi += 1
            out.append(rec)
    finally:
        S.close()
        OUTF.write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, traj_src=SRC, plan_root=str(PLAN_ROOT.relative_to(REPO)),
                                                                                         dense_deg=DENSE_DEG, dd_src="traj_src rows[].oracle_log（ok place）", note="題目設計不夠嚴謹，暫時驗證", urdf=str(XACRO.relative_to(REPO))), rows=out), indent=1, ensure_ascii=False))


HELD = {}

if __name__ == "__main__":
    main()
