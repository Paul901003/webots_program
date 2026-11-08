#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""live_demo_v2.py — live_demo.py 的正規附著版（使用者 2026-11-08 確認；live_demo.py 不改）。
與 live_demo.py 的差別（照 MoveIt Task Constructor 官方 demo/src/pick_place_task.cpp；原因見
llm_label/experiments/moveit_fcl_dup_urdf_20261108/RESULT.md §9–§10）：
  - 執行端用 faithful_v2（moveit_faithful_server_v2）：被夾物體以 attach/detach 在 MoveIt 場景狀態中換身分，請求不再臨時附帶 attached。
  - pick：合爪 → attach → ACM 允許「物體↔table_link、物體↔支撐物」→ 直線抬起 → ACM 取消這些允許。
  - place(table)：平移 dd 的 z 加 0.1 mm（官方 place_surface_offset 0.0001）；下放時**不**允許物體↔桌面 → 開爪 → detach → 抬起。
  - 夾法選擇仍用 oracle grasp_llm3.grasp（同 g12），它要舊介面，所以另開一個舊版 faithful.Server 只給 oracle 用（與 g12 相同，
    含 RESULT §9 的 ACM 遺失風險，oracle 改版留待 g17）；oracle 結束後執行端重設場景。
以下為 live_demo.py 原說明：
live_demo.py — 即時展示一題：LLM 規劃（印 prompt / 回應 / 檢查回饋）→ 計畫通過後逐段運動規劃並即時在 RViz 與 Webots 執行（使用者 2026-11-04 確認）。

規劃：與正式結果 g12（llm_label/plan_llava_g12.py，8B LLaVA、--lenient-json、repetition_penalty 1.0、GT 場景圖、最多 6 輪、
  檢查器 plan_check_g11 + grasp_oracle_g12）同一套 prompt / 範例 / 解碼 / 檢查；每輪在終端機印出完整 prompt（chat 包裝後）、LLM 原始回應、解析出的計畫、檢查結果。
執行（計畫通過後才做；不存任何檔案）：
  場景狀態照 plan_check_g11：moved（放下物體的平移）、on、hold；網格＝grasp_gen_v3.load_scene（GT），grasp_oracle_g11.apply 套用 moved。
  pick(x)：grasp_llm3.grasp（同 oracle 規則）求第一個可行夾法 → 重新規劃：RRT **從目前手臂姿態** → 預備點；笛卡兒下探；合爪；
           附著目標；笛卡兒抬回預備點（ACM 設定同 grasp_llm3.try_ik）。手上有東西時先照 place(table) 放下（同 g12 自動放下）。
  place(x, table)（**新寫**，正式結果不規劃 place 的手臂運動）：空位＝grasp_oracle_g12.spot_far → 平移 dd；放置 TCP＝夾取時 TCP + dd（姿態不變）；
           IK（stage1c.ik_all，種子＝目前姿態）→ RRT（帶附著物體）→ 笛卡兒下放（允許物體↔桌面）→ 開爪 → 笛卡兒抬起（允許夾爪↔物體）。
  每段：發布到 RViz（rviz_traj_pub.py → /display_planned_path）＋送 Webots（controllers/llm_label_live_exec，TCP）並等 Webots 回覆，印出到位誤差與物體位置。
  任何一段運動規劃失敗 → 停止並印原因。
限制：Webots 是物理模擬，MoveIt 規劃通過不保證 Webots 夾得住；Webots 物體依 annotations actual 生成（與 GT 網格同源）。
需求：move_group 已啟動（FCL＋nodup URDF：llm_label/moveit/planning_camfix_nodup_launch.py，ROS_DOMAIN_ID=59；2026-11-08 起流程改用，見 llm_label/experiments/moveit_fcl_dup_urdf_20261108/RESULT.md）、shell 已 source ROS2；Webots 以同一 SCENE 開 worlds/llm_label_live_exec.wbt（除非 --no-webots）。
注意：正式結果 g12 是 Bullet＋camfix（含重複副本）跑的，FCL 下規劃檢查結果可能不同。
用法：ROS_DOMAIN_ID=59 llm_label/exec/live_demo_v2.py stkb3_scene0004 0 [--no-webots] [--no-rviz]
"""
import argparse
import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import faithful as F                           # noqa: E402
import faithful_v2 as F2                        # noqa: E402
import grasp_gen as GG                         # noqa: E402
import grasp_gen_v3 as GG3                     # noqa: E402
import grasp_llm3 as GL                        # noqa: E402
import grasp_oracle_g11 as O11                 # noqa: E402
import grasp_oracle_g12 as O12                 # noqa: E402
import stage1_poses_ik as S1                   # noqa: E402
import stage1c_moveit as C                     # noqa: E402

BAR = "=" * 100
PLAN_TAG = "@@PLAN@@ "
PLACE_SURFACE_OFFSET = 0.0001     # m；MoveIt Task Constructor demo panda_config.yaml place_surface_offset


class Fail(Exception):
    pass


class Link:
    """一行 JSON 進、一行 JSON 出的子行程（RViz 發布）或 TCP（Webots）。"""
    def __init__(self, proc=None, sock=None):
        self.p, self.s = proc, sock
        self.f = sock.makefile("r") if sock else None

    def ask(self, **d):
        line = json.dumps(d) + "\n"
        if self.p:
            self.p.stdin.write(line); self.p.stdin.flush(); r = json.loads(self.p.stdout.readline())
        else:
            self.s.sendall(line.encode()); r = json.loads(self.f.readline())
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        if self.p:
            self.p.stdin.close(); self.p.wait(timeout=10)
        else:
            self.s.close()


class Runner:
    def __init__(self, S, scene, rviz, webots, S_oracle):
        self.S, self.scene, self.rviz, self.webots, self.S_or = S, scene, rviz, webots, S_oracle
        self.sg, self.meshes, self.names = GG3.load_scene(scene)
        self.N = len(self.sg["nodes"])
        self.on = {(a, b) for a in range(self.N) for b in range(self.N) if self.sg["on"][a][b]}
        self.moved, self.hold, self.q, self.grip = {}, None, list(S1.HOME_DEG), None

    def cur(self):
        return O11.apply(self.sg, self.meshes, self.moved, self.on)

    def world(self, skip=()):
        sg2, m2 = self.cur()
        self.S.scene([F.obj_msg(f"O{i}", m2[i], C.BASE) for i in range(self.N) if i not in skip], [f"O{i}" for i in range(50)]); self.S.acm()
        return sg2, m2

    def seg(self, label, kind, r, attached=None, finger=0.0):
        if not r["ok"]:
            raise Fail(f"{label}：{kind} 運動規劃失敗 error_code={r.get('error_code')} fraction={r.get('fraction')}")
        print(f"  ▶ {label}：MoveIt {kind} 通過，{len(r['points'])} 點", flush=True)
        if self.rviz:
            self.rviz.ask(points=r["points"], times=r.get("times"), finger=finger, attached=[attached] if attached else [])
        if self.webots:
            w = self.webots.ask(cmd="line", label=label, qs=r["points"][1:] or r["points"])
            print(f"    Webots：到位={w['ok']} 最大關節誤差 {w['max_err_deg']}°；物體 {w['objects']}", flush=True)
        self.q = r["points"][-1]

    def gripper(self, label, state):
        print(f"  ▶ {label}", flush=True)
        if self.webots:
            w = self.webots.ask(cmd="gripper", label=label, state=state)
            print(f"    Webots：物體 {w['objects']}", flush=True)

    def pick(self, x):
        if self.hold is not None:
            self.place_table(self.hold, auto=True)
        oid = f"O{x}"
        sg2, m2 = self.world()
        objs = {i: F.obj_msg(f"O{i}", m2[i], C.BASE) for i in range(self.N)}
        self.S_or.scene([objs[i] for i in range(self.N)], [f"O{i}" for i in range(50)]); self.S_or.acm()
        res = GL.grasp(self.S_or, x, list(range(self.N)), sg2, m2, objs)
        self.S_or.scene([], [f"O{i}" for i in range(50)]); self.S_or.acm()
        if not res["graspable"]:
            raise Fail(f"pick({oid})：oracle 判不可夾 {res['summary']['cand_outcomes']} {res['summary']['attempt_gates']}")
        cand = next(c for c in res["candidates"] if c.get("ok"))
        cands, _ = GG.candidates(m2[x], np.array(sg2["nodes"][x]["centroid_m"]))
        cd = next(c for c in cands if "skipped" not in c and c["axis"] == cand["axis"] and c["theta"] == cand["theta"]
                  and c["h_sign"] == cand["h_sign"])
        u, k = cd["u"], cand["sign"] * cd["a"]
        g, p_pre, fc = np.array(cand["grasp_point"]), np.array(cand["prep"]), cand["close_finger"]
        print(f"  夾法：{cand['axis']} 軸、θ={cand['theta']}°、h_sign={cand['h_sign']}、合爪角 {fc:.3f} rad", flush=True)
        supports = [z for z in range(self.N) if (x, z) in self.on]
        self.world()
        self.seg(f"pick({oid}) RRT 到預備點", "RRT", self.S.rpc(cmd="plan_joint", start=dict(q=self.q, finger=0.0),
                                                       goal_deg=cand["q_prep"], planning_time=GL.PLAN_TIME, attempts=GL.PLAN_ATTEMPTS))
        self.gripper(f"pick({oid}) 打開夾爪", "open")
        t0 = self.S.fk(self.q, 0.0, ["tool0"])["tool0"]
        t_g = list(np.array(t0[:3]) + (g - p_pre)) + list(t0[3:])
        self.seg(f"pick({oid}) 直線下探", "笛卡兒", self.S.rpc(cmd="cartesian", start=dict(q=self.q, finger=0.0), link="tool0",
                                                         waypoints=[t_g], eef_step=0.01))
        self.gripper(f"pick({oid}) 合起夾爪", "close")
        att = F.attached(self.S, oid, m2[x], C.BASE, self.q, fc)          # 只給 RViz 顯示用
        self.S.attach(oid, self.q, fc)
        self.S.acm([(oid, "table_link")] + [(oid, f"O{z}") for z in supports])
        print(f"  attach {oid}；ACM 允許 {oid}↔table_link" + "".join(f"、{oid}↔O{z}" for z in supports), flush=True)
        self.seg(f"pick({oid}) 直線抬起", "笛卡兒", self.S.rpc(cmd="cartesian", start=dict(q=self.q, finger=fc),
                                                         link="tool0", waypoints=[t0], eef_step=0.01), attached=att, finger=fc)
        self.S.acm()
        print(f"  ACM 取消 {oid} 與桌面/支撐物的允許", flush=True)
        self.on = {t for t in self.on if t[0] != x}
        self.hold, self.grip = x, dict(att=att, fc=fc, u=u, k=k, g=g, p_pre=p_pre)

    def place_table(self, x, auto=False):
        if self.hold != x:
            raise Fail(f"place(O{x})：手上不是 O{x}")
        oid, gp, tag = f"O{x}", self.grip, ("自動放下" if auto else "place")
        sg2, m2 = self.cur()
        dd, _ = O12.spot_far(m2, x, list(range(self.N)), sg2["nodes"][x]["centroid_m"])
        if dd is None:
            raise Fail(f"{tag}({oid})：沒有空位")
        dd = np.asarray(dd, float); dd[2] += PLACE_SURFACE_OFFSET
        print(f"  空位：平移（z 已加 {PLACE_SURFACE_OFFSET*1000:.1f} mm） {np.round(dd, 3).tolist()} m", flush=True)
        self.world(skip=[x])
        qs = C.ik_all(S1.tcp_frame(gp["p_pre"] + dd, gp["u"], gp["k"]), self.q)
        if not qs:
            raise Fail(f"{tag}({oid})：放置預備點無 IK 解")
        st = dict(q=self.q, finger=gp["fc"])
        self.seg(f"{tag}({oid}) RRT 到放置預備點", "RRT", self.S.rpc(cmd="plan_joint", start=st, goal_deg=qs[0],
                                                            planning_time=GL.PLAN_TIME, attempts=GL.PLAN_ATTEMPTS),
                 attached=gp["att"], finger=gp["fc"])
        t0 = self.S.fk(self.q, gp["fc"], ["tool0"])["tool0"]
        t_g = list(np.array(t0[:3]) + (gp["g"] - gp["p_pre"])) + list(t0[3:])
        self.S.acm()                                                      # 下放不允許物體↔桌面（官方 demo）
        self.seg(f"{tag}({oid}) 直線下放", "笛卡兒", self.S.rpc(cmd="cartesian", start=dict(q=self.q, finger=gp["fc"]),
                                                           link="tool0", waypoints=[t_g], eef_step=0.01), attached=gp["att"], finger=gp["fc"])
        self.gripper(f"{tag}({oid}) 打開夾爪", "open")
        self.S.detach(oid, self.q, gp["fc"])
        print(f"  detach {oid}（放回場景）", flush=True)
        self.moved[x] = list(np.asarray(self.moved.get(x, [0, 0, 0]), float) + dd)
        self.hold, self.grip = None, None
        self.world()
        self.S.acm([(oid, f) for f in F.GRIPPER_LINKS])
        self.seg(f"{tag}({oid}) 直線抬起", "笛卡兒", self.S.rpc(cmd="cartesian", start=dict(q=self.q, finger=0.0), link="tool0",
                                                           waypoints=[t0], eef_step=0.01))
        self.S.acm()


def plan_live(scene, target):
    """在 llava 環境跑 live_plan.py（g12 規劃），即時轉印它的輸出；回傳通過的計畫或 None。"""
    p = subprocess.Popen([str(HERE / "live_plan.py"), scene, str(target)], stdout=subprocess.PIPE, text=True, bufsize=1)
    plan = "missing"
    for line in p.stdout:
        if line.startswith(PLAN_TAG):
            plan = json.loads(line[len(PLAN_TAG):])
        else:
            print(line, end="", flush=True)
    if p.wait() != 0 or plan == "missing":
        raise RuntimeError(f"live_plan.py 失敗（exit {p.returncode}）")
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("target", type=int)
    ap.add_argument("--no-webots", action="store_true")
    ap.add_argument("--no-rviz", action="store_true")
    ap.add_argument("--port", type=int, default=5577)
    a = ap.parse_args()
    webots = rviz = None
    if not a.no_webots:                                  # 先連 Webots，連不上就在載模型前報錯
        webots = Link(sock=socket.create_connection(("127.0.0.1", a.port), timeout=None))
        h = webots.ask(cmd="hello")
        if h["scene"] != a.scene:
            raise RuntimeError(f"Webots 開的是 {h['scene']}，不是 {a.scene}（請以 SCENE={a.scene} 重開）")
        print(f"Webots 已連線；物體初始位置 {h['objects']}", flush=True)
    if not a.no_rviz:
        p = subprocess.Popen([str(HERE / "rviz_traj_pub.py")], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        if p.stdout.readline().strip() != "READY":
            raise RuntimeError("rviz_traj_pub 未就緒")
        rviz = Link(proc=p)
    try:
        plan = plan_live(a.scene, a.target)
        print(f"\n{BAR}\n規劃結果：{'通過，開始執行' if plan else '6 輪皆不通過，不執行'}\n{BAR}", flush=True)
        if not plan:
            return
        S, S_or = F2.Server(), F.Server()
        try:
            R = Runner(S, a.scene, rviz, webots, S_or)
            try:
                for st in plan:
                    print(f"\n動作 {json.dumps(st, ensure_ascii=False)}", flush=True)
                    if st["action"] == "pick":
                        R.pick(int(st["target"][1:]))
                    elif st["action"] == "place":
                        R.place_table(int(st["target"][1:]))
                    elif st["action"] == "done":
                        break
                print(f"\n執行完成：手上 = {'O%d' % R.hold if R.hold is not None else '無'}（目標 O{a.target}）", flush=True)
            except Fail as e:
                print(f"\n執行停止：{e}", flush=True)
            finally:
                S.clear()
        finally:
            S.close(); S_or.close()
        if webots:
            h1 = webots.ask(cmd="hello")
            disp = {k: [round(b - c, 4) for c, b in zip(h["objects"][k], h1["objects"][k])] for k in h["objects"]}
            print(f"Webots 物體位移（終−初，m）：{disp}", flush=True)
    finally:
        for L in (rviz, webots):
            if L:
                L.close()


if __name__ == "__main__":
    main()
