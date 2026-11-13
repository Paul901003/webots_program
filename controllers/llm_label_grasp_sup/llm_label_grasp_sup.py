"""llm_label_grasp_sup — Webots 物理夾取測試用的物體 Supervisor（使用者 2026-11-11「a」：手臂/夾爪改由 ROS2 控制，本 controller 只管物體）。
world：worlds/llm_label_grasp_ros2.wbt（獨立 Robot 節點 LABSUP，supervisor TRUE；UR5e 為 <extern> 交給 webots_ros2_driver）。
物體生成沿用 controllers/ycb_supervisor_four_view_multi._make_vrml（與拍攝、llm_label_live_exec 相同的網格/質量/碰撞體）；
  位置 (x, y, z)：z=0 時同資料集 spawn_objects 從半高＋1 cm 放下（2026-11-11 修正）；方向用 rotation 欄位 [0, 0, 1, yaw]（yaw 弧度；annotations 的旋轉角幾乎全為 0）。
TCP 127.0.0.1:PORT（env，預設 5578），一行一個 JSON 指令、一行一個 JSON 回覆（不存檔）：
  {"cmd":"spawn","name":..,"x":..,"y":..,"z":..,"yaw":..} → 先移除既有物體再生成 → {"ok","pos"}
  {"cmd":"remove"} → {"ok"}
  {"cmd":"pose"}   → {"ok","pos":[x,y,z],"rot":[9]}（無物體 → pos null）
  {"cmd":"wait","sec":s} → 模擬前進 s 秒（物體沉澱用）→ {"ok","pos"}
  spawn 可加 "collision":"<絕對路徑 .obj>"（2026-11-12 加，使用者「好」：比較網格碰撞體速度）→ boundingObject 改為該網格
     （Pose 平移同外觀網格的 -center；其餘同 _make_vrml）；不給＝原 _make_vrml 的 Box/Cylinder/Sphere。
  spawn 可加 "obb":{"size":[L,W,H],"translation":[x,y,z],"theta":θ}（2026-11-12 加，使用者「好」）→ boundingObject 改為
     Pose { translation .. rotation 0 0 1 θ children [ Box { size L W H } ] }（貼合旋轉 Box，見 experiments/sayplan_nl_20261111/collision_obb.py）
  spawn 可加 "mbox":[{"size":[L,W,H],"translation":[x,y,z],"axis_angle":[ax,ay,az,θ]},..]（2026-11-12 加，使用者選 1）→ boundingObject 改為
     Group { Pose { translation .. rotation .. children [ Box ] } × 塊數 }（見 experiments/sayplan_nl_20261111/collision_mbox.py、collision_select.py）
  {"cmd":"mode","fast":true|false} → simulationSetMode FAST / REAL_TIME → {"ok"}
  wait 回覆另含 "wall"：該次等待的實際秒數（量模擬速度用）
  {"cmd":"contacts"} → {"ok","robot":[[x,y,z,節點名],..],"object":[[x,y,z,節點名],..]}（2026-11-12 加，診斷手指卡在全開：
     Supervisor Node.getContactPoints(includeDescendants=True)，robot＝DEF UR5E 整支含夾爪、object＝目前生成的物體；節點名＝該 Solid 的 name 欄位，無則 type 名）
等待指令時模擬照常前進。
"""
import json
import os
import socket
import sys
import time

from controller import Supervisor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "controllers", "ycb_supervisor_four_view_multi"))
import ycb_supervisor_four_view_multi as YS   # noqa: E402  (_make_vrml)


def main():
    sv = Supervisor(); ts = int(sv.getBasicTimeStep()); port = int(os.environ.get("PORT", "5578"))
    root = sv.getRoot().getField("children"); node = [None]

    def pos():
        return None if node[0] is None else [round(v, 5) for v in node[0].getPosition()]

    def wait(sec):
        t = sv.getTime()
        while sv.step(ts) != -1 and sv.getTime() - t < sec:
            pass

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port)); srv.listen(1); srv.setblocking(False)
    print("[sup] 等待連線 127.0.0.1:%d" % port, flush=True)
    conn, buf = None, b""
    while sv.step(ts) != -1:
        if conn is None:
            try:
                conn, _ = srv.accept(); conn.setblocking(False); buf = b""
            except BlockingIOError:
                continue
        try:
            chunk = conn.recv(1 << 20)
            if not chunk:
                conn.close(); conn = None; continue
            buf += chunk
        except BlockingIOError:
            pass
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            d = json.loads(line)
            if d["cmd"] in ("spawn", "remove") and node[0] is not None:
                node[0].remove(); node[0] = None; sv.step(ts)
            if d["cmd"] == "spawn":
                # 2026-11-11 修正：ROS2 WebotsLauncher 把 world 複製到 /tmp 開啟，YS 的相對路徑 ../urdfs/ycb_assets 會解析成 /urdfs/… 找不到網格（外觀消失，碰撞框仍在）→ 換絕對路徑
                # 2026-11-11 修正（使用者「兩項都好」）：z=0 時同資料集 FV.spawn_objects 第 164–165 行，從 半高＋SPAWN_CLEARANCE 放下靜置；
                #   原版 z=0 直接生成→物體下半截嵌進桌面再被物理推出
                z = float(d.get("z", 0.0))
                z = z if abs(z) > 1e-6 else max(YS.SPAWN_HEIGHT, YS._half_height(d["name"]) + YS.SPAWN_CLEARANCE)
                vr = YS._make_vrml(d["name"], d["x"], d["y"], z).replace('"../urdfs/ycb_assets/', '"' + os.path.join(REPO, "urdfs", "ycb_assets") + "/")
                if os.path.join(REPO, "urdfs", "ycb_assets") not in vr:
                    raise RuntimeError("網格路徑替換失敗")
                if d.get("obb"):
                    old = YS._bounding(d["name"]); o = d["obb"]
                    if old not in vr or "collision" in d:
                        raise RuntimeError("obb 碰撞體替換失敗")
                    vr = vr.replace(old, 'boundingObject Pose { translation %f %f %f rotation 0 0 1 %f children [ Box { size %f %f %f } ] }'
                                    % (*o["translation"], o["theta"], *o["size"]))
                if d.get("mbox"):
                    old = YS._bounding(d["name"])
                    if old not in vr or "collision" in d or "obb" in d:
                        raise RuntimeError("mbox 碰撞體替換失敗")
                    vr = vr.replace(old, "boundingObject Group { children [ " + " ".join(
                        "Pose { translation %f %f %f rotation %f %f %f %f children [ Box { size %f %f %f } ] }"
                        % (*b["translation"], *b["axis_angle"], *b["size"]) for b in d["mbox"]) + " ] }")
                if d.get("collision"):
                    old = YS._bounding(d["name"]); g = YS._geo(d["name"])["center"]
                    if old not in vr or not os.path.isfile(d["collision"]):
                        raise RuntimeError("碰撞體替換失敗：%s" % d["collision"])
                    vr = vr.replace(old, 'boundingObject Pose { translation %f %f %f children [ Shape { geometry Mesh { url [ "%s" ] } } ] }'
                                    % (-g["x"], -g["y"], -g["z"], d["collision"]))
                root.importMFNodeFromString(-1, vr)
                node[0] = root.getMFNode(-1)
                node[0].getField("rotation").setSFRotation([0.0, 0.0, 1.0, float(d.get("yaw", 0.0))])
                sv.step(ts); res = dict(ok=True, pos=pos())
            elif d["cmd"] == "remove":
                res = dict(ok=True)
            elif d["cmd"] == "pose":
                res = dict(ok=True, pos=pos(), rot=None if node[0] is None else [round(v, 5) for v in node[0].getOrientation()])
            elif d["cmd"] == "contacts":
                def cps(n):
                    out = []
                    for c in ([] if n is None else n.getContactPoints(True)):
                        m = sv.getFromId(c.node_id); f = None if m is None else m.getField("name")
                        out.append([round(v, 5) for v in c.point] + [(f.getSFString() if f is not None else m.getTypeName()) if m is not None else "?"])
                    return out
                ur = sv.getFromDef("UR5E")
                if ur is None:
                    raise RuntimeError("找不到 DEF UR5E")
                res = dict(ok=True, robot=cps(ur), object=cps(node[0]))
            elif d["cmd"] == "wait":
                w0 = time.time(); wait(float(d["sec"])); res = dict(ok=True, pos=pos(), wall=round(time.time() - w0, 4))
            elif d["cmd"] == "mode":
                sv.simulationSetMode(sv.SIMULATION_MODE_FAST if d["fast"] else sv.SIMULATION_MODE_REAL_TIME); res = dict(ok=True)
            else:
                res = dict(error="unknown cmd %s" % d["cmd"])
            conn.setblocking(True); conn.sendall((json.dumps(res) + "\n").encode()); conn.setblocking(False)


if __name__ == "__main__":
    main()
