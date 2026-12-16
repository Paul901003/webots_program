"""llm_label_e2e_sup_real — ★ 新檔（2026-12-14，SPEC_R6b_session_real.md §4）：＝ llm_label_e2e_sup 複本，唯一差別：加指令 spawn_mesh_scene（實機演示用，物體＝管線重建的網格）：
  {"cmd":"spawn_mesh_scene","objects":[{"name","obj":<絕對路徑 .obj，頂點已減去 translation>,"translation":[x,y,z],"mass":kg,"color":[r,g,b]},..]}
  → 每個物體一個 Solid（外形與碰撞體皆為該網格，Physics mass 指定、其餘預設），加入 scene（scene_poses／contacts／track 照舊）。原 controller 不動。
  12-14 加：物體可帶 "static":true → 只有外形（無 boundingObject、無 Physics），純顯示（使用者：「直接生成路徑跑路徑就好，不用真的夾東西」）。
原說明：llm_label_e2e_sup.py — e2e_single_session_20261209/SPEC.md。★ 新檔＝llm_label_grasp_sup.py 複本，唯一差別：加 camera_pose 指令（評估層用）。
原說明：llm_label_grasp_sup — Webots 物理夾取測試用的物體 Supervisor（使用者 2026-11-11「a」：手臂/夾爪改由 ROS2 控制，本 controller 只管物體）。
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
  {"cmd":"spawn_scene","objects":[{"name","position_m":[x,y,z],"rotation_axis_angle":[ax,ay,az,θ],"obb"?:..,"mbox"?:..},..]}
     （2026-11-13 加，使用者「好」：規劃任務物理模擬前的場景靜置量測）→ 先移除單一物體與既有場景，整場依給定位姿生成
     （z 照給的值、不套半高放下規則；碰撞體選項同 spawn）→ {"ok","objects":[{"name","pos","rot":[9]}]}
  contacts 另含 "scene":{名稱: 該物體接觸點列表}（2026-11-13 加，整場生成時用）
  {"cmd":"track_start"} / {"cmd":"track_get"}（2026-11-13 加，使用者選 A＝接觸判定 on、「重跑就好」）：track_start 後每個模擬步讀整場接觸點，
     每個物體保留自己最後一次「接觸點非空」那一步的整場快照 {"t", "snap":{名稱:[[x,y,z],..]}}；track_get 回傳並停止。
     原因：WorldInfo physicsDisableTime 預設 1 s，靜止物體被停用後 getContactPoints 回空（實測 stkb3_scene0002 生成後約 1 s 全部變 0）。
  {"cmd":"manual","on":bool}（2026-11-13 使用者「好」：重現性修正）→ on 時主迴圈不自行 step，模擬只在 wait 指令時前進；斷線自動關閉。
  {"cmd":"time"} → {"ok","t":模擬秒}
  {"cmd":"scene_poses"} → {"ok","objects":[{"name","pos","rot":[9]}]}；{"cmd":"remove_scene"} → {"ok"}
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


def build_vrml(d, x, y, z):
    """_make_vrml＋碰撞體替換（collision／obb／mbox，同 spawn）；d 需含 name。"""
    vr = YS._make_vrml(d["name"], x, y, z).replace('"../urdfs/ycb_assets/', '"' + os.path.join(REPO, "urdfs", "ycb_assets") + "/")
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
    return vr


def main():
    sv = Supervisor(); ts = int(sv.getBasicTimeStep()); port = int(os.environ.get("PORT", "5578"))
    root = sv.getRoot().getField("children"); node = [None]; scene = []

    def scene_poses():
        return [dict(name=n, pos=list(m.getPosition()), rot=list(m.getOrientation())) for n, m in scene]

    def pos():
        return None if node[0] is None else [round(v, 5) for v in node[0].getPosition()]

    track = dict(on=False, last={})

    def snap():
        out = {}
        for n, m in scene:
            out[n] = [[round(v, 6) for v in c.point] for c in m.getContactPoints(True)]
        return out

    def hook():
        """contact 追蹤（2026-11-13）：每個模擬步讀整場接觸點；每個物體保留「自己最後一次非空」那一步的整場快照與時間。"""
        if track["on"] and scene:
            sp = snap()
            for n in sp:
                if sp[n]:
                    track["last"][n] = dict(t=round(sv.getTime(), 4), snap=sp)

    def step():
        r = sv.step(ts); hook(); return r

    def wait(sec):
        t = sv.getTime()
        while step() != -1 and sv.getTime() - t < sec:
            pass

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port)); srv.listen(1); srv.setblocking(False)
    print("[sup] 等待連線 127.0.0.1:%d" % port, flush=True)
    conn, buf = None, b""
    manual = dict(on=False)   # 2026-11-13 手動步進：on 時主迴圈不自行 step，模擬只在 wait/step 指令時前進（LABSUP 為同步 controller，不 step 模擬即停）
    while manual["on"] or step() != -1:
        if conn is None:
            try:
                conn, _ = srv.accept(); conn.setblocking(False); buf = b""
            except BlockingIOError:
                continue
        try:
            if manual["on"] and b"\n" not in buf:
                conn.setblocking(True)
            chunk = conn.recv(1 << 20)
            conn.setblocking(False)
            if not chunk:
                conn.close(); conn = None; manual["on"] = False; continue
            buf += chunk
        except BlockingIOError:
            pass
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            d = json.loads(line)
            if d["cmd"] in ("spawn", "remove") and node[0] is not None:
                node[0].remove(); node[0] = None; sv.step(ts)
            if d["cmd"] in ("spawn_scene", "remove_scene", "spawn_mesh_scene") and (node[0] is not None or scene):
                if node[0] is not None:
                    node[0].remove(); node[0] = None
                for _, m in scene:
                    m.remove()
                scene.clear(); sv.step(ts)
            if d["cmd"] == "spawn":
                # 2026-11-11 修正：ROS2 WebotsLauncher 把 world 複製到 /tmp 開啟，YS 的相對路徑 ../urdfs/ycb_assets 會解析成 /urdfs/… 找不到網格（外觀消失，碰撞框仍在）→ 換絕對路徑
                # 2026-11-11 修正（使用者「兩項都好」）：z=0 時同資料集 FV.spawn_objects 第 164–165 行，從 半高＋SPAWN_CLEARANCE 放下靜置；
                #   原版 z=0 直接生成→物體下半截嵌進桌面再被物理推出
                z = float(d.get("z", 0.0))
                z = z if abs(z) > 1e-6 else max(YS.SPAWN_HEIGHT, YS._half_height(d["name"]) + YS.SPAWN_CLEARANCE)
                vr = build_vrml(d, d["x"], d["y"], z)
                root.importMFNodeFromString(-1, vr)
                node[0] = root.getMFNode(-1)
                node[0].getField("rotation").setSFRotation([0.0, 0.0, 1.0, float(d.get("yaw", 0.0))])
                sv.step(ts); res = dict(ok=True, pos=pos())
            elif d["cmd"] == "spawn_scene":
                names = [o["name"] for o in d["objects"]]
                if len(set(names)) != len(names):
                    raise RuntimeError("場景物體名稱重複：%s" % names)
                for o in d["objects"]:
                    x, y, z = map(float, o["position_m"])
                    root.importMFNodeFromString(-1, build_vrml(o, x, y, z))
                    m = root.getMFNode(-1)
                    if m.getField("name").getSFString() != o["name"]:
                        raise RuntimeError("生成節點名稱不符：%s" % o["name"])
                    m.getField("rotation").setSFRotation([float(v) for v in o["rotation_axis_angle"]])
                    scene.append((o["name"], m))
                sv.step(ts); res = dict(ok=True, objects=scene_poses())
            elif d["cmd"] == "spawn_mesh_scene":
                names = [o["name"] for o in d["objects"]]
                if len(set(names)) != len(names):
                    raise RuntimeError("場景物體名稱重複：%s" % names)
                for o in d["objects"]:
                    if not os.path.isfile(o["obj"]):
                        raise RuntimeError("網格不存在：%s" % o["obj"])
                    r, g, b = o["color"]; x, y, z = map(float, o["translation"])
                    if o.get("static"):
                        vr = ('Solid { translation %f %f %f name "%s" children [ Shape { appearance PBRAppearance { baseColor %f %f %f roughness 1 metalness 0 } '
                              'geometry Mesh { url [ "%s" ] } } ] }' % (x, y, z, o["name"], r, g, b, o["obj"]))
                    else:
                        vr = ('Solid { translation %f %f %f name "%s" children [ Shape { appearance PBRAppearance { baseColor %f %f %f roughness 1 metalness 0 } '
                              'geometry Mesh { url [ "%s" ] } } ] boundingObject Mesh { url [ "%s" ] } physics Physics { density -1 mass %f } }'
                              % (x, y, z, o["name"], r, g, b, o["obj"], o["obj"], float(o["mass"])))
                    root.importMFNodeFromString(-1, vr)
                    m = root.getMFNode(-1)
                    if m.getField("name").getSFString() != o["name"]:
                        raise RuntimeError("生成節點名稱不符：%s" % o["name"])
                    scene.append((o["name"], m))
                sv.step(ts); res = dict(ok=True, objects=scene_poses())
            elif d["cmd"] == "manual":
                manual["on"] = bool(d["on"]); res = dict(ok=True, t=round(sv.getTime(), 4))
            elif d["cmd"] == "time":
                res = dict(ok=True, t=round(sv.getTime(), 4))
            elif d["cmd"] == "track_start":
                track.update(on=True, last={}); res = dict(ok=True, t=round(sv.getTime(), 4))
            elif d["cmd"] == "track_get":
                res = dict(ok=True, t=round(sv.getTime(), 4), last=track["last"]); track.update(on=False, last={})
            elif d["cmd"] == "scene_poses":
                res = dict(ok=True, objects=scene_poses())
            elif d["cmd"] == "remove_scene":
                res = dict(ok=True)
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
                res = dict(ok=True, robot=cps(ur), object=cps(node[0]), scene={n: cps(m) for n, m in scene})
            elif d["cmd"] == "camera_pose":   # 2026-12-09 e2e：只供評估（檢查 b：FK×外參 vs 真值），管線不得使用
                cn = sv.getFromDef("UR5E_CAMERA")
                if cn is None:
                    raise RuntimeError("找不到 DEF UR5E_CAMERA")
                res = dict(ok=True, t=round(sv.getTime(), 4), pos=list(cn.getPosition()), rot=list(cn.getOrientation()))
            elif d["cmd"] == "wait":
                w0 = time.time(); wait(float(d["sec"])); res = dict(ok=True, pos=pos(), wall=round(time.time() - w0, 4))
            elif d["cmd"] == "mode":
                sv.simulationSetMode(sv.SIMULATION_MODE_FAST if d["fast"] else sv.SIMULATION_MODE_REAL_TIME); res = dict(ok=True)
            else:
                res = dict(error="unknown cmd %s" % d["cmd"])
            conn.setblocking(True); conn.sendall((json.dumps(res) + "\n").encode()); conn.setblocking(False)


if __name__ == "__main__":
    main()
