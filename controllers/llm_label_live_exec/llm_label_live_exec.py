"""llm_label_live_exec — 即時接收 llm_label/exec/live_demo.py 的關節路徑與開合爪指令並在 Webots 執行，回傳物體位置（使用者 2026-11-04）

world：worlds/llm_label_live_exec.wbt（= llm_label_traj_viewer_noselfcol.wbt 只換 controller）。
物體生成、手臂/夾爪控制、到位判定沿用 controllers/llm_label_traj_viewer（同 _make_vrml、TOL/逾時、CLOSE_POS），差別只在指令來源：
  本 controller 開 TCP 127.0.0.1:PORT，一行一個 JSON 指令、一行一個 JSON 回覆（不存檔）：
    {"cmd":"hello"}                     → {"ok","scene","objects":{name:[x,y,z]}}
    {"cmd":"line","qs":[[6 deg]...]}    → 逐點 setPosition，每點等到誤差 < TOL_DEG 或逾時 SEG_TIMEOUT → {"ok","max_err_deg","objects"}
    {"cmd":"gripper","state":"open"|"close"} → 兩指 0.0 / CLOSE_POS，等 GRIP_WAIT 秒 → {"ok","objects"}
輸入（env）：SCENE（必填，物體依 data/labels/.../actual/annotations.json 生成）、PORT（預設 5577）、SPEED（預設 0.3 × 馬達最大速度）。
等待指令時模擬照常前進（物體可自然沉澱）；連線中斷後回到等待下一個連線。
"""
import json
import math
import os
import socket
import sys

from controller import Supervisor

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "controllers", "ycb_supervisor_four_view_multi"))
sys.path.insert(0, os.path.join(REPO, "controllers", "llm_label_traj_viewer"))
import ycb_supervisor_four_view_multi as YS   # noqa: E402  (_make_vrml)
import llm_label_traj_viewer as TV            # noqa: E402  (JOINTS / HOME_DEG / GRIPPER_MOTORS / TOL_DEG / 逾時 / CLOSE_POS)


def main():
    sv = Supervisor()
    ts = int(sv.getBasicTimeStep())
    scene = os.environ["SCENE"]
    port = int(os.environ.get("PORT", "5577"))
    speed = float(os.environ.get("SPEED", "0.3"))
    sys.path.insert(0, os.path.join(REPO, "srp", "io"))
    from labels import label_dir
    ann = json.load(open(os.path.join(str(label_dir(scene)), "actual", "annotations.json")))
    root = sv.getRoot().getField("children")
    nodes = {}
    for o in ann["images"][0]["objects"]:
        x, y, z = o["position_m"]
        root.importMFNodeFromString(-1, YS._make_vrml(o["name"], x, y, z))
        n = root.getMFNode(-1)
        n.getField("rotation").setSFRotation([float(v) for v in o.get("rotation_axis_angle", [0, 1, 0, 0])])
        nodes[o["name"]] = n
    motors = [sv.getDevice(j) for j in TV.JOINTS]
    sensors = [sv.getDevice(j + "_sensor") for j in TV.JOINTS]
    grip = [sv.getDevice(g) for g in TV.GRIPPER_MOTORS]
    if any(v is None for v in motors + sensors + grip):
        raise RuntimeError("找不到手臂或夾爪裝置")
    for m in motors:
        m.setVelocity(m.getMaxVelocity() * speed)
    for s in sensors:
        s.enable(ts)

    def wait(sec):
        t = sv.getTime()
        while sv.step(ts) != -1 and sv.getTime() - t < sec:
            pass

    def go(q, timeout):
        for m, v in zip(motors, q):
            m.setPosition(math.radians(v))
        t = sv.getTime(); err = 999.0
        while sv.step(ts) != -1:
            err = max(abs(math.degrees(s.getValue()) - v) for s, v in zip(sensors, q))
            if err < TV.TOL_DEG or sv.getTime() - t > timeout:
                break
        return err

    def obj_pos():
        return {k: [round(v, 4) for v in n.getPosition()] for k, n in nodes.items()}

    for g in grip:
        g.setPosition(0.0)
    wait(1.0)
    err = go(TV.HOME_DEG, TV.MOVE_TIMEOUT)
    print("[live] %s home err=%.2f° 物體 %s；等待連線 127.0.0.1:%d" % (scene, err, obj_pos(), port), flush=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", port)); srv.listen(1); srv.setblocking(False)
    conn, buf = None, b""
    while sv.step(ts) != -1:
        if conn is None:
            try:
                conn, _ = srv.accept(); conn.setblocking(False); buf = b""
                print("[live] 已連線", flush=True)
            except BlockingIOError:
                continue
        try:
            chunk = conn.recv(1 << 20)
            if not chunk:
                conn.close(); conn = None; print("[live] 連線結束，等待下一個連線", flush=True); continue
            buf += chunk
        except BlockingIOError:
            pass
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            d = json.loads(line)
            if d["cmd"] == "hello":
                res = dict(ok=True, scene=scene, objects=obj_pos())
            elif d["cmd"] == "line":
                errs = [go(q, TV.SEG_TIMEOUT) for q in d["qs"]]
                res = dict(ok=max(errs) < TV.TOL_DEG, max_err_deg=round(max(errs), 2), objects=obj_pos())
            elif d["cmd"] == "gripper":
                for g in grip:
                    g.setPosition(0.0 if d["state"] == "open" else TV.CLOSE_POS)
                wait(TV.GRIP_WAIT)
                res = dict(ok=True, objects=obj_pos())
            else:
                res = dict(error="unknown cmd %s" % d["cmd"])
            print("[live] %s → %s" % (d.get("label", d["cmd"]), json.dumps(res, ensure_ascii=False)), flush=True)
            conn.setblocking(True); conn.sendall((json.dumps(res) + "\n").encode()); conn.setblocking(False)


if __name__ == "__main__":
    main()
