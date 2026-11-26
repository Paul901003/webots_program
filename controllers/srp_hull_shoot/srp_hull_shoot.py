"""srp_hull_shoot — 用【真實拍攝相機】把 hull/instance 拍成與原始拍攝完全同規格的影像。

★ 新檔(2026-10-12)。不動 ycb_supervisor_movingcam 與 ycb_movingcam_capture.wbt。

做法:把 srp_hull_viz 的「插 hull .obj」與 ycb_supervisor_movingcam 的「瞬移 D455 + 存圖」
  接在一起 —— 場景裡放的不是 YCB 物體,而是
    · 有語意標籤的 voxel  → 每個 instance 一色,**不透明**(SRP_SHOOT_ALPHA 可調)
    · occupancy 但無標籤  → 灰色、**半透明**(gen_viz_objs 的 --gray-fill)
  相機走 A-3 的 12 視角(與拍攝同一組),由 realsense_auto_capture_controller 存
  1280×720 PNG + pose.json → 與 data/captures_fast 的影像**同相機、同內參、同視角**。

env:
  SRP_SHOOT_SCENE   場景名(必填)
  SRP_SHOOT_ROOT    instances root(必填,如 srp_hull_divB_t101_nbGNL390)
  SRP_SHOOT_NAME    輸出子目錄名(預設 = root)
  SRP_SHOOT_OUT     輸出根(預設 data/eval/viz_shoot)
  SRP_SHOOT_ALPHA   instance 殼的 transparency(0=不透明,預設 0)
  SRP_SHOOT_GRAY_T  灰色定位層 transparency(預設 0.75)
  SRP_SHOOT_GT      1 = 同時擺半透明真實 YCB(預設 0 不擺)
用法: SRP_SHOOT_SCENE=... SRP_SHOOT_ROOT=... webots --batch --minimize worlds/srp_hull_shoot.wbt
"""
import json
import os
import subprocess
import sys
from pathlib import Path

from controller import Supervisor

CUR = Path(__file__).resolve().parent
REPO = CUR.parents[1]
CTRL = CUR.parent
for d in (CTRL / "ycb_supervisor_four_view_multi", CTRL / "ycb_supervisor",
          CTRL / "ycb_supervisor_movingcam"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))
import ycb_supervisor_four_view_multi as FV           # noqa: E402  wait_seconds / read_camera_pose
import ycb_supervisor_movingcam as MCAM               # noqa: E402  build_viewpoints / R_to_axis_angle

GEN = REPO / "srp" / "stage2_instances" / "gen_viz_objs.py"
PY_VIZ = "/home/cho/.pyenv/versions/webots_visual_hull/bin/python3"
OBJ_DIR = CUR / "objs"
CAM_DEF = "MOVING_CAM"
WAIT = float(os.environ.get("MOVINGCAM_WAIT", "0.8"))
SETTLE = float(os.environ.get("MOVE_SETTLE", "0.1"))


def build_objs(scene, root, want_gt):
    OBJ_DIR.mkdir(parents=True, exist_ok=True)
    for old in list(OBJ_DIR.glob("inst_*.obj")) + list(OBJ_DIR.glob("surface.obj")):
        old.unlink()
    cmd = [PY_VIZ, str(GEN), scene, "--out", str(OBJ_DIR), "--root", root,
           "--cubes", "--gray-fill"]
    if not want_gt:
        cmd.append("--no-gt")
    r = subprocess.run(cmd, capture_output=True, text=True)
    print((r.stdout or "").strip(), flush=True)
    if r.returncode != 0:
        print("[shoot] gen_viz_objs 失敗:\n" + r.stderr[-1500:], flush=True)
        return None
    return json.loads((OBJ_DIR / "manifest.json").read_text(encoding="utf-8"))


def insert(sv, mani, alpha, gray_t):
    ch = sv.getRoot().getField("children")
    n = 0
    for it in mani.get("items", []):
        r, g, b = it["color"]
        t = gray_t if it["name"] == "location_gray" else alpha
        url = str((OBJ_DIR / it["file"]).resolve())
        ch.importMFNodeFromString(-1, (
            f'Solid {{ translation 0 0 0 name "{it["name"]}" children [ '
            f'Shape {{ appearance PBRAppearance {{ baseColor {r} {g} {b} '
            f'metalness 0 roughness 1 transparency {t} }} '
            f'geometry Mesh {{ url [ "{url}" ] }} }} ] }}'))
        n += 1
    for it in mani.get("ycb_items", []):
        tx, ty, tz = it["translation"]; ax, ay, az, ang = it["rotation"]
        if abs(ax) + abs(ay) + abs(az) < 1e-9:
            ax, ay, az, ang = 0, 1, 0, 0
        ch.importMFNodeFromString(-1, (
            f'Solid {{ translation {tx} {ty} {tz} rotation {ax} {ay} {az} {ang} '
            f'name "{it["name"]}" children [ Shape {{ appearance PBRAppearance {{ '
            f'baseColorMap ImageTexture {{ url [ "{it["texture"]}" ] }} '
            f'roughness 1 metalness 0 transparency 0.55 }} '
            f'geometry Mesh {{ url [ "{it["mesh"]}" ] }} }} ] }}'))
        n += 1
    return n


def main():
    sv = Supervisor()
    ts = int(sv.getBasicTimeStep())
    scene = os.environ.get("SRP_SHOOT_SCENE")
    root = os.environ.get("SRP_SHOOT_ROOT")
    if not scene or not root:
        print("[shoot] 需要 SRP_SHOOT_SCENE 與 SRP_SHOOT_ROOT"); sv.simulationQuit(1); return
    name = os.environ.get("SRP_SHOOT_NAME") or root
    out_root = Path(os.environ.get("SRP_SHOOT_OUT", str(REPO / "data" / "eval" / "viz_shoot")))
    alpha = float(os.environ.get("SRP_SHOOT_ALPHA", "0"))
    gray_t = float(os.environ.get("SRP_SHOOT_GRAY_T", "0.75"))
    want_gt = os.environ.get("SRP_SHOOT_GT", "0") == "1"
    print(f"[shoot] scene={scene} root={root} name={name} alpha={alpha} gray_t={gray_t} gt={want_gt}",
          flush=True)

    mani = build_objs(scene, root, want_gt)
    if mani is None:
        sv.simulationQuit(1); return
    n = insert(sv, mani, alpha, gray_t)
    print(f"[shoot] 已插入 {n} 個節點(instance {mani['hull']} + YCB {mani.get('ycb', 0)})", flush=True)

    # A-3 的 12 視角(與拍攝同一組);沿用 movingcam 的位姿計算(含 5mm 感測器校正)
    os.environ.setdefault("MOVINGCAM_VIEWPOINTS", "selected_viewpoints_multi_n12_x+035.json")
    vps = MCAM.build_viewpoints()
    cam = sv.getFromDef(CAM_DEF)
    if cam is None:
        print(f"[shoot] 找不到 DEF {CAM_DEF}"); sv.simulationQuit(1); return
    tf, rf = cam.getField("translation"), cam.getField("rotation")
    sdir = out_root / scene / name
    sdir.mkdir(parents=True, exist_ok=True)
    for k, vp in enumerate(vps, 1):
        tf.setSFVec3f(vp["node_pos"]); rf.setSFRotation(vp["rot_aa"])
        if not FV.wait_seconds(sv, ts, SETTLE):
            break
        token = f"{vp['view']}_{int(sv.getTime()*1000)}"
        cam.getField("customData").setSFString(
            f"capture_token={token};view={vp['view']};label={scene};scene_dir={sdir}")
        if not FV.wait_seconds(sv, ts, WAIT):
            break
        print(f"[shoot]   {k}/{len(vps)} {vp['view']}", flush=True)
    print(f"[shoot] 完成 → {sdir}", flush=True)
    sv.simulationQuit(0)


if __name__ == "__main__":
    main()
