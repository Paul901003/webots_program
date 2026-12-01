"""srp_hull_viz — 依 controllerArgs 指定場景,把 srp hull(每 instance 上色)+ 真實 YCB GT 載入 Webots 對照。

參數(worlds/hull_viz.wbt 的 controllerArgs,或 SRP_VIZ_ARGS 環境變數優先):
  controllerArgs [ "<scene>" "<show_gt:1/0>" "<root>" ]   # root 預設 srp_hull
  例: controllerArgs [ "n3_scene0030" "1" ]               # baseline
      controllerArgs [ "n3_scene0030" "1" "srp_hull_am1" ] # 看 allow_miss=1 那組
流程:用 webots_visual_hull python 跑 srp/stage2_instances/gen_viz_objs.py 產 obj+manifest
      → importMFNodeFromString 把每個 instance hull(半透明上色)+ 真實 YCB 模型插入。
token:"surface" 只顯示表面 voxel / "cubes" 逐 voxel 立方體 / "grayfill" 無語意 voxel 顯灰 /
      "nohull" 只擺真實 YCB GT、不畫 hull / "textured" YCB 用貼圖且不透明(同拍攝端外觀)。
      (nohull / textured 皆 2026-10-12 新增,預設 off 行為不變。)
改場景:改 controllerArgs 後重載世界(Ctrl+Shift+R)。
"""
from controller import Supervisor
import json
import os
import subprocess
import sys
from pathlib import Path

CUR = Path(__file__).resolve().parent
REPO = CUR.parent.parent
OBJ_DIR = CUR / "objs"
GEN_PY = REPO / "srp" / "stage2_instances" / "gen_viz_objs.py"
PYTHON = "/home/cho/.pyenv/versions/webots_visual_hull/bin/python3"


def parse_args():
    _env = os.environ.get("SRP_VIZ_ARGS")
    a = _env.split() if _env else sys.argv[1:]
    surface = "surface" in a                 # 加 "surface" token → 顯示 hull 表面 voxel
    cubes = "cubes" in a                      # 加 "cubes" token → 逐 voxel 立方體(不 marching cubes 平滑)
    grayfill = "grayfill" in a                # 加 "grayfill" token → occupancy 無語意 voxel 顯灰(只定位)
    nohull = "nohull" in a                    # 加 "nohull" token → 只擺真實 YCB GT,不畫 hull
    textured = "textured" in a                # 加 "textured" token → YCB 用貼圖且不透明(同拍攝端外觀)
    bbox = "bbox" in a                        # 2026-11-24 加 "bbox" token → 畫 build_meta.boxes 的框(預設 off)
    bboxlab = "bboxlab" in a                  # 2026-12-01 加 "bboxlab" token → 長框結果的重疊(N+1)深灰、邊界(N+2)黑,不當實例(預設 off)
    a = [x for x in a if x not in ("surface", "cubes", "grayfill", "nohull", "textured", "bbox", "bboxlab")]
    scene = a[0] if len(a) >= 1 and a[0] else "n3_scene0030"
    show_gt = (a[1] != "0") if len(a) >= 2 else True
    root = a[2] if len(a) >= 3 and a[2] else "srp_hull"
    tag = a[3] if len(a) >= 4 and a[3] else ""
    return scene, show_gt, root, tag, surface, cubes, grayfill, nohull, textured, bbox, bboxlab


def generate(scene, show_gt, root, tag, surface, cubes, grayfill, nohull=False, bbox=False, bboxlab=False):
    OBJ_DIR.mkdir(parents=True, exist_ok=True)
    cmd = [PYTHON, str(GEN_PY), scene, "--out", str(OBJ_DIR), "--root", root]
    if tag:
        cmd += ["--tag", tag]
    if not show_gt:
        cmd.append("--no-gt")
    if surface:
        cmd.append("--surface")
    if cubes:
        cmd.append("--cubes")
    if nohull:
        cmd.append("--no-hull")
    if grayfill:
        cmd.append("--gray-fill")
    if bbox:
        cmd.append("--bbox")
    if bboxlab:
        cmd.append("--bbox-labels")
    print("[srp_viz] 產生 obj:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(r.stdout.strip())
    if r.returncode != 0:
        print("[srp_viz] 產生失敗:\n", r.stderr[-2000:]); return None
    mani = OBJ_DIR / "manifest.json"
    return json.loads(mani.read_text(encoding="utf-8")) if mani.is_file() else None


def solid_vrml(item):
    """instance hull 殼:obj 世界座標,放原點。"""
    r, g, b = item["color"]; t = item["transparency"]
    url = str((OBJ_DIR / item["file"]).resolve())
    return (f'Solid {{ translation 0 0 0 name "{item["name"]}" children [ '
            f'Shape {{ appearance PBRAppearance {{ baseColor {r} {g} {b} '
            f'metalness 0 roughness 1 transparency {t} }} '
            f'geometry Mesh {{ url [ "{url}" ] }} }} ] }}')


def ycb_vrml(item, textured=False):
    """真實 YCB 模型:擺 GT 位姿(translation = pos - R@center,rotation = axis-angle)。
    textured=True 時用貼圖且不透明 —— appearance 與拍攝端
    (ycb_supervisor_four_view_multi._make_vrml)一字相同:baseColorMap ImageTexture。"""
    r, g, b = item["color"]; t = item["transparency"]
    tx, ty, tz = item["translation"]; ax, ay, az, ang = item["rotation"]
    if abs(ax) + abs(ay) + abs(az) < 1e-9:
        ax, ay, az, ang = 0, 1, 0, 0
    if textured and item.get("texture"):
        app = (f'PBRAppearance {{ baseColorMap ImageTexture {{ url [ "{item["texture"]}" ] }} '
               f'roughness 1 metalness 0 }}')
    else:
        app = (f'PBRAppearance {{ baseColor {r} {g} {b} '
               f'metalness 0 roughness 1 transparency {t} }}')
    return (f'Solid {{ translation {tx} {ty} {tz} rotation {ax} {ay} {az} {ang} '
            f'name "{item["name"]}" children [ '
            f'Shape {{ appearance {app} '
            f'geometry Mesh {{ url [ "{item["mesh"]}" ] }} }} ] }}')



def set_viewpoint(sv, scene, view):
    """把 Webots Viewpoint 擺到拍攝視角 view 的位姿(讀 captures_fast 的 pose.json)。

    ★ 慣例(實測反推,不是猜的):**Webots 的 Viewpoint 看自身 +x**,與 Webots Camera 同慣例,
      所以 orientation 直接就是 pose.json 的 R_body(body→world)的 axis-angle,不用任何轉換。
      反推方法:世界檔預設 `orientation 0 1 -0.02 0.6` / `position -3 0 2`,把該旋轉套到
      +x 得到的方向與「從該位置看向桌面中心 (0.35,0,0)」只差 3.6°,套到 -z/+z/-x 則差 86°~176°。
    """
    import math
    import numpy as _np
    sys.path.insert(0, str(REPO / "srp" / "io"))
    import camera as _cam
    grp = scene.split("_")[0]
    pj = REPO / "data" / "captures_fast" / f"multi_{grp}" / scene / f"{view}_pose.json"
    if not pj.is_file():
        print(f"[srp_viz] 找不到 {pj},維持原視點"); return
    C, Rb = _cam.load_pose(pj)
    R = _np.asarray(Rb, dtype=float)
    ang = math.acos(max(-1.0, min(1.0, (R.trace() - 1) / 2)))
    if ang < 1e-9:
        ax = [0.0, 1.0, 0.0]
    else:
        ax = [(R[2, 1] - R[1, 2]), (R[0, 2] - R[2, 0]), (R[1, 0] - R[0, 1])]
        s = 2 * math.sin(ang)
        ax = [v / s for v in ax]
    ch = sv.getRoot().getField("children")
    vp = None
    for i in range(ch.getCount()):
        nd = ch.getMFNode(i)
        if nd is not None and nd.getTypeName() == "Viewpoint":
            vp = nd; break
    if vp is None:
        print("[srp_viz] 找不到 Viewpoint 節點,維持原視點"); return
    vp.getField("position").setSFVec3f([float(v) for v in C])
    vp.getField("orientation").setSFRotation([float(ax[0]), float(ax[1]), float(ax[2]), float(ang)])
    fov = os.environ.get("SRP_VIZ_FOV")        # 預設不動;要與拍攝同 FOV 可設 1.4746
    if fov and vp.getField("fieldOfView"):
        vp.getField("fieldOfView").setSFFloat(float(fov))
    print(f"[srp_viz] 視點已對到 {view}  pos={[round(float(v),4) for v in C]}", flush=True)


def main():
    sv = Supervisor()
    scene, show_gt, root, tag, surface, cubes, grayfill, nohull, textured, bbox, bboxlab = parse_args()
    print(f"[srp_viz] scene={scene} show_gt={show_gt} root={root} tag={tag} surface={surface} cubes={cubes} grayfill={grayfill} nohull={nohull} textured={textured}")
    mani = generate(scene, show_gt, root, tag, surface, cubes, grayfill, nohull, bbox, bboxlab)
    if mani:
        children = sv.getRoot().getField("children")
        for it in mani.get("items", []):
            children.importMFNodeFromString(-1, solid_vrml(it))
        for it in mani.get("ycb_items", []):
            children.importMFNodeFromString(-1, ycb_vrml(it, textured))
        print(f"[srp_viz] 已載入 instance hull {mani['hull']} + 真實YCB {mani.get('ycb', 0)}(場景 {mani['source']})")
    # ★ 2026-10-12 新增(預設 off):SRP_VIZ_VIEW=<view 名> → 把 Webots 視點對到該拍攝視角,
    #   與 data/captures_fast/<場>/<view>_pose.json 同位姿 → 渲染結果可與原始拍攝圖直接疊合。
    vname = os.environ.get("SRP_VIZ_VIEW")
    if vname:
        set_viewpoint(sv, scene, vname)
    step = int(sv.getBasicTimeStep())
    # ★ 2026-10-12 新增(預設 off,行為不變):SRP_VIZ_SHOT=<png 路徑> → 存一張 3D 視圖後結束。
    #   用途:在沒有人盯著畫面時自動產圖(webots --batch --minimize)。
    shot = os.environ.get("SRP_VIZ_SHOT")
    if shot:
        for _ in range(int(os.environ.get("SRP_VIZ_SETTLE", "40"))):
            if sv.step(step) == -1:
                break
        Path(shot).parent.mkdir(parents=True, exist_ok=True)
        sv.exportImage(shot, 100)
        sv.step(step)
        print(f"[srp_viz] 已存圖 {shot}", flush=True)
        sv.simulationQuit(0)
        return
    while sv.step(step) != -1:
        pass


if __name__ == "__main__":
    main()
