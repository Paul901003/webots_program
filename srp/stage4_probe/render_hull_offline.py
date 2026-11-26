#!/home/cho/.pyenv/versions/3.10.10/bin/python3
"""render_hull_offline.py — 不開 Webots,用 pyrender 把 hull/instance 渲成與拍攝圖
   **逐像素對齊**的影像(1280×720、同內參、同視角)。

★ 新檔(2026-10-12)。唯讀來源,只寫輸出目錄。

為什麼不用 Webots:Webots 的 3D 視埠只有 712 px 寬,而且沒有設定視窗大小的命令列參數。
相機函式直接重用 tools/generate_labels.py 的 camera_intrinsics / webots_camera_pose ——
與 GT 標註、手臂剪影同一套,保證三者對齊(arm_silhouette.py 用的也是這兩支)。

幾何來源:srp/stage2_instances/gen_viz_objs.py 產的 inst_*.obj + manifest.json
  (與 Webots hull_viz 看到的**完全同一批 .obj**,顏色也讀 manifest)。

用法: ./srp/stage4_probe/render_hull_offline.py <scene> <root> [--tag NAME]
        [--name 輸出前綴] [--views all|<view> ...] [--out-dir DIR] [--no-gt] [--alpha 0.85]
  ⚠ --name 是輸出檔名前綴;--inst-tag 才是傳給 gen_viz_objs 的 --tag(instances 檔名後綴)。
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pyrender
import trimesh
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(REPO / "srp" / "io"))
import generate_labels as GL        # noqa: E402  相機內參 / camera-to-world
import viewpoints as VP             # noqa: E402

CAP = REPO / "data" / "captures_fast"
GEN = REPO / "srp" / "stage2_instances" / "gen_viz_objs.py"
PY_VIZ = "/home/cho/.pyenv/versions/webots_visual_hull/bin/python3"
K = GL.camera_intrinsics()


def build_objs(scene, root, tag, no_gt, workdir):
    cmd = [PY_VIZ, str(GEN), scene, "--out", str(workdir), "--root", root,
           "--cubes", "--gray-fill"]
    if tag:
        cmd += ["--tag", tag]
    if no_gt:
        cmd.append("--no-gt")
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"[FAIL] gen_viz_objs 失敗:\n{r.stderr[-1500:]}")
    print("   " + r.stdout.strip().splitlines()[-1])
    return json.loads((workdir / "manifest.json").read_text())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("root")
    ap.add_argument("--name", default="hull", help="輸出檔名前綴(與 gen_viz_objs 的 --tag 無關)")
    ap.add_argument("--inst-tag", default="", dest="inst_tag",
                    help="傳給 gen_viz_objs 的 --tag(instances 檔名後綴),一般不用")
    ap.add_argument("--views", nargs="*", default=["all"])
    ap.add_argument("--out-dir", default=str(REPO / "data" / "eval" / "viz_offline"))
    ap.add_argument("--no-gt", action="store_true", help="不畫真實 YCB 模型(預設畫,半透明)")
    ap.add_argument("--alpha", type=float, default=0.85, help="instance 殼的不透明度")
    a = ap.parse_args()
    views = sorted(VP.selected_view_names(12)) if a.views == ["all"] else a.views
    grp = a.scene.split("_")[0]
    od = Path(a.out_dir) / a.scene
    od.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        wd = Path(td)
        mani = build_objs(a.scene, a.root, a.inst_tag, a.no_gt, wd)
        sc = pyrender.Scene(bg_color=[245, 245, 247, 255], ambient_light=[0.45, 0.45, 0.45])
        for it in mani.get("items", []):
            m = trimesh.load(str(wd / it["file"]), force="mesh")
            r, g, b = it["color"]
            m.visual = trimesh.visual.ColorVisuals(
                m, face_colors=np.tile([int(r * 255), int(g * 255), int(b * 255),
                                        int(255 * a.alpha)], (len(m.faces), 1)))
            sc.add(pyrender.Mesh.from_trimesh(m, smooth=False))
        for it in mani.get("ycb_items", []):
            m = trimesh.load(it["mesh"], force="mesh")
            R = trimesh.transformations.rotation_matrix(it["rotation"][3], it["rotation"][:3])
            R[:3, 3] = it["translation"]
            m.apply_transform(R)
            m.visual = trimesh.visual.ColorVisuals(
                m, face_colors=np.tile([150, 150, 150, 90], (len(m.faces), 1)))
            sc.add(pyrender.Mesh.from_trimesh(m, smooth=False))
        sc.add(pyrender.DirectionalLight(color=[1, 1, 1], intensity=3.0))
        cam = pyrender.IntrinsicsCamera(fx=K[0, 0], fy=K[1, 1], cx=K[0, 2], cy=K[1, 2],
                                        znear=0.01, zfar=10.0)
        cnode = sc.add(cam, pose=np.eye(4))
        rend = pyrender.OffscreenRenderer(GL.CAM_WIDTH, GL.CAM_HEIGHT)
        try:
            for v in views:
                pj = CAP / f"multi_{grp}" / a.scene / f"{v}_pose.json"
                if not pj.is_file():
                    raise SystemExit(f"[FAIL] 缺 {pj}")
                meta = json.loads(pj.read_text())["camera"]
                pos = np.array([meta["position_m"][k] for k in "xyz"], float)
                rr = meta["rotation_rpy_rad"]
                pose = GL.webots_camera_pose(pos, (rr["roll"], rr["pitch"], rr["yaw"]))
                sc.set_pose(cnode, pose)
                col, _ = rend.render(sc, flags=pyrender.RenderFlags.RGBA)
                Image.fromarray(col).convert("RGB").save(od / f"{a.name}_{a.scene}_{v}.png")
        finally:
            rend.delete()
    print(f"[存檔] {od}  {len(views)} 張 {GL.CAM_WIDTH}x{GL.CAM_HEIGHT}")


if __name__ == "__main__":
    main()
