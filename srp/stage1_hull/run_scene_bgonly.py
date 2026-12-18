#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""run_scene_bgonly.py — = run_scene.py,前景改為:
  (該視角全部 SAM 遮罩聯集) ∩ (RGB 與空場景同視角 RGB 不完全相同的像素;三通道最大差 > 0),再照 run_scene 扣手臂剪影。
無工作空間規則(carve 只在 BOX_MIN~BOX_MAX 內,框外遮罩本就碰不到 voxel)、無面積/碰邊界規則、無數字門檻。

★ 新檔(2026-12-17,使用者定第一步:只扣空場景)。run_scene.py、run_scene_bg.py 不改。
空場景 = data/captures_fast/multi_empty/empty_scene0001(ycb_multicam_capture_empty 拍);位姿不同 → raise。
依據:stkb3 前 20 場 run_scene_bg(工作空間+扣空場景)IoU 0.621 vs 舊面積規則 0.619;GT 背景像素 99.82% 與空場景相同。
★ 手臂剪影:run_scene.load_scene 仍會再扣 srp_arm_masks 剪影(全量 2026-12-17 這次即如此)。使用者 12-17 定「扣手臂剪影不需要存在」:
  stkb3 前 20 場 240 視角 GT 手臂像素 100% 與空場景相同、現有剪影與 GT 手臂逐像素一致 → 扣空場景已扣掉手臂,再扣剪影不改前景。
  下游(mvs_surface_hull_v2 等)不再扣剪影。
用法同 run_scene.py(一定加 --num-views 12 --allow-miss 1);env SAM_ROOT、CAPTURES_ROOT 吃完整路徑。
"""
import json, os, sys
from pathlib import Path
import numpy as np, cv2
sys.path[:0] = [str(Path(__file__).resolve().parent)]
import run_scene as RS          # noqa: E402

EMPTY = Path(os.environ.get("EMPTY_SCENE_DIR", str(RS.REPO / "data/captures_fast/multi_empty/empty_scene0001")))


def view_foreground_bgonly(vdir):
    vdir = Path(vdir); sc = vdir.parent.name; g = sc.split("_")[0]
    sdir = RS.CAPTURES / f"multi_{g}" / sc
    pose = sdir / f"{vdir.name}_pose.json"
    if not pose.is_file(): raise FileNotFoundError(pose)
    if json.load(open(EMPTY / f"{vdir.name}_pose.json"))["camera"] != json.load(open(pose))["camera"]:
        raise ValueError(f"空場景位姿與 {sc}/{vdir.name} 不同")
    im = cv2.imread(str(sdir / f"{vdir.name}.png")); em = cv2.imread(str(EMPTY / f"{vdir.name}.png"))
    if im is None or em is None or im.shape != em.shape: raise ValueError(f"讀圖失敗 {sc}/{vdir.name}")
    changed = np.abs(im.astype(np.int16) - em.astype(np.int16)).max(2) > 0
    fg = None
    for mp in sorted((vdir / "masks").glob("mask_*.png")):
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None: raise ValueError(f"讀不到 {mp}")
        b = m > 127; fg = b if fg is None else (fg | b)
    if fg is None: return None
    fg = fg & changed
    return fg if fg.any() else None


RS.view_foreground = view_foreground_bgonly
_orig = RS.process


def process_bgonly(scene, voxel, use_table, allow_miss, out_root=RS.OUT_ROOT, tag="", num_views=None, miss_frac=None):
    h = _orig(scene, voxel, use_table, allow_miss, out_root, tag, num_views, miss_frac)
    if h is None: raise RuntimeError(f"{scene}: 有效視角 < 2")
    f = out_root / scene / f"hull{RS._suf(tag)}.npz"; z = dict(np.load(f)); m = json.loads(str(z["build_meta"]))
    m.update(script="run_scene_bgonly.py(包 run_scene.py)", empty_scene=str(EMPTY.relative_to(RS.REPO)),
             mask_filter="全部 SAM 遮罩聯集 ∩ 與空場景 RGB 不完全相同的像素(差>0);無工作空間/面積/碰邊界規則")
    z["build_meta"] = json.dumps(m, ensure_ascii=False); np.savez_compressed(f, **z)
    return h


RS.process = process_bgonly
if __name__ == "__main__":
    RS.main()
