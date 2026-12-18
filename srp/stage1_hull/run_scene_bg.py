#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""run_scene_bg.py — = run_scene.py,前景改為:
  (workspace_masks.filter_masks 保留的 SAM 遮罩聯集) ∩ (該視角 RGB 與空場景同視角 RGB 不完全相同的像素;三通道最大差 > 0)
再照 run_scene 扣手臂剪影。無數字門檻(差 > 0 即不同)。

★ 新檔(2026-12-17,使用者同意:用空場景逐像素扣背景,取代面積/碰邊界規則)。run_scene.py 不改。
空場景 = data/captures_fast/multi_empty/empty_scene0001(ycb_multicam_capture_empty 拍,12 視角位姿與 stkb3_scene0001 差 0)。
已知:stkb3 前 20 場 240 視角,GT 背景像素 99.82% 與空場景完全相同,0.18% 不同(位置未查)。
用法同 run_scene.py(一定加 --num-views 12 --allow-miss 1);env SAM_ROOT、CAPTURES_ROOT 吃完整路徑。
"""
import json, os, sys
from pathlib import Path
import numpy as np, cv2
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "io")]
import run_scene as RS          # noqa: E402
import workspace_masks as WM    # noqa: E402

EMPTY = Path(os.environ.get("EMPTY_SCENE_DIR", str(RS.REPO / "data/captures_fast/multi_empty/empty_scene0001")))


def view_foreground_bg(vdir):
    vdir = Path(vdir); sc = vdir.parent.name; g = sc.split("_")[0]
    sdir = RS.CAPTURES / f"multi_{g}" / sc
    pose = sdir / f"{vdir.name}_pose.json"
    if not pose.is_file(): raise FileNotFoundError(pose)
    ep = EMPTY / f"{vdir.name}_pose.json"
    if json.load(open(ep))["camera"] != json.load(open(pose))["camera"]:
        raise ValueError(f"空場景位姿與 {sc}/{vdir.name} 不同")
    im = cv2.imread(str(sdir / f"{vdir.name}.png")); em = cv2.imread(str(EMPTY / f"{vdir.name}.png"))
    if im is None or em is None or im.shape != em.shape: raise ValueError(f"讀圖失敗 {sc}/{vdir.name}")
    changed = (np.abs(im.astype(np.int16) - em.astype(np.int16)).max(2) > 0)
    keep, _ = WM.filter_masks(vdir, pose)
    fg = None
    for b, _n in keep: fg = b if fg is None else (fg | b)
    if fg is None: return None
    fg = fg & changed
    return fg if fg.any() else None


RS.view_foreground = view_foreground_bg
_orig = RS.process


def process_bg(scene, voxel, use_table, allow_miss, out_root=RS.OUT_ROOT, tag="", num_views=None, miss_frac=None):
    h = _orig(scene, voxel, use_table, allow_miss, out_root, tag, num_views, miss_frac)
    if h is None: return h
    f = out_root / scene / f"hull{RS._suf(tag)}.npz"; z = dict(np.load(f)); m = json.loads(str(z["build_meta"]))
    m.update(script="run_scene_bg.py(包 run_scene.py)", empty_scene=str(EMPTY.relative_to(RS.REPO)),
             mask_filter="workspace_masks.filter_masks 遮罩聯集 ∩ 與空場景 RGB 不完全相同的像素(差>0);無面積/碰邊界規則")
    z["build_meta"] = json.dumps(m, ensure_ascii=False); np.savez_compressed(f, **z)
    return h


RS.process = process_bg
if __name__ == "__main__":
    RS.main()
