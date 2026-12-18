#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""run_scene_ws.py — = run_scene.py,唯一差別:每視角前景遮罩改用 srp/io/workspace_masks.filter_masks(工作空間外才去除),
取代 masks.kept_object_masks(面積 >50%、碰邊界 >20% 規則)。手臂照 run_scene 從前景扣掉剪影。

★ 新檔(2026-12-17,使用者:遮罩去除只用工作空間,選 A)。run_scene.py 不改;build_meta 另加 mask_filter。
用法同 run_scene.py(scenes 要展開;一定加 --num-views 12 --allow-miss 1);env SAM_ROOT、CAPTURES_ROOT 吃完整路徑。
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / "io")]
import run_scene as RS          # noqa: E402
import workspace_masks as WM    # noqa: E402


def view_foreground_ws(vdir):
    vdir = Path(vdir); sc = vdir.parent.name; g = sc.split("_")[0]
    pose = RS.CAPTURES / f"multi_{g}" / sc / f"{vdir.name}_pose.json"
    if not pose.is_file(): raise FileNotFoundError(pose)
    keep, _ = WM.filter_masks(vdir, pose)
    fg = None
    for b, _n in keep: fg = b if fg is None else (fg | b)
    return fg if fg is not None and fg.any() else None


RS.view_foreground = view_foreground_ws
_orig = RS.process


def process_ws(scene, voxel, use_table, allow_miss, out_root=RS.OUT_ROOT, tag="", num_views=None, miss_frac=None):
    h = _orig(scene, voxel, use_table, allow_miss, out_root, tag, num_views, miss_frac)
    if h is None: return h
    f = out_root / scene / f"hull{RS._suf(tag)}.npz"; z = dict(np.load(f)); m = json.loads(str(z["build_meta"]))
    m.update(script="run_scene_ws.py(包 run_scene.py)", mask_filter="workspace_masks.filter_masks:工作空間投影無交集才去除;無面積/碰邊界規則")
    z["build_meta"] = json.dumps(m, ensure_ascii=False); np.savez_compressed(f, **z)
    return h


RS.process = process_ws
if __name__ == "__main__":
    RS.main()
