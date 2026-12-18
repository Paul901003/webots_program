#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""mvs_surface_hull_v2.py — = mvs_surface_hull.py 的規則,只把寫死的 hull root / MVS 目錄 / 輸出 root 改成參數,前景規則改為只扣空場景。

★ 新檔(2026-12-17)。mvs_surface_hull.py 不改。
規則(逐字同原版):hull occupancy 內任何 voxel 有 ≥2 視角 MVS 點落入 = 新殼(labels 1);不刪 voxel;點只算落點 voxel(floor);
  同視角同 voxel 只記 1 次;像素中心 +0.5 反投影,內參依深度解析度分別縮放 x/y;前景最近鄰縮到深度解析度。
前景(改):該視角全部 SAM 遮罩聯集 ∩ 與空場景 RGB 不完全相同的像素(差>0)。不另扣手臂剪影
  (2026-12-17 使用者定:stkb3 前 20 場 240 視角 GT 手臂像素 100% 與空場景相同,扣空場景已含手臂;最早 20 場 A/B 殼是有扣剪影的版本,因手臂像素全被扣,前景相同)。
輸出(已存在 raise):data/eval/<--out-root>/<場>/instances.npz:labels、occupancy、grid_min、voxel_size、support_views、build_meta。
用法:mvs_surface_hull_v2.py <場...> --hull-root R --mvs NAME --out-root OUT
"""
import argparse, json, sys
from datetime import datetime
from pathlib import Path
import cv2, numpy as np
R = Path(__file__).resolve().parents[2]; EV = R / "data" / "eval"
sys.path[:0] = [str(R / "srp" / "io"), str(R / "srp" / "stage1_hull")]
import camera as cam   # noqa: E402
import run_scene_bgonly as BG   # noqa: E402  (view_foreground_bgonly = 遮罩聯集 ∩ 與空場景不同)
MIN_VIEWS = 2


def run(sc, hull_root, mvs, out_root):
    out = EV / out_root / sc
    if out.exists(): raise FileExistsError(out)
    hz = np.load(EV / hull_root / sc / "hull.npz"); occ = hz["occupancy"].astype(bool); gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"]); shape = np.array(occ.shape)
    mdir = EV / "mvsanywhere" / sc / mvs; meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    if meta["target_image_size"] != [480, 640]: raise ValueError(f"{sc}: 解析度不符")
    H0, W0 = meta["input_hw"]; sdir = R / "data" / "captures_fast" / f"multi_{sc.split('_')[0]}" / sc
    BG.RS.CAPTURES = R / "data" / "captures_fast"
    support = np.zeros(occ.shape, np.uint8)
    for v in meta["views"]:
        d = np.load(mdir / f"depth_{v}.npz")["depth"].astype(np.float32); H, W = d.shape
        fg = BG.view_foreground_bgonly(EV / "mobilesamv2_fast" / sc / v)
        fg = np.zeros((H0, W0), bool) if fg is None else fg
        if (H, W) != (H0, W0): fg = cv2.resize(fg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        ok = fg & np.isfinite(d) & (d > 0)
        C, Rb = cam.load_pose(sdir / f"{v}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb)
        K = cam.intrinsics(W0, H0); K[0] *= W / W0; K[1] *= H / H0
        vv, uu = np.nonzero(ok); z = d[vv, uu]
        Xc = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0] * z, (vv + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1); Pw = (Xc - t) @ Rw
        ix = np.floor((Pw - gm) / vs).astype(int); inb = np.all((ix >= 0) & (ix < shape), 1); ix = ix[inb]
        hit = np.zeros(occ.shape, bool); hit[tuple(ix.T)] = True; support += hit.astype(np.uint8)
    new = occ & (support >= MIN_VIEWS)
    labels = np.zeros(occ.shape, np.int32); labels[new] = 1
    bm = dict(script="srp/stage4_probe/mvs_surface_hull_v2.py", when=datetime.now().isoformat(timespec="seconds"), hull_root=hull_root,
              mvsanywhere=f"mvsanywhere/<場>/{mvs}", mvs_depth_range=meta["depth_range"], depth="float16 npz", min_views=MIN_VIEWS,
              neighborhood="只落點 voxel", fg_rule="全部 SAM 遮罩聯集 ∩ 與空場景 RGB 不同(差>0);run_scene_bgonly.view_foreground_bgonly(不另扣手臂剪影)",
              rule="新殼 = occupancy 內任何 voxel 且 support ≥ 2;不刪 voxel", label="1 = 新殼;0 = 其餘佔據", n_new=int(new.sum()))
    out.mkdir(parents=True)
    np.savez_compressed(out / "instances.npz", labels=labels, occupancy=hz["occupancy"], grid_min=hz["grid_min"], voxel_size=hz["voxel_size"],
                        support_views=support, build_meta=json.dumps(bm, ensure_ascii=False))
    return bm["n_new"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="+")
    ap.add_argument("--hull-root", required=True); ap.add_argument("--mvs", required=True); ap.add_argument("--out-root", required=True)
    a = ap.parse_args()
    for sc in a.scenes: print(sc, run(sc, a.hull_root, a.mvs, a.out_root), flush=True)
