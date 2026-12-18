#!/home/cho/.venvs/mvsa/bin/python
"""run_mvsanywhere_v2.py — = run_mvsanywhere.py 的 process_scene,只把寫死的 hull root / 輸出目錄改成參數,並新增深度範圍 wsbox。

★ 新檔(2026-12-17,使用者同意:新 hull(只扣空場景)後重跑 MVS,先 20 場比 A/B)。run_mvsanywhere.py 不改。
深度範圍:
  hullbbox(A):每視角 = 相機到 <hull-root> 佔據 bbox 8 角點的最近/最遠深度 ±0.05 m(min 0.05),同原版。
  wsbox(B)   :每視角 = 相機到工作空間框(run_scene.py BOX_MIN/BOX_MAX = x 0~0.7、y −0.35~0.35、z 0~0.35 m)8 角點的最近/最遠深度 ±0.05 m(min 0.05);
               與遮罩/hull 無關。±0.05 沿用原版數字(原版未寫出處)。
其餘同原版:r640 = [480,640]、num_refinement_steps=1、其餘 11 視角為來源、權重 hero、commit 5bd49bb;深度存 float16 npz;不寫 ply。
輸出:data/eval/mvsanywhere/<場>/<--out-name>/depth_<視角>.npz + meta.json(已存在 raise)。
用法:run_mvsanywhere_v2.py <場...> --depth-range hullbbox|wsbox [--hull-root R] --out-name NAME
"""
import argparse, json, sys, time
from datetime import datetime
from pathlib import Path
import cv2, numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mvsanywhere as RM   # noqa: E402
REPO = RM.REPO; cam = RM.cam; VP = RM.VP
WS_MIN = np.array([0.0, -0.35, 0.0]); WS_MAX = np.array([0.7, 0.35, 0.35])


def process(model, sc, mode, hull_root, out_name):
    out = REPO / "data" / "eval" / "mvsanywhere" / sc / out_name
    if out.exists(): raise FileExistsError(out)
    sdir = REPO / "data" / "captures_fast" / f"multi_{sc.split('_')[0]}" / sc
    views = sorted(VP.selected_view_names(12)); imgs, poses = [], []
    for v in views:
        imgs.append(cv2.cvtColor(cv2.imread(str(sdir / f"{v}.png")), cv2.COLOR_BGR2RGB))
        C, Rb = cam.load_pose(sdir / f"{v}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb)
        T = np.eye(4); T[:3, :3] = Rw; T[:3, 3] = t; poses.append(np.linalg.inv(T))
    H0, W0 = imgs[0].shape[:2]
    if any(i.shape[:2] != (H0, W0) for i in imgs): raise ValueError("影像尺寸不一致")
    K0 = np.eye(4); K0[:3, :3] = cam.intrinsics(W0, H0)
    if mode == "hullbbox":
        hz = np.load(REPO / "data" / "eval" / hull_root / sc / "hull.npz")
        idx = np.array(np.nonzero(hz["occupancy"])); gm = hz["grid_min"].astype(float); vs = float(hz["voxel_size"])
        lo, hi = gm + idx.min(1) * vs, gm + (idx.max(1) + 1) * vs
    else:
        lo, hi = WS_MIN, WS_MAX
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    drange = []
    for i in range(len(views)):
        Xc = (corners - poses[i][:3, 3]) @ poses[i][:3, :3]
        drange.append(np.array([max(0.05, Xc[:, 2].min() - 0.05), Xc[:, 2].max() + 0.05], np.float32))
    out.mkdir(parents=True); per = []
    for i, v in enumerate(views):
        src = [j for j in range(len(views)) if j != i]
        torch.cuda.synchronize(); t0 = time.time()
        with torch.inference_mode():
            o = model.preprocess_and_run(cur_image=imgs[i], src_image=[imgs[j] for j in src], cur_pose=poses[i].copy(),
                                         src_pose=np.stack([poses[j] for j in src]), cur_intrinsics=K0.copy(),
                                         src_intrinsics=np.stack([K0.copy() for _ in src]), depth_range=drange[i],
                                         num_refinement_steps=1, target_image_size=RM.RES["r640"], device="cuda")
        torch.cuda.synchronize(); dt = time.time() - t0
        d = o["depth"].float().cpu().numpy().reshape(o["depth"].shape[-2:])
        np.savez_compressed(out / f"depth_{v}.npz", depth=d.astype(np.float16))
        per.append(dict(view=v, sec=round(dt, 3), depth_range=[round(float(x), 4) for x in drange[i]]))
    meta = dict(script="run_mvsanywhere_v2.py", when=datetime.now().isoformat(timespec="seconds"), scene=sc, res="r640",
                target_image_size=RM.RES["r640"], input_hw=[H0, W0], views=views, mvsanywhere_commit="5bd49bb",
                weights="mvsanywhere_hero.ckpt", num_refinement_steps=1, depth_range=mode,
                hull_root=(hull_root if mode == "hullbbox" else None),
                range_box=[lo.tolist() if hasattr(lo, "tolist") else list(lo), hi.tolist() if hasattr(hi, "tolist") else list(hi)],
                margin_m=0.05, sources="其餘 11 視角", depth_format="npz_float16", per_view=per,
                total_sec=round(sum(p["sec"] for p in per), 2))
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(sc, mode, out_name, meta["total_sec"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="+")
    ap.add_argument("--depth-range", required=True, choices=["hullbbox", "wsbox"])
    ap.add_argument("--hull-root", default=None); ap.add_argument("--out-name", required=True)
    a = ap.parse_args()
    if a.depth_range == "hullbbox" and not a.hull_root: ap.error("hullbbox 需 --hull-root")
    model = RM.load_model()
    for sc in a.scenes: process(model, sc, a.depth_range, a.hull_root, a.out_name)
