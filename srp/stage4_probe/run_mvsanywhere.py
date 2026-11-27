#!/home/cho/.venvs/mvsa/bin/python
"""run_mvsanywhere.py — 用 MVSAnywhere(Niantic, CVPR 2025)從 12 視角 RGB+位姿估計深度,融合成點雲。

★ 新檔(2026-11-25,使用者指定:解析度 1280×720 與 640×480 各做一次,先做一場,Webots 呈現同 COLMAP)。
  「深度不行」= 深度相機;估計深度可用(使用者 2026-11-25 澄清)。本檔**不讀** captures 的 depth.npy。
環境:/home/cho/.venvs/mvsa(venv,.pth 共用 webots_visual_hull 的 torch 2.6+cu124,另裝 kornia 0.6.7、loguru 0.7.2、
  einops、antialiased-cnns、lightning、torchmetrics、moviepy 1.0.3 等,皆 --no-deps;未動 webots_visual_hull)。
程式碼:/home/cho/mvsanywhere @ 5bd49bb(hubconf.MVSAnywhereInference,hero 權重,metadata cost volume)。授權:非商業。
拿什麼:
  data/captures_fast/multi_<前綴>/<場>/<視角>.png(1280×720)與 <視角>_pose.json;視角 = A-3 selected 12。
  位姿/內參:srp/io/camera.py(load_pose、pose_to_w2c、intrinsics,HFOV 1.4746,OpenCV 相機座標)。
做什麼:每個視角當參考影像,其餘 11 個當來源影像,preprocess_and_run(num_refinement_steps=1,自動深度範圍);
  解析度 r640 = target_image_size [480,640](非等比縮放,內參 x/y 分別縮放,同 hubconf);r1280 = 原尺寸 [720,1280]。
  輸出深度依其解析度的內參反投影成世界座標點,12 視角全部合併(不過濾、不融合去重)。
輸出:data/eval/mvsanywhere/<場>/<r640|r1280>/
  depth_<視角>.npy(輸出解析度深度)、fused.ply(所有點,含顏色)、meta.json(每視角秒數、GPU 峰值記憶體、點數、輸出尺寸)
用法:./run_mvsanywhere.py <場> [<場> ...] [--res r640 r1280] [--depth-range auto|hullbbox] [--no-ply]
"""
import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
MVSA = Path("/home/cho/mvsanywhere")
sys.path.insert(0, str(REPO / "srp" / "io"))
import camera as cam          # noqa: E402
import viewpoints as VP       # noqa: E402

RES = {"r640": [480, 640], "r1280": [720, 1280]}


def write_ply(path, P, C):
    with open(path, "w") as f:
        f.write(f"ply\nformat ascii 1.0\nelement vertex {len(P)}\nproperty float x\nproperty float y\nproperty float z\n"
                "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
        for p, c in zip(P, C):
            f.write(f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def load_model():
    sys.path.insert(0, str(MVSA / "src")); sys.path.insert(0, str(MVSA))
    wdir = MVSA / "weights"; wdir.mkdir(exist_ok=True); cwd = os.getcwd(); os.chdir(wdir)
    sys.argv = [sys.argv[0]]          # MVSAnywhere 的 OptionsHandler 會解析 sys.argv,清掉本檔參數
    import mvsanywhere.options as _opts
    import inspect as _ins
    torch.serialization.add_safe_globals([c for _, c in _ins.getmembers(_opts, _ins.isclass) if c.__module__ == _opts.__name__])  # torch 2.6 預設 weights_only;只放行 mvsanywhere.options 內的設定類別
    _dl = torch.hub.download_url_to_file
    torch.hub.download_url_to_file = lambda url, dst, *k, **kw: None if Path(dst).is_file() else _dl(url, dst, *k, **kw)  # 已下載就不重抓 2.25 GB
    import hubconf
    model = hubconf.MVSAnywhereInference(pretrained=True, dot_model=False).cuda().eval()
    os.chdir(cwd)
    return model


def process_scene(model, sc, ress, depth_range_mode, write_fused, save_f16=False):
    t_scene0 = time.time()
    sdir = REPO / "data" / "captures_fast" / f"multi_{sc.split('_')[0]}" / sc
    views = sorted(VP.selected_view_names(12))
    imgs, poses = [], []
    for v in views:
        im = cv2.cvtColor(cv2.imread(str(sdir / f"{v}.png")), cv2.COLOR_BGR2RGB)
        C, Rb = cam.load_pose(sdir / f"{v}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb)
        T = np.eye(4); T[:3, :3] = Rw; T[:3, 3] = t
        imgs.append(im); poses.append(np.linalg.inv(T))           # world_T_cam
    H0, W0 = imgs[0].shape[:2]
    if any(i.shape[:2] != (H0, W0) for i in imgs):
        raise ValueError("影像尺寸不一致")
    K0 = np.eye(4); K0[:3, :3] = cam.intrinsics(W0, H0)
    drange = [None] * len(views)
    if depth_range_mode == "hullbbox":
        hz = np.load(REPO / "data" / "eval" / "srp_hull_mv2_v12_am1" / sc / "hull.npz")
        idx = np.array(np.nonzero(hz["occupancy"])); gm = hz["grid_min"].astype(float); vs = float(hz["voxel_size"])
        lo, hi = gm + idx.min(1) * vs, gm + (idx.max(1) + 1) * vs
        corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        for i in range(len(views)):
            Xc = (corners - poses[i][:3, 3]) @ poses[i][:3, :3]     # 世界 → 相機(OpenCV),取 z
            drange[i] = np.array([max(0.05, Xc[:, 2].min() - 0.05), Xc[:, 2].max() + 0.05], np.float32)
    t_prep = time.time() - t_scene0
    for rk in ress:
        out = REPO / "data" / "eval" / "mvsanywhere" / sc / (rk + ("_dr" if depth_range_mode == "hullbbox" else "")); out.mkdir(parents=True, exist_ok=True)
        allP, allC, per = [], [], []
        t_save = 0.0
        for i, v in enumerate(views):
            src = [j for j in range(len(views)) if j != i]
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t0 = time.time()
            with torch.inference_mode():
                o = model.preprocess_and_run(cur_image=imgs[i], src_image=[imgs[j] for j in src],
                                             cur_pose=poses[i].copy(), src_pose=np.stack([poses[j] for j in src]),
                                             cur_intrinsics=K0.copy(), src_intrinsics=np.stack([K0.copy() for _ in src]),
                                             depth_range=drange[i], num_refinement_steps=1, target_image_size=RES[rk], device="cuda")
            torch.cuda.synchronize(); dt = time.time() - t0
            mem = torch.cuda.max_memory_allocated() / 2**20
            d = o["depth"].float().cpu().numpy().reshape(o["depth"].shape[-2:]); h, w = d.shape   # preprocess_and_run 回傳已去掉批次維度 (H,W)
            ts = time.time()
            if save_f16:                       # opt-in(2026-11-26):float16 壓縮 npz,省空間(實測每場約 1.2 MB、最大誤差 <0.5 mm)
                np.savez_compressed(out / f"depth_{v}.npz", depth=d.astype(np.float16))
            else:
                np.save(out / f"depth_{v}.npy", d)
            t_save += time.time() - ts
            ok = np.isfinite(d) & (d > 0)
            if write_fused:
                K = cam.intrinsics(W0, H0); K[0] *= w / W0; K[1] *= h / H0     # 輸出解析度的內參
                uu, vv = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
                Xc = np.stack([(uu[ok] - K[0, 2]) / K[0, 0] * d[ok], (vv[ok] - K[1, 2]) / K[1, 1] * d[ok], d[ok]], 1)
                allP.append(Xc @ poses[i][:3, :3].T + poses[i][:3, 3])
                allC.append(cv2.resize(imgs[i], (w, h), interpolation=cv2.INTER_AREA)[ok])
            per.append(dict(view=v, sec=round(dt, 3), gpu_peak_mib=round(mem, 1), out_hw=[h, w], n_pts=int(ok.sum()),
                            depth_min=float(d[ok].min()), depth_max=float(d[ok].max()),
                            depth_range=(None if drange[i] is None else [round(float(x), 4) for x in drange[i]])))
            print(sc, rk, v, per[-1]["sec"], flush=True)
        n_pts = 0
        if write_fused:
            P = np.concatenate(allP); Cc = np.concatenate(allC); n_pts = int(len(P))
            ts = time.time(); write_ply(out / "fused.ply", P, Cc); t_save += time.time() - ts
        meta = dict(script="run_mvsanywhere.py", when=datetime.now().isoformat(timespec="seconds"), scene=sc, res=rk,
                    target_image_size=RES[rk], input_hw=[H0, W0], views=views, mvsanywhere_commit="5bd49bb",
                    weights="mvsanywhere_hero.ckpt", num_refinement_steps=1, depth_range=depth_range_mode,
                    sources="其餘 11 視角", n_points=n_pts, fused_written=write_fused, per_view=per,
                    depth_format=("npz_float16" if save_f16 else "npy_float32"),
                    total_sec=round(sum(p["sec"] for p in per), 2), prep_sec=round(t_prep, 3), save_sec=round(t_save, 3),
                    note="未過濾、未去重;不讀 captures depth.npy;total_sec = 12 視角推論合計(不含載入模型)")
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
        print(sc, rk, "推論總秒數", meta["total_sec"], "前處理", meta["prep_sec"], "存檔", meta["save_sec"], flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    ap.add_argument("--res", nargs="+", default=["r640", "r1280"])
    ap.add_argument("--depth-range", choices=["auto", "hullbbox"], default="auto",
                    help="hullbbox:每視角深度範圍 = 相機到 srp_hull_mv2_v12_am1 佔據 bbox 8 角點的最近/最遠距離 ±0.05 m(只用輪廓 hull,不用深度相機);輸出目錄加 _dr")
    ap.add_argument("--no-ply", action="store_true", help="只存逐視角深度,不寫 fused.ply(1280 一場約 430 MB)")
    ap.add_argument("--save-f16", action="store_true", help="opt-in:深度存 depth_<視角>.npz(float16 壓縮,鍵 depth),不存 .npy")
    a = ap.parse_args()
    t0 = time.time(); model = load_model(); t_load = time.time() - t0
    print("模型載入秒數", round(t_load, 2), flush=True)
    for sc in a.scenes:
        process_scene(model, sc, a.res, a.depth_range, not a.no_ply, a.save_f16)


if __name__ == "__main__":
    main()
