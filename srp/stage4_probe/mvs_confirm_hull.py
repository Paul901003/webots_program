#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""mvs_confirm_hull.py — 用 MVSAnywhere 估計深度點,標記「有表面點支持」的 hull 表面 voxel(不刪任何 voxel)。

★ 新檔(2026-11-25,使用者選做法 A:標記不刪;取代挖 hull 的 mvscarve,那個會誤挖真實 voxel 9%)。
  唯讀上游;只寫新 root data/eval/srp_hull_mvsconfirm_am1/<場>/instances.npz 與 srp/stage4_probe/RESULT_mvs_confirm_hull.md。
拿什麼:
  hull       data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz(occupancy / surface)
  估計深度   data/eval/mvsanywhere/<場>/r1280_dr/depth_<視角>.npy(run_mvsanywhere.py --res r1280 --depth-range hullbbox)
  物體遮罩   mobilesamv2_fast 的 kept_object_masks 聯集 − srp_arm_masks 手臂剪影(同 mvscarve_pipeline)
做什麼:
  每個視角:物體遮罩內每個像素依估計深度反投影成世界點(像素中心 +0.5,camera.intrinsics、pose_to_w2c,同 run_mvsanywhere)
  → 落在哪個 voxel(floor)→ 該 voxel 與其 26 鄰居(1 個 voxel 內)記「此視角支持」。
  hull 表面 voxel 被 ≥ MIN_VIEWS 個不同視角支持 → 標記為「確認」(label 1);其餘佔據 voxel = 0(grayfill 顯灰)。
  MIN_VIEWS = 2:單一視角的離譜深度(浮空點)不能單獨確認一個 voxel。
  hull 一個 voxel 都不刪。
輸出 instances.npz:labels(1=確認表面)、occupancy(原 hull)、grid_min、voxel_size、support_views(每 voxel 支持視角數,uint8)、build_meta。
評估(只用於報告):GT 網格實體 eval_mesh.solid_mesh_occ(use_cache=False);鬼影 = hull 佔據但不在 GT 實體內。
用法:./mvs_confirm_hull.py [--neigh 0|26] [--mvsa r1280_dr|r640_dr] <場> [...](--mvsa 需在 --neigh 之後)
"""
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EVAL = REPO / "data" / "eval"
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import camera as cam          # noqa: E402
import masks as MK            # noqa: E402
import eval_mesh as EM        # noqa: E402

HULL = "srp_hull_mv2_v12_am1"
OUT = "srp_hull_mvsconfirm_am1"
MVSA_DIR = "r1280_dr"
MIN_VIEWS = 2
NEIGH = 26          # 26 = 落點 voxel 加 26 鄰;0 = 只算落點 voxel 本身(--neigh 0,輸出 root 加 0)
ST26 = ndimage.generate_binary_structure(3, 3)


def run(sc):
    t0 = time.time()
    hz = np.load(EVAL / HULL / sc / "hull.npz")
    occ = hz["occupancy"].astype(bool); surf = hz["surface"].astype(bool) & occ
    gm = hz["grid_min"].astype(float); vs = float(hz["voxel_size"]); shape = np.array(occ.shape)
    mdir = EVAL / "mvsanywhere" / sc / MVSA_DIR
    meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    if meta["depth_range"] != "hullbbox" or meta["target_image_size"] not in ([720, 1280], [480, 640]):
        raise ValueError(f"{sc}: MVSAnywhere 設定不符")
    H0, W0 = meta["input_hw"]
    sdir = REPO / "data" / "captures_fast" / f"multi_{sc.split('_')[0]}" / sc
    support = np.zeros(occ.shape, np.uint8)
    for v in meta["views"]:
        fmt = os.environ.get("MVSA_DEPTH_FMT", "auto")     # opt-in(2026-11-26):auto=有 .npy 讀 .npy,否則讀 float16 .npz;npz=強制讀 .npz(比對用)
        if fmt == "npz" or (fmt == "auto" and not (mdir / f"depth_{v}.npy").is_file()):
            d = np.load(mdir / f"depth_{v}.npz")["depth"].astype(np.float32)
        else:
            d = np.load(mdir / f"depth_{v}.npy")
        H, W = d.shape
        fg = np.zeros((H0, W0), bool)
        for b, _ in MK.kept_object_masks(EVAL / "mobilesamv2_fast" / sc / v):
            fg |= b
        ap = EVAL / "srp_arm_masks" / sc / f"{v}_arm.png"
        if ap.is_file():
            fg &= ~(cv2.imread(str(ap), 0) > 127)
        if (H, W) != (H0, W0):                    # 深度解析度與原圖不同(r640)→ 遮罩用最近鄰縮到深度解析度
            fg = cv2.resize(fg.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST).astype(bool)
        ok = fg & np.isfinite(d) & (d > 0)
        C, Rb = cam.load_pose(sdir / f"{v}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb)
        K = cam.intrinsics(W0, H0); K[0] *= W / W0; K[1] *= H / H0      # 原圖內參依深度解析度分別縮放 x/y(r640 為非等比縮放)
        vv, uu = np.nonzero(ok); z = d[vv, uu]
        Xc = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0] * z, (vv + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
        Pw = (Xc - t) @ Rw                      # 相機 → 世界:R_w2c^T (X − t)
        ix = np.floor((Pw - gm) / vs).astype(int)
        inb = np.all((ix >= 0) & (ix < shape), 1); ix = ix[inb]
        hit = np.zeros(occ.shape, bool); hit[tuple(ix.T)] = True
        support += (ndimage.binary_dilation(hit, ST26) if NEIGH == 26 else hit).astype(np.uint8)     # 26:1 個 voxel 內;0:只落點
    conf = surf & (support >= MIN_VIEWS)
    labels = np.zeros(occ.shape, np.int32); labels[conf] = 1
    secs = time.time() - t0
    g = EM.solid_mesh_occ(sc, gm, vs, occ.shape, use_cache=False); gs = np.zeros_like(occ)
    for m in g.values():
        gs |= m
    st = dict(n_surf=int(surf.sum()), n_conf=int(conf.sum()),
              surf_true=int((surf & gs).sum()), surf_ghost=int((surf & ~gs).sum()),
              conf_true=int((conf & gs).sum()), conf_ghost=int((conf & ~gs).sum()), sec=round(secs, 2))
    bm = dict(script="mvs_confirm_hull.py", when=datetime.now().isoformat(timespec="seconds"), hull_root=HULL,
              mvsanywhere=f"mvsanywhere/<場>/{MVSA_DIR}", min_views=MIN_VIEWS, neighborhood=("26 鄰(1 voxel 內)" if NEIGH == 26 else "只落點 voxel"),
              fg_rule="kept_object_masks 聯集 − 手臂剪影", label="1 = 確認表面;0 = 其餘佔據(含內部)", stats=st)
    out = EVAL / os.environ.get("MVSC_OUT", OUT) / sc; out.mkdir(parents=True, exist_ok=True)   # MVSC_OUT:opt-in 改輸出 root(比對用)
    np.savez_compressed(out / "instances.npz", labels=labels, occupancy=hz["occupancy"], grid_min=hz["grid_min"],
                        voxel_size=hz["voxel_size"], support_views=support, build_meta=json.dumps(bm, ensure_ascii=False))
    return st


def main():
    global NEIGH, OUT
    args = sys.argv[1:]
    if args[:1] == ["--neigh"]:
        NEIGH = int(args[1]); args = args[2:]
        if NEIGH not in (0, 26):
            raise ValueError("--neigh 只能 0 或 26")
    global MVSA_DIR
    if args[:1] == ["--mvsa"]:
        MVSA_DIR = args[1]; args = args[2:]
    if NEIGH == 0:
        OUT = "srp_hull_mvsconfirm0_am1" if MVSA_DIR == "r1280_dr" else f"srp_hull_mvsconfirm0_{MVSA_DIR}_am1"
    rows = []
    for sc in args:
        st = run(sc); st["scene"] = sc; rows.append(st); print(json.dumps(st, ensure_ascii=False), flush=True)
    tot = {k: sum(r[k] for r in rows) for k in ("n_surf", "n_conf", "surf_true", "surf_ghost", "conf_true", "conf_ghost")}
    L = ["# MVSAnywhere 估計深度標記 hull 表面 voxel(不刪)\n",
         f"- 產生:`srp/stage4_probe/mvs_confirm_hull.py`,{datetime.now().isoformat(timespec='seconds')};{len(rows)} 場。",
         f"- 規則:物體遮罩內像素依估計深度反投影,落點 voxel {'及其 26 鄰' if NEIGH == 26 else '本身(不含鄰居)'}記該視角支持;hull **表面** voxel 被 ≥{MIN_VIEWS} 個視角支持 = 確認。hull 不刪任何 voxel。",
         "- 鬼影 = 不在 GT 網格實體內(`eval_mesh.solid_mesh_occ`,只用於評估;取樣未固定種子,邊界 voxel 兩次執行可能差 1–2 個)。",
         "- 「標記」= 有 ≥2 視角的 MVS 點支持(看起來是真表面);鬼影被誤標記比例 = 鬼影表面中被標記的數量 ÷ 鬼影表面數量。\n",
         "| 場景 | 表面 voxel | 其中真實 | 其中鬼影 | 標記 | 標記中真實 | 標記中鬼影 | 真實表面被標記比例(越高越好) | 鬼影被誤標記比例(越低越好) | 秒數 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows + [dict(tot, scene="**合計**", sec=round(sum(x["sec"] for x in rows), 2))]:
        L.append(f"| {r['scene']} | {r['n_surf']} | {r['surf_true']} | {r['surf_ghost']} | {r['n_conf']} | {r['conf_true']} | {r['conf_ghost']} | "
                 f"{r['conf_true']/max(r['surf_true'],1):.3f} | {r['conf_ghost']/max(r['surf_ghost'],1):.3f} | {r['sec']} |")
    L.append(f"\nWebots(方塊、不平滑;確認=彩色,其餘佔據=灰):`SRP_VIZ_ARGS=\"<場> 1 {OUT} cubes grayfill\"`,先完全關閉 Webots,"
             "`cd /home/cho/webots_program && SRP_VIZ_ARGS=... webots /home/cho/webots_program/worlds/hull_viz.wbt`。")
    if os.environ.get("MVSC_NO_RESULT") == "1":        # opt-in:全量加跑時不覆寫既有 RESULT 檔
        return
    (HERE / ("RESULT_mvs_confirm_hull.md" if NEIGH == 26 else ("RESULT_mvs_confirm_hull_neigh0.md" if MVSA_DIR == "r1280_dr" else f"RESULT_mvs_confirm_hull_neigh0_{MVSA_DIR}.md"))).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[4:]))


if __name__ == "__main__":
    main()
