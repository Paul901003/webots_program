#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""verify_visibility.py — 驗證「可見表面判定」是否正確,用三個獨立檢查。

★ 新檔(2026-10-07)。純驗證,不產評估數字,不改任何既有檔案。

被驗證的對象(擬加進 eval_geom3d.py 的可見判定):
  對 GT 網格的一個採樣點 p(法向 n)與相機位置 c:
    ① 法向測試:n·(c−p) > 0
    ② 遮擋測試:從 p 沿 p→c 射線(起點外推 2mm 避免自碰),不被場景任何網格擋住
  任一相機通過 ①②,該點算「可見」。

三個獨立檢查:
  A【最強】GT modal 遮罩交叉比對。annotations.json 的 actual/ modal 遮罩是模擬器自己渲染的
    「該物體在該視角實際可見的輪廓」,與射線法完全獨立。逐視角比對:
      判可見的點 → 投影後應落在該物體 modal 遮罩【內】
      判被擋的點 → 應落在遮罩【外】
    遮罩是像素量化的,輪廓邊界上的點會兩邊都算對/錯 → 另外統計「邊界帶(dilate−erode)」內的點,
    把邊界效應與真正的錯誤分開。
  B 物理事實:相機全在物體上方(實測 z 0.325~0.650m),所以法向朝下(n_z < -0.7)的點
    不可能被任何相機看到 → 被判可見的比例應 ≈ 0。
  C 對比:單物體場景(n1,無他物遮擋)的不可見比例應明顯低於堆疊場景(stkb)。
    若兩者相近 → 遮擋測試沒在作用。

用法:./verify_visibility.py [--scenes stkb3_scene0001 stkb5_scene0003 n1_scene0001] [--npts 20000]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_geom3d as G                                   # mesh_world
import build_vis_index_v2 as BV                           # gt_modal
import camera as cam                                      # load_pose / intrinsics / pose_to_w2c
import viewpoints as VP

CAPT = REPO / "data" / "captures_fast"
try:
    from trimesh.ray import ray_pyembree
    ENGINE = ray_pyembree.RayMeshIntersector
except Exception:
    ENGINE = None


def cams_of(scene, views):
    d = CAPT / f"multi_{scene.split('_')[0]}" / scene
    out = []
    for v in views:
        p = d / f"{v}_pose.json"
        if not p.is_file():
            continue
        C, Rb = cam.load_pose(p)
        out.append((v, np.asarray(C, float), Rb))
    return out


def visible_per_cam(pts, N, C, inter):
    """回該相機下的可見布林陣列(①法向 + ②遮擋)。"""
    d = C[None, :] - pts
    front = np.einsum("ij,ij->i", N, d) > 0
    vis = np.zeros(len(pts), bool)
    idx = np.where(front)[0]
    if len(idx) == 0:
        return vis
    o = pts[idx]; dv = C[None, :] - o
    dn = dv / np.linalg.norm(dv, axis=1, keepdims=True)
    hit = inter.intersects_any(ray_origins=o + dn * 2e-3, ray_directions=dn)
    vis[idx[~hit]] = True
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+",
                    default=["stkb3_scene0001", "stkb5_scene0003", "n1_scene0001"])
    ap.add_argument("--npts", type=int, default=20000)
    a = ap.parse_args()
    views = sorted(VP.selected_view_names(12))
    print(f"embree 後端: {'可用 ✓' if ENGINE else '不可用(用慢速 fallback)'}   "
          f"視角 {len(views)} 個   採樣 {a.npts} 點/物體\n")

    cmp_tot = dict(vis_in=0, vis_out=0, occ_in=0, occ_out=0, band=0, n=0)
    for sc in a.scenes:
        mws = G.mesh_world(sc)
        if not mws:
            print(f"[skip] {sc}: 無 GT 網格"); continue
        scene_mesh = trimesh.util.concatenate(list(mws.values()))
        inter = ENGINE(scene_mesh) if ENGINE else scene_mesh.ray
        cl = cams_of(sc, views)
        objs, names, per = BV.gt_modal(sc)
        if objs is None:
            print(f"[skip] {sc}: 無 modal 遮罩"); continue
        id_of = {n: o for o, n in zip(objs, names)}
        print(f"===== {sc}   物體 {len(mws)}   位姿 {len(cl)}/{len(views)}   "
              f"modal 遮罩視角 {len(per)} =====")

        for nm, mw in mws.items():
            pts, fid = trimesh.sample.sample_surface(mw, a.npts)
            pts = np.asarray(pts, float); N = mw.face_normals[fid]
            anyvis = np.zeros(len(pts), bool)
            # ---- 檢查 A:逐視角比對 modal 遮罩 ----
            A = dict(vis_in=0, vis_out=0, occ_in=0, occ_out=0, band=0, n=0)
            for (vn, C, Rb) in cl:
                vis = visible_per_cam(pts, N, C, inter)
                anyvis |= vis
                mk = (per.get(vn) or {}).get(id_of.get(nm))
                if mk is None:
                    continue
                Hh, Ww = mk.shape
                K = cam.intrinsics(Ww, Hh)
                Rw, t = cam.pose_to_w2c(C, Rb)
                Pc = (Rw @ pts.T).T + t
                ok = Pc[:, 2] > 1e-6
                uv = (K @ Pc[ok].T).T
                u = np.round(uv[:, 0] / uv[:, 2]).astype(int)
                v = np.round(uv[:, 1] / uv[:, 2]).astype(int)
                inb = (u >= 0) & (u < Ww) & (v >= 0) & (v < Hh)
                gi = np.where(ok)[0][inb]
                uu, vv = u[inb], v[inb]
                core = ndimage.binary_erosion(mk, np.ones((3, 3), bool), iterations=2)
                wide = ndimage.binary_dilation(mk, np.ones((3, 3), bool), iterations=2)
                band = wide & ~core
                isc = core[vv, uu]; isb = band[vv, uu]
                vsel = vis[gi]
                A["n"] += len(gi); A["band"] += int(isb.sum())
                A["vis_in"] += int((vsel & isc).sum())
                A["vis_out"] += int((vsel & ~isc & ~isb).sum())
                A["occ_in"] += int((~vsel & isc).sum())
                A["occ_out"] += int((~vsel & ~isc & ~isb).sum())
            dn_ = A["vis_in"] + A["vis_out"]; do_ = A["occ_in"] + A["occ_out"]
            print(f"  {nm}")
            print(f"    A 遮罩比對(非邊界帶 {A['n']-A['band']}/{A['n']} 點;邊界帶另計 {A['band']}):")
            print(f"       判【可見】{dn_:7d} 點 → 落遮罩內 {A['vis_in']:7d} "
                  f"({A['vis_in']/max(dn_,1):6.1%})  落遮罩外 {A['vis_out']:7d}  ← 內比例要高")
            print(f"       判【被擋】{do_:7d} 點 → 落遮罩外 {A['occ_out']:7d} "
                  f"({A['occ_out']/max(do_,1):6.1%})  落遮罩內 {A['occ_in']:7d}  ← 外比例要高")
            for k in cmp_tot:
                cmp_tot[k] += A[k]
            # ---- 檢查 B:法向朝下的點 ----
            # ★ 2026-10-07 修:原門檻 n_z<-0.7 等於「朝下 44 度」,而相機在仰角 20-30 度,
            #   同側低仰角相機【看得到】朝下 44 度的面(幾何:朝下 theta 度的面,仰角 e 度的
            #   相機可見條件 theta < 90-e;e=20 → theta<70 → n_z > -0.94)。故改 -0.95。
            for thr, lbl in ((-0.7, "-0.7(朝下44度,會看得到,舊錯誤門檻)"),
                             (-0.95, "-0.95(朝下72度,全部相機都看不到)")):
                down = N[:, 2] < thr
                if down.any():
                    print(f"    B n_z<{lbl}:{int(down.sum())} 點 → 被判可見 "
                          f"{int(anyvis[down].sum())} 個({anyvis[down].mean():.2%})")
                else:
                    print(f"    B n_z<{lbl}:0 點")
            print(f"    不可見(12 視角都看不到)= {int((~anyvis).sum())}/{len(pts)} "
                  f"= {(~anyvis).mean():.1%}")
    dn_ = cmp_tot["vis_in"] + cmp_tot["vis_out"]; do_ = cmp_tot["occ_in"] + cmp_tot["occ_out"]
    print(f"\n===== 檢查 A 總計(全部場景、全部物體、全部視角)=====")
    print(f"  判【可見】{dn_} 點 → 落遮罩內 {cmp_tot['vis_in']} = {cmp_tot['vis_in']/max(dn_,1):.2%}")
    print(f"  判【被擋】{do_} 點 → 落遮罩外 {cmp_tot['occ_out']} = {cmp_tot['occ_out']/max(do_,1):.2%}")
    print(f"  邊界帶(±2px)另計 {cmp_tot['band']} 點 / 總投影 {cmp_tot['n']} 點")
    print("\n★ 檢查 C 請看各場景最後一行的「不可見」比例:n1(單物體)應明顯低於 stkb(堆疊)")


if __name__ == "__main__":
    main()
