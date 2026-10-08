#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_avgdis_scale.py — 量 MapAnything 的 avg_dis 正規化尺度 s_pred 與 s_gt 的差距。

★ 新檔(2026-10-08)。純量測,不改任何指標、不產評估數字。

【為什麼量這個】
MapAnything(facebookresearch/map-anything,Meta Reality Labs + CMU,
"MapAnything: Universal Feed-Forward Metric 3D Reconstruction")的 dense_n_view benchmark 在算
m_rel_ae / thresh_inliers 之前,會把 pred 與 GT 【各自】用 normalize_multiple_pointclouds(
norm_mode="avg_dis") 正規化。原始碼註解說明目的是
  "This detaches the predicted metric scaling factor from the geometry"
—— 它要拆開「模型預測出來的尺度因子」與幾何。我們沒有預測尺度(hull 的尺度由 5mm 網格與
相機位姿決定,是已知常數),所以這一步對我們沒有對應物。

但代數上:若 s_pred == s_gt,則 e = ||X_p/s - X_g/s|| / ||X_g/s|| = ||X_p - X_g|| / ||X_g||,
s 完全抵消 → 做不做都一樣。若 s_pred != s_gt,這一步會把那個差異消掉 —— 而那個差異
可能正是「殼系統性膨脹」這個真實誤差,消掉就是遮蓋。
所以要先量 s_pred / s_gt 差多少,才能決定要不要做這一步。

【s 的定義】照 MapAnything,逐場算一個:
    s = (1/N) * sum_j || X_j - C_0 ||_2
  C_0        = sorted(selected_view_names(12))[0] 那個視角的相機中心
               (captures_fast/multi_<組>/<場>/<視角>_pose.json 的 camera.position_m)
  s_pred     的點集 = 該場【有群編號】的 hull 外殼方塊中心(labels > 0)
  s_pred_all 的點集 = 該場【全部】hull 外殼方塊中心(含無群的,作對照)
  s_gt       的點集 = 該場【非 GEX】物體的 mesh 表面採樣點(50000/物體)

【分母 / 排除項】每組取前 N 場(預設 50);GEX 物體排除(三組實測皆 0,仍套用並回報);
  無 CAD 檔的物體 → raise,不靜默跳過。
【一致性】mesh_world / load_cams / GEX / N_MESH_PTS 全部 import eval_geom3d,與既有評估同一套;
  hull root 由 HULL_ROOT_NAME 指定(預設 srp_hull_mv2_v12_am1)。
【限制】只量 avg_dis 的 s。不含相對化指標本身,也不改主指標。
  instances root 固定用 GBM 那個 —— s_pred 只取決於「哪些方塊有群」,
  而三個 root 的「有群的方塊數」實測完全相同(5139307),所以用哪個都一樣。

用法:HULL_ROOT_NAME=srp_hull_mv2_v12_am1 ./diag_avgdis_scale.py [--limit 50]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_geom3d as G                                   # mesh_world / load_cams / GEX / N_MESH_PTS

GROUPS = [("stkb(堆疊)", "scenes_stkb_heldout1268.txt", "srp_hull_divB_t101_GBMtest70"),
          ("occb(遮擋)", "scenes_occb.txt",             "srp_hull_divB_t101_occbGBM70"),
          ("nb(單純)",   "scenes_nb.txt",               "srp_hull_divB_t101_nbGBM70")]
PCTS = (0, 10, 25, 50, 75, 90, 100)


def s_of(points, C0):
    """照 MapAnything:s = mean(|| X - C_0 ||)。"""
    if len(points) == 0:
        raise ValueError("點集為空,無法算 s")
    return float(np.linalg.norm(points - C0[None, :], axis=1).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50)
    a = ap.parse_args()
    EVAL = REPO / "data" / "eval"
    L = []
    print(f"hull={G.HULL_ROOT.name}  每組前 {a.limit} 場  GT 採樣 {G.N_MESH_PTS} 點/物體  "
          f"GEX={sorted(G.GEX)}", flush=True)
    for gname, scf, root in GROUPS:
        scenes = [l.strip() for l in open(REPO / "srp" / "nk_lowel" / scf) if l.strip()][:a.limit]
        rp, rpa, n_gex_tot, n_obj_tot = [], [], 0, 0
        sp_l, spa_l, sg_l = [], [], []
        for sc in scenes:
            hz = np.load(G.HULL_ROOT / sc / "hull.npz")
            surf = hz["surface"].astype(bool)
            gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
            lab = np.load(EVAL / root / sc / "instances.npz")["labels"]
            vox = np.array(np.nonzero(surf)).T
            C_all = gm + (vox + 0.5) * vs
            pred = lab[tuple(vox.T)]
            C_lab = C_all[pred > 0]
            cams = G.load_cams(sc)                        # 已排序,[0] 即 view 0
            C0 = cams[0][1]
            mws = G.mesh_world(sc)
            names = [n for n in mws if n not in G.GEX]
            n_gex_tot += len(mws) - len(names); n_obj_tot += len(names)
            if not names:
                raise ValueError(f"{sc}: 排除 GEX 後無 GT 物體")
            Q = np.vstack([np.asarray(trimesh.sample.sample_surface(mws[n], G.N_MESH_PTS)[0], float)
                           for n in names])
            sp, spa, sg = s_of(C_lab, C0), s_of(C_all, C0), s_of(Q, C0)
            sp_l.append(sp); spa_l.append(spa); sg_l.append(sg)
            rp.append(sp / sg); rpa.append(spa / sg)
        q = lambda v: np.percentile(v, list(PCTS))
        L.append((gname, root, len(scenes), n_obj_tot, n_gex_tot,
                  np.mean(sp_l), np.mean(spa_l), np.mean(sg_l), q(rp), q(rpa),
                  float(np.mean(rp)), float(np.mean(rpa))))
        print(f"  {gname} 完成({len(scenes)} 場)", flush=True)

    out = ["# avg_dis 正規化尺度的量測:s_pred vs s_gt\n",
           f"腳本:`srp/stage2_instances/diag_avgdis_scale.py`  hull:`{G.HULL_ROOT.name}`\n",
           f"每組取場景清單的前 **{a.limit}** 場。GT 採樣 **{G.N_MESH_PTS}** 點/物體。\n",
           "s 的定義(照 MapAnything):`s = mean(|| X - C_0 ||)`,"
           "`C_0` = `sorted(selected_view_names(12))[0]` 的相機中心。\n",
           "\n## s 的絕對值(逐場算,再對場取平均;單位 m)\n",
           "| 組 | instances root | 場數 | GT物體 | GEX排除 | s_pred(有群的方塊) | "
           "s_pred_all(全部外殼方塊) | s_gt(GT 採樣點) |",
           "|---|---|---|---|---|---|---|---|"]
    for (gn, rt, n, no, ng, sp, spa, sg, _a, _b, _c, _d) in L:
        out.append(f"| {gn} | `{rt}` | {n} | {no} | {ng} | {sp:.4f} | {spa:.4f} | {sg:.4f} |")
    out.append("\n## 比值 s_pred / s_gt 的分布(逐場)\n")
    out.append("| 組 | 點集 | min | p10 | p25 | **p50** | p75 | p90 | max | 平均 |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for (gn, _rt, _n, _no, _ng, _sp, _spa, _sg, qp, qpa, mp, mpa) in L:
        out.append(f"| {gn} | 有群的方塊 | " + " | ".join(f"{v:.4f}" for v in qp) + f" | {mp:.4f} |")
        out.append(f"| {gn} | 全部外殼方塊 | " + " | ".join(f"{v:.4f}" for v in qpa) + f" | {mpa:.4f} |")
    out.append("\n## 判讀依據\n")
    out.append("- 比值 **接近 1.0** → `avg_dis` 幾乎是 no-op(代數上 s 相等時完全抵消)→ 不做也一樣")
    out.append("- 比值**明顯偏離 1.0** → `avg_dis` 會把這個差異消掉。該差異可能正是"
               "「殼系統性膨脹」這個真實誤差 → 做了會遮蓋,應改為**單獨回報這個比值**")
    p = HERE / "RESULT_avgdis_scale.md"
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("\n" + "\n".join(out))
    print(f"\n[存檔] {p}")


if __name__ == "__main__":
    main()
