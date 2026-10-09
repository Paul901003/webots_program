#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_surface.py — 表面評估:(A) 幾何 + (B) 實例,各算「全部表面」與「可見表面」兩版。

★ 新檔(2026-10-09)。不改 eval_geom3d.py / match_eval_v2.py。

================================ 只用三樣輸入 ================================
  ① 預測的 voxel  : 有群編號的 hull 外殼方塊中心 P,每個帶群編號 I_hat(p)
  ② 真實物體 mesh : CAD 網格擺到場景位姿(只用來產生 ③)
  ③ mesh 表面採樣 : Q,50000 點/物體,seed=0。【每個點知道自己來自哪個物體】→ I(q)
  (可見判定額外用相機位置,來自 captures_fast 的 pose.json)
==============================================================================

【(A) 幾何】Tanks&Temples 的雙向最近鄰距離(已核過 tanksandtemples.org/tutorial 原文:
  P(d) = (100/|R|) sum[e_r->G < d]、R(d) = (100/|G|) sum[e_g->R < d]、F = 2PR/(P+R))
  d_P(p) = min_q ||p-q||,  d_Q(q) = min_p ||q-p||
  Accuracy     = mean(d_P)                 ← 分母 |P|,與可見性無關
  Completeness = mean(d_Q)                 ← 全部版用 |Q|,可見版用 |Q_V|
  Precision@t  = frac(d_P < t)             ← 分母 |P|,與可見性無關
  Recall@t     = frac(d_Q < t)             ← 全部版 |Q|,可見版 |Q_V|
  F@t          = 2PR/(P+R)
  另報 d_P / d_Q 的 p10/p25/p50/p75/p90/p95/max
  ★ 偏離 T&T 之處:T&T 是整場;本檔也是整場(P、Q 都取全場聯集)—— 與 eval_geom3d 的
    逐物體版不同,兩者並存不互相取代。

【(B) 實例】最近鄰標籤傳遞(PanSt3R, ICCV 2025, Appendix B 原文:
  "the labels of the predicted point-cloud are remapped to the GT point-cloud
   via nearest-neighbor sampling")
  I_hat(q) = 最近的那個預測方塊的群編號
  IoU(k,l) = |{q: I_hat=k} ∩ {q: I=l}| / |{q: I_hat=k} ∪ {q: I=l}|
  Recall@IoU    = 有 >=1 群與它 IoU >= 門檻的物體數 / 物體數
  Precision@IoU = 有 >=1 物體與它 IoU >= 門檻的群數 / 群數
  PQ = SQ * RQ,SQ = sum(IoU of TP)/|TP|,RQ = |TP|/(|TP|+0.5|FP|+0.5|FN|),TP = IoU > 0.5 唯一配對
  ★【不報 AP】:AP 需每實例信心分數,我們的 union-find 分群沒有。PanSt3R 主報的 PQ
    不需信心分數(已查證:"standard PQ computation uses IoU-based matching without
    confidence thresholding")。
  ★ (B) 對幾何誤差【盲目】:鬼影方塊若不是任何採樣點的最近鄰就不被罰;沒覆蓋到的區域
    仍會被指派最近群的標籤 → 必須與 (A) 並列,不可取代。
  ★ 不可見採樣點的預測標籤【沒有觀測依據】→ 這正是兩版都報的理由。

【可見判定】對採樣點 q(法向 n)與相機 c:
  ① 法向 n·(c-q) > 0  ② 射線 q->c(起點外推 2mm)不被場景任何 mesh 擋住(embree)
  ③ 投影落在 1280x720 內且在相機前方。任一視角三條都過 → 可見。
  已獨立驗證(verify_visibility.py 三個檢查):判可見的點 98.72% 落在模擬器渲染的
  GT modal 遮罩內;朝下 >72 度的面被判可見 9 物體中 8 個為 0.00%;
  同一物體單獨 28.0% -> 堆疊中 38.0% 不可見。
  可見佔比 = |Q_V| / |Q|

【參照值】mesh 自己體素化到同一 5mm 網格(只標外殼、不填實心)→ 方塊中心當 P,重跑 (A)。
  ★ 措辭:稱「參照值」,不稱「天花板/理論極限」。它是【形狀完全正確、只剩 5mm 離散誤差時這套
  指標給出的實測值】;對 recall 實質是上限,但對 Accuracy/precision 並非嚴格下界。
  給出「形狀完美時的上限」。兩版都算。

【排除項】GEX(skillet_lid/windex_bottle/colored_wood_blocks/dice)—— 三組實測皆 0 個,
  仍套用並回報。無 CAD 檔的物體 → raise,不靜默跳過。
【GT 採樣的已知偏差】precision 隨採樣點數單調上升,50k->100k 差 0.0004~0.0007,
  約為方法差距(0.0137)的 15%,方向一致、排序不受影響。定案維持 50k
  (見 RESULT_sampling_convergence.md)。

用法:HULL_ROOT_NAME=srp_hull_mv2_v12_am1 ./eval_surface.py --root <root> --scenes <清單> [--limit N]
"""
import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_geom3d as G                    # mesh_world / load_cams / GEX / visible_mask / RAY_ENGINE
import camera as cam                        # noqa: E402
from labels import label_dir                # noqa: E402

EVAL = REPO / "data" / "eval"
TAUS_MM = (2.5, 5.0, 10.0, 20.0)
IOU_THRS = (0.25, 0.5, 0.75)
PCTS = (10, 25, 50, 75, 90, 95, 100)
N_PTS = int(os.environ.get("N_MESH_PTS", "50000"))
SEED = int(os.environ.get("MESH_SEED", "0"))


def geom(P, Q, vb, taus_m):
    """(A) 幾何。回 dict:全部版與可見版。vb = Q 的可見布林。"""
    o = {}
    if len(P) == 0 or len(Q) == 0:
        raise ValueError("P 或 Q 為空")
    dP = cKDTree(Q).query(P)[0]
    dQ = cKDTree(P).query(Q)[0]
    dQv = dQ[vb] if vb.any() else dQ[:0]
    o["acc_mm"] = float(dP.mean()) * 1000                                  # 分母 |P|
    o["comp_mm"] = float(dQ.mean()) * 1000                                 # 分母 |Q|
    o["comp_vis_mm"] = float(dQv.mean()) * 1000 if len(dQv) else ""        # 分母 |Q_V|
    for t in taus_m:
        tm = round(t * 1000, 1)
        pr = float((dP < t).mean())
        re = float((dQ < t).mean())
        rev = float((dQv < t).mean()) if len(dQv) else np.nan
        o[f"pr@{tm}"] = round(pr, 6)
        o[f"re@{tm}"] = round(re, 6)
        o[f"f@{tm}"] = round(0.0 if pr + re == 0 else 2 * pr * re / (pr + re), 6)
        o[f"re_vis@{tm}"] = round(rev, 6) if not np.isnan(rev) else ""
        o[f"f_vis@{tm}"] = (round(0.0 if pr + rev == 0 else 2 * pr * rev / (pr + rev), 6)
                            if not np.isnan(rev) else "")
    for tag, d in (("dP", dP), ("dQ", dQ), ("dQv", dQv)):
        for q in PCTS:
            o[f"{tag}_p{q}_mm"] = (round(float(np.percentile(d, q)) * 1000, 4)
                                   if len(d) else "")
    return o


def inst(P, lab_of_P, Q, I_of_Q, vb, n_obj, iou_thrs):
    """(B) 實例:最近鄰標籤傳遞 → IoU → Recall/Precision@IoU + PQ。全部版與可見版。"""
    _d, idx = cKDTree(P).query(Q)
    Ihat = lab_of_P[idx]                            # 每個採樣點的預測群編號
    out = {}
    for suffix, sel in (("", np.ones(len(Q), bool)), ("_vis", vb)):
        if not sel.any():
            for t in iou_thrs:
                out[f"re@iou{t}{suffix}"] = ""; out[f"pr@iou{t}{suffix}"] = ""
            out[f"SQ{suffix}"] = out[f"RQ{suffix}"] = out[f"PQ{suffix}"] = ""
            out[f"n_Q{suffix}"] = 0
            continue
        ih, ig = Ihat[sel], I_of_Q[sel]
        ks = np.unique(ih[ih > 0]); ls = np.unique(ig[ig >= 0])
        M = np.zeros((len(ks), len(ls)))
        for a, k in enumerate(ks):
            mk = ih == k
            nk = int(mk.sum())
            for b, l in enumerate(ls):
                ml = ig == l
                inter = int((mk & ml).sum())
                u = nk + int(ml.sum()) - inter
                M[a, b] = inter / u if u else 0.0
        out[f"n_Q{suffix}"] = int(sel.sum())
        for t in iou_thrs:
            out[f"re@iou{t}{suffix}"] = (round(float((M.max(axis=0) >= t).mean()), 6)
                                         if len(ks) and len(ls) else 0.0)
            out[f"pr@iou{t}{suffix}"] = (round(float((M.max(axis=1) >= t).mean()), 6)
                                         if len(ks) and len(ls) else 0.0)
        # PQ:IoU > 0.5 的唯一配對(> 0.5 數學上保證唯一)
        tp = [(a, b, M[a, b]) for a in range(len(ks)) for b in range(len(ls)) if M[a, b] > 0.5]
        ntp = len(tp); nfp = len(ks) - ntp; nfn = len(ls) - ntp
        sq = (sum(x[2] for x in tp) / ntp) if ntp else 0.0
        rq = (ntp / (ntp + 0.5 * nfp + 0.5 * nfn)) if (ntp + nfp + nfn) else 0.0
        out[f"SQ{suffix}"] = round(sq, 6); out[f"RQ{suffix}"] = round(rq, 6)
        out[f"PQ{suffix}"] = round(sq * rq, 6)
        out[f"tp{suffix}"] = ntp; out[f"fp{suffix}"] = nfp; out[f"fn{suffix}"] = nfn
    out["n_obj"] = n_obj
    return out


def shell_centers(pts, gm, vs, shape):
    """mesh 採樣點落到同一 5mm 網格、只標外殼(不填實心)→ 方塊中心。參照值用。"""
    idx = np.floor((pts - gm) / vs).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    if not ok.any():
        return np.zeros((0, 3))
    g = np.zeros(shape, bool); i2 = idx[ok]
    g[i2[:, 0], i2[:, 1], i2[:, 2]] = True
    vx = np.array(np.nonzero(g)).T
    return gm + (vx + 0.5) * vs


def process(scene, root, taus_m):
    hp = G.HULL_ROOT / scene / "hull.npz"
    ip = EVAL / root / scene / "instances.npz"
    for p in (hp, ip):
        if not p.is_file():
            raise FileNotFoundError(f"{scene}: 缺 {p}")
    hz = np.load(hp)
    surf = hz["surface"].astype(bool)
    gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    z = np.load(ip); labels = z["labels"]
    if not (np.allclose(gm, np.asarray(z["grid_min"], float))
            and abs(vs - float(z["voxel_size"])) < 1e-12 and labels.shape == surf.shape):
        raise ValueError(f"{scene}: 網格不一致")                                  # 斷言
    nz = labels > 0
    if int((nz & ~surf).sum()) != 0:
        raise ValueError(f"{scene}: {int((nz & ~surf).sum())} 個 labels 落在 surface 外")
    if nz.any() and ndimage.binary_erosion(nz, ndimage.generate_binary_structure(3, 1)).any():
        raise ValueError(f"{scene}: labels 是實心版(fill_solid 填過),本檔只吃原生表面版")

    vox = np.array(np.nonzero(surf)).T
    C_all = gm + (vox + 0.5) * vs
    pred = labels[tuple(vox.T)]
    P = C_all[pred > 0]
    lab_P = pred[pred > 0]
    if len(P) == 0:
        raise ValueError(f"{scene}: 沒有任何有群編號的方塊")

    # ③ 採樣點 Q + 它來自哪個物體 I(q)
    mws = G.mesh_world(scene)
    names = [n for n in mws if n not in G.GEX]
    n_gex = len(mws) - len(names)
    if not names:
        raise ValueError(f"{scene}: 排除 GEX 後無 GT 物體")
    n_vis_idx = len(np.load(G.HULL_ROOT / scene / "vis_index_12v_v2.npz")["objs"])
    if len(mws) != n_vis_idx:
        raise ValueError(f"{scene}: GT 物體 {len(mws)} != vis_index objs {n_vis_idx}")
    Qs, Is, Ns = [], [], []
    for oi, n in enumerate(names):
        q, fid = trimesh.sample.sample_surface(mws[n], N_PTS, seed=SEED)
        Qs.append(np.asarray(q, float)); Ns.append(mws[n].face_normals[fid])
        Is.append(np.full(len(q), oi, np.int32))
    Q = np.vstack(Qs); NRM = np.vstack(Ns); I_Q = np.concatenate(Is)

    # 可見判定
    if G.RAY_ENGINE is None:
        raise RuntimeError("embree 後端不可用 → 可見判定會慢數十倍,請安裝 embreex")
    cams = G.load_cams(scene)
    scene_mesh = trimesh.util.concatenate(list(mws.values()))      # 含 GEX:遮擋是物理事實
    inter = G.RAY_ENGINE(scene_mesh)
    ann = json.loads((label_dir(scene) / "actual" / "annotations.json").read_text())
    W_img = int(ann["images"][0]["width"]); H_img = int(ann["images"][0]["height"])
    K1 = cam.intrinsics(W_img, H_img)
    Rws = [cam.pose_to_w2c(C, Rb) for (_v, C, Rb) in cams]
    vb, nrej = G.visible_mask(Q, NRM, cams, inter, Rws, [K1] * len(cams), (H_img, W_img))

    row = {"scene": scene, "root": root, "n_obj": len(names), "n_gex": n_gex,
           "n_views": len(cams), "n_mesh_pts": N_PTS, "mesh_seed": SEED,
           "n_P": len(P), "n_grp": int(len(np.unique(lab_P))),
           "n_surf_vox": len(vox), "n_Q_all": len(Q), "n_Q_vis": int(vb.sum()),
           "vis_frac": round(float(vb.mean()), 6), "fov_reject": nrej}
    row.update(geom(P, Q, vb, taus_m))                                        # (A)
    row.update({f"I_{k}": v for k, v in inst(P, lab_P, Q, I_Q, vb,
                                             len(names), IOU_THRS).items()})  # (B)
    # 參照值:mesh 自己體素化當 P
    Pc = shell_centers(Q, gm, vs, surf.shape)
    if len(Pc):
        row.update({f"CEIL_{k}": v for k, v in geom(Pc, Q, vb, taus_m).items()})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.root.endswith("_solid"):
        raise SystemExit("[FAIL] 本檔只吃原生表面版 root,不要傳 *_solid")
    scenes = [l.strip() for l in open(a.scenes) if l.strip()]
    if a.limit:
        scenes = scenes[:a.limit]
    if not scenes:
        raise SystemExit(f"[FAIL] {a.scenes} 讀到 0 場")
    taus_m = [t / 1000.0 for t in TAUS_MM]
    print(f"root={a.root}  hull={G.HULL_ROOT.name}  場數={len(scenes)}  "
          f"tau={list(TAUS_MM)}mm  IoU門檻={IOU_THRS}  "
          f"GT採樣={N_PTS}點/物體 seed={SEED}  GEX={sorted(G.GEX)}", flush=True)
    rows = []; t0 = time.time()
    for i, sc in enumerate(scenes):
        rows.append(process(sc, a.root, taus_m))
        if (i + 1) % 20 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(scenes)}  {el:.0f}s  ({el/(i+1):.2f}s/場)", flush=True)
    if len(rows) != len(scenes):
        raise ValueError(f"評估 {len(rows)} 場 != 輸入 {len(scenes)} 場")
    out = HERE / f"surface_{a.root}_perscene.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    S = lambda k: sum(int(r[k]) for r in rows)
    MN = lambda k: float(np.mean([float(r[k]) for r in rows if r[k] != ""]))
    print("\n" + "=" * 78)
    print(f"## {a.root}  場數={len(rows)}(= 輸入 ✓)")
    print(f"分母:GT物體 {S('n_obj')}  群 {S('n_grp')}  預測方塊 |P| {S('n_P')}  "
          f"採樣點 |Q| {S('n_Q_all')}  其中可見 |Q_V| {S('n_Q_vis')}")
    print(f"排除項:GEX {S('n_gex')} 個物體   視野裁切剔除 {S('fov_reject')} 個(點,視角)")
    print(f"★ 可見佔比 = {S('n_Q_vis')/S('n_Q_all'):.4f}(逐場平均 {MN('vis_frac'):.4f})")
    print(f"\n### (A) 幾何距離(mm)")
    print("| 量 | 值 |")
    print("|---|---|")
    print(f"| Accuracy(預測→真實,分母 \\|P\\|) | {MN('acc_mm'):.3f} |")
    print(f"| Completeness(真實→預測,**全部**表面) | {MN('comp_mm'):.3f} |")
    print(f"| Completeness(真實→預測,**可見**表面) | {MN('comp_vis_mm'):.3f} |")
    print(f"\n### (A) Precision / Recall / F @tau")
    print("| tau(mm) | precision | recall(全部) | F(全部) | recall(**可見**) | F(**可見**) | "
          "參照 pr | 參照 re(全部) | 參照 re(可見) |")
    print("|---|---|---|---|---|---|---|---|---|")
    for t in TAUS_MM:
        print(f"| {t} | {MN(f'pr@{t}'):.4f} | {MN(f're@{t}'):.4f} | {MN(f'f@{t}'):.4f} | "
              f"{MN(f're_vis@{t}'):.4f} | {MN(f'f_vis@{t}'):.4f} | {MN(f'CEIL_pr@{t}'):.4f} | "
              f"{MN(f'CEIL_re@{t}'):.4f} | {MN(f'CEIL_re_vis@{t}'):.4f} |")
    print(f"\n### (B) 實例(最近鄰標籤傳遞)")
    print("| 量 | 全部表面 | **可見表面** |")
    print("|---|---|---|")
    for t in IOU_THRS:
        print(f"| Recall@IoU{t} | {MN(f'I_re@iou{t}'):.4f} | {MN(f'I_re@iou{t}_vis'):.4f} |")
    for t in IOU_THRS:
        print(f"| Precision@IoU{t} | {MN(f'I_pr@iou{t}'):.4f} | {MN(f'I_pr@iou{t}_vis'):.4f} |")
    for k in ("SQ", "RQ", "PQ"):
        print(f"| {k} | {MN(f'I_{k}'):.4f} | {MN(f'I_{k}_vis'):.4f} |")
    print(f"\n[存檔] {out.name}   總耗時 {time.time()-t0:.0f}s")
    print("★ 不報 AP(需每實例信心分數,我們沒有);PQ 不需信心分數")
    print("★ (B) 對幾何誤差盲目,必須與 (A) 並列,不可取代")


if __name__ == "__main__":
    main()
