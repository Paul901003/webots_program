#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_surface_ceiling.py — (B) 實例的參照值:方塊位置與標籤【都完全正確】時的 PQ。

★ 新檔(2026-10-10)。不改 eval_surface.py,直接 import 它的 shell_centers / inst,不複製邏輯。

【為什麼】eval_surface.py 已算 (A) 幾何的參照值(把 P 換成「GT 採樣點落入的那些 5mm 方塊」),
  但 (B) 實例【沒有】參照值。本檔補上。

【做法】
  1. P_ref = GT 採樣點落入的那些 5mm 方塊的中心(與 (A) 參照值同一組,用 shell_centers)
  2. 每個 P_ref 方塊的群編號 = 落在該方塊內的 GT 採樣點的【多數物體編號】
  3. 用 P_ref + 該標籤跑 eval_surface.inst() 的同一套公式
  4. 另報【混合方塊比例】= 含 >=2 個不同物體採樣點的 P_ref 方塊 / 全部 P_ref 方塊
     → 相觸處的方塊本來就同時含兩個物體的表面,5mm 網格下無法分開。
       這個比例就是「網格解析度造成的實例分割參照值不到 1.0」的來源。

【★ 參照值與 root 無關】只取決於 hull 的網格(grid_min/voxel_size/shape)與 GT 採樣點,
  完全不碰 instances.npz。所以每組只需跑一個 root 的場景清單。
【分母/排除項】GT 物體數;GEX 三組皆 0(仍套用並回報);採樣 50000 點/物體 seed=0;
  可見與全部兩版都算。
【措辭】稱「參照值」而非「理論極限/下界」—— 它是【形狀與標籤完全正確時這套指標給出的值】,
  不是數學下界(對 Accuracy 而言,只輸出貼在表面上的方塊可以更低,但會犧牲 Completeness)。

用法:HULL_ROOT_NAME=srp_hull_mv2_v12_am1 ./eval_surface_ceiling.py --group <stkb|occb|nb>
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_geom3d as G                     # mesh_world / load_cams / GEX / visible_mask / RAY_ENGINE
import eval_surface as ES                   # shell_centers / inst / N_PTS / SEED / IOU_THRS
import camera as cam                        # noqa: E402
from labels import label_dir                # noqa: E402

GROUPS = {"stkb": "scenes_stkb_heldout1268.txt",
          "occb": "scenes_occb.txt",
          "nb":   "scenes_nb.txt"}


def shell_centers_labeled(Q, I_Q, gm, vs, shape):
    """回 (方塊中心, 多數票標籤, 混合方塊數, 總方塊數)。
    多數票:落在同一方塊內的採樣點,取出現最多的物體編號。
    混合:該方塊內含 >=2 個不同物體的採樣點。"""
    idx = np.floor((Q - gm) / vs).astype(int)
    ok = np.all((idx >= 0) & (idx < np.array(shape)), axis=1)
    if not ok.any():
        raise ValueError("GT 採樣點全部落在網格外")
    idx = idx[ok]; lab = I_Q[ok]
    flat = (idx[:, 0] * shape[1] + idx[:, 1]) * shape[2] + idx[:, 2]
    order = np.lexsort((lab, flat))
    flat, lab = flat[order], lab[order]
    uniq, start, cnt = np.unique(flat, return_index=True, return_counts=True)
    maj = np.empty(len(uniq), np.int32)
    mixed = 0
    for i, (s, c) in enumerate(zip(start, cnt)):
        seg = lab[s:s + c]
        vals, vc = np.unique(seg, return_counts=True)
        maj[i] = vals[int(vc.argmax())]
        if len(vals) > 1:
            mixed += 1
    z = uniq % shape[2]
    y = (uniq // shape[2]) % shape[1]
    x = uniq // (shape[2] * shape[1])
    C = gm + (np.stack([x, y, z], 1) + 0.5) * vs
    return C, maj + 1, mixed, len(uniq)        # +1:讓群編號從 1 開始(0 保留給「無群」)


def process(scene):
    hz = np.load(G.HULL_ROOT / scene / "hull.npz")
    surf = hz["surface"].astype(bool)
    gm = np.asarray(hz["grid_min"], float); vs = float(hz["voxel_size"])
    shape = surf.shape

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
        q, fid = trimesh.sample.sample_surface(mws[n], ES.N_PTS, seed=ES.SEED)
        Qs.append(np.asarray(q, float)); Ns.append(mws[n].face_normals[fid])
        Is.append(np.full(len(q), oi, np.int32))
    Q = np.vstack(Qs); NRM = np.vstack(Ns); I_Q = np.concatenate(Is)

    if G.RAY_ENGINE is None:
        raise RuntimeError("embree 後端不可用")
    cams = G.load_cams(scene)
    inter = G.RAY_ENGINE(trimesh.util.concatenate(list(mws.values())))
    ann = json.loads((label_dir(scene) / "actual" / "annotations.json").read_text())
    W, Hh = int(ann["images"][0]["width"]), int(ann["images"][0]["height"])
    K1 = cam.intrinsics(W, Hh)
    Rws = [cam.pose_to_w2c(C, Rb) for (_v, C, Rb) in cams]
    vb, nrej = G.visible_mask(Q, NRM, cams, inter, Rws, [K1] * len(cams), (Hh, W))

    P_ref, lab_ref, mixed, n_ref = shell_centers_labeled(Q, I_Q, gm, vs, shape)
    row = {"scene": scene, "n_obj": len(names), "n_gex": n_gex, "n_views": len(cams),
           "n_mesh_pts": ES.N_PTS, "mesh_seed": ES.SEED,
           "n_Q_all": len(Q), "n_Q_vis": int(vb.sum()), "vis_frac": round(float(vb.mean()), 6),
           "fov_reject": nrej,
           "n_ref_vox": n_ref, "n_ref_mixed": mixed,
           "mixed_frac": round(mixed / n_ref, 6),
           "n_grp": int(len(np.unique(lab_ref)))}
    row.update({f"R_{k}": v for k, v in
                ES.inst(P_ref, lab_ref, Q, I_Q, vb, len(names), ES.IOU_THRS).items()})
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", required=True, choices=list(GROUPS))
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    scf = REPO / "srp" / "nk_lowel" / GROUPS[a.group]
    scenes = [l.strip() for l in open(scf) if l.strip()]
    if a.limit:
        scenes = scenes[:a.limit]
    if not scenes:
        raise SystemExit(f"[FAIL] {scf} 讀到 0 場")
    print(f"組={a.group}  hull={G.HULL_ROOT.name}  場數={len(scenes)}  "
          f"GT採樣={ES.N_PTS}點/物體 seed={ES.SEED}  IoU門檻={ES.IOU_THRS}  "
          f"GEX={sorted(G.GEX)}\n★ 參照值與 root 無關(不碰 instances.npz)", flush=True)
    rows = []; t0 = time.time()
    for i, sc in enumerate(scenes):
        rows.append(process(sc))
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(scenes)}  {el:.0f}s  ({el/(i+1):.2f}s/場)", flush=True)
    if len(rows) != len(scenes):
        raise ValueError(f"評估 {len(rows)} 場 != 輸入 {len(scenes)} 場")
    out = HERE / f"surface_ceiling_{a.group}_perscene.csv"
    with open(out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), extrasaction="ignore")
        w.writeheader(); w.writerows(rows)
    S = lambda k: sum(int(r[k]) for r in rows)
    WM = lambda k, wk: (sum(float(r[k]) * float(r[wk]) for r in rows if r[k] != "")
                        / sum(float(r[wk]) for r in rows if r[k] != ""))
    print("\n" + "=" * 78)
    print(f"## {a.group} 的 (B) 參照值(方塊位置與標籤都完全正確)  場數={len(rows)}")
    print(f"分母:GT物體 {S('n_obj')}  參照方塊 {S('n_ref_vox')}  群數 {S('n_grp')}  "
          f"採樣點 {S('n_Q_all')}  可見 {S('n_Q_vis')}")
    print(f"排除項:GEX {S('n_gex')} 個  視野裁切剔除 {S('fov_reject')}")
    print(f"★ 可見佔比 = {S('n_Q_vis')/S('n_Q_all'):.4f}")
    print(f"★ **混合方塊**(含 ≥2 個物體的採樣點)= {S('n_ref_mixed')}/{S('n_ref_vox')} "
          f"= **{S('n_ref_mixed')/S('n_ref_vox'):.4f}** ← 5mm 網格下無法分開的部分")
    print(f"\n| 量 | 全部表面 | 可見表面 |")
    print("|---|---|---|")
    for t in ES.IOU_THRS:
        print(f"| Recall@IoU{t} | {WM(f'R_re@iou{t}','n_obj'):.4f} | "
              f"{WM(f'R_re@iou{t}_vis','n_obj'):.4f} |")
    for t in ES.IOU_THRS:
        print(f"| Precision@IoU{t} | {WM(f'R_pr@iou{t}','n_grp'):.4f} | "
              f"{WM(f'R_pr@iou{t}_vis','n_grp'):.4f} |")
    for k in ("SQ", "RQ", "PQ"):
        print(f"| {k} | {WM(f'R_{k}','n_obj'):.4f} | {WM(f'R_{k}_vis','n_obj'):.4f} |")
    print(f"\n[存檔] {out.name}   總耗時 {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
