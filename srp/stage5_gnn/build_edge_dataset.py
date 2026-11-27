#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_edge_dataset.py — GNN 最小版【第 1 步】:逐場逐邊切出點雲樣本,存成每場一個 npz。

★ 新檔(2026-10-10)。唯讀上游,只寫自己的快取目錄;不碰任何既有 root。

為什麼需要:要讓網路看見【整個 voxel 陣列】,包含那 73.6%~86.1% 的無標籤體積
  (實測 12 場;無標籤分兩種:occupancy=1&surface=0 的【內部】、surface=1&label=0 的
   【表面但沒分到群】)。11/19 個手工特徵一個都沒碰過內部 —— bnd_njump_deg 只看表面交界,
  permutation importance 僅 +0.0041、單特徵 AUC 0.5767,是手工壓縮失敗的直接證據。

拿什麼:
  data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz            occupancy / surface / grid_min / voxel_size
  data/eval/srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}/<場>/instances.npz   labels
  srp/stage2_instances/pair_feats_pooled.csv              只取 scene/group/gid_x/gid_y/y
                                                          (**不取那 11 個手工特徵**)
做什麼(逐邊):
  rim  = (labels==x & dilate(labels==y, 26鄰接)) | (labels==y & dilate(labels==x, 26鄰接))
  nbhd = dilate(rim, 6鄰接, iterations=R) & occupancy          R = RADIUS(預設 5 voxel = 25 mm)
  每個 nbhd voxel 一個點:座標減【rim 質心】再除以 voxel_size(平移不變、保留重力方向 z),
  類別 ∈ {0: 屬群 x, 1: 屬群 y, 2: surface 但無標籤, 3: 內部(surface=0),
          4: surface 且屬【其他群】}
  ★ 類別 4 是跑第一版時被斷言抓出來的漏洞(nb3_scene0236 邊 (4,5) 有 15 個點無類別):
    鄰域裡可能夾著第三個群的表面 voxel。這個類別本來就該有 —— 兩群之間有沒有第三群,
    是判斷該不該併的直接資訊。
  ★ 不設點數上限(2026-10-10 改)。原本設 1024,實測 107 條邊有 47.66% 超過 → 被砍點,
    而且【接觸面大的邊被砍得多】,接觸面大小本身就是訊號(舊實驗量過接面大小 AUC 0.68)
    → 等於專挑有訊號的地方砍,是系統性偏差。
    拿掉上限的代價:快取約 224 MB(3200 萬點 × 7 bytes)、訓練時最壞一個場景約 2.9 MB
    (27 邊 × 3415 點 × 8 維 float32),GPU 12.6 GB 完全無壓力。
    本檔的快取是 ptr 式不規則佈局,PointNet 的 max-pool 本來就吃不等長點集,不需要補零。
做什麼(逐節點):
  該群的表面 voxel(labels==g),座標減【群質心】除以 voxel_size。★ 同樣不設上限
  (每群 50~3468 個表面 voxel,中位 296)。
★ 另存每條邊的 rim 質心絕對座標、每個節點的質心絕對座標(各 3 個 float)——
  模型可自行決定是否使用絕對高度,不必重建快取。
★ 類別第 0/1 維(屬 x / 屬 y)不對稱 → 由訓練端隨機交換 x/y 做增強,本檔只按 gid 原序存。

半徑的依據(實測 12 條 stkb 邊,鄰域內 occupancy voxel 數 中位/最小/最大):
  R=3(15mm) 443 / 162 / 1328   R=5(25mm) 876 / 373 / 2394   R=8(40mm) 1756 / 869 / 4686
  定 R=5:與 plane_step 量到的接觸尺度同量級。⚠ R 是第一個該掃的軸,不是定論。
  ⚠ 上面那 12 條邊的統計樣本太小:107 條邊(含 occb/nb)實測每邊原始點數
    p0 274 / p25 722 / p50 995 / p75 1410 / p95 2261 / p100 3415。

一致性檢查(不過就 raise):
  - 每場的邊數與 pair_feats_pooled.csv 一致;每條邊的 rim 必須非空
  - labels 必須全落在 surface 內、全落在 occupancy 內(與 eval_surface.py 同一斷言)
  - 網格一致:hull.npz 與 instances.npz 的 grid_min / voxel_size / shape 相同
  - 類別只能是 0~4;點數 >= 1
輸出:data/eval/gnn_edge_cache/<場>.npz  ＋ gnn_edge_cache/build_meta.json
  每場 npz 的鍵:
    e_ptr(E+1,) e_xyz(P,3 float16) e_cat(P,) uint8   逐邊點雲(用 ptr 切;類別 0~4)
    e_gid(E,2) e_y(E,) e_nraw(E,) e_sub(E,) e_rimc(E,3)
    n_ptr(G+1,) n_xyz(Q,3 float16) n_gid(G,) n_nraw(G,) n_cen(G,3)
用法:./build_edge_dataset.py [--limit N] [--radius 5] [--max-edge-pts 1024] [--jobs 1]
env :無(路徑寫在檔內常數,改路徑請改這裡並記在 build_meta)
"""
import argparse
import csv
import json
import os
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EVAL = REPO / "data" / "eval"
HULL = "srp_hull_mv2_v12_am1"
BASE = {"stkb": "srp_hull_semcluster_reNNfpSd_am1_stkb",
        "occb": "srp_hull_semcluster_reNNfpSd_am1_occb",
        "nb": "srp_hull_semcluster_reNNfpSd_am1_nb"}
OUT = EVAL / "gnn_edge_cache"
# opt-in(2026-11-26,SPEC_train_gnn_mk_20261126.md §5):不設時與原本完全相同
if os.environ.get("GNN_BASE_PREFIX"):
    BASE = {g: f"{os.environ['GNN_BASE_PREFIX']}_{g}" for g in ("stkb", "occb", "nb")}
if os.environ.get("GNN_CACHE"):
    OUT = EVAL / os.environ["GNN_CACHE"]
PAIRS_CSV = Path(os.environ["GNN_PAIRS"]) if os.environ.get("GNN_PAIRS") else REPO / "srp/stage2_instances/pair_feats_pooled.csv"
ST26 = ndimage.generate_binary_structure(3, 3)
ST6 = ndimage.generate_binary_structure(3, 1)


def scene_sample(sc, grp, edges, radius, max_e, max_n, rng):
    hz = np.load(EVAL / HULL / sc / "hull.npz")
    occ = hz["occupancy"].astype(bool)
    surf = hz["surface"].astype(bool)
    gm = np.asarray(hz["grid_min"], float)
    vs = float(hz["voxel_size"])
    iz = np.load(EVAL / BASE[grp] / sc / "instances.npz")
    lab = iz["labels"]
    if not (np.allclose(gm, np.asarray(iz["grid_min"], float))
            and abs(vs - float(iz["voxel_size"])) < 1e-12 and lab.shape == occ.shape):
        raise ValueError(f"{sc}: 網格不一致")
    L = lab > 0
    if int((L & ~surf).sum()):
        raise ValueError(f"{sc}: {int((L & ~surf).sum())} 個 labels 落在 surface 外")
    if int((L & ~occ).sum()):
        raise ValueError(f"{sc}: labels 落在 occupancy 外")

    # 類別圖:0=屬 x(逐邊填) 1=屬 y(逐邊填) 2=surface 無標籤 3=內部 4=surface 屬其他群
    base_cat = np.full(occ.shape, 255, np.uint8)
    base_cat[occ & surf & ~L] = 2
    base_cat[occ & ~surf] = 3
    base_cat[occ & surf & L] = 4          # 先全標 4,逐邊再把 x/y 覆寫成 0/1

    e_xyz, e_cat, e_ptr, e_gid, e_y, e_nraw, e_sub, e_rimc = [], [], [0], [], [], [], [], []
    for (x, y, lbl) in edges:
        mx, my = (lab == x), (lab == y)
        rim = (mx & ndimage.binary_dilation(my, ST26)) | (my & ndimage.binary_dilation(mx, ST26))
        nr = int(rim.sum())
        if nr == 0:
            raise ValueError(f"{sc} ({x},{y}): rim 為空 —— 這兩群不是 3D 相鄰,"
                             f"但它出現在候選邊清單裡")
        nbhd = ndimage.binary_dilation(rim, ST6, iterations=radius) & occ
        idx = np.array(np.nonzero(nbhd)).T                      # (N,3) voxel 索引
        cat = base_cat[tuple(idx.T)].copy()
        cat[mx[tuple(idx.T)]] = 0
        cat[my[tuple(idx.T)]] = 1
        if (cat == 255).any():
            raise ValueError(f"{sc} ({x},{y}): {int((cat==255).sum())} 個點沒分到類別")
        rimc = gm + (np.array(np.nonzero(rim)).T.mean(0) + 0.5) * vs     # rim 質心(絕對,公尺)
        xyz = (gm + (idx + 0.5) * vs - rimc) / vs                        # 相對,單位 = voxel
        n0 = len(idx)
        sub = bool(max_e) and n0 > max_e
        if sub:
            pick = rng.choice(n0, max_e, replace=False)
            xyz, cat = xyz[pick], cat[pick]
        e_xyz.append(xyz.astype(np.float16)); e_cat.append(cat)
        e_ptr.append(e_ptr[-1] + len(xyz))
        e_gid.append((x, y)); e_y.append(lbl); e_nraw.append(n0); e_sub.append(int(sub))
        e_rimc.append(rimc)

    gids = sorted(int(k) for k in np.unique(lab) if k > 0)
    n_xyz, n_ptr, n_gid, n_nraw, n_cen = [], [0], [], [], []
    for g in gids:
        idx = np.array(np.nonzero(lab == g)).T
        cen = gm + (idx.mean(0) + 0.5) * vs
        xyz = (gm + (idx + 0.5) * vs - cen) / vs
        n0 = len(idx)
        if max_n and n0 > max_n:
            xyz = xyz[rng.choice(n0, max_n, replace=False)]
        n_xyz.append(xyz.astype(np.float16)); n_ptr.append(n_ptr[-1] + len(xyz))
        n_gid.append(g); n_nraw.append(n0); n_cen.append(cen)

    return dict(e_xyz=np.vstack(e_xyz), e_cat=np.concatenate(e_cat),
                e_ptr=np.array(e_ptr, np.int64), e_gid=np.array(e_gid, np.int32),
                e_y=np.array(e_y, np.int8), e_nraw=np.array(e_nraw, np.int32),
                e_sub=np.array(e_sub, np.int8), e_rimc=np.array(e_rimc, np.float32),
                n_xyz=np.vstack(n_xyz), n_ptr=np.array(n_ptr, np.int64),
                n_gid=np.array(n_gid, np.int32), n_nraw=np.array(n_nraw, np.int32),
                n_cen=np.array(n_cen, np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="只做前 N 場(0=全部),用於計時")
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--max-edge-pts", type=int, default=0, help="0 = 不設上限(預設)")
    ap.add_argument("--max-node-pts", type=int, default=0, help="0 = 不設上限(預設)")
    a = ap.parse_args()

    R = list(csv.DictReader(open(PAIRS_CSV)))
    bys = defaultdict(list)
    grp = {}
    for r in R:
        bys[r["scene"]].append((int(r["gid_x"]), int(r["gid_y"]), int(r["y"])))
        grp[r["scene"]] = r["group"]
    scenes = sorted(bys)
    if a.limit:
        rngs = np.random.default_rng(0)
        scenes = [scenes[i] for i in sorted(rngs.choice(len(scenes), a.limit, replace=False))]
    OUT.mkdir(parents=True, exist_ok=True)
    print(f"場數 {len(scenes)}  邊數 {sum(len(bys[s]) for s in scenes)}  "
          f"R={a.radius}  點數上限 邊 {a.max_edge_pts or '不限'} / "
          f"節點 {a.max_node_pts or '不限'}", flush=True)

    t0 = time.time()
    tot_e = tot_sub = tot_n = 0
    nraw_all = []
    for i, sc in enumerate(scenes):
        rng = np.random.default_rng(abs(hash(sc)) % (2**32))      # 逐場固定種子 → 可重現
        d = scene_sample(sc, grp[sc], bys[sc], a.radius, a.max_edge_pts, a.max_node_pts, rng)
        if len(d["e_y"]) != len(bys[sc]):
            raise SystemExit(f"[FAIL] {sc}: 輸出 {len(d['e_y'])} 邊,期望 {len(bys[sc])}")
        np.savez_compressed(OUT / f"{sc}.npz", **d)
        tot_e += len(d["e_y"]); tot_sub += int(d["e_sub"].sum()); tot_n += len(d["n_gid"])
        nraw_all += d["e_nraw"].tolist()
        if (i + 1) % 100 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(scenes)}  已用 {el/60:.1f} 分  "
                  f"推估總計 {el/(i+1)*len(scenes)/60:.1f} 分", flush=True)
    el = time.time() - t0
    q = np.percentile(nraw_all, [0, 25, 50, 75, 95, 100]).astype(int).tolist()
    meta = dict(script="build_edge_dataset.py",
                when=datetime.now().isoformat(timespec="seconds"),
                hull_root=HULL, base_root=BASE, pairs_csv=str(PAIRS_CSV), radius=a.radius,
                max_edge_pts=a.max_edge_pts, max_node_pts=a.max_node_pts,
                n_scenes=len(scenes), n_edges=tot_e, n_nodes=tot_n,
                n_edges_subsampled=tot_sub,
                edge_nraw_pct={"p0": q[0], "p25": q[1], "p50": q[2],
                               "p75": q[3], "p95": q[4], "p100": q[5]},
                secs=round(el, 1), partial=bool(a.limit))
    (OUT / ("build_meta_limit.json" if a.limit else "build_meta.json")).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n完成 {len(scenes)} 場 / {tot_e} 邊 / {tot_n} 節點  耗時 {el/60:.1f} 分"
          f"  ({el/len(scenes):.2f} s/場)")
    print(f"  被降採樣的邊:{tot_sub}/{tot_e} = {tot_sub/tot_e:.2%}")
    print(f"  每邊原始點數:p0 {q[0]} / p25 {q[1]} / p50 {q[2]} / p75 {q[3]} / "
          f"p95 {q[4]} / p100 {q[5]}")
    if not a.limit:
        import subprocess
        sz = subprocess.run(["du", "-sh", str(OUT)], capture_output=True, text=True).stdout.split()[0]
        print(f"  快取大小 {sz}")


if __name__ == "__main__":
    main()
