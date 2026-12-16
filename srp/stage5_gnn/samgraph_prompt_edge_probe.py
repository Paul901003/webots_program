#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""samgraph_prompt_edge_probe.py — 照 SAM-guided Graph Cut(Guo et al., ECCV 2024)的邊分數做法,
在我們的語意分群實例(分群 A)上,用 MobileSAMv2「以實例取 5 點當 prompt」重新出遮罩算邊分數,
與「同公式、改用全自動來源遮罩」的邊分數比較區分同/異物體的能力。

★ 新檔(2026-12-16,使用者同意規格「好」)。唯讀既有資料,只寫新 root。不訓練、不改管線。
★ 參考:論文筆記 srp/stage5_gnn/NOTES_samgraph_20261216.md;官方程式碼 zju3dv/SAM-Graph b390572
  (predict_masks.py:8-41 取點/去小塊、edge_weights.py:16-30 遮罩選擇/加權平均)。

一條邊 (實例 a, 實例 b)、一個視角 v 的計算:
  1. 實例可見區域(深度解析度 480×640):每個像素以 MVSAnywhere r640_dr 深度反投影 → 落進的 voxel →
     instances.npz labels 的實例號(投影寫法複製自 voxel_sem_cluster_mvssurf.py:148-158)。手臂剪影像素不用。
     與相鄰不同號(含無號)的邊界 ≤ BOUND_ERODE(2) 像素去掉(同現行 MASK_ERODE=2 定義)。
     各實例 < MIN_CC(100) 像素的連通塊去掉(同 SAM-Graph predict_masks.py:119)。
  2. 取點:距離轉換取最大點、把半徑=最大值的圓清 0,重複 K=5 次(同 predict_masks.py:24-41);
     座標換到 RGB 解析度(720×1280,非等比:x×2、y×1.5)。
  3. MobileSAMv2(efficientvit_l2 encoder + Prompt_guided_Mask_Decoder,與 mobilesamv2_seg.py 同權重,不用 YOLO)
     5 點(全前景)prompt,multimask_output=True 出 3 張 → select_mask(同 edge_weights.py:16-22,偏好大尺度)。
  4. w_v = max(|A∩B|/|A|, |A∩B|/|B|)。c_v = 兩實例 5 點中心的 2D 距離(RGB 像素)× iou_a × iou_b。
     w = Σ c_v w_v / Σ c_v(同 edge_weights.py:24-30)。兩實例在 v 都有可見區域才算該視角。
  5. 對照 w_auto:同一條邊、同樣那些視角,A/B 改用 instances.json instances[].masks 記錄的該實例在 v 的
     全自動來源遮罩(mobilesamv2_fast 原始遮罩檔,非甜甜圈)聯集;沒有信心分數 → c_v = 2D 距離。
     某實例在 v 沒有來源遮罩 → 該視角不進 w_auto。
  另存逐視角 w_v,可算不加權平均(各視角係數相同)作對照。
★ 命名:「邊分數」= 論文原名 edge weight(圖論用語),內容是同物體分數;本檔只對應論文直接拿它判斷的用法。

邊與標籤:gnn_graph_mvssurf_occ/<scene>.npz 的 e_src/e_dst(節點序)、n_gid(節點→實例號)、e_y
  (1 同物體/0 不同/-1 無物體/-2 GEX;正式模型訓練用同一份)。

用法: ./samgraph_prompt_edge_probe.py <scene ...> | --first N [--viz]
輸出: data/eval/samgraph_prompt_edge_stkb/<scene>.npz(+ viz/<scene>_<view>.jpg)
"""
import argparse, json, os, sys, datetime as _dt
from pathlib import Path
import numpy as np, cv2, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "srp" / "io"))
import camera as cam, viewpoints as VP   # noqa: E402
MV2_DIR = REPO / "MobileSAM" / "MobileSAMv2"
sys.path.insert(0, str(MV2_DIR))
from mobilesamv2 import sam_model_registry, SamPredictor   # noqa: E402

EV = REPO / "data" / "eval"
CAP = REPO / "data" / "captures_fast"
INST_ROOT = "srp_hull_semclusterMVSSe2_r640f16_am1_stkb"
GRAPH_ROOT = "gnn_graph_mvssurf_occ"
MV2_ROOT = "mobilesamv2_fast"
ARM_ROOT = "srp_arm_masks"
OUT = EV / "samgraph_prompt_edge_stkb"
K_PTS, MIN_CC, BOUND_ERODE, N_VIEWS = 5, 100, 2, 12


def build_model(dev):
    pg = sam_model_registry["PromptGuidedDecoder"](str(MV2_DIR / "PromptGuidedDecoder" / "Prompt_guided_Mask_Decoder.pt"))
    m = sam_model_registry["vit_h"]()
    m.prompt_encoder = pg["PromtEncoder"]; m.mask_decoder = pg["MaskDecoder"]
    m.image_encoder = sam_model_registry["efficientvit_l2"](str(MV2_DIR / "weight" / "l2.pt"))
    m.to(dev).eval()
    return SamPredictor(m)


def select_mask(masks, ious):          # 同 SAM-Graph edge_weights.py:16-22
    if ious[2] > ious.max() - 0.05: return masks[2], float(ious[2])
    if ious[1] > ious[0] - 0.05: return masks[1], float(ious[1])
    return masks[0], float(ious[0])


def sample_points(region, k=K_PTS):    # 同 SAM-Graph predict_masks.py:24-41
    h, w = region.shape
    ext = np.zeros((h + 2, w + 2), np.uint8); ext[1:-1, 1:-1] = region.astype(np.uint8) * 255
    dt = cv2.distanceTransform(ext, cv2.DIST_L2, 5)[1:-1, 1:-1].copy()
    pts = []
    for _ in range(k):
        _, mx, _, loc = cv2.minMaxLoc(dt); pts.append(loc); cv2.circle(dt, loc, int(mx), 0, -1)
    return pts                          # (x, y) 深度解析度


def visible_regions(sc, vname, labels, gm, vs, arm_rgb):
    """回 (inst_map[Hd,Wd] int32:-1 無, H0, W0)。投影寫法複製自 voxel_sem_cluster_mvssurf.py:148-158。"""
    mdir = EV / "mvsanywhere" / sc / "r640_dr"; mmeta = json.loads((mdir / "meta.json").read_text()); H0, W0 = mmeta["input_hw"]
    d = np.load(mdir / f"depth_{vname}.npz")["depth"].astype(np.float32); Hd, Wd = d.shape
    pf = CAP / f"multi_{sc.split('_')[0]}" / sc / f"{vname}_pose.json"
    C, Rb = cam.load_pose(pf); Rwc, t = cam.pose_to_w2c(C, Rb)
    ok = np.isfinite(d) & (d > 0)
    if arm_rgb is not None:
        ok &= ~(cv2.resize(arm_rgb.astype(np.uint8), (Wd, Hd), interpolation=cv2.INTER_NEAREST) > 0)
    Kd = cam.intrinsics(W0, H0); Kd[0] *= Wd / W0; Kd[1] *= Hd / H0
    yy, xx = np.nonzero(ok); zz = d[yy, xx]
    Pw = (np.stack([(xx + 0.5 - Kd[0, 2]) / Kd[0, 0] * zz, (yy + 0.5 - Kd[1, 2]) / Kd[1, 1] * zz, zz], 1) - t) @ Rwc
    ix = np.floor((Pw - gm) / vs).astype(int); inb = np.all((ix >= 0) & (ix < np.array(labels.shape)), 1)
    im = np.full((Hd, Wd), -1, np.int32)
    lv = np.zeros(len(ix), np.int32); lv[inb] = labels[tuple(ix[inb].T)]
    im[yy, xx] = np.where(lv > 0, lv, -1)
    # 邊界去除:與 4 鄰號不同(含 -1)的像素,距離 ≤ BOUND_ERODE 的不用(同 MASK_ERODE 定義)
    e = np.zeros(im.shape, bool); dd = im[:, 1:] != im[:, :-1]; e[:, 1:] |= dd; e[:, :-1] |= dd
    dd = im[1:] != im[:-1]; e[1:] |= dd; e[:-1] |= dd
    im = np.where(cv2.distanceTransform((~e).astype(np.uint8), cv2.DIST_L2, 3) <= BOUND_ERODE, -1, im)
    # 去小連通塊(同 predict_masks.py:8-21)
    for i in np.unique(im[im > 0]):
        n, cc, st, _ = cv2.connectedComponentsWithStats((im == i).astype(np.uint8), connectivity=8)
        for c in range(1, n):
            if st[c, cv2.CC_STAT_AREA] < MIN_CC: im[cc == c] = -1
    return im, H0, W0, C, Rb


def wavg(rows):                         # rows: [(w_v, c_v)]
    s = sum(c for _, c in rows)
    return float(sum(w * c for w, c in rows) / s) if s > 0 else np.nan


def process(sc, pred, dev, viz):
    g = np.load(EV / GRAPH_ROOT / f"{sc}.npz")
    nz = np.load(EV / INST_ROOT / sc / "instances.npz", allow_pickle=True)
    labels, gm, vs = nz["labels"], nz["grid_min"], float(nz["voxel_size"])
    ij = json.loads((EV / INST_ROOT / sc / "instances.json").read_text())
    srcm = {int(r["instance"]): r["masks"] for r in ij["instances"]}
    gid = g["n_gid"]; es, ed, ey = g["e_src"], g["e_dst"], g["e_y"]
    if gid.max() > labels.max(): raise ValueError(f"{sc}: n_gid 超出 labels")
    views = sorted(VP.selected_view_names(N_VIEWS))
    if len(views) != N_VIEWS: raise ValueError(f"{sc}: 視角數 {len(views)} ≠ {N_VIEWS}")
    E = len(es)
    wp = np.full((E, N_VIEWS), np.nan, np.float32); cp = np.zeros((E, N_VIEWS), np.float32)
    wa = np.full((E, N_VIEWS), np.nan, np.float32); ca = np.zeros((E, N_VIEWS), np.float32)
    nreg = np.zeros((len(gid), N_VIEWS), np.int32)
    for vi, vn in enumerate(views):
        ap = EV / ARM_ROOT / sc / f"{vn}_arm.png"
        arm = (cv2.imread(str(ap), 0) > 127) if ap.is_file() else None
        im, H0, W0, _, _ = visible_regions(sc, vn, labels, gm, vs, arm)
        Hd, Wd = im.shape; sx, sy = W0 / Wd, H0 / Hd
        rgb = cv2.cvtColor(cv2.imread(str(CAP / f"multi_{sc.split('_')[0]}" / sc / f"{vn}.png")), cv2.COLOR_BGR2RGB)
        if rgb.shape[:2] != (H0, W0): raise ValueError(f"{sc}/{vn}: RGB 尺寸 {rgb.shape[:2]} ≠ meta {H0,W0}")
        present = [int(i) for i in np.unique(im[im > 0])]
        if not present: continue
        pts = {i: [((x + 0.5) * sx, (y + 0.5) * sy) for x, y in sample_points(im == i)] for i in present}
        for i in present: nreg[np.where(gid == i)[0], vi] = int((im == i).sum())
        pred.set_image(rgb)
        P = np.array([pts[i] for i in present], np.float32)
        tp = torch.as_tensor(pred.transform.apply_coords(P, (H0, W0)), device=dev)
        with torch.no_grad():
            M, I, _ = pred.predict_torch(tp, torch.ones(tp.shape[:2], dtype=torch.int, device=dev), multimask_output=True)
        M = M.cpu().numpy(); I = I.cpu().numpy()
        pm = {}
        for k, i in enumerate(present): pm[i] = select_mask(M[k], I[k])
        ctr = {i: np.array(pts[i]).mean(0) for i in present}
        mdir = EV / MV2_ROOT / sc / vn / "masks"; cache = {}
        def auto(i):
            fs = srcm.get(i, {}).get(vn)
            if not fs: return None
            u = None
            for f in fs:
                if f not in cache:
                    cache[f] = cv2.imread(str(mdir / f), 0) > 127
                u = cache[f] if u is None else (u | cache[f])
            return u
        for e in range(E):
            a, b = int(gid[es[e]]), int(gid[ed[e]])
            if a not in pm or b not in pm: continue
            dist = float(np.linalg.norm(ctr[a] - ctr[b]))
            (A, ia), (B, ib) = pm[a], pm[b]
            inter = float((A & B).sum())
            wp[e, vi] = max(inter / max(A.sum(), 1), inter / max(B.sum(), 1)); cp[e, vi] = dist * ia * ib
            Aa, Ba = auto(a), auto(b)
            if Aa is not None and Ba is not None:
                it = float((Aa & Ba).sum())
                wa[e, vi] = max(it / max(Aa.sum(), 1), it / max(Ba.sum(), 1)); ca[e, vi] = dist
        if viz:
            vd = OUT / "viz"; vd.mkdir(parents=True, exist_ok=True)
            th = []
            fg = cv2.resize((im > 0).astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST) > 0   # 裁到所有實例區域外框
            for i in present: fg |= pm[i][0]
            ys, xs = np.nonzero(fg); y0, y1 = max(ys.min() - 40, 0), min(ys.max() + 40, H0); x0, x1 = max(xs.min() - 40, 0), min(xs.max() + 40, W0)
            for i in present:
                img = rgb.copy(); A = pm[i][0]
                img[A] = (0.5 * img[A] + 0.5 * np.array([255, 0, 0])).astype(np.uint8)
                reg = cv2.resize((im == i).astype(np.uint8), (W0, H0), interpolation=cv2.INTER_NEAREST) > 0
                cs, _ = cv2.findContours(reg.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                cv2.drawContours(img, cs, -1, (0, 255, 0), 2)
                for x, y in pts[i]: cv2.circle(img, (int(x), int(y)), 5, (255, 255, 0), -1)
                img = img[y0:y1, x0:x1].copy()
                cv2.putText(img, f"inst {i} iou {pm[i][1]:.2f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 2)
                th.append(cv2.resize(img, (400, int(400 * (y1 - y0) / (x1 - x0)))))
            while len(th) % 5: th.append(np.zeros_like(th[0]))
            grid = np.vstack([np.hstack(th[r:r + 5]) for r in range(0, len(th), 5)])
            cv2.imwrite(str(vd / f"{sc}_{vn}.jpg"), cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    w_prompt = np.array([wavg([(wp[e, v], cp[e, v]) for v in range(N_VIEWS) if not np.isnan(wp[e, v])]) for e in range(E)])
    w_auto = np.array([wavg([(wa[e, v], ca[e, v]) for v in range(N_VIEWS) if not np.isnan(wa[e, v])]) for e in range(E)])
    meta = dict(script="srp/stage5_gnn/samgraph_prompt_edge_probe.py", when=_dt.datetime.now().isoformat(timespec="seconds"),
                scene=sc, inst=INST_ROOT, graph=GRAPH_ROOT, mv2_auto=MV2_ROOT, depth="mvsanywhere/r640_dr", arm=ARM_ROOT,
                captures="captures_fast", views=views, k_pts=K_PTS, min_cc=MIN_CC, bound_erode=BOUND_ERODE,
                sam="MobileSAMv2 efficientvit_l2 + Prompt_guided_Mask_Decoder, 點 prompt, multimask=True, select_mask 同 SAM-Graph",
                w="max(|A∩B|/|A|,|A∩B|/|B|);prompt c_v=2D距離×iou_a×iou_b;auto c_v=2D距離;沒共同視角=NaN",
                auto_masks="instances.json instances[].masks 原始遮罩檔聯集(非甜甜圈)")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{sc}.npz", e_src=es, e_dst=ed, e_y=ey, n_gid=gid, w_prompt=w_prompt, w_auto=w_auto,
                        wv_prompt=wp, cv_prompt=cp, wv_auto=wa, cv_auto=ca, n_region=nreg, build_meta=json.dumps(meta, ensure_ascii=False))
    m = (ey >= 0)
    print(f"{sc}: 邊 {E}(e_y≥0 {int(m.sum())});w_prompt NaN {int(np.isnan(w_prompt[m]).sum())}、w_auto NaN {int(np.isnan(w_auto[m]).sum())}", flush=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="*"); ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--viz", action="store_true"); a = ap.parse_args()
    sc = a.scenes
    if a.first:
        have = {p.stem for p in (EV / GRAPH_ROOT).glob("stkb*.npz")}
        sc = sorted(s for s in os.listdir(EV / INST_ROOT) if s in have)[:a.first]
    if not sc: raise SystemExit("沒有場景")
    dev = "cuda"; pred = build_model(dev)
    for s in sc:
        if (OUT / f"{s}.npz").is_file() and os.environ.get("FORCE") != "1":
            print(f"[已存在] {s}"); continue
        process(s, pred, dev, a.viz)


if __name__ == "__main__":
    main()
