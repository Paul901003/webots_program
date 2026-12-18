#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""partition_masks_bg_gpu.py — partition_masks_bg.py 的 GPU 版(原檔不改),輸出規則與格式逐字相同。

★ 新檔(2026-12-18,使用者:「改成gpu看看」)。逐項計時(stkb3_scene0001)顯示讀檔 40%、可搬 GPU 且結果不變的
  第 2–6 項(空場景比對∩遮罩、組合切區域、邊界、編號、裁 bbox/填色/補正方)41%。本檔只搬這幾項到 GPU;
  縮 224(cv2.resize)、正規化(CPU torch)、CLIP 推論(同一批次組成)照原樣,以保證特徵與 CPU 版一致。
區域編號:CPU 版是 np.unique(packbits 列) 的字典序;本檔把同一 bit 序(第 0 張遮罩在最高位)壓成 int64 字(每字 63 bit)後
  torch.unique(dim=0) 排序,字典序相同 → 編號相同(--verify 實測核對)。
輸出同 data/eval/mv2bg_partition/<場>/<視角>/{regions.png, regions.json, clip_feats.npy};已存在 → raise(不覆蓋)。
另寫 data/eval/mv2bg_partition/_logs/gpu_scenes.txt(哪些場由本檔產生)。
用法: partition_masks_bg_gpu.py <場...>              產出
      partition_masks_bg_gpu.py --verify <場...>     只在記憶體重算,與既有輸出比對(regions.png 逐像素、json 全等、特徵 atol 1e-5),不寫檔
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, cv2, torch

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "srp" / "io"), str(REPO / "srp" / "stage2_instances")]
import partition_masks_bg as PB    # noqa: E402  (共用 SAM/CAP/EMPTY/OUT/VIEWS/write_meta,確保來源相同)
import mask_clip_cluster as MC     # noqa: E402

DEV = "cuda"
FILL = torch.tensor(MC.CLIP_FILL, dtype=torch.uint8, device=DEV)


def load_view(sc, vn):
    g = sc.split("_")[0]; sdir = PB.CAP / f"multi_{g}" / sc
    pose = sdir / f"{vn}_pose.json"
    if not pose.is_file(): raise FileNotFoundError(pose)
    if json.load(open(PB.EMPTY / f"{vn}_pose.json"))["camera"] != json.load(open(pose))["camera"]:
        raise ValueError(f"空場景位姿與 {sc}/{vn} 不同")
    im = cv2.imread(str(sdir / f"{vn}.png")); em = cv2.imread(str(PB.EMPTY / f"{vn}.png"))
    if im is None or em is None or im.shape != em.shape: raise ValueError(f"讀圖失敗 {sc}/{vn}")
    raw, names = [], []
    for p in sorted((PB.SAM / sc / vn / "masks").glob("mask_*.png")):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None: raise ValueError(f"讀不到 {p}")
        raw.append(m); names.append(p.name)
    return im, em, raw, names


@torch.no_grad()
def compute_view(im, em, raw, names):
    """回 (lab uint16 np, covering, names_kept, feats np K×512)。"""
    imt = torch.from_numpy(im).to(DEV); emt = torch.from_numpy(em).to(DEV)
    ch = (imt.short() - emt.short()).abs().amax(2) > 0                                   # 2. 與空場景不同
    H, W = ch.shape
    if raw:
        A = (torch.from_numpy(np.stack(raw)).to(DEV) > 127) & ch                         # 2. 遮罩 ∩ 有變化
        keep = A.flatten(1).any(1)
        idx = torch.nonzero(keep).flatten().tolist()
        A = A[keep]; names_k = [names[i] for i in idx]
    else:
        A = torch.zeros((0, H, W), dtype=torch.bool, device=DEV); names_k = []
    M = A.shape[0]
    if M == 0:
        return np.zeros((H, W), np.uint16), [], names_k, np.zeros((0, 512), np.float32)
    cov = A.any(0)
    nw = (M + 62) // 63                                                                  # 3. 組合 → int64 字(第 0 張在最高位)
    P = A[:, cov].T                                                                      # (Npix, M) bool
    keys = torch.zeros((P.shape[0], nw), dtype=torch.int64, device=DEV)
    for j in range(M):
        w, b = divmod(j, 63)
        keys[:, w] |= P[:, j].long() << (62 - b)
    uk, inv = torch.unique(keys, dim=0, return_inverse=True)
    lab = torch.zeros((H, W), dtype=torch.int64, device=DEV); lab[cov] = inv + 1
    b = torch.zeros((H, W), dtype=torch.bool, device=DEV)                                # 4. 邊界(4 鄰兩側)+畫面外圈
    d = lab[:-1] != lab[1:]; b[:-1] |= d; b[1:] |= d
    d = lab[:, :-1] != lab[:, 1:]; b[:, :-1] |= d; b[:, 1:] |= d
    b[0, :] = True; b[-1, :] = True; b[:, 0] = True; b[:, -1] = True
    lab2 = torch.where(b & cov, torch.zeros_like(lab), lab)
    ids = torch.unique(lab2[lab2 > 0])                                                   # 4. 重新編號 1..K
    remap = torch.zeros(int(lab.max()) + 1, dtype=torch.int64, device=DEV); remap[ids] = torch.arange(1, len(ids) + 1, device=DEV)
    out = remap[lab2]
    K = int(out.max())
    if K > 65535: raise ValueError("區域數超過 uint16")
    if K == 0:                                                                           # 同 CPU 版:無區域 → 不跑 CLIP,特徵 0×512
        return out.to(torch.int32).cpu().numpy().astype(np.uint16), [], names_k, np.zeros((0, 512), np.float32)
    shifts = torch.tensor([62 - (j % 63) for j in range(M)], device=DEV); words = torch.tensor([j // 63 for j in range(M)], device=DEV)
    bits = ((uk[ids - 1][:, words] >> shifts) & 1).bool().cpu().numpy()                 # covering:每區域被哪些遮罩蓋
    covering = [np.nonzero(r)[0].tolist() for r in bits]
    # 5–6. 每區域 bbox → 裁切、區域外填色、補正方(GPU);之後下載做 cv2.resize + 正規化(同 CPU 版)
    flat = out.flatten(); pix = torch.nonzero(flat > 0).flatten(); lk = flat[pix]
    ys = pix // W; xs = pix % W
    big = torch.iinfo(torch.int64).max
    y0 = torch.full((K + 1,), big, device=DEV).scatter_reduce(0, lk, ys, "amin"); y1 = torch.full((K + 1,), -1, device=DEV).scatter_reduce(0, lk, ys, "amax")
    x0 = torch.full((K + 1,), big, device=DEV).scatter_reduce(0, lk, xs, "amin"); x1 = torch.full((K + 1,), -1, device=DEV).scatter_reduce(0, lk, xs, "amax")
    y0, y1, x0, x1 = y0.tolist(), y1.tolist(), x0.tolist(), x1.tolist()
    rgbt = imt[..., [2, 1, 0]]                                                           # BGR→RGB(同 cv2.cvtColor)
    ims = []
    for k in range(1, K + 1):
        a, bb, c, dd = y0[k], y1[k] + 1, x0[k], x1[k] + 1
        crop = rgbt[a:bb, c:dd].clone(); crop[out[a:bb, c:dd] != k] = FILL
        h, w = crop.shape[:2]; s = max(h, w)
        sq = FILL.expand(s, s, 3).clone(); oy, ox = (s - h) // 2, (s - w) // 2; sq[oy:oy + h, ox:ox + w] = crop
        r = cv2.resize(sq.cpu().numpy(), (224, 224))                                    # 7. 同 CPU 版
        ims.append((torch.from_numpy(r).permute(2, 0, 1).float() / 255 - MC.CMEAN) / MC.CSTD)   # 8. 同 CPU 版
    f = MC._clip().encode_image(torch.stack(ims).to(MC.dev)).float()                     # 9. 同一批次組成
    f = (f / f.norm(dim=-1, keepdim=True)).cpu().numpy().astype(np.float32)
    if np.isnan(f).any(): raise RuntimeError("CLIP 有 NaN")
    return out.to(torch.int32).cpu().numpy().astype(np.uint16), covering, names_k, f


def regions_json(lab, covering, names):
    K = int(lab.max()); area = np.bincount(lab.ravel(), minlength=K + 1)[1:]
    return {"masks": names, "regions": [{"id": k + 1, "covering": [names[i] for i in covering[k]], "area": int(area[k])} for k in range(K)]}


def run_view(sc, vn, verify):
    od = PB.OUT / sc / vn
    if not verify and od.exists(): raise FileExistsError(od)
    im, em, raw, names = load_view(sc, vn)
    lab, covering, names_k, feats = compute_view(im, em, raw, names)
    rj = regions_json(lab, covering, names_k)
    if verify:
        old = cv2.imread(str(od / "regions.png"), cv2.IMREAD_UNCHANGED)
        ok_lab = old is not None and np.array_equal(old, lab)
        ok_json = json.load(open(od / "regions.json")) == rj
        of = np.load(od / "clip_feats.npy")
        ok_f = of.shape == feats.shape and np.allclose(of, feats, atol=1e-5)
        return int(lab.max()), ok_lab, ok_json, ok_f, (float(np.abs(of - feats).max()) if of.shape == feats.shape and feats.size else 0.0)
    od.mkdir(parents=True)
    cv2.imwrite(str(od / "regions.png"), lab)
    back = cv2.imread(str(od / "regions.png"), cv2.IMREAD_UNCHANGED)
    if back is None or back.dtype != np.uint16 or not np.array_equal(back, lab): raise RuntimeError(f"{sc}/{vn} regions.png 讀回不一致")
    json.dump(rj, open(od / "regions.json", "w"), ensure_ascii=False)
    np.save(od / "clip_feats.npy", feats)
    return int(lab.max()), int(sum(r["area"] for r in rj["regions"]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="+"); ap.add_argument("--verify", action="store_true"); a = ap.parse_args()
    MC._clip()
    if not a.verify:
        PB.write_meta(); lg = PB.OUT / "_logs"; lg.mkdir(parents=True, exist_ok=True)
    nbad = 0
    for sc in a.scenes:
        t = time.time()
        if a.verify:
            res = [run_view(sc, vn, True) for vn in PB.VIEWS]
            bad = [vn for vn, r in zip(PB.VIEWS, res) if not (r[1] and r[2] and r[3])]; nbad += len(bad)
            print(sc, "regions", sum(r[0] for r in res), "views_bad", len(bad), bad, "max_feat_diff", f"{max(r[4] for r in res):.2e}", "sec", round(time.time() - t, 2), flush=True)
        else:
            K = P = 0
            for vn in PB.VIEWS:
                k, p = run_view(sc, vn, False); K += k; P += p
            with open(PB.OUT / "_logs" / "gpu_scenes.txt", "a") as fh: fh.write(sc + "\n")
            print(sc, "regions", K, "px", P, "sec", round(time.time() - t, 2), flush=True)
    if a.verify: print("VERIFY scenes", len(a.scenes), "views", 12 * len(a.scenes), "bad_views", nbad)
