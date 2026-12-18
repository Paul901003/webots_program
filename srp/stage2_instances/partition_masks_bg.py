#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""partition_masks_bg.py — 每視角把 SAM 遮罩切成互不重疊的新遮罩(區域),並對每個區域算 CLIP 特徵。

★ 新檔(2026-12-17,使用者定第 2 步)。不改任何舊檔、不覆蓋任何既有產物。

規則(無任何數字門檻、不依大小刪任何區域):
  1. 每張原始遮罩 data/eval/mobilesamv2_fast/<sc>/<view>/masks/mask_*.png(>127)∩ changed;交完為空的丟掉。
     changed = 該視角 RGB 與空場景同視角 RGB 三通道最大差 > 0(同 srp/stage1_hull/run_scene_bgonly.py;相機位姿不同 → raise)。
  2. 像素依「被哪幾張遮罩蓋住」的組合分區;組合完全相同 = 同一區域(不相連也算同一個)。
  3. 區域邊界(4 鄰居,與鄰居區域編號不同,兩側都算)及畫面最外圈設為 0,不屬於任何區域。
  4. 每個區域(剩下的像素)算 CLIP:mask_clip_cluster.clip_feats(rgb, segs, "mean")
     = 外框裁切、框內遮罩外填 CLIP 平均色、補正方形、resize 224、open_clip ViT-B-32 openai、L2 正規化。
     不相連區域的外框涵蓋所有塊。去偏(扣 F_BG)不在這裡做,照舊由分群時做;存的是未去偏特徵。
     1 px 等極小區域照算(使用者 12-17 選 A:照算,分群後再用 GT 量)。
依據:20 場(stkb3 前 10 + stkb6 前 10,240 視角)統計 —— 新遮罩 3,050 張、12,023,733 px;邊界排除 7.51%;
     純度上限錯誤像素 1.07%;不相連次要塊 98.9% 像素與主體同 GT 物體(對話 2026-12-17,AUDIT_pipeline_intent_vs_code_20261217.md)。

輸出 data/eval/mv2bg_partition/<sc>/<view>/:
  regions.png   uint16,0 = 不屬於任何區域,k = 區域 k
  regions.json  {"masks": [保留的原始遮罩檔名(依檔名排序)], "regions": [{"id": k, "covering": [檔名...], "area": px}, ...]}
  clip_feats.npy N×512 float32,第 i 列 = 區域 i+1
根目錄 build_meta.json(provenance)。輸出已存在 → raise(不覆蓋)。
用法: partition_masks_bg.py <scene> [<scene> ...]
"""
import argparse, json, os, sys, time, datetime as _dt
from pathlib import Path
import numpy as np, cv2

REPO = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(REPO / "srp" / "io"), str(REPO / "srp" / "stage2_instances")]
import viewpoints as VP            # noqa: E402
import mask_clip_cluster as MC     # noqa: E402

SAM = REPO / "data/eval/mobilesamv2_fast"
CAP = REPO / "data/captures_fast"
EMPTY = Path(os.environ.get("EMPTY_SCENE_DIR", str(REPO / "data/captures_fast/multi_empty/empty_scene0001")))
OUT = REPO / "data/eval/mv2bg_partition"
VIEWS = sorted(VP.selected_view_names(12))


def changed_mask(sc, vn):
    g = sc.split("_")[0]; sdir = CAP / f"multi_{g}" / sc
    pose = sdir / f"{vn}_pose.json"
    if not pose.is_file(): raise FileNotFoundError(pose)
    if json.load(open(EMPTY / f"{vn}_pose.json"))["camera"] != json.load(open(pose))["camera"]:
        raise ValueError(f"空場景位姿與 {sc}/{vn} 不同")
    im = cv2.imread(str(sdir / f"{vn}.png")); em = cv2.imread(str(EMPTY / f"{vn}.png"))
    if im is None or em is None or im.shape != em.shape: raise ValueError(f"讀圖失敗 {sc}/{vn}")
    return im, np.abs(im.astype(np.int16) - em.astype(np.int16)).max(2) > 0


def partition(ms):
    """ms: list of bool HxW(已 ∩ changed、非空)。回 (lab2 uint16, covering list per region id 1..K)。"""
    A = np.stack(ms); cov = A.any(0)
    keys = np.packbits(A, axis=0)[:, cov].T
    uk, inv = np.unique(keys, axis=0, return_inverse=True)
    lab = np.zeros(cov.shape, np.int64); lab[cov] = inv.ravel() + 1
    b = np.zeros(lab.shape, bool)
    b[:-1] |= lab[:-1] != lab[1:]; b[1:] |= lab[1:] != lab[:-1]
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]; b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[0, :] = b[-1, :] = True; b[:, 0] = b[:, -1] = True
    lab2 = np.where(b & cov, 0, lab)
    # 重新編號:只留還有像素的區域,1..K 連號
    ids = np.unique(lab2[lab2 > 0])
    remap = np.zeros(lab.max() + 1, np.int64); remap[ids] = np.arange(1, len(ids) + 1)
    out = remap[lab2]
    if out.max() > 65535: raise ValueError("區域數超過 uint16")
    covering = [np.nonzero(np.unpackbits(uk[i - 1])[:len(ms)])[0].tolist() for i in ids]
    return out.astype(np.uint16), covering


def run_view(sc, vn):
    od = OUT / sc / vn
    if od.exists(): raise FileExistsError(od)
    im, ch = changed_mask(sc, vn)
    rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    ms, names = [], []
    for p in sorted((SAM / sc / vn / "masks").glob("mask_*.png")):
        m = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if m is None: raise ValueError(f"讀不到 {p}")
        m = (m > 127) & ch
        if m.any(): ms.append(m); names.append(p.name)
    od.mkdir(parents=True)
    if not ms:
        lab = np.zeros(ch.shape, np.uint16); covering = []
    else:
        lab, covering = partition(ms)
    K = int(lab.max())
    area = np.bincount(lab.ravel(), minlength=K + 1)[1:]
    feats = np.zeros((K, 512), np.float32)
    if K:
        f = MC.clip_feats(rgb, [lab == k for k in range(1, K + 1)], "mean")
        if any(x is None for x in f): raise RuntimeError(f"{sc}/{vn} 有區域算不出 CLIP")
        feats = np.stack(f).astype(np.float32)
        if np.isnan(feats).any(): raise RuntimeError(f"{sc}/{vn} CLIP 有 NaN")
    cv2.imwrite(str(od / "regions.png"), lab)
    back = cv2.imread(str(od / "regions.png"), cv2.IMREAD_UNCHANGED)
    if back is None or back.dtype != np.uint16 or not np.array_equal(back, lab): raise RuntimeError(f"{sc}/{vn} regions.png 讀回不一致")
    json.dump({"masks": names, "regions": [{"id": k + 1, "covering": [names[i] for i in covering[k]], "area": int(area[k])}
                                            for k in range(K)]}, open(od / "regions.json", "w"), ensure_ascii=False)
    np.save(od / "clip_feats.npy", feats)
    return K, int(area.sum())


def write_meta():
    f = OUT / "build_meta.json"
    if f.exists(): return
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump({"script": "srp/stage2_instances/partition_masks_bg.py", "created": _dt.datetime.now().isoformat(timespec="seconds"),
               "sam_root": str(SAM.relative_to(REPO)), "captures_root": str(CAP.relative_to(REPO)),
               "empty_scene": str(EMPTY.relative_to(REPO)), "views": VIEWS,
               "rule": "原始遮罩∩(與空場景RGB差>0);遮罩組合相同=同區域(不相連也同);區域邊界(4鄰居兩側)+畫面外圈=0;無門檻",
               "clip": "mask_clip_cluster.clip_feats bg_mode=mean;open_clip ViT-B-32 openai;L2 正規化;未去偏"},
              open(f, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="+"); a = ap.parse_args()
    write_meta()
    for sc in a.scenes:
        t = time.time(); K = P = 0
        for vn in VIEWS:
            k, p = run_view(sc, vn); K += k; P += p
        print(sc, "regions", K, "px", P, "sec", round(time.time() - t, 2), flush=True)
