#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_pair_features.py — 混合訓練【階段 1】:把 stkb+occb+nb 三組的配對特徵湊成一張表。

★ 新檔(2026-10-10)。不覆蓋任何既有檔案、不產生 instances root、不跑 CLIP/GPU。

為什麼需要這支:現行 gbm_pair_score_heldout.py 只能「訓練吃一個 semcluster root、
  測試吃另一個 root」(build() 的 base_root 參數是整批共用)。混三組時三組的 root 不同
  (stkb/occb/nb 各一個),必須【逐場】解析 root,所以把特徵計算獨立出來先存成檔。
  存成檔的第二個好處:階段 2 的四個加權變體共用同一份特徵,不必各算一次(每場 0.45s)。

拿什麼(全部現成,不重跑任何上游):
  ① 四份配對 CSV(由 diag_nest_signal.py 產;含標籤 same_obj + A 組 5 特徵)
       diag_nest_signal_base_pairs.csv       2171 對 /  293 場  (stkb,GBM 原訓練集)
       diag_nest_signal_heldout_pairs.csv    9933 對 / 1267 場  (stkb,原 held-out)
       diag_nest_signal_occb_pairs.csv       8299 對 / 1539 場
       diag_nest_signal_nb_pairs.csv         8688 對 / 1570 場
     A 組 5 特徵:span_frac nest_or nest_dir cont_med covis
  ② hull occupancy:data/eval/$HULL_ROOT_NAME/<場>/hull.npz 的 occupancy
     (srp_hull_mv2_v12_am1 一個 root 就含 stkb 1562 + occb 1640 + nb 1696 = 4898 場,已查證)
  ③ 語意分群 labels:data/eval/<逐場解析的 root>/<場>/instances.npz 的 labels
     stkb* → $BASE_STKB   occb* → $BASE_OCCB   nb* → $BASE_NB
  由 ②③ 經 diag_pair_learnability.scene_feats() 算 B 組 6 特徵:
     div_min div_max nvox_min nvox_max nvox_ratio bnd_njump_deg

★ 沒有新特徵。11 個特徵與 gbm_pair_score_heldout.py 的 FEATS_B 一字不差,
  只是母體從 stkb 293 場擴成三組 4669 場。

一致性檢查(不過就 raise,不 continue 不靜默跳過):
  - 每一對都要拿到全部 11 個特徵
  - ★ NaN 只允許出現在 bnd_njump_deg(見下),其餘 10 個特徵有 NaN/inf 一律 raise
  - base 與 heldout 兩批 stkb 場景不可重疊(heldout 的定義)
  - 四批之間場景不可重疊;組別只能由場景名前綴決定
  - 輸出列數 == 四份 CSV 列數之和
★ bnd_njump_deg 的 NaN 是【既有設計的缺值】,不是 bug:
  diag_pair_learnability.scene_feats() 在「交界 voxel 不足 5 個」或「梯度退化(有效梯度 < 3 個)」
  時回 np.nan(該檔 :80-89)。現行 gbm_pair_score_heldout.py:86-88 的做法是
  【用訓練集的中位數填補,不可用測試集統計(那是洩漏)】。本檔【不填補】、原樣存 NaN,
  把填補留給階段 2 逐 fold 做(填補統計必須只來自該 fold 的訓練列)。
  實測 A 組 5 特徵在四份來源 CSV 皆無缺值(grep nan/空欄 = 0 列)。

輸出:pair_feats_pooled.csv
  欄位 scene,group,gid_x,gid_y,y,n_pairs_scene,<11 個特徵>
  n_pairs_scene = 該場在本表的對數(供階段 2 的 V2/V3 算 sample_weight=1/對數,不必重算)
  provenance:同時寫 pair_feats_pooled.meta.json(來源檔+筆數+root+特徵清單+時間)
用法:./build_pair_features.py [--out pair_feats_pooled.csv]
env :HULL_ROOT_NAME(預設 srp_hull_mv2_v12_am1)
     BASE_STKB / BASE_OCCB / BASE_NB(預設 srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb})
"""
import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(HERE))
import diag_pair_learnability as DL          # 用它的 scene_feats,不重寫

FEATS_A = ["span_frac", "nest_or", "nest_dir", "cont_med", "covis"]
FEATS_B = ["div_min", "div_max", "nvox_min", "nvox_max", "nvox_ratio", "bnd_njump_deg"]
FEATS = FEATS_A + FEATS_B                     # 與 gbm_pair_score_heldout.FEATS_B 同序

SRC = [("diag_nest_signal_base_pairs.csv", "stkb"),
       ("diag_nest_signal_heldout_pairs.csv", "stkb"),
       ("diag_nest_signal_occb_pairs.csv", "occb"),
       ("diag_nest_signal_nb_pairs.csv", "nb")]

BASE_ROOT = {"stkb": os.environ.get("BASE_STKB", "srp_hull_semcluster_reNNfpSd_am1_stkb"),
             "occb": os.environ.get("BASE_OCCB", "srp_hull_semcluster_reNNfpSd_am1_occb"),
             "nb":   os.environ.get("BASE_NB",   "srp_hull_semcluster_reNNfpSd_am1_nb")}


def group_of(scene):
    for g in ("stkb", "occb", "nb"):
        if scene.startswith(g):
            return g
    raise ValueError(f"場景名前綴無法判定組別:{scene}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="pair_feats_pooled.csv")
    a = ap.parse_args()

    # ---- 讀四份 CSV,順便檢查組別與場景不重疊 ----
    allrows, seen, per_src = [], {}, []
    for fn, gexp in SRC:
        R = list(csv.DictReader(open(HERE / fn)))
        if not R:
            raise SystemExit(f"[FAIL] {fn} 空檔")
        sc = sorted({r["scene"] for r in R})
        for s in sc:
            if group_of(s) != gexp:
                raise SystemExit(f"[FAIL] {fn} 的 {s} 前綴不是 {gexp}")
            if s in seen:
                raise SystemExit(f"[FAIL] 場景 {s} 同時出現在 {seen[s]} 與 {fn}"
                                 f"(base/heldout 必須互斥)")
            seen[s] = fn
        per_src.append((fn, gexp, len(R), len(sc)))
        for r in R:
            r["_src"] = fn; r["_grp"] = gexp
        allrows += R
        print(f"  [{fn}] {len(R)} 對 / {len(sc)} 場 ({gexp})", flush=True)

    bys = defaultdict(list)
    for r in allrows:
        bys[r["scene"]].append((int(r["gid_x"]), int(r["gid_y"])))
    npair = {s: len(v) for s, v in bys.items()}
    print(f"\n合計 {len(allrows)} 對 / {len(bys)} 場;開始算 B 組 3D 特徵 ...", flush=True)

    # ---- 逐場算 B 組特徵(root 按前綴解析)----
    t0 = time.time()
    F = {}
    for i, sc in enumerate(sorted(bys)):
        F[sc] = DL.scene_feats(sc, bys[sc], base_root=BASE_ROOT[group_of(sc)])
        if (i + 1) % 250 == 0:
            el = time.time() - t0
            print(f"      {i+1}/{len(bys)}  已用 {el/60:.1f} 分,"
                  f"推估總計 {el/(i+1)*len(bys)/60:.1f} 分", flush=True)

    # ---- 寫出 ----
    out = HERE / a.out
    nrow = 0
    nan_nj = defaultdict(int)          # bnd_njump_deg 的缺值數(逐組)
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "group", "gid_x", "gid_y", "y", "n_pairs_scene"] + FEATS)
        for r in allrows:
            sc = r["scene"]; k = (int(r["gid_x"]), int(r["gid_y"]))
            if k not in F[sc]:
                raise SystemExit(f"[FAIL] {sc} 的配對 {k} 沒有 B 組特徵")
            d = F[sc][k]
            vals = [float(r[c]) for c in FEATS_A] + [float(d[c]) for c in FEATS_B]
            # NaN 只允許在 bnd_njump_deg(既有設計的缺值);其餘 10 個有缺值就是 bug
            for c, v in zip(FEATS, vals):
                if not np.isfinite(v) and c != "bnd_njump_deg":
                    raise SystemExit(f"[FAIL] {sc} {k} 的 {c} = {v}(只有 bnd_njump_deg "
                                     f"可以缺值):{dict(zip(FEATS, vals))}")
            if not np.isfinite(vals[FEATS.index("bnd_njump_deg")]):
                nan_nj[r["_grp"]] += 1
            w.writerow([sc, r["_grp"], k[0], k[1], int(r["same_obj"]), npair[sc]]
                       + ["" if not np.isfinite(v) else f"{v:.6g}" for v in vals])
            nrow += 1
    if nrow != len(allrows):
        raise SystemExit(f"[FAIL] 寫出 {nrow} 列,期望 {len(allrows)}")

    meta = dict(script="build_pair_features.py", when=datetime.now().isoformat(timespec="seconds"),
                hull_root=DL.HULL, base_root=BASE_ROOT, feats=FEATS,
                sources=[dict(file=f, group=g, pairs=p, scenes=s) for f, g, p, s in per_src],
                n_pairs=nrow, n_scenes=len(bys),
                n_pos=sum(1 for r in allrows if int(r["same_obj"]) == 1),
                n_neg=sum(1 for r in allrows if int(r["same_obj"]) == 0),
                nan_bnd_njump_deg=dict(nan_nj),
                nan_note="bnd_njump_deg 的缺值為既有設計(交界<5 voxel 或梯度退化);"
                         "本檔原樣存空欄,填補由階段 2 逐 fold 以訓練列中位數進行",
                secs=round(time.time() - t0, 1))
    (HERE / (a.out.rsplit(".", 1)[0] + ".meta.json")).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n[存檔] {out}  {nrow} 列 / {len(bys)} 場  "
          f"正 {meta['n_pos']} 負 {meta['n_neg']}(負佔 {meta['n_neg']/nrow:.3%})")
    print(f"       耗時 {meta['secs']/60:.1f} 分   hull={DL.HULL}")
    for g in ("stkb", "occb", "nb"):
        n = sum(1 for r in allrows if r["_grp"] == g)
        s = len({r["scene"] for r in allrows if r["_grp"] == g})
        y1 = sum(1 for r in allrows if r["_grp"] == g and int(r["same_obj"]) == 1)
        print(f"       {g}: {n} 對 / {s} 場  正 {y1} 負 {n-y1}(負佔 {(n-y1)/n:.3%})"
              f"  bnd_njump_deg 缺值 {nan_nj[g]} 對({nan_nj[g]/n:.3%})")


if __name__ == "__main__":
    main()
