#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_pair_features_nb.py — 在 11 個單對特徵之外附加 8 個鄰域特徵 → 19 欄。

★ 新檔(2026-10-10)。純 CSV 計算,**不讀 hull、不讀 instances、不碰 GPU**,幾秒跑完。
★ 鄰域欄位呼叫 nb_feats.neighbor_feats()(唯一實作,與 feat_ablation_neighbor.py 共用同一份程式)。

為什麼:RESULT_feat_ablation_neighbor.md 實測 11 → 19 欄的配對 AUC
  0.9752 → 0.9827(+0.0075,cluster bootstrap 按場重抽 2000 次,95% 區間 [+0.0054, +0.0097],不含 0),
  比移除任一既有特徵的影響都大(最大的 span_frac 是 +0.0053)。該消融的母體是【被評估的 26920 對】;
  本檔把同樣的欄位算到【全部 29091 對 / 4669 場】,供正式訓練使用(訓練要含 stkb 的 293 場)。

拿什麼:srp/stage2_instances/pair_feats_pooled.csv(29091 列,11 特徵 + scene/group/gid/y/n_pairs_scene)
做什麼:附加 nb_feats.NB_COLS 這 8 欄,原 11 欄與其他欄位一字不動
一致性檢查(不過就 raise):
  - 輸入/輸出列數相同且為 29091;場數 4669
  - 原 11 欄逐格與輸入相同(字串比對,不經浮點轉換)
  - NaN 只允許出現在 bnd_njump_deg 與 nb_* 四欄
  - 順序不變:由 nb_feats.neighbor_feats() 內部斷言(抽 200 對)
輸出:pair_feats_pooled19.csv ＋ pair_feats_pooled19.meta.json
用法:./build_pair_features_nb.py
"""
import csv
import json
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(HERE))
import nb_feats as NBF

FEATS11 = ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
           "div_min", "div_max", "nvox_min", "nvox_max", "nvox_ratio", "bnd_njump_deg"]
META = ["scene", "group", "gid_x", "gid_y", "y", "n_pairs_scene"]


def main():
    src = HERE / "pair_feats_pooled.csv"
    R = list(csv.DictReader(open(src)))
    if len(R) != 29091:
        raise SystemExit(f"[FAIL] 輸入 {len(R)} 列,期望 29091")
    nsc = len({r["scene"] for r in R})
    if nsc != 4669:
        raise SystemExit(f"[FAIL] 輸入 {nsc} 場,期望 4669")
    print(f"輸入 {len(R)} 對 / {nsc} 場")

    XN, nb = NBF.neighbor_feats(R)
    if XN.shape != (len(R), len(nb)):
        raise SystemExit(f"[FAIL] 鄰域矩陣形狀 {XN.shape}")
    print(f"附加 {len(nb)} 個鄰域欄位:{', '.join(nb)}")

    # 缺值檢查:NaN 只允許在白名單
    nanok = {"bnd_njump_deg"} | NBF.NB_NAN_OK
    for j, c in enumerate(nb):
        bad = int(np.isnan(XN[:, j]).sum())
        if bad and c not in nanok:
            raise SystemExit(f"[FAIL] {c} 有 {bad} 個缺值,但它不在白名單")
    nan_nb = {c: int(np.isnan(XN[:, j]).sum()) for j, c in enumerate(nb)}
    nan11 = {c: sum(1 for r in R if not np.isfinite(NBF.fv(r[c]))) for c in FEATS11}
    for c, v in nan11.items():
        if v and c not in nanok:
            raise SystemExit(f"[FAIL] {c} 有 {v} 個缺值,但它不在白名單")

    out = HERE / "pair_feats_pooled19.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(META + FEATS11 + nb)
        for i, r in enumerate(R):
            w.writerow([r[c] for c in META] + [r[c] for c in FEATS11]
                       + ["" if not np.isfinite(v) else f"{v:.6g}" for v in XN[i]])

    # 斷言:原 11 欄與 META 逐格字串相同
    chk = list(csv.DictReader(open(out)))
    if len(chk) != len(R):
        raise SystemExit(f"[FAIL] 輸出 {len(chk)} 列")
    for i, (a, b) in enumerate(zip(R, chk)):
        for c in META + FEATS11:
            if a[c] != b[c]:
                raise SystemExit(f"[FAIL] 第 {i} 列的 {c} 被改動:{a[c]} → {b[c]}")
    print("✓ 原 11 欄與 META 逐格字串完全相同(未被改動)")

    meta = dict(script="build_pair_features_nb.py",
                when=datetime.now().isoformat(timespec="seconds"),
                src=src.name, n_pairs=len(R), n_scenes=nsc,
                feats11=FEATS11, feats_nb=nb,
                nan_feats11={k: v for k, v in nan11.items() if v},
                nan_nb={k: v for k, v in nan_nb.items() if v},
                note="鄰域欄位由 nb_feats.neighbor_feats() 算;comp_n_vox 為近似值"
                     "(pair CSV 無 gid→voxel 數對應,用各群鄰邊 nvox_max 的最大值代表,會高估)",
                evidence="RESULT_feat_ablation_neighbor.md:26920 對母體上 11→19 欄 "
                         "AUC 0.9752→0.9827(+0.0075,95% CI [+0.0054,+0.0097])")
    (HERE / "pair_feats_pooled19.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[存檔] {out}  {len(R)} 列 × {len(META)+len(FEATS11)+len(nb)} 欄")
    print(f"       缺值:{ {k: v for k, v in {**nan11, **nan_nb}.items() if v} }")


if __name__ == "__main__":
    main()
