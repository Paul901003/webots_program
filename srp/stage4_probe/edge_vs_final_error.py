#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""edge_vs_final_error.py — 邊層級錯誤 vs 最終分群錯誤的對帳(純 CSV,不產生任何 root)。

★ 新檔(2026-10-10)。唯讀、不碰 hull/instances、不跑 GPU。

問兩件事:
  ① 多少比例的「GBM 判錯的邊」最終真的造成分群錯?
  ② 每個「被污染的群」裡有幾條判錯的邊?

為什麼不是 100%:
  - **誤併邊(FP:prob>門檻 但 same_obj=0)** 一定讓該 component 含兩個物體 → 最終群必錯。
    但多條 FP 邊可能污染【同一個】component → 錯邊數 > 錯群數。
  - **漏併邊(FN:prob<=門檻 但 same_obj=1)** 不一定造成錯:兩端可能**經其他邊**
    仍落在同一個 component(傳遞性「救回」)→ 邊判錯但最終群是對的。

拿什麼:srp/stage2_instances/pair_score_gbm_pooled.csv
  欄位 scene,group,gid_x,gid_y,same_obj,prob_V0
  場景限制在【被評估的 4604 場】:scenes_stkb_heldout1268.txt + scenes_occb.txt + scenes_nb.txt
  (排除 stkb 的 293 場訓練集,與 C1 的評估母體一致)

做什麼(逐場):
  accepted = {邊 | prob > PROB_THR};在 accepted 上做 union-find
  ★ θ=1.01 時 merge_gbm_guard 的完整度守衛恆不觸發(div<=1 < 1.01 → 沒有群算「完整」),
    所以等價於【純 union-find】,與 C1 建 root 的行為相同,且與邊的處理順序無關。
  FP 邊 = accepted 且 same_obj==0          → 必造成錯群
  FN 邊 = 未 accepted 且 same_obj==1        → comp(x)==comp(y) 則被救回,否則留下過切
  污染群 = 含 >=1 條 FP 邊的 component

分母(明列):
  「錯邊中造成錯群的比例」分母 = FP + FN(該門檻下所有判錯的邊)
  「每個污染群幾條 FP 邊」分母 = 污染群數
  ⚠ CSV 只含【有候選邊】的群。完全孤立的群(無任何 3D 連通相鄰對)不在 CSV,
    不影響上面兩個比例的分子分母(它們沒有邊)。

一致性檢查(不過就 raise):
  - union-find 後每個 gid 恰好屬於 1 個 component
  - FP/FN 計數與直接用 (prob, same_obj) 算的混淆矩陣相同
用法:./edge_vs_final_error.py [--thr 0.5 0.7 ...]
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
H2 = REPO / "srp" / "stage2_instances"
LISTS = ["srp/nk_lowel/scenes_stkb_heldout1268.txt",
         "srp/nk_lowel/scenes_occb.txt", "srp/nk_lowel/scenes_nb.txt"]


def uf(gids, edges):
    par = {g: g for g in gids}

    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    return {g: find(g) for g in gids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thr", type=float, nargs="+",
                    default=[0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--src", default="pair_score_gbm_pooled.csv")
    a = ap.parse_args()

    keep = set()
    for f in LISTS:
        keep |= {l.strip() for l in open(REPO / f) if l.strip()}
    R = [r for r in csv.DictReader(open(H2 / a.src)) if r["scene"] in keep]
    if not R:
        raise SystemExit("[FAIL] 0 列")
    bys = defaultdict(list)
    for r in R:
        bys[r["scene"]].append((int(r["gid_x"]), int(r["gid_y"]),
                                int(r["same_obj"]), float(r["prob_V0"])))
    print(f"母體:{len(R)} 對 / {len(bys)} 場(被評估的 4604 場中有候選邊的部分)")
    print(f"      正類「該併」{sum(1 for r in R if r['same_obj']=='1')}  "
          f"負類「不該併」{sum(1 for r in R if r['same_obj']=='0')}\n")

    print("## ① 錯邊中,有多少真的造成最終分群錯\n")
    print("| 門檻 | 誤併邊 FP | 漏併邊 FN | 錯邊合計 | FN 被傳遞性救回 | FN 未救回 | "
          "造成錯群的錯邊 | **佔錯邊比例** |")
    print("|---|---|---|---|---|---|---|---|")
    STATS = {}
    for t in a.thr:
        FP = FN = FNres = 0
        fp_per_comp = []
        for sc, es in bys.items():
            gids = sorted({x[0] for x in es} | {x[1] for x in es})
            acc = [(x, y) for x, y, _s, p in es if p > t]
            comp = uf(gids, acc)
            if len({g for g in gids if g not in comp}) != 0:
                raise SystemExit(f"[FAIL] {sc}: 有 gid 沒分到 component")
            fpc = defaultdict(int)
            for x, y, s, p in es:
                if p > t and s == 0:
                    FP += 1; fpc[comp[x]] += 1
                elif p <= t and s == 1:
                    FN += 1
                    if comp[x] == comp[y]:
                        FNres += 1
            fp_per_comp += list(fpc.values())
        # 斷言:與直接混淆矩陣一致
        p_ = np.array([x[3] for es in bys.values() for x in es])
        y_ = np.array([x[2] for es in bys.values() for x in es])
        if FP != int(((p_ > t) & (y_ == 0)).sum()) or FN != int(((p_ <= t) & (y_ == 1)).sum()):
            raise SystemExit("[FAIL] FP/FN 與混淆矩陣不符")
        bad = FP + (FN - FNres)
        STATS[t] = (FP, FN, FNres, fp_per_comp)
        print(f"| {t:.1f} | {FP} | {FN} | {FP+FN} | {FNres} | {FN-FNres} | {bad} | "
              f"**{100*bad/(FP+FN):.1f}%** |")

    print("\n## ② 每個「被污染的群」裡有幾條誤併邊\n")
    print("| 門檻 | 誤併邊 FP | 被污染的群數 | **FP/污染群** | 1 條 | 2 條 | 3 條 | 4 條 | ≥5 條 | 最多 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for t in a.thr:
        FP, FN, FNres, fpc = STATS[t]
        c = np.array(fpc)
        if c.sum() != FP:
            raise SystemExit(f"[FAIL] 門檻 {t}: 逐群 FP 加總 {c.sum()} != FP {FP}")
        h = [int((c == k).sum()) for k in (1, 2, 3, 4)] + [int((c >= 5).sum())]
        print(f"| {t:.1f} | {FP} | {len(c)} | **{FP/len(c):.2f}** | "
              + " | ".join(str(v) for v in h) + f" | {int(c.max())} |")


if __name__ == "__main__":
    main()
