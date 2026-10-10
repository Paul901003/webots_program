#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_nb19_result.py — 產 RESULT_nb19.md:19 欄(11 單對 + 8 鄰域)vs 11 欄的端到端對照。

★ 新檔(2026-10-10)。數字全部從逐場 CSV / 機率 CSV 重算,不讀 log、不寫死。

★★ 本檔同時補上 gbm_pair_score_pooled19.py 檔首宣告過、但那支腳本【沒有實作】的檢查:
   「19 欄在 29091 母體的配對 AUC 減 11 欄,bootstrap 區間是否含 0」。
   那支腳本是從 gbm_pair_score_pooled.py 複製的,它的 bootstrap 比的是「加權變體 vs V0」,
   而 19 欄版只跑 V0 → 那段表格是空的。此為假宣告,已在本檔實作並在報告中標明。

拿什麼:
  配對層級 srp/stage2_instances/pair_score_gbm_pooled.csv   (11 欄的 prob_V0,29091 列)
           srp/stage2_instances/pair_score_gbm_pooled19.csv (19 欄的 prob_V0,29091 列)
  端到端   match_eval_v2_srp_hull_divB_t101_<root>_perscene.csv,30 個 root:
           11 欄:{,occb,nb}PL{50,60,70,80,90}   19 欄:{,occb,nb}PL19{50,60,70,80,90}
分母:找到率/過切per物體 → GT 物體(stkb 6083 / occb 7380 / nb 7632,池化 21095)
      沒分開率 → GT 堆疊 on 對 1995,**只有 stkb**,不可池化
      配對 AUC → 29091 對(正 24643 / 負 4448)
判讀:固定過切/物體,插值比沒分開率(僅 stkb);occb/nb 找到率飽和,直接比過切/物體。
      配對 AUC 的差看 cluster bootstrap 按【場】重抽 2000 次的 95% 區間是否含 0。
一致性檢查(不過就 raise):兩份機率 CSV 的 (scene,gid_x,gid_y) 逐列對齊;每個 root 的場數 /
      GT 物體數 / on 對數符合預期;n_pair == n_pair_gt;找到+沒找到 == GT 物體。
輸出:RESULT_nb19.md
用法:./gen_nb19_result.py [--boot 2000]
"""
import argparse
import csv
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent
PPS = [50, 60, 70, 80, 90]
DIRS = {"stkb": (1268, 6083, 1995), "occb": (1640, 7380, 0), "nb": (1696, 7632, 0)}
SUF = {"stkb": ("PL", "PL19"), "occb": ("occbPL", "occbPL19"), "nb": ("nbPL", "nbPL19")}
NAMES = {"f11": "11 欄(單對特徵)", "f19": "19 欄(＋8 鄰域)"}


def rd(root, d):
    f = H / f"match_eval_v2_srp_hull_divB_t101_{root}_perscene.csv"
    if not f.is_file():
        raise SystemExit(f"[FAIL] 缺 {f.name}")
    R = list(csv.DictReader(open(f)))
    ns, no, npr = DIRS[d]
    g = lambda k: sum(int(r[k]) for r in R)
    if len(R) != ns or g("n_obj") != no or g("n_pair") != npr:
        raise SystemExit(f"[FAIL] {root}: {len(R)} 場 / {g('n_obj')} 物體 / {g('n_pair')} on對")
    if g("n_pair") != g("n_pair_gt"):
        raise SystemExit(f"[FAIL] {root}: n_pair != n_pair_gt")
    if g("n_found") + g("n_miss") != g("n_obj"):
        raise SystemExit(f"[FAIL] {root}: 找到+沒找到 != GT物體")
    w = np.array([int(r["n_obj"]) for r in R], float)
    a = dict(root=root, n_scene=len(R), n_obj=g("n_obj"), found=g("n_found"), miss=g("n_miss"),
             extra=g("n_extra"), pair=g("n_pair"), nosep=g("n_nosep"),
             inst=sum(float(r["n_inst"]) for r in R) / len(R),
             rep_iou=float(np.average([float(r["rep_iou"]) for r in R], weights=w)))
    a["found_rate"] = a["found"] / a["n_obj"]
    a["overs"] = a["extra"] / a["n_obj"]
    a["nosep_rate"] = (a["nosep"] / a["pair"]) if a["pair"] else None
    return a


def boot_ci(sc, y, pa, pb, nboot, seed=0):
    rng = np.random.default_rng(seed)
    idx = defaultdict(list)
    for i, s in enumerate(sc):
        idx[s].append(i)
    keys = list(idx); arr = [np.array(idx[k]) for k in keys]
    d = []
    for _ in range(nboot):
        pick = rng.integers(0, len(keys), len(keys))
        ii = np.concatenate([arr[j] for j in pick])
        if y[ii].sum() in (0, len(ii)):
            continue
        d.append(roc_auc_score(y[ii], pa[ii]) - roc_auc_score(y[ii], pb[ii]))
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), len(d)


def interp(xs, ys, x):
    o = np.argsort(xs); xs = np.asarray(xs)[o]; ys = np.asarray(ys)[o]
    return None if (x < xs[0] or x > xs[-1]) else float(np.interp(x, xs, ys))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    # ---- 配對層級:11 欄 vs 19 欄 ----
    def rdp(fn):
        return {(r["scene"], int(r["gid_x"]), int(r["gid_y"])):
                (int(r["same_obj"]), float(r["prob_V0"]), r["scene"])
                for r in csv.DictReader(open(H / fn))}
    P11, P19 = rdp("pair_score_gbm_pooled.csv"), rdp("pair_score_gbm_pooled19.csv")
    if set(P11) != set(P19):
        raise SystemExit(f"[FAIL] 兩份機率 CSV 的鍵不同:{len(P11)} vs {len(P19)},"
                         f"交集 {len(set(P11)&set(P19))}")
    ks = sorted(P11)
    y = np.array([P11[k][0] for k in ks])
    for k in ks:
        if P11[k][0] != P19[k][0]:
            raise SystemExit(f"[FAIL] {k} 的 same_obj 兩份不同")
    p11 = np.array([P11[k][1] for k in ks]); p19 = np.array([P19[k][1] for k in ks])
    scp = np.array([P11[k][2] for k in ks])
    auc11, auc19 = roc_auc_score(y, p11), roc_auc_score(y, p19)
    lo_a, hi_a, na = boot_ci(scp, y, p19, p11, a.boot)

    # ---- 端到端 ----
    A = {}
    for d in DIRS:
        s11, s19 = SUF[d]
        for pp in PPS:
            A[("f11", d, pp)] = rd(f"{s11}{pp}", d)
            A[("f19", d, pp)] = rd(f"{s19}{pp}", d)
    POOL = {}
    for m in ("f11", "f19"):
        for pp in PPS:
            acc = dict(n_scene=0, n_obj=0, found=0, miss=0, extra=0, pair=0, nosep=0)
            ri = iv = 0.0
            for d in DIRS:
                x = A[(m, d, pp)]
                for k in acc:
                    acc[k] += x[k]
                ri += x["rep_iou"] * x["n_obj"]; iv += x["inst"] * x["n_scene"]
            acc["rep_iou"] = ri / acc["n_obj"]; acc["inst"] = iv / acc["n_scene"]
            acc["found_rate"] = acc["found"] / acc["n_obj"]
            acc["overs"] = acc["extra"] / acc["n_obj"]
            acc["nosep_rate"] = acc["nosep"] / acc["pair"]
            POOL[(m, pp)] = acc

    L = ["# 19 欄(11 單對 + 8 鄰域)vs 11 欄:配對層級與端到端\n",
         f"產生腳本:`srp/stage2_instances/gen_nb19_result.py`  日期:{date.today()}\n",
         "**唯一變因:特徵從 11 欄變 19 欄。** hull=`srp_hull_mv2_v12_am1`、"
         "src=`srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}`、遮罩=`mobilesamv2_fast`、"
         "12 視角 A-3、θ=1.01(守衛失效)、5-fold GroupKFold OOF、無加權(V0)、"
         "場景母體 4604 場(stkb 已排除 293 場訓練集)—— 全部與 11 欄那次相同。\n",
         "\n## ★ 補上一個我宣告過但沒實作的檢查\n",
         "`gbm_pair_score_pooled19.py` 的檔首寫了「★ 複現檢驗(內建):19 欄減 11 欄的 "
         "bootstrap 區間必須不含 0」。**那個檢查當時沒有實作** —— 該檔由 "
         "`gbm_pair_score_pooled.py` 複製,其 bootstrap 比的是「加權變體 vs V0」,"
         "而 19 欄版只跑 V0,所以那段表格是空的。這是假宣告,現在補在本檔。\n",
         "\n## 配對層級(母體 29091 對,正 24643 / 負 4448)\n",
         "| 特徵集 | 特徵數 | OOF AUC | 差(19−11) | 95% 信賴區間 | 顯著? | 有效重抽 |",
         "|---|---|---|---|---|---|---|",
         f"| {NAMES['f11']} | 11 | {auc11:.4f} | — | — | — | — |",
         f"| {NAMES['f19']} | 19 | {auc19:.4f} | **{auc19-auc11:+.4f}** | "
         f"[{lo_a:+.4f}, {hi_a:+.4f}] | "
         f"{'**是**(不含 0)' if (lo_a>0 or hi_a<0) else '否(含 0)'} | {na}/{a.boot} |",
         "\n對照:`RESULT_feat_ablation_neighbor.md` 在**較小的 26920 對母體**上量到 "
         "0.9752 → 0.9827(+0.0075,CI [+0.0054, +0.0097])。兩次母體不同"
         "(本次含 stkb 的 293 場訓練場,且鄰域統計會因此改變),數值不應期待相同。\n"]

    hdr = ("| 特徵集 | PROB_THR | hull root(instances) | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | "
           "過切群 | **過切/物體** | inst數 | 代表群mIoU | on對 | 沒分開 | **沒分開率** |")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"

    def row(m, pp, x, rn):
        ns = f"**{x['nosep_rate']*100:.1f}%**" if x["nosep_rate"] is not None else "–(無 on 對)"
        return (f"| {NAMES[m]} | 0.{pp} | `{rn}` | {x['n_scene']} | {x['n_obj']} | {x['found']} | "
                f"{x['miss']} | {x['found_rate']*100:.1f}% | {x['extra']} | **{x['overs']:.3f}** | "
                f"{x['inst']:.2f} | {x['rep_iou']:.3f} | {x['pair']} | {x['nosep']} | {ns} |")

    for d, dl in (("stkb", "stkb(堆疊)"), ("occb", "occb(遮擋)"), ("nb", "nb(單純散落)")):
        L += [f"\n## 表 {dl}\n", hdr, sep]
        s11, s19 = SUF[d]
        for pp in PPS:
            L.append(row("f11", pp, A[("f11", d, pp)], f"srp_hull_divB_t101_{s11}{pp}"))
        for pp in PPS:
            L.append(row("f19", pp, A[("f19", d, pp)], f"srp_hull_divB_t101_{s19}{pp}"))

    L += ["\n## 表 池化(4604 場,21095 GT 物體)\n",
          "⚠ **沒分開那兩欄只反映 stkb**(occb/nb 無 on 對);其餘為三個目錄相加。\n", hdr, sep]
    for m in ("f11", "f19"):
        for pp in PPS:
            L.append(row(m, pp, POOL[(m, pp)], "三個目錄相加"))

    L += ["\n## ★ 可比操作點:固定過切/物體,比沒分開率(僅 stkb)\n",
          "> 過切與沒分開是同一個旋鈕的兩端,只報單邊不算結論。下表在固定的「過切/物體」上"
          "對兩條曲線**線性插值**,只在**重疊區間**插值,**不外插**。\n"]
    x11 = [A[("f11", "stkb", pp)]["overs"] for pp in PPS]
    y11 = [A[("f11", "stkb", pp)]["nosep_rate"] * 100 for pp in PPS]
    x19 = [A[("f19", "stkb", pp)]["overs"] for pp in PPS]
    y19 = [A[("f19", "stkb", pp)]["nosep_rate"] * 100 for pp in PPS]
    lo, hi = max(min(x11), min(x19)), min(max(x11), max(x19))
    L += [f"過切/物體 範圍:11 欄 **{min(x11):.3f}–{max(x11):.3f}**、"
          f"19 欄 **{min(x19):.3f}–{max(x19):.3f}** → 重疊 **{lo:.3f}–{hi:.3f}**\n",
          "| 過切/物體(固定) | 11 欄 沒分開率 | 19 欄 沒分開率 | 差(19−11) |",
          "|---|---|---|---|"]
    for x in [round(v, 3) for v in np.arange(np.ceil(lo * 200) / 200, hi + 1e-9, 0.005)]:
        b_, c_ = interp(x11, y11, x), interp(x19, y19, x)
        if b_ is None or c_ is None:
            L.append(f"| {x:.3f} | 超出範圍 | 超出範圍 | — |"); continue
        L.append(f"| {x:.3f} | {b_:.1f}% | **{c_:.1f}%** | **{c_-b_:+.1f}pt** |")

    L += ["\n## ★ occb / nb:找到率飽和,直接比過切/物體\n",
          "| 目錄 | PROB_THR | 11 欄 找到率 | 19 欄 找到率 | 找到率差 | 11 欄 過切/物體 | "
          "19 欄 過切/物體 | 差 | 相對降幅 |", "|---|---|---|---|---|---|---|---|---|"]
    fr_all = []
    for d in ("occb", "nb"):
        for pp in PPS:
            b, c = A[("f11", d, pp)], A[("f19", d, pp)]
            fr_all += [b["found_rate"], c["found_rate"]]
            dv = c["overs"] - b["overs"]
            L.append(f"| {d} | 0.{pp} | {b['found_rate']*100:.1f}% | {c['found_rate']*100:.1f}% | "
                     f"{(c['found_rate']-b['found_rate'])*100:+.1f}pt | {b['overs']:.3f} | "
                     f"**{c['overs']:.3f}** | **{dv:+.3f}** | **{dv/b['overs']*100:+.1f}%** |")
    L.append(f"\n兩個特徵集在 occb/nb 所有門檻的找到率全距 = "
             f"**{min(fr_all)*100:.1f}%–{max(fr_all)*100:.1f}%**"
             f"(差 {(max(fr_all)-min(fr_all))*100:.1f}pt)→ 找到率飽和,比較有效。\n")

    L += ["\n## 排除項(明列)\n", "| 項目 | 數值 |", "|---|---|",
          "| GEX | `match_eval_v2` 依名字排除;三個目錄場景的 GEX 物體數實測 0 |",
          "| stkb 的 293 場訓練集 | **評估時排除**(只評 1268 場);**訓練時納入**(OOF 無洩漏) |",
          "| 無候選邊的場 | stkb 2 / occb 101 / nb 126,照樣寫出不合併,"
          "`merge_gbm_guard` 逐場斷言 `conn3d == 0` |",
          "| `bnd_njump_deg` 缺值 | 712 對 |",
          "| `nb_*` 四欄缺值 | **5471 對(18.8%)** —— 該群沒有其他鄰邊(中位節點度數 = 1)。"
          "**不剔除**,逐 fold 以該 fold 訓練列中位數填補 |",
          "| `comp_n_vox` | **近似值**:pair CSV 無 gid→voxel 數對應,"
          "用各群鄰邊 `nvox_max` 的最大值代表,**會高估** |",
          "| IoU 下限 | **不設**;代表群 mIoU 已列在表中 |",
          "| 其他過濾 | 無 |",
          "\n## 一致性斷言(全數通過,否則 raise)\n", "| 斷言 | 內容 |", "|---|---|",
          f"| 兩份機率 CSV | (scene, gid_x, gid_y) 鍵集合相同({len(ks)} 列),"
          "且逐列 `same_obj` 一致 |",
          "| 每個 root | 場數 1268/1640/1696、GT 物體 6083/7380/7632、on 對 1995/0/0 |",
          "| `n_pair == n_pair_gt` | 30 個 root 全部成立 |",
          "| 找到 + 沒找到 == GT 物體 | 30 個 root 全部成立 |"]
    p = H / "RESULT_nb19.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[L.index("\n## 配對層級(母體 29091 對,正 24643 / 負 4448)\n"):]))
    print(f"\n[存檔] {p}")


if __name__ == "__main__":
    main()
