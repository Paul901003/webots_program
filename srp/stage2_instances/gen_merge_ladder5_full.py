#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_merge_ladder5_full.py — 五法比較【stkb 全量 1562 場版,不排除 common294】。

★ 新檔(2026-10-11)。數字全部從逐場 CSV 重算,不讀 log、不寫死。
與 gen_merge_ladder5.py(1268 場版)的**唯一差別**:stkb 不過濾 common294 的 294 場。
兩個檔並存,1268 版保留當對照。

★★ 為什麼有兩個版本:那 294 場是開發期的調參母體 ——
  **方法 2 的 SPAN_THR=0.99 與 θ=0.60 就是看著這 294 場挑的**,加回來它的數字會偏好看;
  方法 3/4/5 的機率是 5-fold OOF(每場由沒訓練過它的折預測),這部分乾淨,
  但特徵集與超參也有一部分在 294 場上定過(**偏差程度未量**)。
  → 讀本表時,方法 1/2 與 3/4/5 的「被看過程度」不同,**不是完全對等的比較**。

要回答的問題:**在合併決策這一步,「網路自己從 voxel 學的表示」有沒有贏「手工設計的特徵」?**
其餘全部固定:同一份 hull(srp_hull_mv2_v12_am1)、同一份語意分群
(srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb})、同一組 12 視角 A-3、同一個 θ=1.01
(不合併與手工規則除外,見下)、同一套 guarded_union_find、同一個評估腳本 match_eval_v2.py、
同一批 4604 場。**唯一變因是「一條邊用什麼描述、門檻怎麼來」。**

五個方法:
  1 不合併(θ=0)                   —— 尺規:沒有它,過切 0.112 與 0.077 的差距看不出意義
  2 手工規則 SPAN>0.99 θ=0.60      —— 兩個手調門檻,不是訓練出來的
  3 GBM 11 欄(手工單對純量)        —— 混合訓練 4669 場,scenecv 版
  4 GBM 19 欄(＋8 手工鄰域聚合)     —— 同上,scenecv 版
  5 GNN lr 3e-4(voxel 點雲)        —— 學習式表示

★★ 方法 3/4 用的是 scenecv 版 GBM(`pair_score_gbm_scenecv{,19}.csv`),
  不是先前的 pooled 版。理由 = **驗證協定要與 GNN 對齊**:pooled 版靠 sklearn
  `early_stopping` 內部**逐列**切 10% 驗證,同一場的邊會跨進驗證集 → 對 GBM 有利;
  scenecv 版與 GNN 用**同一組 fold、同一個 rng(seed*1000+fold) 按場景抽 10%**。
  三者因此都是「每 fold 訓練 3361~3362 場 / 驗證 374 場 / 測試 933~934 場」,訓練資料量相同。

★ 方法 5 的設定:lr 3e-4、cosine(**T_max = 100 常數**)、100 epoch 跑滿、
  **還原驗證 loss 最低那個 epoch 的權重**(fold 0~4 分別 ep28/23/37/39/22)、
  dim=128、2 層 NNConv、batch 16 場、seed 0、val_frac 0.1。OOF 邊層級 AUC 0.9917。
  lr 由 **fold 0 的驗證集**選出(12 組掃描 + G3/baseline 各跑多個 seed),未看任何測試分數。

拿什麼:srp/stage2_instances/match_eval_v2_<root>_perscene.csv
★ stkb 的「不合併」與「手工規則」root 有 1562 場,**必須過濾成 scenes_stkb_heldout1268.txt
  的 1268 場**,否則分母與其他五個方法不可比(既有 gen_methods_table.py:31,121 同樣做法)。

分母:找到率、過切/物體 → GT 物體(stkb 6083 / occb 7380 / nb 7632,池化 21095)
      沒分開率        → GT 堆疊 on 對 **1995,只有 stkb**,occb/nb 為 0 → **不可池化**
判讀:★ 固定過切/物體、插值比沒分開率(僅 stkb)。過切與沒分開是同一個旋鈕的兩端,
      只報單邊不算結論(不合併的沒分開率 3.4% 是全場最低,但過切是 9 倍 —— 退化目標)。
      方法 1、2 各只有一個 θ → **單點,不能插值**,在圖表上以單點標示。
      occb/nb 無 on 對 → 另一軸是找到率;若飽和則直接比過切/物體。
一致性檢查(不過就 raise):每個 root 的場數 / GT 物體數 / on 對數符合預期;
      n_pair == n_pair_gt;找到 + 沒找到 == GT 物體。
輸出:RESULT_merge_ladder5_full.md
用法:./gen_merge_ladder5_full.py
"""
import csv
from datetime import date
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
NK = H.parents[0] / "nk_lowel"
EXP = {"stkb": (1562, 7564, 2562), "occb": (1640, 7380, 0), "nb": (1696, 7632, 0)}

# (顯示名, 一條邊用什麼描述, 每個目錄的 root 清單 [(門檻標籤, stkb_root, occb_root, nb_root)])
METHODS = [
    ("1 不合併(θ=0)", "—(不合併)",
     [("θ=0", "srp_hull_divB_t0_FULL99", "srp_hull_divB_t0_occbGBM30",
       "srp_hull_divB_t0_nbGBM30")]),
    ("2 手工規則 SPAN>0.99 θ=0.60", "2 個手調門檻",
     [("θ=0.60", "srp_hull_divB_t60_FULL99", "srp_hull_divB_t60_occbSP99",
       "srp_hull_divB_t60_nbSP99")]),
    ("3 GBM 11 欄(scenecv)", "手工單對純量 ×11",
     [(f"p=0.{p}", f"srp_hull_divB_t101_SC11{p}+srp_hull_divB_t101_SC11{p}X", f"srp_hull_divB_t101_occbSC11{p}",
       f"srp_hull_divB_t101_nbSC11{p}") for p in (50, 60, 70, 80, 90)]),
    ("4 GBM 19 欄(scenecv)", "＋8 手工鄰域聚合",
     [(f"p=0.{p}", f"srp_hull_divB_t101_SC19{p}+srp_hull_divB_t101_SC19{p}X", f"srp_hull_divB_t101_occbSC19{p}",
       f"srp_hull_divB_t101_nbSC19{p}") for p in (50, 60, 70, 80, 90)]),
    ("5 GNN lr 3e-4", "學習式(voxel 點雲)",
     [(f"p=0.{p}", f"srp_hull_divB_t101_GNL3{p}+srp_hull_divB_t101_GNL3{p}X", f"srp_hull_divB_t101_occbGNL3{p}",
       f"srp_hull_divB_t101_nbGNL3{p}") for p in (50, 60, 70, 80, 90)]),
]


def rd(root, d):
    """root 可以是 "A+B":把兩份 perscene CSV 的列【相加】(場景集互斥,逐場加總本可加)。
    1268 場版在這裡會過濾 common294;**本檔不過濾**。"""
    R = []
    for rn in root.split("+"):
        f = H / f"match_eval_v2_{rn}_perscene.csv"
        if not f.is_file():
            raise SystemExit(f"[FAIL] 缺 {f.name}")
        R += list(csv.DictReader(open(f)))
    if len({r["scene"] for r in R}) != len(R):
        raise SystemExit(f"[FAIL] {root}: 場景重複({len(R)} 列 / {len({r['scene'] for r in R})} 場)")
    ns, no, npr = EXP[d]
    g = lambda k: sum(int(r[k]) for r in R)
    if len(R) != ns or g("n_obj") != no or g("n_pair") != npr:
        raise SystemExit(f"[FAIL] {root}: {len(R)} 場 / {g('n_obj')} 物體 / {g('n_pair')} on對"
                         f",期望 {ns} / {no} / {npr}")
    if g("n_pair") != g("n_pair_gt"):
        raise SystemExit(f"[FAIL] {root}: n_pair != n_pair_gt")
    if g("n_found") + g("n_miss") != g("n_obj"):
        raise SystemExit(f"[FAIL] {root}: 找到+沒找到 != GT物體")
    w = np.array([int(r["n_obj"]) for r in R], float)
    return dict(n_scene=len(R), n_obj=g("n_obj"), found=g("n_found"), miss=g("n_miss"),
                extra=g("n_extra"), pair=g("n_pair"), nosep=g("n_nosep"),
                inst=sum(float(r["n_inst"]) for r in R) / len(R),
                rep_iou=float(np.average([float(r["rep_iou"]) for r in R], weights=w)))


def fin(a):
    a["found_rate"] = a["found"] / a["n_obj"]
    a["overs"] = a["extra"] / a["n_obj"]
    a["nosep_rate"] = (a["nosep"] / a["pair"]) if a["pair"] else None
    return a


def pool(per):
    acc = dict(n_scene=0, n_obj=0, found=0, miss=0, extra=0, pair=0, nosep=0)
    ri = iv = 0.0
    for x in per:
        for k in acc:
            acc[k] += x[k]
        ri += x["rep_iou"] * x["n_obj"]; iv += x["inst"] * x["n_scene"]
    acc["rep_iou"] = ri / acc["n_obj"]; acc["inst"] = iv / acc["n_scene"]
    return fin(acc)


def interp(xs, ys, x):
    o = np.argsort(xs); xs = np.asarray(xs)[o]; ys = np.asarray(ys)[o]
    return None if (x < xs[0] or x > xs[-1]) else float(np.interp(x, xs, ys))


def main():
    A = {}
    for name, desc, pts in METHODS:
        for lbl, rs, ro, rn in pts:
            A[(name, lbl)] = dict(
                stkb=fin(rd(rs, "stkb")), occb=fin(rd(ro, "occb")), nb=fin(rd(rn, "nb")),
                roots=(rs, ro, rn))
            A[(name, lbl)]["pool"] = pool([A[(name, lbl)][d] for d in ("stkb", "occb", "nb")])

    L = ["# 合併決策的五個方法【stkb 全量 1562 場,不排除 common294】\n",
         f"產生腳本:`srp/stage2_instances/gen_merge_ladder5_full.py`  日期:{date.today()}\n",
         "⚠ **方法 2 的兩個門檻是看著 common294 那 294 場挑的**,本表把那 294 場算進來 → "
         "它的數字偏好看;方法 3/4/5 的機率是 OOF,對這 294 場乾淨,但特徵集/超參也在 294 場上定過"
         "(偏差程度**未量**)。**本表不是完全對等的比較**,1268 場版見 `RESULT_merge_ladder5.md`。\n",
         "**要回答的問題:在合併決策這一步,「網路自己從 voxel 學的表示」有沒有贏"
         "「手工設計的特徵」?**\n",
         "其餘全部固定:hull `srp_hull_mv2_v12_am1`、語意分群 "
         "`srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}`、遮罩 `mobilesamv2_fast`、"
         "12 視角 A-3、`guarded_union_find`、評估腳本 `match_eval_v2.py`、場景母體 4604 場"
         "(stkb **全量,未排除任何場**)。方法 3~5 的訓練資料都是三類混合 4669 場、"
         "同一組 5-fold `GroupKFold(groups=scene)`(確定性切分,實測三者 fold 完全相同),"
         "且**內層驗證抽法相同**(`rng(seed*1000+fold)` 按場景抽 10%)→ 每 fold 都是"
         "訓練 3361~3362 場 / 驗證 374 場 / 測試 933~934 場。\n",
         "\n## 五個方法\n",
         "| # | 方法 | 一條邊用什麼描述 | 門檻 | 可畫曲線? |", "|---|---|---|---|---|"]
    for name, desc, pts in METHODS:
        L.append(f"| {name.split()[0]} | {name} | {desc} | "
                 f"{', '.join(p[0] for p in pts)} | "
                 f"{'**是**(' + str(len(pts)) + ' 點)' if len(pts) > 1 else '否(單點)'} |")

    L += ["\n⚠ **方法 3/4 用 scenecv 版 GBM,不是先前的 pooled 版。** pooled 版靠 sklearn "
          "`early_stopping` 逐【列】切驗證,同場的邊會跨進驗證集 → 對 GBM 有利、與 GNN 不可比。"
          "本表三個學習式方法的 fold、內層驗證抽法、訓練場數完全相同。\n",
          "\n⚠ **方法 5 的 lr 3e-4 是用 fold 0 的驗證集選的**(12 組設定掃描 + 多 seed 確認),"
          "沒有看過任何測試分數。**不得用本表回頭挑超參**(那才是拿測試集選超參)。\n",
          "\n## 分母\n", "| 指標 | 分母 |", "|---|---|",
          "| 找到率、過切/物體 | GT 物體:stkb **7564** / occb **7380** / nb **7632**,池化 **22576** |",
          "| 沒分開率 | GT 堆疊 `on` 對 **2562**,⚠ **只有 stkb**(occb/nb 為 0)→ **不可池化** |",
          "| 代表群 mIoU | 以該場 GT 物體數加權 |"]

    hdr = ("| 方法 | 門檻 | hull root(instances) | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | "
           "過切群 | **過切/物體** | inst數 | 代表群mIoU | on對 | 沒分開 | **沒分開率** |")
    sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"

    def row(name, lbl, x, rn):
        ns = f"**{x['nosep_rate']*100:.1f}%**" if x["nosep_rate"] is not None else "–(無 on 對)"
        return (f"| {name} | {lbl} | `{rn}` | {x['n_scene']} | {x['n_obj']} | {x['found']} | "
                f"{x['miss']} | {x['found_rate']*100:.1f}% | {x['extra']} | **{x['overs']:.3f}** | "
                f"{x['inst']:.2f} | {x['rep_iou']:.3f} | {x['pair']} | {x['nosep']} | {ns} |")

    for di, dl in (("stkb", "stkb(堆疊)"), ("occb", "occb(遮擋)"), ("nb", "nb(單純散落)")):
        L += [f"\n## 表 {dl}\n", hdr, sep]
        for name, desc, pts in METHODS:
            for lbl, rs, ro, rn in pts:
                k = {"stkb": rs, "occb": ro, "nb": rn}[di]
                L.append(row(name, lbl, A[(name, lbl)][di], k))
    L += ["\n## 表 池化(4898 場,22576 GT 物體)\n",
          "⚠ **沒分開那兩欄只反映 stkb**(occb/nb 無 on 對);其餘為三個目錄相加。\n", hdr, sep]
    for name, desc, pts in METHODS:
        for lbl, rs, ro, rn in pts:
            L.append(row(name, lbl, A[(name, lbl)]["pool"], "三個目錄相加"))

    # ---- 可比操作點 ----
    L += ["\n## ★ 可比操作點:固定過切/物體,比沒分開率(僅 stkb,分母 2562 對)\n",
          "> 過切與沒分開是**同一個旋鈕的兩端**,只報單邊不算結論 —— 不合併的沒分開率是全場最低,"
          "但它的過切是 9 倍(退化目標)。下表在固定的「過切/物體」上對各曲線**線性插值**,"
          "只在**重疊區間**插值,**不外插**。方法 1、2 只有單點,列在表下。\n"]
    curves = {}
    for name, desc, pts in METHODS:
        if len(pts) == 1:
            continue
        xs = [A[(name, l)]["stkb"]["overs"] for l, *_ in pts]
        ys = [A[(name, l)]["stkb"]["nosep_rate"] * 100 for l, *_ in pts]
        curves[name] = (xs, ys)
    lo = max(min(v[0]) for v in curves.values())
    hi = min(max(v[0]) for v in curves.values())
    names = list(curves)
    L += [f"各曲線的過切/物體 範圍:" + "、".join(
        f"**{n}** {min(curves[n][0]):.3f}–{max(curves[n][0]):.3f}" for n in names)
        + f" → 重疊 **{lo:.3f}–{hi:.3f}**\n",
        "| 過切/物體(固定) | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names)]
    for x in [round(v, 3) for v in np.arange(np.ceil(lo * 200) / 200, hi + 1e-9, 0.005)]:
        cells = []
        for n in names:
            v = interp(*curves[n], x)
            cells.append("超出範圍" if v is None else f"{v:.1f}%")
        L.append(f"| {x:.3f} | " + " | ".join(cells) + " |")
    L += ["", "**單點方法(無法插值):**", "",
          "| 方法 | 過切/物體 | 沒分開率 |", "|---|---|---|"]
    for name, desc, pts in METHODS:
        if len(pts) != 1:
            continue
        x = A[(name, pts[0][0])]["stkb"]
        L.append(f"| {name} | {x['overs']:.3f} | {x['nosep_rate']*100:.1f}% |")

    # ---- occb/nb ----
    L += ["\n## ★ occb / nb:先看找到率是否飽和,再比過切/物體\n",
          "| 目錄 | 方法 | 門檻 | 找到率 | 過切/物體 |", "|---|---|---|---|---|"]
    fr = []
    for di in ("occb", "nb"):
        for name, desc, pts in METHODS:
            for lbl, *_ in pts:
                x = A[(name, lbl)][di]; fr.append(x["found_rate"])
                L.append(f"| {di} | {name} | {lbl} | {x['found_rate']*100:.1f}% | "
                         f"**{x['overs']:.3f}** |")
    L.append(f"\n所有方法在 occb/nb 的找到率全距 = **{min(fr)*100:.1f}%–{max(fr)*100:.1f}%**"
             f"(差 {(max(fr)-min(fr))*100:.1f}pt)。"
             f"{'飽和 → 直接比過切/物體有效。' if max(fr)-min(fr) < 0.005 else '★ 未飽和 → 不可只比過切/物體。'}\n")

    L += ["\n## 排除項(明列)\n", "| 項目 | 數值 |", "|---|---|",
          "| GEX(`skillet_lid`/`windex_bottle`/`colored_wood_blocks`/`dice`) | "
          "`match_eval_v2` 依名字排除;三個目錄場景的 GEX 物體數實測 0 |",
          "| stkb 的 common294 | **本檔不排除**,全量 1562 場。方法 1、2 的 root 本就有 1562 場;"
          "方法 3/4/5 由 1268 場 root ＋ 294 場 `...X` root 兩份 perscene CSV 相加 |",
          "| 無候選邊的場 | stkb 2 / occb 101 / nb 126,照樣寫出不合併,"
          "`merge_gbm_guard` 逐場斷言 `conn3d == 0` |",
          "| IoU 下限 | **不設**;代表群 mIoU 已列在表中 |",
          "| 其他過濾 | 無 |",
          "\n## 一致性斷言(全數通過,否則 raise)\n", "| 斷言 | 內容 |", "|---|---|",
          "| 場數 | stkb 1562 / occb 1640 / nb 1696 |",
          "| GT 物體數 | 7564 / 7380 / 7632 |",
          "| on 對數 | stkb 2562、occb 0、nb 0 |",
          "| 場景不重複 | 兩份 CSV 相加後場景數 == 列數(stkb) |",
          "| `n_pair == n_pair_gt` | 全部 root 成立 |",
          "| 找到 + 沒找到 == GT 物體 | 全部 root 成立 |"]
    p = H / "RESULT_merge_ladder5_full.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[L.index("\n## ★ 可比操作點:固定過切/物體,比沒分開率(僅 stkb,分母 2562 對)\n"):]))
    print(f"\n[存檔] {p}")


if __name__ == "__main__":
    main()
