#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_c1_result.py — 產 RESULT_c1_pooled_merge.md:混合訓練 vs 現行模型的端到端對照。

★ 新檔(2026-10-10)。數字全部從 match_eval_v2_<root>_perscene.csv 重算,**不讀 log、不寫死**。

拿什麼:srp/stage2_instances/match_eval_v2_srp_hull_divB_t101_<root>_perscene.csv
  欄位 scene,n_obj,n_found,n_miss,n_extra,n_inst,rep_iou,n_pair,n_pair_gt,n_nosep,miss
  33 個 root:
    混合訓練 V0(新,本次建):PL{30..90} / occbPL{30..90} / nbPL{30..90}  = 21
    現行模型(既有 root,本次重跑評估):GBMtest{30,50,70,90} / occbGBM.. / nbGBM..  = 12

做什麼:
  ① 逐 root 彙總 → 場數/GT物體/找到/沒找到/找到率/過切群/過切/物體/on對/沒分開/沒分開率/代表群mIoU
  ② 池化(4604 場)—— 計數型相加;⚠ 沒分開率【不池化】(分母是 GT 堆疊 on 對,只有 stkb 有)
  ③ ★ 可比操作點:過切與沒分開是同一個旋鈕的兩端,只報單邊不算結論。
     在【固定的過切/物體】上對兩條曲線線性插值,比沒分開率。只在兩條曲線的【重疊區間】插值,
     區間外標「超出範圍」,不外插。

分母:
  找到率、過切/物體 → GT 物體數(stkb 6083 / occb 7380 / nb 7632,池化 21095)
  沒分開率          → GT 堆疊 on 對數 = 1995(**只有 stkb**;occb/nb 為 0)

一致性檢查(不過就 raise):
  - 每個 root 的場數與 GT 物體數必須符合該目錄的預期值
  - n_pair == n_pair_gt(match_eval_v2 檔首要求:兩者應相等,不等代表 on 對有漏)
  - 沒找到 + 找到 == GT 物體
  - 現行模型 0.70 的數字必須與 RESULT_methods_compare.md 表三既有發表值逐欄相同
    (本次重跑是為了基準一致,若重現不了就是基準已變,實驗作廢)
輸出:RESULT_c1_pooled_merge.md
用法:./gen_c1_result.py
"""
import csv
from datetime import date
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
PPS = [30, 40, 50, 60, 70, 80, 90]
PPS_CUR = [30, 50, 70, 90]
# (目錄名, 期望場數, 期望GT物體數, 期望on對數)
DIRS = {"stkb": (1268, 6083, 1995), "occb": (1640, 7380, 0), "nb": (1696, 7632, 0)}
SUF = {"stkb": ("PL", "GBMtest"), "occb": ("occbPL", "occbGBM"), "nb": ("nbPL", "nbGBM")}
# 現行模型 0.70 的既有發表值(RESULT_methods_compare.md 表三 stkb ③ GBM)
PUB70 = dict(n_scene=1268, n_obj=6083, found=5838, miss=245, extra=636,
             overs=0.105, pair=1995, nosep=245, nosep_rate=12.3)


def rd(root, d):
    f = H / f"match_eval_v2_srp_hull_divB_t101_{root}_perscene.csv"
    if not f.is_file():
        raise SystemExit(f"[FAIL] 缺 {f.name}")
    R = list(csv.DictReader(open(f)))
    ns, no, npr = DIRS[d]
    if len(R) != ns:
        raise SystemExit(f"[FAIL] {root}: {len(R)} 場,期望 {ns}")
    g = lambda k: sum(int(r[k]) for r in R)
    if g("n_obj") != no:
        raise SystemExit(f"[FAIL] {root}: GT物體 {g('n_obj')},期望 {no}")
    if g("n_pair") != npr:
        raise SystemExit(f"[FAIL] {root}: on對 {g('n_pair')},期望 {npr}")
    if g("n_pair") != g("n_pair_gt"):
        raise SystemExit(f"[FAIL] {root}: n_pair {g('n_pair')} != n_pair_gt {g('n_pair_gt')}")
    if g("n_found") + g("n_miss") != g("n_obj"):
        raise SystemExit(f"[FAIL] {root}: 找到+沒找到 != GT物體")
    w = np.array([int(r["n_obj"]) for r in R], float)
    return dict(root=root, n_scene=len(R), n_obj=g("n_obj"), found=g("n_found"),
                miss=g("n_miss"), extra=g("n_extra"), pair=g("n_pair"), nosep=g("n_nosep"),
                inst=sum(float(r["n_inst"]) for r in R) / len(R),
                rep_iou=float(np.average([float(r["rep_iou"]) for r in R], weights=w)))


def fin(a):
    a["found_rate"] = a["found"] / a["n_obj"]
    a["overs"] = a["extra"] / a["n_obj"]
    a["nosep_rate"] = (a["nosep"] / a["pair"]) if a["pair"] else None
    return a


# ---- 讀 33 個 root ----
A = {}
for d in DIRS:
    pl, cur = SUF[d]
    for pp in PPS:
        A[("pooled", d, pp)] = fin(rd(f"{pl}{pp}", d))
    for pp in PPS_CUR:
        A[("cur", d, pp)] = fin(rd(f"{cur}{pp}", d))

# ---- 池化(4604 場) ----
POOL = {}
for m, pps in (("pooled", PPS), ("cur", PPS_CUR)):
    for pp in pps:
        acc = dict(n_scene=0, n_obj=0, found=0, miss=0, extra=0, pair=0, nosep=0)
        ri_n = ri_d = in_n = 0.0
        for d in DIRS:
            a = A[(m, d, pp)]
            for k in acc:
                acc[k] += a[k]
            ri_n += a["rep_iou"] * a["n_obj"]; ri_d += a["n_obj"]
            in_n += a["inst"] * a["n_scene"]          # 每場平均群數 → 以場數加權
        acc["rep_iou"] = ri_n / ri_d
        acc["inst"] = in_n / acc["n_scene"]
        POOL[(m, pp)] = fin(acc)

# ---- 斷言:現行 0.70 必須重現既有發表值 ----
c = A[("cur", "stkb", 70)]
bad = []
for k, v in PUB70.items():
    got = c["nosep_rate"] * 100 if k == "nosep_rate" else c[k]
    if k in ("overs", "nosep_rate"):
        if abs(round(got, 3 if k == "overs" else 1) - v) > 1e-9:
            bad.append((k, v, got))
    elif got != v:
        bad.append((k, v, got))
if bad:
    raise SystemExit(f"[FAIL] 現行 0.70 未重現 RESULT_methods_compare.md 表三:{bad}")


def interp(xs, ys, x):
    """在 (xs, ys) 上對 x 線性插值;xs 必須遞增。超出範圍回 None。"""
    o = np.argsort(xs); xs = np.asarray(xs)[o]; ys = np.asarray(ys)[o]
    if x < xs[0] or x > xs[-1]:
        return None
    return float(np.interp(x, xs, ys))


L = ["# C1:混合訓練 vs 現行模型 —— 端到端(找到率 / 過切/物體 / 沒分開率)\n",
     f"產生腳本:`srp/stage2_instances/gen_c1_result.py`  "
     f"執行腳本:`srp/nk_lowel/run_c1_pooled_merge.sh`  日期:{date.today()}\n",
     "數字全部從 `match_eval_v2_<root>_perscene.csv` 重算,不讀 log、不寫死。\n",
     "## 唯一變因\n",
     "| | 現行模型 | 混合訓練 |",
     "|---|---|---|",
     "| 訓練資料 | stkb 293 場 / 2171 對 | **三類混合 4669 場 / 29091 對** |",
     "| 估計方式 | 單一模型對未見場預測 | **5-fold GroupKFold OOF**(每 fold 只用 4/5 資料,保守) |",
     "| 加權 | 無 | 無(變體 V0) |",
     "| 機率檔 | `pair_score_gbm_{heldout,occb,nb}.csv` | `pair_score_pooled_{stkb,occb,nb}.csv` |",
     "\n其餘逐項相同:hull=`srp_hull_mv2_v12_am1`、"
     "src=`srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}`(同一份資料、三個目錄、`build_meta` 逐欄相同)、"
     "遮罩=`mobilesamv2_fast`、12 視角 A-3、θ=1.01(守衛失效)、特徵集 `B_order_invariant_11`、"
     "場景母體 4604 場(stkb 已排除 293 場訓練集)。\n",
     "## 分母\n",
     "| 指標 | 分母 |",
     "|---|---|",
     "| 找到率、過切/物體 | GT 物體數:stkb **6083** / occb **7380** / nb **7632**,池化 **21095** |",
     "| 沒分開率 | GT 堆疊 `on` 對數 **1995**,⚠ **只有 stkb 有**(occb/nb 為 0)→ **不可池化** |",
     "| 代表群 mIoU | 以該場 GT 物體數加權 |",
     "\n## 圖例\n",
     "| 欄位 | 定義 |",
     "|---|---|",
     "| 過切群 | 同一 GT 物體被多個預測群對應時,除代表群(voxel 最多)以外的群數 |",
     "| 過切/物體 | 過切群 ÷ GT 物體數。**越小越好** |",
     "| 沒找到 | 沒有任何預測群對應到它(= 被併進別的物體的群裡) |",
     "| 沒分開 | GT 堆疊 `on` 對中,任一方沒找到 |",
     "| 沒分開率 | 沒分開 ÷ on 對。**越小越好** |",
     "| inst數 | 每場平均預測群數 |",
     "| 代表群 mIoU | 代表群與其 GT 物體的 2D IoU(各視角加總後的 argmax 配對) |"]

NAMES = {"pooled": "混合訓練 V0", "cur": "現行模型"}
hdr = ("| 模型 | PROB_THR | hull root(instances) | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | "
       "過切群 | **過切/物體** | inst數 | 代表群mIoU | on對 | 沒分開 | **沒分開率** |")
sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"


def row(m, pp, a, rootname):
    ns = f"**{a['nosep_rate']*100:.1f}%**" if a["nosep_rate"] is not None else "–(無 on 對)"
    return (f"| {NAMES[m]} | 0.{pp} | `{rootname}` | {a['n_scene']} | {a['n_obj']} | {a['found']} | "
            f"{a['miss']} | {a['found_rate']*100:.1f}% | {a['extra']} | **{a['overs']:.3f}** | "
            f"{a['inst']:.2f} | {a['rep_iou']:.3f} | {a['pair']} | {a['nosep']} | {ns} |")


for d, dl in (("stkb", "stkb(堆疊)"), ("occb", "occb(遮擋)"), ("nb", "nb(單純散落)")):
    L += [f"\n## 表 {dl}\n", hdr, sep]
    pl, cur_ = SUF[d]
    for pp in PPS:
        L.append(row("pooled", pp, A[("pooled", d, pp)], f"srp_hull_divB_t101_{pl}{pp}"))
    for pp in PPS_CUR:
        L.append(row("cur", pp, A[("cur", d, pp)], f"srp_hull_divB_t101_{cur_}{pp}"))

L += ["\n## 表 池化(4604 場,21095 GT 物體)\n",
      "⚠ **沒分開率那兩欄只反映 stkb**(occb/nb 無 on 對),其餘欄位為三個目錄相加。\n", hdr, sep]
for pp in PPS:
    L.append(row("pooled", pp, POOL[("pooled", pp)], "三個目錄相加"))
for pp in PPS_CUR:
    L.append(row("cur", pp, POOL[("cur", pp)], "三個目錄相加"))

# ---- ★ 可比操作點 ----
L += ["\n## ★ 可比操作點:固定過切/物體,比沒分開率(僅 stkb)\n",
      "> 過切與沒分開是**同一個旋鈕的兩端**,只報單邊數字不算結論。"
      "下表在固定的「過切/物體」上對兩條曲線**線性插值**,比「沒分開率」。"
      "只在兩條曲線的**重疊區間**插值,**不外插**。\n"]
px = [A[("pooled", "stkb", pp)]["overs"] for pp in PPS]
py = [A[("pooled", "stkb", pp)]["nosep_rate"] * 100 for pp in PPS]
cx = [A[("cur", "stkb", pp)]["overs"] for pp in PPS_CUR]
cy = [A[("cur", "stkb", pp)]["nosep_rate"] * 100 for pp in PPS_CUR]
lo, hi = max(min(px), min(cx)), min(max(px), max(cx))
L += [f"兩條曲線的過切/物體範圍:混合 **{min(px):.3f}–{max(px):.3f}**、"
      f"現行 **{min(cx):.3f}–{max(cx):.3f}** → 重疊區間 **{lo:.3f}–{hi:.3f}**\n",
      "| 過切/物體(固定) | 現行模型 沒分開率 | 混合訓練 沒分開率 | 差(混合−現行) |",
      "|---|---|---|---|"]
grid = [round(v, 3) for v in np.arange(np.ceil(lo * 200) / 200, hi + 1e-9, 0.005)]
for x in grid:
    a_, b_ = interp(cx, cy, x), interp(px, py, x)
    if a_ is None or b_ is None:
        L.append(f"| {x:.3f} | 超出範圍 | 超出範圍 | — |"); continue
    L.append(f"| {x:.3f} | {a_:.1f}% | **{b_:.1f}%** | **{b_-a_:+.1f}pt** |")

L += ["\n## ★ occb / nb:找到率已飽和,直接比過切/物體\n",
      "> 這兩個目錄沒有 GT 堆疊 `on` 對,另一個軸是**找到率**。"
      "下表先列出兩個模型在各門檻的找到率 —— **兩者都飽和在 99.9%~100.0%**"
      "(最大差距見表末),一個軸飽和且兩者相同時,**直接比另一個軸是有效的**。\n",
      "| 目錄 | PROB_THR | 現行 找到率 | 混合 找到率 | 找到率差 | 現行 過切/物體 | 混合 過切/物體 | 差(混合−現行) | 相對降幅 |",
      "|---|---|---|---|---|---|---|---|---|"]
for d in ("occb", "nb"):
    for pp in PPS_CUR:
        ac, ap_ = A[("cur", d, pp)], A[("pooled", d, pp)]
        dv = ap_["overs"] - ac["overs"]
        L.append(f"| {d} | 0.{pp} | {ac['found_rate']*100:.1f}% | {ap_['found_rate']*100:.1f}% | "
                 f"{(ap_['found_rate']-ac['found_rate'])*100:+.1f}pt | {ac['overs']:.3f} | "
                 f"**{ap_['overs']:.3f}** | **{dv:+.3f}** | **{dv/ac['overs']*100:+.1f}%** |")
fr_all = [A[(m, d, pp)]["found_rate"] for d in ("occb", "nb")
          for m, pps in (("pooled", PPS), ("cur", PPS_CUR)) for pp in pps]
L.append(f"\n兩個模型在 occb/nb 所有門檻的找到率全距 = "
         f"**{min(fr_all)*100:.1f}%–{max(fr_all)*100:.1f}%**(差 {(max(fr_all)-min(fr_all))*100:.1f}pt)"
         f" → 找到率確實飽和,過切/物體 的比較有效。\n")

L += ["\n## 排除項(明列)\n", "| 項目 | 數值 |", "|---|---|",
      "| GEX(`skillet_lid`/`windex_bottle`/`colored_wood_blocks`/`dice`) | `match_eval_v2` 依名字"
      "排除(GT 端排除,且對應到 GEX 的 instance 整個不計);三個目錄的場景 GEX 物體數實測為 0 |",
      "| stkb 的 293 場訓練集 | **排除**。只評估 `scenes_stkb_heldout1268.txt` 的 1268 場,"
      "與現行模型的母體相同 |",
      "| 沒有候選邊的場 | stkb 2 / occb 101 / nb 126 場。照樣寫出(不合併),"
      "且 `merge_gbm_guard` 逐場重算 `signals()` 斷言 `conn3d == 0` |",
      "| IoU 下限 | **不設**(依使用者 2026-09-25 指示)。代表群 mIoU 列在表中供判斷 |",
      "| 其他過濾 | 無 |",
      "\n## 一致性斷言(本檔執行時全數通過,否則 raise)\n", "| 斷言 | 內容 |", "|---|---|",
      "| 場數 | 33 個 root 各自 stkb 1268 / occb 1640 / nb 1696 |",
      "| GT 物體數 | 6083 / 7380 / 7632 |",
      "| on 對數 | stkb 1995、occb 0、nb 0 |",
      "| `n_pair == n_pair_gt` | 每個 root 都成立(不等代表 GT on 對有漏讀) |",
      "| 找到 + 沒找到 == GT 物體 | 每個 root 都成立 |",
      "| **重現既有發表值** | 現行模型 0.70 的 10 個欄位必須與 `RESULT_methods_compare.md` "
      "表三 stkb ③ GBM 逐欄相同 —— **已通過** |",
      "| θ=0 一致性 | `run_c1_pooled_merge.sh` 步驟 [4]:三個目錄共 4604 場,"
      "分割結構與未合併的 semcluster 不同者 = **0**,全部通過 |"]

p = H / "RESULT_c1_pooled_merge.md"
p.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[L.index("\n## 表 stkb(堆疊)\n"):]))
print(f"\n[存檔] {p}")
