#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_surface_result.py — 產 RESULT_surface.md:三組 × 三方法的表面評估。
★ 新檔(2026-10-09)。數字全部從 surface_*_perscene.csv 重算,不寫死。
池化:計數型相加;比例/距離型用該場的點數當權重(precision 用 n_P、recall 全部版用 n_Q_all、
      recall 可見版用 n_Q_vis、實例指標用 n_obj)—— 不加權會變成「每場等權」而非「每點/每物體等權」。
斷言:場數 / GT 物體數 / GEX=0,任一不符就 raise。
參照值:讀 surface_ceiling_<組>_perscene.csv(由 eval_surface_ceiling.py 產,與 root 無關)。
用法:./gen_surface_result.py
"""
import csv
from datetime import date
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
TAUS = (2.5, 5.0, 10.0, 20.0)
IOUS = (0.25, 0.5, 0.75)
PQ = (10, 25, 50, 75, 90, 95, 100)
M = ["① 語意分群(不合併)", "② 手工規則 SPAN>0.99 θ=0.60", "③ GBM 機率>0.70 θ=1.01"]
GRP = [("stkb(堆疊)", 1268, 6083, ["srp_hull_divB_t0_FULL99", "srp_hull_divB_t60_FULL99",
                                   "srp_hull_divB_t101_GBMtest70"]),
       ("occb(遮擋)", 1640, 7380, ["srp_hull_divB_t0_occbGBM30", "srp_hull_divB_t60_occbSP99",
                                   "srp_hull_divB_t101_occbGBM70"]),
       ("nb(單純)",   1696, 7632, ["srp_hull_divB_t0_nbGBM30", "srp_hull_divB_t60_nbSP99",
                                   "srp_hull_divB_t101_nbGBM70"])]


def rd(root, nexp, oexp):
    rows = list(csv.DictReader(open(H / f"surface_{root}_perscene.csv")))
    if len(rows) != nexp:
        raise SystemExit(f"[FAIL] {root}: {len(rows)} 場,期望 {nexp}")
    if sum(int(r["n_obj"]) for r in rows) != oexp:
        raise SystemExit(f"[FAIL] {root}: GT物體 {sum(int(r['n_obj']) for r in rows)},期望 {oexp}")
    if sum(int(r["n_gex"]) for r in rows) != 0:
        raise SystemExit(f"[FAIL] {root}: GEX != 0")
    return rows


def si(rows, k):
    return sum(int(r[k]) for r in rows)


def wm(rows, k, wkey):
    n = d = 0.0
    for r in rows:
        if r[k] == "":
            continue
        w = float(r[wkey]); n += float(r[k]) * w; d += w
    if d == 0:
        raise SystemExit(f"[FAIL] 欄 {k} 加權分母 0")
    return n / d


def rdc(tag, nexp, oexp):
    """讀 (A)(B) 的參照值逐場 CSV(與 root 無關,一組一支)。"""
    rows = list(csv.DictReader(open(H / f"surface_ceiling_{tag}_perscene.csv")))
    if len(rows) != nexp:
        raise SystemExit(f"[FAIL] ceiling {tag}: {len(rows)} 場,期望 {nexp}")
    if sum(int(r["n_obj"]) for r in rows) != oexp:
        raise SystemExit(f"[FAIL] ceiling {tag}: GT物體 {sum(int(r['n_obj']) for r in rows)},期望 {oexp}")
    if sum(int(r["n_gex"]) for r in rows) != 0:
        raise SystemExit(f"[FAIL] ceiling {tag}: GEX != 0")
    return rows


D = {}
REF = {}
for gn, ns, no, roots in GRP:
    for mi, rt in enumerate(roots):
        D[(gn, mi)] = dict(root=rt, rows=rd(rt, ns, no))
    REF[gn] = rdc(gn.split("(")[0], ns, no)

L = [f"# 表面評估:幾何(T&T)+ 實例(最近鄰標籤傳遞),全部表面 vs 可見表面\n",
     f"產生腳本:`srp/stage2_instances/gen_surface_result.py`  "
     f"評估腳本:`srp/stage2_instances/eval_surface.py`  日期:{date.today()}\n", """
## 只用三樣輸入
| | 內容 | 來源 |
|---|---|---|
| ① 預測 voxel | 有群編號的 hull 外殼方塊中心 **P** + 群編號 | `srp_hull_mv2_v12_am1/<場>/hull.npz` 的 `surface`/`grid_min`/`voxel_size` + `<root>/<場>/instances.npz` 的 `labels` |
| ② 真實 mesh | CAD 網格擺到場景位姿(**只用來產生 ③**) | `urdfs/ycb_assets/<name>/google_16k/` + `labels/<...>/actual/annotations.json` 的 `position_m`/`rotation_axis_angle` |
| ③ mesh 表面採樣 | **Q**,50000 點/物體,`seed=0`,**每點知道自己來自哪個物體** | 由 ② 採樣 |
| (可見判定額外用) | 12 視角相機位置 | `captures_fast/multi_<組>/<場>/<視角>_pose.json` 的 `camera.position_m` |

## (A) 幾何 — Tanks & Temples 雙向最近鄰(已核過官方原文)
`d_P(p) = min_q ||p−q||`、`d_Q(q) = min_p ||q−p||`

| 指標 | 公式 | 分母 | 有可見版嗎 |
|---|---|---|---|
| **Accuracy**(mm) | `mean(d_P)` | \\|P\\| | 無(與可見性無關) |
| **Completeness**(mm) | `mean(d_Q)` | \\|Q\\| 或 \\|Q_V\\| | **有** |
| **Precision@τ** | `frac(d_P < τ)` | \\|P\\| | 無 |
| **Recall@τ** | `frac(d_Q < τ)` | \\|Q\\| 或 \\|Q_V\\| | **有** |
| **F@τ** | `2PR/(P+R)` | — | **有** |

T&T 官方:`P(d)=(100/|R|)Σ[e_r→G<d]`、`R(d)=(100/|G|)Σ[e_g→R<d]`、`F(d)=2PR/(P+R)`。本檔**整場**計算,與 T&T 同;與 `eval_geom3d.py` 的**逐物體**版並存,不互相取代。

## (B) 實例 — 最近鄰標籤傳遞
出處:**PanSt3R**(ICCV 2025)Appendix B 原文 —— 「the labels of the predicted point-cloud are remapped to the GT point-cloud via nearest-neighbor sampling」

每個採樣點拿到兩個標籤:**真實** `I(q)` = 它採樣自哪個物體(**與預測無關**);**預測** `Î(q)` = 最近的那個預測方塊的群編號。

`IoU(k,l) = |{q:Î=k} ∩ {q:I=l}| / |{q:Î=k} ∪ {q:I=l}|`

| 指標 | 公式 | 分母 |
|---|---|---|
| **Recall@IoU** | 有 ≥1 群與它 IoU ≥ 門檻的物體數 ÷ 物體數 | GT 物體數 |
| **Precision@IoU** | 有 ≥1 物體與它 IoU ≥ 門檻的群數 ÷ 群數 | 群數 |
| **PQ** | `SQ × RQ`,`SQ = Σ(IoU of TP)/|TP|`,`RQ = |TP|/(|TP|+0.5|FP|+0.5|FN|)`,TP = IoU > 0.5 唯一配對 | — |

**不報 AP** —— AP 需每實例信心分數,我們的 union-find 分群沒有。PanSt3R 主報的 PQ **不需要**信心分數(已查證原文)。

⚠ **(B) 對幾何誤差盲目**:鬼影方塊若不是任何採樣點的最近鄰就不被罰;沒覆蓋到的區域仍會被指派最近群的標籤。**必須與 (A) 並列,不可取代。**
⚠ **不可見採樣點的預測標籤沒有觀測依據** → 這正是兩版都報的理由。

## 可見表面判定
① 法向 `n·(cam−q) > 0` ② 射線 `q→cam`(起點外推 2mm)不被場景任何 mesh 擋住(embree) ③ 投影落在 1280×720 內且在相機前方。任一視角三條都過 → 可見。

已獨立驗證(`verify_visibility.py`,三個檢查):判可見的點 **98.72%** 落在模擬器渲染的 GT modal 遮罩內;朝下 >72° 的面被判可見 9 物體中 8 個為 **0.00%**;同一物體單獨 **28.0%** → 堆疊中 **38.0%** 不可見。
"""]

# ---- 可見佔比 ----
L.append("\n## 可見表面佔全部表面的比例\n")
L.append("| 組 | hull root | 方法 | 場數 | GT物體 | GEX排除 | 採樣點 \\|Q\\| | 可見 \\|Q_V\\| | "
         "**可見佔比** | 視野裁切剔除(點,視角) |")
L.append("|---|---|---|---|---|---|---|---|---|---|")
for gn, _ns, _no, _r in GRP:
    for mi in range(3):
        d = D[(gn, mi)]; rs = d["rows"]
        qa, qv = si(rs, "n_Q_all"), si(rs, "n_Q_vis")
        L.append(f"| {gn} | `{d['root']}` | {M[mi]} | {len(rs)} | {si(rs,'n_obj')} | "
                 f"{si(rs,'n_gex')} | {qa} | {qv} | **{qv/qa:.4f}** | {si(rs,'fov_reject')} |")

# ---- (A) 距離 ----
L.append("\n## (A) 幾何距離(mm)\n")
L.append("| 組 | hull root | 方法 | 預測方塊 \\|P\\| | **Accuracy** | "
         "**Completeness(全部)** | **Completeness(可見)** |")
L.append("|---|---|---|---|---|---|---|")
for gn, _ns, _no, _r in GRP:
    for mi in range(3):
        d = D[(gn, mi)]; rs = d["rows"]
        L.append(f"| {gn} | `{d['root']}` | {M[mi]} | {si(rs,'n_P')} | "
                 f"{wm(rs,'acc_mm','n_P'):.3f} | {wm(rs,'comp_mm','n_Q_all'):.3f} | "
                 f"{wm(rs,'comp_vis_mm','n_Q_vis'):.3f} |")

# ---- (A) P/R/F ----
L.append("\n## (A) Precision / Recall / F @τ(含參照值)\n")
L.append("> **參照值的定義**:把 GT 網格**自己**體素化到同一個 5mm 網格(只標外殼、不填實心),"
         "拿這些方塊中心當 **P**,重跑同一套公式。它回答「如果形狀**完全正確**、只剩 5mm 網格化本身的"
         "離散誤差,這個指標會是多少」。\n")
L.append("> ⚠ **它是實測出來的,不是推導出來的上界。** 對 recall 它實質是上限(GT 自己的體素最多就這麼貼合"
         "自己的採樣點);但對 **Accuracy / precision 它不是嚴格下界** —— 一個刻意只留極少數超準方塊的"
         "預測,precision 可以高於參照值。所以**不可**稱為「天花板」或「理論極限」。\n")
L.append("| 組 | hull root | 方法 | τ(mm) | precision | 參照 pr | recall(全部) | "
         "參照 re(全部) | F(全部) | **recall(可見)** | **參照 re(可見)** | **F(可見)** |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for gn, _ns, _no, _r in GRP:
    for mi in range(3):
        d = D[(gn, mi)]; rs = d["rows"]
        for t in TAUS:
            L.append(f"| {gn} | `{d['root']}` | {M[mi]} | {t} | "
                     f"{wm(rs,f'pr@{t}','n_P'):.4f} | {wm(rs,f'CEIL_pr@{t}','n_P'):.4f} | "
                     f"{wm(rs,f're@{t}','n_Q_all'):.4f} | {wm(rs,f'CEIL_re@{t}','n_Q_all'):.4f} | "
                     f"{wm(rs,f'f@{t}','n_Q_all'):.4f} | "
                     f"{wm(rs,f're_vis@{t}','n_Q_vis'):.4f} | "
                     f"{wm(rs,f'CEIL_re_vis@{t}','n_Q_vis'):.4f} | "
                     f"{wm(rs,f'f_vis@{t}','n_Q_vis'):.4f} |")

# ---- (A) 距離分布 ----
L.append("\n## (A) 距離分布(mm)\n")
L.append("| 組 | hull root | 方法 | 距離 | " + " | ".join(f"p{q}" for q in PQ) + " |")
L.append("|---|---|---|---|" + "---|" * len(PQ))
for gn, _ns, _no, _r in GRP:
    for mi in range(3):
        d = D[(gn, mi)]; rs = d["rows"]
        for tag, lbl, wk in (("dP", "dP 預測→真實", "n_P"), ("dQ", "dQ 真實→預測(全部)", "n_Q_all"),
                             ("dQv", "dQ 真實→預測(可見)", "n_Q_vis")):
            L.append(f"| {gn} | `{d['root']}` | {M[mi]} | {lbl} | "
                     + " | ".join(f"{wm(rs,f'{tag}_p{q}_mm',wk):.3f}" for q in PQ) + " |")

# ---- (B) 實例 ----
L.append("\n## (B) 實例(最近鄰標籤傳遞)\n")
L.append("| 組 | hull root | 方法 | GT物體 | 群數 | " +
         " | ".join(f"Re@IoU{t}" for t in IOUS) + " | " +
         " | ".join(f"Pr@IoU{t}" for t in IOUS) +
         " | SQ | RQ | **PQ** | 參照 PQ | **PQ÷參照** | 版本 |")
L.append("|---|---|---|---|---|" + "---|" * (2 * len(IOUS) + 6))
for gn, _ns, _no, _r in GRP:
    for mi in range(3):
        d = D[(gn, mi)]; rs = d["rows"]
        rf = REF[gn]
        for suf, vlbl in (("", "全部表面"), ("_vis", "**可見表面**")):
            pq = wm(rs, f"I_PQ{suf}", "n_obj")
            rpq = wm(rf, f"R_PQ{suf}", "n_obj")
            L.append(f"| {gn} | `{d['root']}` | {M[mi]} | {si(rs,'n_obj')} | {si(rs,'n_grp')} | "
                     + " | ".join(f"{wm(rs,f'I_re@iou{t}{suf}','n_obj'):.4f}" for t in IOUS)
                     + " | "
                     + " | ".join(f"{wm(rs,f'I_pr@iou{t}{suf}','n_grp'):.4f}" for t in IOUS)
                     + f" | {wm(rs,f'I_SQ{suf}','n_obj'):.4f} | {wm(rs,f'I_RQ{suf}','n_obj'):.4f} "
                       f"| **{pq:.4f}** | {rpq:.4f} | **{pq/rpq:.4f}** | {vlbl} |")

# ---- (B) 參照值 ----
L.append("\n## (B) 實例的參照值(與 root 無關,一組一支)\n")
L.append("> **定義**:把 GT 網格體素化到同一 5mm 外殼網格,每個方塊的標籤 = 落在它裡面的採樣點的"
         "**多數票物體**。拿這批「形狀與標籤都完全正確」的方塊當 P,重跑 (B) 的同一套公式。\n")
L.append("> 它不是 1.0 的唯一原因是 **5mm 網格化本身**:同一個方塊裡可能同時有兩個物體的採樣點"
         "(下表「混合方塊」),多數票只能留一個。產生腳本 `eval_surface_ceiling.py`,**不讀 "
         "`instances.npz`**,所以三個方法共用同一份。\n")
L.append("| 組 | 場數 | GT物體 | 參照方塊 | 混合方塊 | **混合佔比** | 參照群數 | " +
         " | ".join(f"Re@IoU{t}" for t in IOUS) + " | " +
         " | ".join(f"Pr@IoU{t}" for t in IOUS) + " | SQ | RQ | **PQ** | 版本 |")
L.append("|---|---|---|---|---|---|---|" + "---|" * (2 * len(IOUS) + 4))
for gn, _ns, _no, _r in GRP:
    rf = REF[gn]
    nv, nmx = si(rf, "n_ref_vox"), si(rf, "n_ref_mixed")
    for suf, vlbl in (("", "全部表面"), ("_vis", "**可見表面**")):
        L.append(f"| {gn} | {len(rf)} | {si(rf,'n_obj')} | {nv} | {nmx} | **{nmx/nv:.4f}** | "
                 f"{si(rf,'n_grp')} | "
                 + " | ".join(f"{wm(rf,f'R_re@iou{t}{suf}','n_obj'):.4f}" for t in IOUS)
                 + " | "
                 + " | ".join(f"{wm(rf,f'R_pr@iou{t}{suf}','n_grp'):.4f}" for t in IOUS)
                 + f" | {wm(rf,f'R_SQ{suf}','n_obj'):.4f} | {wm(rf,f'R_RQ{suf}','n_obj'):.4f} "
                   f"| **{wm(rf,f'R_PQ{suf}','n_obj'):.4f}** | {vlbl} |")


L.append("""
## 排除項(明列)
| 項目 | 數值 |
|---|---|
| GEX(`skillet_lid`/`windex_bottle`/`colored_wood_blocks`/`dice`) | 三組皆 **0** 個物體(腳本有斷言) |
| GT 表面採樣 | **50000** 點/物體,`seed=0`。平均間距 0.33–0.50mm,比 5mm 方塊細 10–15 倍(已驗證) |
| **GT 採樣的已知偏差** | precision 隨採樣點數**單調上升**,50k→100k 差 **0.0004–0.0007**,約為三方法差距(0.0137)的 **15%**,方向對所有方法一致、**排序不受影響**。定案維持 50k(見 `RESULT_sampling_convergence.md`) |
| 不報的指標 | **AP**(需每實例信心分數)、**3D IoU 對實心 GT**(殼對實心上限僅 14.9%)、**Semantic mIoU**(本方法 class-agnostic,不輸出語意類別)、**相對門檻**(T&T 不做此正規化) |

## 池化方式
計數型(場數/物體/群/點數)直接相加;比例與距離型用該場的點數加權 —— precision 用 `n_P`、recall 全部版用 `n_Q_all`、recall 可見版用 `n_Q_vis`、實例指標用 `n_obj`。不加權會變成「每場等權」而非「每點/每物體等權」。

## 一致性斷言(本腳本執行時全數通過,否則 raise)
| 斷言 | 內容 |
|---|---|
| 場數 | stkb 1268 / occb 1640 / nb 1696 |
| GT 物體數 | 6083 / 7380 / 7632 |
| GEX = 0 | 九個 root ＋ 三支參照值 CSV 全部成立 |
| 參照值 CSV | `surface_ceiling_{stkb,occb,nb}_perscene.csv` 的場數與 GT 物體數必須與對應組相同(1268/6083、1640/7380、1696/7632) |
| (在 `eval_surface.py` 內)網格一致、labels 全落在 `surface` 內、labels 必須是表面版、embree 可用 | 違反即 raise |
""")
p = H / "RESULT_surface.md"
p.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[L.index("\n## 可見表面佔全部表面的比例\n"):]))
print(f"\n[存檔] {p}")
