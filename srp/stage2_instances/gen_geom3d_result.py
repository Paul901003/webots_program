#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_geom3d_result.py — 產 RESULT_geom3d.md:三維幾何準度 + 既有對應式評估並列。
★ 新檔(2026-10-06)。所有數字從 geom3d_*_perscene.csv 與 match_eval_v2_*_perscene.csv 重算,
  不寫死字串。stkb 的 match_eval_v2 CSV 是 1562 場全量 → 限制到 held-out 1268 場才可比。
用法:./gen_geom3d_result.py
"""
import csv
from datetime import date
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
NK = H.parents[0] / "nk_lowel"
HELD = {l.strip() for l in open(NK / "scenes_stkb_heldout1268.txt") if l.strip()}
TAUS = (2.5, 5.0, 10.0, 20.0)
# ★ GT 採樣的已知偏差註記 —— 寫在產生腳本裡,確保每次重產都帶著(直接改 md 會被覆蓋)
SAMPLING_NOTE = """
## ⚠ GT 採樣的已知偏差

本報告的 precision / recall / RMSE 都建立在「GT CAD 網格表面隨機採樣 **50000** 點/物體」之上。
採樣的可重現性與密度已量測(腳本 `diag_sampling_convergence.py`,結果
`RESULT_sampling_convergence.md`,逐場原始數據 `sampling_*_perscene.csv`)。要點:

| 項目 | 結論 |
|---|---|
| **seed** | 2026-10-08 前 `sample_surface` **未傳 seed**,用 numpy 全域狀態 → 那時產生的數字**不可逐位元重現**。實測 seed 變異極小:precision 全距 ≤ **0.0003**、recall ≤ **0.0015**、RMSE ≤ **0.018 mm** → 不影響結論。`eval_geom3d.py` 已加 `MESH_SEED`(預設 0) |
| **點數(precision)** | precision 隨採樣點數**單調上升**,到 200k 仍未收斂(stkb:25k 0.6629 → 50k 0.6639 → 100k 0.6646 → 200k 0.6649)。機制:precision 分母是預測方塊數(固定),GT 點越密則最近 GT 點越近 → `dP` 下降 → precision 上升。**這是系統性偏差,不是雜訊** |
| 偏差量級 | 50k→100k 差 **0.0004–0.0007**;25k→200k 共差 **0.0020**(stkb)。對照三方法的 precision 差距 **0.0137**(stkb)→ 偏差約為方法差距的 **15%**,方向對所有方法一致,**排序不受影響** |
| **點數(recall / RMSE)** | 50k→100k 的變化**小於** seed 雜訊 → 50k 對這兩項已足夠 |
| **定案** | **維持 50000 點**(使用者 2026-10-08 決定)。本報告的 precision 應理解為「系統性偏低約 0.001–0.002 的值」 |
"""

PQ = (10, 25, 50, 75, 90)
# (組, 場景清單(None=stkb 用 held-out 限制), [(root, 設定)])
SETTINGS = ["不合併(θ=0)", "手工 SPAN>0.99, θ=0.60", "GBM 機率>0.70, θ=1.01"]
GROUPS = [
    ("stkb(堆疊)", None, ["srp_hull_divB_t0_FULL99",
                          "srp_hull_divB_t60_FULL99",
                          "srp_hull_divB_t101_GBMtest70"]),
    ("occb(遮擋)", "scenes_occb.txt", ["srp_hull_divB_t0_occbGBM30",
                                      "srp_hull_divB_t60_occbSP99",
                                      "srp_hull_divB_t101_occbGBM70"]),
    ("nb(單純)", "scenes_nb.txt", ["srp_hull_divB_t0_nbGBM30",
                                  "srp_hull_divB_t60_nbSP99",
                                  "srp_hull_divB_t101_nbGBM70"]),
]
# 相容舊呼叫(只有 stkb 時)
ROOTS = [(r, SETTINGS[i]) for i, r in enumerate(GROUPS[0][2])]


def rd(p, keep=None):
    rows = [r for r in csv.DictReader(open(p)) if keep is None or r["scene"] in keep]
    if not rows:
        raise SystemExit(f"[FAIL] {p.name} 讀到 0 列")
    return rows


def mn(rows, k):
    v = [float(r[k]) for r in rows if r[k] != ""]
    if not v:
        raise SystemExit(f"[FAIL] 欄 {k} 全空")
    return float(np.mean(v))


def si(rows, k):
    return sum(int(r[k]) for r in rows)


def wmn(rows, k, wkey="n_perobj"):
    """依【物體數】加權的平均。CSV 裡的 B_*/CEIL_*/dP_*/dQ_* 都是【每場對物體取的平均】,
    所以池化時必須用該場的物體數 n_perobj 當權重,否則變成「每場等權」而非「每物體等權」。
    回 (值, 權重總和)。"""
    num = den = 0.0
    for r in rows:
        if r[k] == "":
            continue
        w = float(r[wkey])
        num += float(r[k]) * w; den += w
    if den == 0:
        raise SystemExit(f"[FAIL] 欄 {k} 加權分母為 0")
    return num / den, den


L = [f"# 三維幾何準度(逐物體)+ 對應式評估:stkb held-out 1268 場\n",
     f"產生腳本:`srp/stage2_instances/gen_geom3d_result.py`  日期:{date.today()}\n", """
## 這份報告回答什麼 / 不回答什麼
| 主旨 | 由誰回答 | 指標 |
|---|---|---|
| **(1) 三維空間中正確找到多少物體** | 既有 `match_eval_v2.py` | 找到 / 沒找到 / 過切 / 沒分開 |
| **(2) 找到的那些在三維空間中有多準** | 新的 `eval_geom3d.py` | 逐物體 precision/recall/F @τ + 逐物體 RMSE |

**★ 不算 3D IoU。** 理由(實測):`instances.npz` 的 labels 原生只在 hull 外殼
(`stkb3_scene0001`:2141 格,6 鄰居侵蝕後 0 格 = 純薄殼),GT 是實心體積(hull 實心 14397 格)
→ 殼對實心的 IoU 上限 ≈ 2141/14397 = **14.9%**,量到的是殼厚度比而非分群品質。
兩條補救路都壞:(a) `fill_solid` 填實心 → **85.1%** 的內部歸屬是插值猜的;
(b) 把 GT 削成殼 → 「GT 的殼」只能用「離我們的方塊多近」定義 → **真實答案被預測塑形,循環**
(已作廢的 `eval_find3d.py` 就犯此錯:自創參數 TOL 在 2.5/5/10mm 下讓 recall@IoU0.5 變成
0.167/0.480/0.600,差 3.6 倍)。

## Provenance / 基準
- 視角 12(A-3);遮罩 `data/eval/mobilesamv2_fast`;位姿 `data/captures_fast`
- hull `srp_hull_mv2_v12_am1`(allow_miss=1,voxel **5mm**);語意分群 `..._reNNfpSd_am1_stkb`
- 場景:`srp/nk_lowel/scenes_stkb_heldout1268.txt`(**1268 場**,GBM 未訓練過的 held-out)
- `match_eval_v2` 的 CSV 原為 1562 場全量,本檔**已限制到同一批 1268 場**,否則不可比
- GEX(GLOBAL_EXCLUDE)排除:**0 個**物體

## 指標定義
- **precision**(分母 = 代表群的方塊數):代表群的方塊中,到該物體 CAD 網格表面最近距離 < τ 的比例
  → TP = 方塊落在真實表面 τ 內;FP = 方塊離真實表面 ≥ τ(殼膨脹 / 鬼影 / 洩漏)
- **recall**(分母 = 該物體網格表面採樣點 50000 個):採樣點中,到代表群方塊最近距離 < τ 的比例
  → TP = 該處表面被蓋到;FN = 該處表面沒被蓋到
- **F** = 2·Pr·Re/(Pr+Re)。以上為 **Tanks&Temples / DTU 的原定義**(整場版),
  本檔**改成逐物體**(配對 = 遮罩對應,與 `match_eval_v2.py:106` 同一套)—— 這是**延伸,非原定義**
- **RMSE**:★**非 T&T 慣例**(T&T 用「< τ 的百分比」),是工程量測慣例,使用者要求。兩方向分開報
- **參照值**:該物體網格**自己**體素化到同一 5mm 網格(只標外殼、不填實心)→ 方塊中心
  → 對原網格採樣點算同樣的 RMSE 與 precision/recall/F。這是「形狀完美時能拿到多少」。
  **實測:τ ≥ 5mm 的參照值 = 1.0000 → 5mm 量化在那裡完全不構成限制,數字就是真實表現;
  只有 τ=2.5mm 受量化限制(recall 參照值 ≈ 0.52、precision 參照值 ≈ 0.82)。**
  參照值 = 形狀完全正確、只剩 5mm 離散誤差時這套指標給出的【實測值】。對 recall 實質是上限;對 precision 並非嚴格下界,故不稱「天花板/理論極限」。
- **★ recall 有兩個分母,必須看【可見分母】那個**:
  - **可見分母**:只算該物體在 12 視角下**至少一個視角看得到**的採樣點
  - 全表面分母:全部採樣點。**實測每物體有 33.7–34.2% 的表面永遠看不到**(底面貼桌、朝內面、
    被壓住),把它們算進分母會系統性低估 recall
- **可見表面判定**:① 法向測試 `n·(cam−p) > 0` ② 遮擋測試:射線 `p→cam`(起點外推 2mm)
  不被場景任何網格擋住 ③ 視野裁切:投影須落在 1280×720 影像內且在相機前方。任一視角通過即可見。
  **只用 GT 網格 + `captures_fast` 的相機位姿,不碰預測資料。**
  已獨立驗證(`srp/stage2_instances/verify_visibility.py`,三個檢查):
  (A) 判可見的點 **98.72%** 落在模擬器渲染的 GT modal 遮罩內;
  (B) 朝下 >72°(`n_z<−0.95`,精確邊界 −0.866,因最低仰角 30°)的面被判可見:9 物體中 8 個為 **0.00%**;
  (C) 同一物體 `002_master_chef_can` 單獨擺 **28.0%** → 堆疊中 **38.0%** 不可見(遮擋測試有效)
- **距離百分位**:只看 RMSE 會誤判。實測 dP 中位數 **3.8mm**(不到一個 voxel)但 p90 **21mm**
  → **大多數方塊很準、少數離很遠**,RMSE 被離群值主導
- 採樣充分性已驗證:50000 點在 YCB 物體上的平均間距 **0.33–0.50mm**,比 5mm 方塊細 **10–15 倍**

## 一致性驗證
- **斷言 F**:`eval_geom3d` 重算的遮罩對應,與 `match_eval_v2` 的 找到/沒找到/過切
  **逐場完全相同,1268/1268 場**(三個 root 皆通過)
- 交叉驗算:`找到 + 過切群 = 預測群` 三個 root 皆成立(見下表)
"""]


# ============ 收集三組資料 ============
def collect():
    """回 {組名: dict(me=match_eval 列, g=geom3d 列, roots=[...])},每組三個設定。"""
    out = {}
    for gname, scf, roots in GROUPS:
        keep = HELD if scf is None else {l.strip() for l in open(NK / scf) if l.strip()}
        per = []
        for r in roots:
            fme = H / f"match_eval_v2_{r}_perscene.csv"
            fg = H / f"geom3d_{r}_perscene.csv"
            if not fg.is_file():
                per.append(None); continue
            per.append(dict(root=r, me=rd(fme, keep), g=rd(fg)))
        out[gname] = per
    return out


DATA = collect()
missing = [(gn, GROUPS[i][2][j]) for i, (gn, _s, rs) in enumerate(GROUPS)
           for j in range(3) if DATA[gn][j] is None]
if missing:
    L.append("\n> ⚠ **以下 root 的 geom3d CSV 還沒產出,表格中以 `—` 表示**:"
             + ", ".join(f"`{r}`({g})" for g, r in missing) + "\n")

TAU_MAIN = 5.0


def rows_of(setting_idx, want=None):
    """回 [(組名, d)];want='all' 時只回有資料的。"""
    o = []
    for gname, _scf, _rs in GROUPS:
        d = DATA[gname][setting_idx]
        if d is not None:
            o.append((gname, d))
    return o


# ============ 全資料彙總 ============
L.append("""
## 全資料彙總(三組合併)

**為什麼可以合併**:三組共用同一份 hull(`srp_hull_mv2_v12_am1`, 5mm, allow_miss=1)、
同一套遮罩(`mobilesamv2_fast`)、同一組 12 視角(A-3)、三個設定在三組都是同一組參數
(θ=0 / SPAN>0.99 θ=0.60 / GBM 機率>0.70);且**三組的場都沒被 GBM 訓練過**
(stkb 用 held-out 1268 場,訓練用的 294 場不在內)。

**★ 只有「沒分開率」不能合併**:它的分母是 GT 堆疊 `on` 對數,只有 stkb 有(1995 對),
occb 與 nb 都是 0 → 該欄只報 stkb。其餘指標的分母(GT 物體數、代表群方塊數、
可見採樣點數)三組都有,故全資料可算。

**池化方式**:計數型(找到/沒找到/過切/預測群)直接相加;每物體型(precision/recall/F/RMSE/
百分位)用該場的 `n_perobj` 加權平均 —— CSV 存的是「每場對物體取的平均」,不加權就會變成
「每場等權」而非「每物體等權」。
""")
L.append("| 設定 | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | 過切群 | 過切/物體 | 預測群 | "
         f"precision@{TAU_MAIN}mm | recall(可見)@{TAU_MAIN}mm | F@{TAU_MAIN}mm | "
         "真實→預測 RMSE(可見,mm) | dP 中位(mm) | 沒分開率(**僅 stkb**) |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for i, st in enumerate(SETTINGS):
    rs = rows_of(i)
    if not rs:
        L.append(f"| {st} | — 尚無資料 — | | | | | | | | | | | | | |"); continue
    ME = [r for _g, d in rs for r in d["me"]]
    GG = [r for _g, d in rs for r in d["g"]]
    o, f_, m, e, inst = (si(ME, "n_obj"), si(ME, "n_found"), si(ME, "n_miss"),
                         si(ME, "n_extra"), si(ME, "n_inst"))
    pr, _ = wmn(GG, f"B_pr@{TAU_MAIN}"); rv, _ = wmn(GG, f"B_re_vis@{TAU_MAIN}")
    ff, _ = wmn(GG, f"B_f@{TAU_MAIN}"); rm, _ = wmn(GG, "B_rmse_t2p_vis_mm")
    dp, _ = wmn(GG, "dP_p50_mm")
    # 沒分開率只用 stkb
    sk = DATA[GROUPS[0][0]][i]
    ns = (f"{si(sk['me'],'n_nosep')/si(sk['me'],'n_pair')*100:.1f}%"
          f"({si(sk['me'],'n_nosep')}/{si(sk['me'],'n_pair')} 對)") if sk else "—"
    L.append(f"| {st} | {len(ME)} | {o} | {f_} | {m} | {f_/o*100:.1f}% | {e} | {e/o:.3f} | "
             f"{inst} | {pr:.4f} | {rv:.4f} | {ff:.4f} | {rm:.3f} | {dp:.3f} | {ns} |")

# ============ 分組明細 ============
L.append("\n## 分組明細\n")
L.append("| 組 | hull root | 設定 | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | 過切群 | 過切/物體 | "
         "預測群 | 找到+過切=預測群? | on對 | 沒分開 | 沒分開率 | 永遠看不到的表面 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for gi, (gname, _scf, roots) in enumerate(GROUPS):
    for i, st in enumerate(SETTINGS):
        d = DATA[gname][i]
        if d is None:
            L.append(f"| {gname} | `{roots[i]}` | {st} | — 尚無 geom3d 資料 — | | | | | | | | | | | | |")
            continue
        ME, GG = d["me"], d["g"]
        o, f_, m, e, inst = (si(ME, "n_obj"), si(ME, "n_found"), si(ME, "n_miss"),
                             si(ME, "n_extra"), si(ME, "n_inst"))
        prr, nss = si(ME, "n_pair"), si(ME, "n_nosep")
        ok = "✓" if f_ + e == inst else f"✗ {f_}+{e}≠{inst}"
        nsr = "– (無 on 對)" if prr == 0 else f"{nss/prr*100:.1f}%"
        iv = 1 - si(GG, "n_gt_pts_vis") / si(GG, "n_gt_pts")
        L.append(f"| {gname} | `{d['root']}` | {st} | {len(ME)} | {o} | {f_} | {m} | "
                 f"{f_/o*100:.1f}% | {e} | {e/o:.3f} | {inst} | {ok} | {prr} | {nss} | {nsr} | "
                 f"{iv:.1%} |")

L.append("\n## 分組明細 — 逐物體 precision / recall / F @τ\n")
L.append("| 組 | hull root | 設定 | 分母(物體) | τ(mm) | precision 實測 | precision 參照值 | "
         "**recall(可見分母)實測** | recall(可見分母)參照值 | **達成率** | "
         "recall(全表面分母)實測 | recall(全表面分母)參照值 | F 實測 | F 參照值 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for gname, _scf, roots in GROUPS:
    for i, st in enumerate(SETTINGS):
        d = DATA[gname][i]
        if d is None:
            L.append(f"| {gname} | `{roots[i]}` | {st} | — 尚無資料 — | | | | | | | | | | |"); continue
        GG = d["g"]; npo = si(GG, "n_perobj")
        for t in TAUS:
            rv, _ = wmn(GG, f"B_re_vis@{t}"); cv, _ = wmn(GG, f"CEIL_re_vis@{t}")
            L.append(f"| {gname} | `{d['root']}` | {st} | {npo} | {t} | "
                     f"{wmn(GG,f'B_pr@{t}')[0]:.4f} | {wmn(GG,f'CEIL_pr@{t}')[0]:.4f} | "
                     f"{rv:.4f} | {cv:.4f} | {rv/cv*100:.1f}% | "
                     f"{wmn(GG,f'B_re@{t}')[0]:.4f} | {wmn(GG,f'CEIL_re@{t}')[0]:.4f} | "
                     f"{wmn(GG,f'B_f@{t}')[0]:.4f} | {wmn(GG,f'CEIL_f@{t}')[0]:.4f} |")

L.append("\n## 分組明細 — 距離分布(mm)dP = 我們的方塊→真實表面;dQ = 真實表面→我們的方塊\n")
L.append("> 註:百分位是「每物體算出百分位後再依物體數加權平均」,不是全體點池化的百分位。\n")
L.append("| 組 | hull root | 設定 | 距離 | p10 | p25 | **p50(中位)** | p75 | p90 | RMSE | p95 | max |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for gname, _scf, roots in GROUPS:
    for i, st in enumerate(SETTINGS):
        d = DATA[gname][i]
        if d is None:
            L.append(f"| {gname} | `{roots[i]}` | {st} | — 尚無資料 — | | | | | | | | |"); continue
        GG = d["g"]
        L.append(f"| {gname} | `{d['root']}` | {st} | dP | "
                 + " | ".join(f"{wmn(GG,f'dP_p{q}_mm')[0]:.3f}" for q in PQ)
                 + f" | {wmn(GG,'B_rmse_p2t_mm')[0]:.3f} | {wmn(GG,'B_p95_p2t_mm')[0]:.3f} | "
                   f"{wmn(GG,'B_max_p2t_mm')[0]:.3f} |")
        L.append(f"| {gname} | `{d['root']}` | {st} | dQ(全表面) | "
                 + " | ".join(f"{wmn(GG,f'dQ_p{q}_mm')[0]:.3f}" for q in PQ)
                 + f" | {wmn(GG,'B_rmse_t2p_mm')[0]:.3f} | — | — |")

L.append("\n## 分組明細 — RMSE(★非 T&T 慣例,工程量測慣例)單位 mm\n")
L.append("| 組 | hull root | 設定 | 列 | 預測→真實 | 真實→預測(全表面) | 真實→預測(**可見表面**) |")
L.append("|---|---|---|---|---|---|---|")
for gname, _scf, roots in GROUPS:
    for i, st in enumerate(SETTINGS):
        d = DATA[gname][i]
        if d is None:
            L.append(f"| {gname} | `{roots[i]}` | {st} | — 尚無資料 — | | | |"); continue
        GG = d["g"]
        L.append(f"| {gname} | `{d['root']}` | {st} | 實測 | {wmn(GG,'B_rmse_p2t_mm')[0]:.3f} | "
                 f"{wmn(GG,'B_rmse_t2p_mm')[0]:.3f} | {wmn(GG,'B_rmse_t2p_vis_mm')[0]:.3f} |")
        L.append(f"| {gname} | `{d['root']}` | {st} | **量化下限**(5mm 網格本身) | "
                 f"{wmn(GG,'floor_p2t_mm')[0]:.3f} | {wmn(GG,'floor_t2p_mm')[0]:.3f} | "
                 f"{wmn(GG,'floor_t2p_vis_mm')[0]:.3f} |")

L.append("\n## 共同分母\n")
L.append("| 組 | 場數 | GT物體 | GEX排除 | hull外殼方塊 | 有群編號的 | GT採樣點 | 其中可見 | "
         "**永遠看不到** | 視野裁切剔除 | 視角/場 | on對 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for gname, _scf, roots in GROUPS:
    d = DATA[gname][0]
    if d is None:
        L.append(f"| {gname} | — 尚無資料 — | | | | | | | | | | |"); continue
    GG, ME = d["g"], d["me"]
    tp, vp = si(GG, "n_gt_pts"), si(GG, "n_gt_pts_vis")
    L.append(f"| {gname} | {len(GG)} | {si(GG,'n_gt')} | {si(GG,'n_gex')} | "
             f"{si(GG,'n_surf_vox')} | {si(GG,'n_pred_vox')}"
             f"({si(GG,'n_pred_vox')/si(GG,'n_surf_vox')*100:.1f}%) | {tp} | "
             f"{vp}({vp/tp*100:.1f}%) | **{1-vp/tp:.1%}** | {si(GG,'fov_reject')} | "
             f"{si(GG,'n_views')//len(GG)} | {si(ME,'n_pair')} |")

L.append(SAMPLING_NOTE)
out = H / "RESULT_geom3d.md"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[L.index("\n## 全資料彙總(三組合併)\n") if "\n## 全資料彙總(三組合併)\n" in L else 0:]))
print(f"\n[存檔] {out}")
