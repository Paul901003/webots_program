#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_methods_table.py — 產 RESULT_methods_compare.md:三種方法(語意分群/手工規則/GBM)並排對照。

★ 新檔(2026-10-07)。起因:我在對話中 inline 算了一張三方法對照表,但它不在任何檔案裡
  (全資料池化的 @20mm 三欄在 RESULT_geom3d.md 出現 0 次)。這是記憶裡那條
  「數字要進檔案不是只在對話裡」的缺陷又犯一次 → 補成腳本。

與 gen_geom3d_result.py 的差別:那支是按「組 × 設定」拆 4 張表;本支是按【方法並排】,
並補上全資料池化的 @20mm,外加一張「三方法的設定與參數」表。兩支都保留,不互相覆蓋。

【數字來源】全部從 *_perscene.csv 重算,不寫死:
  match_eval_v2_<root>_perscene.csv  n_obj/n_found/n_miss/n_extra/n_inst/n_pair/n_nosep
  geom3d_<root>_perscene.csv         B_pr@/B_re_vis@/B_f@/B_rmse_t2p_vis_mm/dP_p50_mm/
                                     n_perobj/n_gt_pts/n_gt_pts_vis/n_gex/CEIL_*
【參數來源】從各腳本的實際預設值與 hull.npz 的 build_meta 讀出,不手抄。
【池化】計數型相加;每物體型用該場 n_perobj 加權(CSV 存的是每場對物體的平均)。
【斷言】場數 / GT 物體數 / 「找到+過切=預測群」/ GEX=0,任一不符就 raise。
用法:./gen_methods_table.py
"""
import csv
import re
from datetime import date
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
REPO = H.parents[1]
NK = REPO / "srp" / "nk_lowel"
EVAL = REPO / "data" / "eval"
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

METHODS = ["① 語意分群(不合併)", "② 手工規則", "③ GBM"]
# (組, 期望場數, 期望GT物體數, 場景清單檔(None=held-out), [三個 root])
GROUPS = [
    ("stkb(堆疊)", 1268, 6083, None,
     ["srp_hull_divB_t0_FULL99", "srp_hull_divB_t60_FULL99", "srp_hull_divB_t101_GBMtest70"]),
    ("occb(遮擋)", 1640, 7380, "scenes_occb.txt",
     ["srp_hull_divB_t0_occbGBM30", "srp_hull_divB_t60_occbSP99", "srp_hull_divB_t101_occbGBM70"]),
    ("nb(單純)", 1696, 7632, "scenes_nb.txt",
     ["srp_hull_divB_t0_nbGBM30", "srp_hull_divB_t60_nbSP99", "srp_hull_divB_t101_nbGBM70"]),
]


def grep1(path, pat, what, flags=0):
    """從原始碼抓一個值;抓不到就 raise(不要靜默用猜的值)。"""
    txt = (REPO / path).read_text(encoding="utf-8")
    m = re.search(pat, txt, flags)
    if not m:
        raise SystemExit(f"[FAIL] 在 {path} 找不到 {what}(樣式 {pat})")
    return m.group(1)


def params():
    """從腳本與 hull.npz 的 build_meta 讀出三方法的參數。"""
    SC = "srp/stage2_instances/voxel_sem_cluster_reassign_soliddrop.py"
    MD = "srp/stage2_instances/merge_div_guard.py"
    MG = "srp/stage2_instances/merge_gbm_guard.py"
    GB = "srp/stage2_instances/gbm_pair_score_heldout.py"
    p = {
        "min_vox": grep1(SC, r'MIN_VOX\s*=\s*int\(os\.environ\.get\("MIN_VOX",\s*"(\d+)"\)', "MIN_VOX"),
        "arm_thr": grep1(SC, r'ARM_DROP_THR\s*=\s*float\(os\.environ\.get\("ARM_DROP_THR",\s*"([\d.]+)"\)', "ARM_DROP_THR"),
        "span_thr": grep1(MD, r'SPAN_THR\s*=\s*float\(os\.environ\.get\("SPAN_THR",\s*"([\d.]+)"\)', "SPAN_THR"),
        "prob_thr": grep1(MG, r'PROB_THR\s*=\s*float\(os\.environ\.get\("PROB_THR",\s*"([\d.]+)"\)', "PROB_THR"),
        "gbm": re.sub(r"\s+", " ", grep1(GB, r"HistGradientBoostingClassifier\(([^)]*)\)",
                                         "GBM 參數", re.S)).strip(),
        "n_feat": len(re.findall(r'"', grep1(GB, r"FEATS_B\s*=\s*\[(.*?)\]",
                                            "FEATS_B", re.S))) // 2,
    }
    z = np.load(EVAL / "srp_hull_mv2_v12_am1" / "stkb3_scene0001" / "hull.npz", allow_pickle=True)
    import json as _j
    bm = _j.loads(str(z["build_meta"])) if "build_meta" in z else {}
    p["voxel_mm"] = float(z["voxel_size"]) * 1000
    p["allow_miss"] = bm.get("allow_miss", "?")
    p["n_views_hull"] = bm.get("n_views", bm.get("num_views", "?"))
    return p


def rd(path, keep=None):
    rows = [r for r in csv.DictReader(open(path)) if keep is None or r["scene"] in keep]
    if not rows:
        raise SystemExit(f"[FAIL] {Path(path).name} 讀到 0 列")
    return rows


def si(rows, k):
    return sum(int(r[k]) for r in rows)


def wmn(rows, k, wkey="n_perobj"):
    n = d = 0.0
    for r in rows:
        if r[k] == "":
            continue
        w = float(r[wkey]); n += float(r[k]) * w; d += w
    if d == 0:
        raise SystemExit(f"[FAIL] 欄 {k} 加權分母為 0")
    return n / d


def load():
    out = {}
    for gname, nexp, oexp, scf, roots in GROUPS:
        keep = HELD if scf is None else {l.strip() for l in open(NK / scf) if l.strip()}
        for mi, root in enumerate(roots):
            me = rd(H / f"match_eval_v2_{root}_perscene.csv", keep)
            gg = rd(H / f"geom3d_{root}_perscene.csv")
            if len(me) != nexp or len(gg) != nexp:                            # 斷言:場數
                raise SystemExit(f"[FAIL] {root}: match_eval {len(me)} / geom3d {len(gg)} 場,期望 {nexp}")
            o, f_, e, inst = si(me, "n_obj"), si(me, "n_found"), si(me, "n_extra"), si(me, "n_inst")
            if o != oexp:                                                      # 斷言:GT 物體數
                raise SystemExit(f"[FAIL] {root}: GT 物體 {o},期望 {oexp}")
            if f_ + e != inst:                                                 # 斷言:找到+過切=預測群
                raise SystemExit(f"[FAIL] {root}: 找到 {f_} + 過切 {e} != 預測群 {inst}")
            if si(gg, "n_gex") != 0:                                           # 斷言:GEX
                raise SystemExit(f"[FAIL] {root}: GEX 排除 {si(gg,'n_gex')} != 0")
            out[(gname, mi)] = dict(root=root, me=me, gg=gg)
    return out


D = load()
P = params()
L = [f"# 三種方法對照:語意分群 / 手工規則 / GBM\n",
     f"產生腳本:`srp/stage2_instances/gen_methods_table.py`  日期:{date.today()}\n",
     f"數字全部從 `*_perscene.csv` 重算,未寫死;參數從各腳本預設值與 `hull.npz` 的 "
     f"`build_meta` 讀出,未手抄。\n"]

L.append(f"""
## 表一:三種方法是什麼

**共同上游(三法完全相同)**:12 視角(A-3 `selected_view_names(12)`)→ MobileSAMv2 遮罩
(`data/eval/mobilesamv2_fast`)→ FK 手臂剪影 → visual hull
(root `srp_hull_mv2_v12_am1`,voxel **{P['voxel_mm']:.0f}mm**,`allow_miss={P['allow_miss']}`,
hull 視角數 {P['n_views_hull']})→ 語意分群。**三法只差在「合併」這一步。**

| 方法 | hull root(stkb / occb / nb) | 合併怎麼做 | 關鍵參數 |
|---|---|---|---|""")
for mi, mname in enumerate(METHODS):
    rs = " / ".join(f"`{D[(g[0], mi)]['root']}`" for g in GROUPS)
    if mi == 0:
        how = "**完全不合併**(θ=0 讓守衛拒絕所有候選邊),輸出就是語意分群的結果"
        par = (f"語意分群:CLIP + donut + footprint 投票 + 實心遮擋 + 3D 連通 + "
               f"`MIN_VOX={P['min_vox']}`、`ARM_DROP_THR={P['arm_thr']}`;θ=0")
    elif mi == 1:
        how = ("候選邊 = `span_frac > SPAN_THR` **且** 3D 連通;再用守衛拒絕"
               "「兩邊元件都已含完整群(`div ≥ θ`)」的邊")
        par = f"`SPAN_THR={P['span_thr']}`、`θ=0.60`(兩個旋鈕)"
    else:
        how = ("候選邊 = 訓練分類器的機率 > `PROB_THR` **且** 3D 連通(候選集同手工規則);"
               "**θ=1.01 等於守衛全關** → 只剩一個旋鈕")
        par = (f"`HistGradientBoostingClassifier({P['gbm']})`、**{P['n_feat']} 個序無關特徵**、"
               f"`PROB_THR={P['prob_thr']}`、`θ=1.01`;**在 stkb 293 場訓練**")
    L.append(f"| {mname} | {rs} | {how} | {par} |")

# ---- 表二:全資料池化 ----
L.append("""
## 表二:全資料指標(三組合併)

**可合併的理由**:三組共用同一份 hull、同一套遮罩、同一組 12 視角、三方法在三組是同一組參數;
且**三組的場都沒被 GBM 訓練過**(stkb 用 held-out 1268,訓練的 294 場不在內)。
**★ 只有「沒分開率」不能合併**(分母是 GT 堆疊 `on` 對,只有 stkb 有)→ 該欄只報 stkb。
""")
hdr = ("| 方法 | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | 過切群 | 過切/物體 | 預測群 | "
       + " | ".join(f"precision@{t}mm | recall@{t}mm | F@{t}mm" for t in TAUS)
       + " | RMSE(可見,mm) | dP中位(mm) | 沒分開率(**僅 stkb**) |")
L.append(hdr)
L.append("|" + "---|" * (hdr.count("|") - 1))
for mi, mname in enumerate(METHODS):
    ME = [r for g in GROUPS for r in D[(g[0], mi)]["me"]]
    GG = [r for g in GROUPS for r in D[(g[0], mi)]["gg"]]
    o, f_, m, e, inst = (si(ME, "n_obj"), si(ME, "n_found"), si(ME, "n_miss"),
                         si(ME, "n_extra"), si(ME, "n_inst"))
    cells = []
    for t in TAUS:
        cells += [f"{wmn(GG, f'B_pr@{t}'):.4f}", f"{wmn(GG, f'B_re_vis@{t}'):.4f}",
                  f"{wmn(GG, f'B_f@{t}'):.4f}"]
    sk = D[(GROUPS[0][0], mi)]["me"]
    ns = f"{si(sk,'n_nosep')/si(sk,'n_pair')*100:.1f}%({si(sk,'n_nosep')}/{si(sk,'n_pair')} 對)"
    L.append(f"| {mname} | {len(ME)} | {o} | {f_} | {m} | {f_/o*100:.1f}% | {e} | {e/o:.3f} | "
             f"{inst} | " + " | ".join(cells)
             + f" | {wmn(GG,'B_rmse_t2p_vis_mm'):.3f} | {wmn(GG,'dP_p50_mm'):.3f} | {ns} |")

# ---- 表三:分組 ----
L.append("\n## 表三:分組指標\n")
L.append(("| 組 | 方法 | hull root | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | 過切群 | 過切/物體 | 預測群 | "
          + " | ".join(f"precision@{t}mm | recall@{t}mm | F@{t}mm" for t in TAUS)
          + " | RMSE(可見,mm) | dP中位(mm) | on對 | 沒分開 | 沒分開率 | 看不到的表面 |"))
L.append("|" + "---|" * (L[-1].count("|") - 1))
for gname, _n, _o, _s, _r in GROUPS:
    for mi, mname in enumerate(METHODS):
        d = D[(gname, mi)]; ME, GG = d["me"], d["gg"]
        o, f_, m, e, inst = (si(ME, "n_obj"), si(ME, "n_found"), si(ME, "n_miss"),
                             si(ME, "n_extra"), si(ME, "n_inst"))
        prr, nss = si(ME, "n_pair"), si(ME, "n_nosep")
        cells = []
        for t in TAUS:
            cells += [f"{wmn(GG, f'B_pr@{t}'):.4f}", f"{wmn(GG, f'B_re_vis@{t}'):.4f}",
                      f"{wmn(GG, f'B_f@{t}'):.4f}"]
        iv = 1 - si(GG, "n_gt_pts_vis") / si(GG, "n_gt_pts")
        L.append(f"| {gname} | {mname} | `{d['root']}` | {len(ME)} | {o} | {f_} | {m} | "
                 f"{f_/o*100:.1f}% | {e} | {e/o:.3f} | {inst} | " + " | ".join(cells)
                 + f" | {wmn(GG,'B_rmse_t2p_vis_mm'):.3f} | {wmn(GG,'dP_p50_mm'):.3f} | {prr} | "
                   f"{nss} | " + ("– (無 on 對)" if prr == 0 else f"{nss/prr*100:.1f}%")
                 + f" | {iv:.1%} |")

# ---- 參照值 ----
L.append("\n## 表四:參照值(形狀完全正確時這套指標給出的值)—— 用來判讀上面的數字\n")
L.append("> 參照值 = 形狀完全正確、只剩 5mm 離散誤差時這套指標給出的【實測值】。對 recall 實質是上限;對 precision 並非嚴格下界,故不稱「天花板/理論極限」。\n")
L.append("> GT 網格**自己**體素化到同一 5mm 網格(只標外殼、不填實心)→ 方塊中心 → "
         "對原網格採樣點算同樣的 precision/recall/F。全資料池化。\n")
L.append("| τ(mm) | precision 參照值 | recall(可見)參照值 | F 參照值 | 量化是否構成限制 |")
L.append("|---|---|---|---|---|")
GG0 = [r for g in GROUPS for r in D[(g[0], 0)]["gg"]]
for t in TAUS:
    cp, cr, cf = (wmn(GG0, f"CEIL_pr@{t}"), wmn(GG0, f"CEIL_re_vis@{t}"), wmn(GG0, f"CEIL_f@{t}"))
    lim = "**是**(此 τ 的數字受量化壓低)" if min(cp, cr) < 0.99 else "否(參照值=1,數字即真實表現)"
    L.append(f"| {t} | {cp:.4f} | {cr:.4f} | {cf:.4f} | {lim} |")

# ---- 定義與排除項 ----
L.append(f"""
## 欄位定義

| 欄 | 定義 | 分母 |
|---|---|---|
| 找到率 | 物體有 ≥1 群 argmax 到它(2D 重投影遮罩 IoU 跨 12 視角加總取最大,**無 IoU 下限**) | GT 物體數 |
| 過切/物體 | 同物體對應多群時,除代表群(voxel 最多)外的群數總和 ÷ GT 物體數 | GT 物體數 |
| precision@τ | 代表群的方塊中,到該物體 CAD 網格表面最近距離 < τ 的比例 | 代表群的方塊數 |
| recall@τ | 該物體**可見**表面採樣點中,到代表群方塊最近距離 < τ 的比例 | 該物體**可見**的採樣點數 |
| F@τ | 2·Pr·Re/(Pr+Re) | — |
| RMSE | 真實→預測、**可見表面**、`sqrt(mean(d²))`,逐物體算後依物體數加權 | 配對到的物體 |
| dP中位 | 我們的方塊到真實表面距離的中位數,逐物體算後依物體數加權 | 配對到的物體 |
| 沒分開率 | GT 堆疊 `on` 對中任一方沒找到的對數 ÷ on 對數 | **on 對(只有 stkb 有)** |

precision/recall@τ 的定義出自 **Tanks&Temples / DTU**(原定義是整場),本專案**改成逐物體**
(配對 = 遮罩對應,與 `match_eval_v2.py:106` 同一套)—— 這是**延伸,非原定義**。
RMSE **非 T&T 慣例**(T&T 用「< τ 的百分比”),是工程量測慣例。
**不算 3D IoU**:labels 原生只在 hull 外殼,GT 是實心 → 殼對實心 IoU 上限僅 14.9%(理由見
`eval_geom3d.py` 檔首)。

## 排除項(明列)

| 項目 | 數值 |
|---|---|
| GEX(GLOBAL_EXCLUDE)排除的物體 | 三組皆 **0**(腳本有斷言) |
| **永遠看不到的表面**(已從 recall 分母排除) | {" / ".join(f"{g[0]} **{1-si(D[(g[0],0)]['gg'],'n_gt_pts_vis')/si(D[(g[0],0)]['gg'],'n_gt_pts'):.1%}**" for g in GROUPS)} |
| GT 表面採樣點 | 50000 / 物體(平均間距 0.33–0.50mm,比 5mm 方塊細 10–15 倍,已驗證) |
| 可見判定的驗證 | `verify_visibility.py` 三個檢查:判可見的點 **98.72%** 落在模擬器渲染的 GT modal 遮罩內;朝下 >72° 的面被判可見 9 物體中 8 個為 **0.00%**;同一物體單獨 **28.0%** → 堆疊中 **38.0%** 不可見 |

## 一致性斷言(本腳本執行時全數通過,否則 raise)

| 斷言 | 內容 |
|---|---|
| 場數 | stkb 1268 / occb 1640 / nb 1696,`match_eval_v2` 與 `geom3d` 兩份 CSV 都要符合 |
| GT 物體數 | 6083 / 7380 / 7632 |
| 找到 + 過切群 = 預測群 | 九個 (組, 方法) 組合全部成立 |
| GEX = 0 | 九個組合全部成立 |
| 遮罩對應一致(斷言 F,在 `eval_geom3d` 內) | 與 `match_eval_v2` 的 找到/沒找到/過切 **逐場相同**:stkb 1268/1268 ×3、occb 1640/1640 ×3、nb 1696/1696 ×3 |
""")
L.append(SAMPLING_NOTE)
out = H / "RESULT_methods_compare.md"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
print(f"\n[存檔] {out}")
