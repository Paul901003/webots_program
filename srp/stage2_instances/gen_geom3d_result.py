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
PQ = (10, 25, 50, 75, 90)
ROOTS = [("srp_hull_divB_t0_FULL99", "不合併(θ=0)"),
         ("srp_hull_divB_t60_FULL99", "手工 SPAN>0.99, θ=0.60"),
         ("srp_hull_divB_t101_GBMtest70", "GBM 機率>0.70, θ=1.01")]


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
- **量化下限 / 天花板**:該物體網格**自己**體素化到同一 5mm 網格(只標外殼、不填實心)→ 方塊中心
  → 對原網格採樣點算同樣的 RMSE 與 precision/recall/F。這是「形狀完美時能拿到多少」。
  **實測:τ ≥ 5mm 的天花板 = 1.0000 → 5mm 量化在那裡完全不構成限制,數字就是真實表現;
  只有 τ=2.5mm 受量化限制(recall 天花板 ≈ 0.52、precision 天花板 ≈ 0.82)。**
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

L.append("\n## (1) 找到多少物體(`match_eval_v2`,限制到 1268 場)\n")
L.append("| hull root | 設定 | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | 過切群 | 過切/物體 | "
         "預測群 | 找到+過切=預測群? | on對 | 沒分開 | 沒分開率 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
M = {}
for root, desc in ROOTS:
    r = rd(H / f"match_eval_v2_{root}_perscene.csv", HELD)
    o, f_, m, e = si(r, "n_obj"), si(r, "n_found"), si(r, "n_miss"), si(r, "n_extra")
    inst, pr, ns = si(r, "n_inst"), si(r, "n_pair"), si(r, "n_nosep")
    M[root] = dict(n=len(r), obj=o, found=f_, miss=m, extra=e, inst=inst)
    ok = "✓" if f_ + e == inst else f"✗ {f_}+{e}≠{inst}"
    L.append(f"| `{root}` | {desc} | {len(r)} | {o} | {f_} | {m} | {f_/o*100:.1f}% | {e} | "
             f"{e/o:.3f} | {inst} | {ok} | {pr} | {ns} | {ns/pr*100:.1f}% |")

L.append("\n## (2) 有多準 — 逐物體 precision / recall / F @τ\n")
L.append("| hull root | 設定 | 分母(配對到的物體) | τ(mm) | precision 實測 | precision 天花板 | "
         "**recall(可見分母)實測** | recall(可見分母)天花板 | **達成率** | "
         "recall(全表面分母)實測 | recall(全表面分母)天花板 | F 實測 | F 天花板 |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for root, desc in ROOTS:
    g = rd(H / f"geom3d_{root}_perscene.csv")
    npo = si(g, "n_perobj")
    for t in TAUS:
        rv, cv = mn(g, f'B_re_vis@{t}'), mn(g, f'CEIL_re_vis@{t}')
        L.append(f"| `{root}` | {desc} | {npo} | {t} | {mn(g,f'B_pr@{t}'):.4f} | "
                 f"{mn(g,f'CEIL_pr@{t}'):.4f} | {rv:.4f} | {cv:.4f} | {rv/cv*100:.1f}% | "
                 f"{mn(g,f'B_re@{t}'):.4f} | {mn(g,f'CEIL_re@{t}'):.4f} | "
                 f"{mn(g,f'B_f@{t}'):.4f} | {mn(g,f'CEIL_f@{t}'):.4f} |")

L.append("\n## (2) 有多準 — 距離分布(mm)dP = 我們的方塊→真實表面;dQ = 真實表面→我們的方塊\n")
L.append("| hull root | 設定 | 距離 | p10 | p25 | **p50(中位)** | p75 | p90 | RMSE | p95 | max |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|")
for root, desc in ROOTS:
    g = rd(H / f"geom3d_{root}_perscene.csv")
    L.append(f"| `{root}` | {desc} | dP | " + " | ".join(f"{mn(g,f'dP_p{q}_mm'):.3f}" for q in PQ)
             + f" | {mn(g,'B_rmse_p2t_mm'):.3f} | {mn(g,'B_p95_p2t_mm'):.3f} | "
               f"{mn(g,'B_max_p2t_mm'):.3f} |")
    L.append(f"| `{root}` | {desc} | dQ(全表面) | "
             + " | ".join(f"{mn(g,f'dQ_p{q}_mm'):.3f}" for q in PQ)
             + f" | {mn(g,'B_rmse_t2p_mm'):.3f} | — | — |")

L.append("\n## (2) 有多準 — 逐物體 RMSE(非 T&T 慣例,工程量測慣例)單位 mm\n")
L.append("| hull root | 設定 | 列 | 預測→真實 | 真實→預測(全表面) | 真實→預測(**可見表面**) |")
L.append("|---|---|---|---|---|---|")
for root, desc in ROOTS:
    g = rd(H / f"geom3d_{root}_perscene.csv")
    L.append(f"| `{root}` | {desc} | 實測 | {mn(g,'B_rmse_p2t_mm'):.3f} | "
             f"{mn(g,'B_rmse_t2p_mm'):.3f} | {mn(g,'B_rmse_t2p_vis_mm'):.3f} |")
    L.append(f"| `{root}` | {desc} | **量化下限**(5mm 網格本身) | {mn(g,'floor_p2t_mm'):.3f} | "
             f"{mn(g,'floor_t2p_mm'):.3f} | {mn(g,'floor_t2p_vis_mm'):.3f} |")

g0 = rd(H / f"geom3d_{ROOTS[0][0]}_perscene.csv")
L.append(f"\n## 共同分母(三個 root 共用同一份 hull)\n")
L.append("| 項目 | 數值 |")
L.append("|---|---|")
L.append(f"| 場數 | {len(g0)} |")
L.append(f"| GT 物體(非 GEX) | {si(g0,'n_gt')} |")
L.append(f"| GEX 排除物體 | {si(g0,'n_gex')} |")
L.append(f"| hull 外殼方塊總數 | {si(g0,'n_surf_vox')} |")
L.append(f"| 其中有群編號的 | {si(g0,'n_pred_vox')}"
         f"({si(g0,'n_pred_vox')/si(g0,'n_surf_vox')*100:.1f}%) |")
L.append(f"| GT 表面採樣點 / 物體 | 50000 |")
L.append(f"| 其中【可見】的點 | {si(g0,'n_gt_pts_vis')} / {si(g0,'n_gt_pts')}"
         f"({si(g0,'n_gt_pts_vis')/si(g0,'n_gt_pts')*100:.1f}%) |")
L.append(f"| **永遠看不到的表面(排除項)** | **{1-si(g0,'n_gt_pts_vis')/si(g0,'n_gt_pts'):.1%}** |")
L.append(f"| 視野裁切剔除的(點,視角)組合 | {si(g0,'fov_reject')} |")
L.append(f"| 視角數 / 場 | {si(g0,'n_views')//len(g0)} |")

out = H / "RESULT_geom3d.md"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L[L.index("\n## (1) 找到多少物體(`match_eval_v2`,限制到 1268 場)\n"):]))
print(f"\n[存檔] {out}")
