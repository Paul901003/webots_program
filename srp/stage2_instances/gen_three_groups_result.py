#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""產 RESULT_three_groups_final.md:三種場景類型(stkb/occb/nb)× 兩種合併法的最終指標。

★ 新檔(2026-10-04)。所有數字從 match_eval_v2 的 *_perscene.csv 重算,不寫死字串。
★ 基準一致性:stkb 的手工規則 root(FULL60/FULL99)是 1562 場全量,但 GBM 只在
  1268 場 held-out 上評估 → 本腳本把 stkb 的所有列【限制到 scenes_stkb_heldout1268.txt】
  的同一批場,否則不可比。occb/nb 兩法都是全組,不需限制。

輸入:srp/stage2_instances/match_eval_v2_<root>_perscene.csv
      欄位 scene, n_obj, n_found, n_miss, n_extra, n_inst, rep_iou, n_pair, n_nosep
輸出:srp/stage2_instances/RESULT_three_groups_final.md
用法:./gen_three_groups_result.py
"""
import csv
from pathlib import Path
from datetime import date

H = Path(__file__).resolve().parent
NK = H.parents[0] / "nk_lowel"
HELD = {l.strip() for l in open(NK / "scenes_stkb_heldout1268.txt") if l.strip()}

def agg(tag, keep=None):
    f = H / f"match_eval_v2_{tag}_perscene.csv"
    if not f.is_file():
        return None
    d = dict(n=0, obj=0, found=0, miss=0, extra=0, inst=0, pair=0, nosep=0)
    ious = []
    for r in csv.DictReader(open(f)):
        if keep is not None and r["scene"] not in keep:
            continue
        d["n"] += 1
        for k, c in (("obj","n_obj"),("found","n_found"),("miss","n_miss"),
                     ("extra","n_extra"),("inst","n_inst"),("pair","n_pair"),("nosep","n_nosep")):
            d[k] += int(r[c])
        if float(r["rep_iou"]) > 0:
            ious.append(float(r["rep_iou"]))
    d["iou"] = sum(ious)/len(ious) if ious else 0.0
    return d

# (組, 期望場數, 是否限制到 held-out, [(root, 設定說明)])
GROUPS = [
 ("stkb(堆疊)", 1268, True, [
   ("srp_hull_divB_t0_FULL99",   "未合併基準(θ=0)"),
   ("srp_hull_divB_t20_FULL99",  "手工 SPAN>0.99, θ=0.20"),
   ("srp_hull_divB_t30_FULL99",  "手工 SPAN>0.99, θ=0.30"),
   ("srp_hull_divB_t40_FULL99",  "手工 SPAN>0.99, θ=0.40"),
   ("srp_hull_divB_t50_FULL99",  "手工 SPAN>0.99, θ=0.50"),
   ("srp_hull_divB_t60_FULL99",  "手工 SPAN>0.99, θ=0.60"),
   ("srp_hull_divB_t70_FULL99",  "手工 SPAN>0.99, θ=0.70"),
   ("srp_hull_divB_t80_FULL99",  "手工 SPAN>0.99, θ=0.80"),
   ("srp_hull_divB_t101_FULL99", "手工 SPAN>0.99, θ=1.01(全合併極限)"),
   ("srp_hull_divB_t40_FULL60",  "手工 SPAN>0.60, θ=0.40"),
   ("srp_hull_divB_t101_FULL60", "手工 SPAN>0.60, θ=1.01(全合併極限)"),
   ("srp_hull_divB_t101_GBMtest30", "GBM P>0.30, θ=1.01"),
   ("srp_hull_divB_t101_GBMtest50", "GBM P>0.50, θ=1.01"),
   ("srp_hull_divB_t101_GBMtest70", "GBM P>0.70, θ=1.01"),
   ("srp_hull_divB_t101_GBMtest90", "GBM P>0.90, θ=1.01"),
 ]),
 ("occb(遮擋)", 1640, False, [
   ("srp_hull_divB_t0_occbGBM30",   "未合併基準(θ=0)"),
   ("srp_hull_divB_t40_occbSP60",   "手工 SPAN>0.60, θ=0.40"),
   ("srp_hull_divB_t60_occbSP99",   "手工 SPAN>0.99, θ=0.60"),
   ("srp_hull_divB_t101_occbGBM30", "GBM P>0.30, θ=1.01"),
   ("srp_hull_divB_t101_occbGBM50", "GBM P>0.50, θ=1.01"),
   ("srp_hull_divB_t101_occbGBM70", "GBM P>0.70, θ=1.01"),
   ("srp_hull_divB_t101_occbGBM90", "GBM P>0.90, θ=1.01"),
 ]),
 ("nb(單純)", 1696, False, [
   ("srp_hull_divB_t0_nbGBM30",   "未合併基準(θ=0)"),
   ("srp_hull_divB_t40_nbSP60",   "手工 SPAN>0.60, θ=0.40"),
   ("srp_hull_divB_t60_nbSP99",   "手工 SPAN>0.99, θ=0.60"),
   ("srp_hull_divB_t101_nbGBM30", "GBM P>0.30, θ=1.01"),
   ("srp_hull_divB_t101_nbGBM50", "GBM P>0.50, θ=1.01"),
   ("srp_hull_divB_t101_nbGBM70", "GBM P>0.70, θ=1.01"),
   ("srp_hull_divB_t101_nbGBM90", "GBM P>0.90, θ=1.01"),
 ]),
]

# pair 層級(從各組步驟6 的日誌數字;此處只記錄,不重算)
PAIR = [
 ("stkb held-out 1268 場", 9933, 6509, 3424, "0.9576", "0.8592"),
 ("occb 1640 場",          8299, 8164,  135, "0.8297", "0.8366"),
 ("nb 1696 場",            8688, 8571,  117, "0.8298", "0.8692"),
]

L = []
L.append("# 三種場景類型的最終指標:GBM 分類器 vs 手工規則\n")
L.append(f"產生腳本:`srp/stage2_instances/gen_three_groups_result.py`  產生日期:{date.today()}\n")
L.append("""
## Provenance / 基準
- 視角 12(A-3 `selected_view_names(12)`);遮罩 `data/eval/mobilesamv2_fast`;位姿 `data/captures_fast`
- hull `srp_hull_mv2_v12_am1`(allow_miss=1);語意分群 `srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}`
- GBM:`HistGradientBoostingClassifier(max_iter=300, lr=0.06, max_depth=4)`,11 個序無關特徵,
  **只在 stkb 的 293 場上訓練** → occb 與 nb 是跨場景類型測試
- **★ stkb 的所有列都限制到 `scenes_stkb_heldout1268.txt` 的 1268 場**(手工規則原本跑 1562 場全量,
  GBM 只在 1268 場 held-out 上評估;不限制就不可比)
- GEX(GLOBAL_EXCLUDE)排除:三組皆 **0**

## 欄位定義
- **場數** = 實際評估的場景數;**GT物體** = 非 GEX 的 GT 物體數(比例的分母)
- **找到 / 沒找到** = 物體有 ≥1 群 argmax 到它 / 有 0 群(= 被併進別人群裡,或上游從未給它群)
- **找到率** = 找到 ÷ GT物體
- **過切群數** = 同一物體對應多群時,除代表群(voxel 最多)外的群數總和;**過切/物體** = ÷ GT物體
- **inst數** = 每場平均 instance 數
- **代表群mIoU** = ★**2D 重投影 IoU,不是 3D、不是 amodal**(2026-10-04 更正,先前本檔誤寫為
  「vs GT amodal 的 3D IoU」)。實際算法見 `match_eval_v2.py:100-122` + `build_vis_index_v2.py:75`:
  代表群的表面 voxel 投影到各視角成 2D 遮罩,與該物體的 **GT modal 遮罩**
  (`data/labels/<場>/actual/annotations.json`)算 2D IoU,再對「該物體 GT 面積 > 0 的視角」取平均。
  ⚠ 既有結論指出 2D 指標不可用於跨方法排序(不同 voxel 選取規則會偏);本表各列**共用同一份 hull
  與同一套表面 voxel**,只有分群不同,所以內部可比,但**不可拿去和文獻的 3D mask AP 對照**。
- ⚠ 本專案目前**沒有任何 3D voxel IoU 的最終指標**;要和文獻(ScanNet mask AP)對照必須另算
- **on對 / 沒分開 / 沒分開率** = GT 堆疊 `on` 對數 / 其中任一方沒找到的對數 / 比值
- ⚠ **occb 與 nb 的 on 對 = 0 → 沒分開率無定義(`–`)**,錯併只能從「沒找到」欄看。
  **沒分開率只有 stkb 可量**,這是「全場景正確」這個說法的實際量測限制
- ⚠ 沒找到有兩種來源:**合併造成的錯併**,以及**合併前(θ=0)就沒找到**(上游 hull/語意分群漏掉)。
  看「比 θ=0 多出多少」才是合併的責任
""")

hdr = ("| hull root | 設定 | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | 過切群數 | 過切/物體 "
       "| inst數 | 代表群mIoU | on對 | 沒分開 | 沒分開率 |")
sep = "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
for gname, nexp, restrict, roots in GROUPS:
    L.append(f"\n## {gname}\n")
    L.append(hdr); L.append(sep)
    for root, desc in roots:
        a = agg(root, HELD if restrict else None)
        if a is None:
            L.append(f"| `{root}` | {desc} | — 缺 perscene CSV — | | | | | | | | | | | |"); continue
        if a["n"] != nexp:
            raise SystemExit(f"[FAIL] {root}: 評估 {a['n']} 場,期望 {nexp} 場 → 基準不一致,停止")
        nsr = "–" if a["pair"] == 0 else f"{a['nosep']/a['pair']*100:.1f}%"
        L.append(f"| `{root}` | {desc} | {a['n']} | {a['obj']} | {a['found']} | {a['miss']} | "
                 f"{a['found']/a['obj']*100:.1f}% | {a['extra']} | {a['extra']/a['obj']:.3f} | "
                 f"{a['inst']/a['n']:.2f} | {a['iou']:.3f} | {a['pair']} | {a['nosep']} | {nsr} |")

L.append("\n## 對層級(合併決策本身的難度);來源:各組步驟6 的 `*_6*gbm.log`\n")
L.append("| 母體 | 候選對(conn3d) | 該併(正類) | 不該併(負類) | 負類佔比 | GBM held-out AUC | `span_frac` 單特徵 AUC |")
L.append("|---|---|---|---|---|---|---|")
for pop, tot, pos, neg, ag, asf in PAIR:
    L.append(f"| {pop} | {tot} | {pos} | {neg} | {neg/tot*100:.1f}% | {ag} | {asf} |")

out = H / "RESULT_three_groups_final.md"
out.write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
