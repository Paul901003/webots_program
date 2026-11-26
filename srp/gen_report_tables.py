#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_report_tables.py — 產報告用的兩張總體表(CSV)。

★ 新檔(2026-10-12)。唯讀:只讀既有評估輸出,**不重跑任何評估、不碰任何 data/eval root**。
每個數字都當場從來源 CSV 重算(不寫死),一致性檢查任一不過就 raise。

輸出:
  srp/RESULT_table_cluster_mixing.csv  表1 語意分群混群程度(總體)
  srp/RESULT_table_hull_accuracy.csv   表2 hull 準度 recall@3D-IoU0.5 / mIoU(總體)
  srp/RESULT_table_notes.md            兩張表的分母/基準/provenance/排除項註記

來源與基準(★寫進 CSV 的 source 欄,報告請一併引用):
  表1 data/eval/_diag/cluster_purity/cluster_purity_{perscene,perinst,perobject}.csv
      產生者 srp/stage4_probe/cluster_purity_eval.py
      基準:舊資料集 367 場 / 1276 GT 物體;SAM=mobilesamv2_fast、ROOT=srp_hull_semcluster_clip、
            SEM_THR=0.40、A-3 12 視角、HIT_IOU=0.6。量的是**遮罩層**分群,不是體素層。
  表2 data/eval/mv2_eval_summary_iou0.5.csv 的「全體」列
      欄位組與 srp/stage2_instances/eval.py 輸出一致(3D IoU Hungarian 配對)。
      基準:舊資料集 364 場 / 1273 GT 物體(無 n1),12 視角,semcluster **未經 GNN/GBM 合併**。
      ⚠ provenance 缺口:該彙總檔(2026-08-03)grep 全 repo 找不到產生腳本、per-scene 明細
        亦不存在 → **無法重建**,也無法確認各方法讀的是哪個 root、是否都已 fill_solid 填實心。

⚠ 兩張表皆為**舊資料集**,平衡資料集(nb/occb/stkb 共 4898 場)沒有對應量測。
⚠ 兩張表皆**未排除 GLOBAL_EXCLUDE**(skillet_lid / windex / colored_wood_blocks / dice)。

用法: ./srp/gen_report_tables.py
"""
import csv
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
CP = REPO / "data" / "eval" / "_diag" / "cluster_purity"
MV2 = REPO / "data" / "eval" / "mv2_eval_summary_iou0.5.csv"
OUT1 = REPO / "srp" / "RESULT_table_cluster_mixing.csv"
OUT2 = REPO / "srp" / "RESULT_table_hull_accuracy.csv"
OUTN = REPO / "srp" / "RESULT_table_notes.md"

SRC1 = "data/eval/_diag/cluster_purity/*.csv (srp/stage4_probe/cluster_purity_eval.py)"
SRC2 = "data/eval/mv2_eval_summary_iou0.5.csv"
BASIS1 = ("舊資料集367場;SAM=mobilesamv2_fast;ROOT=srp_hull_semcluster_clip;"
          "SEM_THR=0.40;A-3 12視角;HIT_IOU=0.6;遮罩層;未排除GLOBAL_EXCLUDE")
BASIS2 = ("舊資料集364場(無n1);12視角;semcluster未經GNN/GBM合併;"
          "3D IoU Hungarian;未排除GLOBAL_EXCLUDE")


def rd(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def wavg(rows, key, wkey):
    v = np.array([float(r[key]) for r in rows])
    w = np.maximum(np.array([float(r[wkey]) for r in rows]), 1e-9)
    return float(np.average(v, weights=w))


def table1():
    PS, PI, PO = (rd(CP / f"cluster_purity_{k}.csv") for k in ("perscene", "perinst", "perobject"))
    # ── 一致性檢查(fail loud)──
    if len(PS) != 367 or len(PI) != 367:
        raise SystemExit(f"[FAIL] perscene {len(PS)} / perinst {len(PI)},期望各 367 場")
    if len(PO) != 1276:
        raise SystemExit(f"[FAIL] perobject {len(PO)} 列,期望 1276 個 GT 物體")
    s1, s2 = {r["scene"] for r in PS}, {r["scene"] for r in PI}
    if s1 != s2:
        raise SystemExit(f"[FAIL] perscene/perinst 場景集合不同,差 {len(s1 ^ s2)} 場")
    s3 = {r["scene"] for r in PO}
    if not s3 <= s1:
        raise SystemExit(f"[FAIL] perobject 有 {len(s3 - s1)} 場不在 perscene 內")

    n_cl = int(sum(float(r["n_clusters"]) for r in PS))
    n_mx = int(round(sum(float(r["mixed_rate_cl"]) * float(r["n_clusters"]) for r in PS)))
    n_lab = int(sum(float(r["n_labeled"]) for r in PS))
    n_inst = sum(int(r["n_inst"]) for r in PI)
    n_minst = sum(int(r["n_mixed_inst"]) for r in PI)
    con = [r for r in PO if r["contaminated"] == "1"]
    unc = [r for r in PO if r["contaminated"] != "1"]
    if len(con) + len(unc) != len(PO):
        raise SystemExit("[FAIL] contaminated 欄位有第三種值")
    fr = lambda L: float(np.mean([int(r["found"]) for r in L]))

    R = [("遮罩層", "群數", "—", n_cl),
         ("遮罩層", "有GT標籤的遮罩數", "—", n_lab),
         ("遮罩層", "混群數(群內遮罩跨≥2個GT物體)", f"{n_cl} 群", n_mx),
         ("遮罩層", "混群率", f"{n_cl} 群", n_mx / n_cl),
         ("遮罩層", "weighted_purity(每群主物佔比;遮罩加權)", f"{n_lab} 遮罩", wavg(PS, "weighted_purity", "n_labeled")),
         ("遮罩層", "homogeneity", f"{n_lab} 遮罩", wavg(PS, "homogeneity", "n_labeled")),
         ("遮罩層", "completeness", f"{n_lab} 遮罩", wavg(PS, "completeness", "n_labeled")),
         ("遮罩層", "v_measure", f"{n_lab} 遮罩", wavg(PS, "vmeasure", "n_labeled")),
         ("遮罩層", "ARI", f"{n_lab} 遮罩", wavg(PS, "ARI", "n_labeled")),
         ("遮罩層", "NMI", f"{n_lab} 遮罩", wavg(PS, "NMI", "n_labeled")),
         ("遮罩層", "contamination(遮罩落在主物≠自己的群)", f"{n_lab} 遮罩", wavg(PS, "contamination", "n_labeled")),
         ("遮罩層", "masks_in_mixed_frac(遮罩落在混群內)", f"{n_lab} 遮罩", wavg(PS, "masks_in_mixed_frac", "n_labeled")),
         ("遮罩層", "obj_overseg(每GT物體被拆到幾個群)", f"{len(PO)} 物體", wavg(PS, "obj_overseg", "n_labeled")),
         ("實例層", "實例總數", "—", n_inst),
         ("實例層", "混群實例數(來源遮罩跨≥2個GT物體)", f"{n_inst} 實例", n_minst),
         ("實例層", "混群實例率", f"{n_inst} 實例", n_minst / n_inst),
         ("物體層", "受污染物體數", f"{len(PO)} 物體", len(con)),
         ("物體層", "污染率", f"{len(PO)} 物體", len(con) / len(PO)),
         ("物體層", "受污染者 found@0.6", f"{len(con)} 物體", fr(con)),
         ("物體層", "未污染者 found@0.6", f"{len(unc)} 物體", fr(unc))]

    with open(OUT1, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer", "metric", "denominator", "value", "n_scene", "n_gt_object", "basis", "source"])
        for lay, met, den, val in R:
            v = f"{val:.3f}" if isinstance(val, float) else str(val)
            w.writerow([lay, met, den, v, 367, len(PO), BASIS1, SRC1])
    print(f"[存檔] {OUT1}  ({len(R)} 列)")
    return dict(n_cl=n_cl, n_mx=n_mx, n_inst=n_inst, n_minst=n_minst,
                n_obj=len(PO), n_con=len(con))


def table2():
    M = rd(MV2)
    tot = [r for r in M if r["group"] == "全體"]
    if len(tot) != 6:
        raise SystemExit(f"[FAIL] 『全體』列有 {len(tot)} 筆,期望 6 個方法")
    for r in tot:
        if int(r["n_scene"]) != 364 or int(r["sum_gt"]) != 1273:
            raise SystemExit(f"[FAIL] {r['method']}: n_scene={r['n_scene']} sum_gt={r['sum_gt']},"
                             " 期望 364 / 1273")
        rr = int(r["sum_found"]) / int(r["sum_gt"])
        if abs(rr - float(r["recall"])) > 0.01:
            raise SystemExit(f"[FAIL] {r['method']}: recall 場平均 {r['recall']} 與"
                             f" 總數比 {rr:.3f} 差 >0.01")
        if int(r["sum_pred"]) - int(r["sum_found"]) != int(r["phantom"]):
            raise SystemExit(f"[FAIL] {r['method']}: sum_pred-sum_found != phantom")
    NAME = {"semcluster": "semcluster(語意分群)", "semvote": "semvote(語意投票)",
            "sempaper": "sempaper(論文法)", "cg": "cg(ConceptGraphs 逐視角)",
            "base": "base(3D 連通元件 baseline)", "cgbatch": "cgbatch(ConceptGraphs 全域批次)"}
    if set(NAME) != {r["method"] for r in tot}:
        raise SystemExit(f"[FAIL] 方法名不符:{sorted({r['method'] for r in tot})}")
    tot.sort(key=lambda r: -float(r["recall"]))
    with open(OUT2, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["method", "n_scene", "sum_gt", "sum_pred", "sum_found", "phantom",
                    "recall_at_3diou_0.5", "recall_sum_ratio", "precision", "mean_iou",
                    "basis", "source"])
        for r in tot:
            w.writerow([NAME[r["method"]], r["n_scene"], r["sum_gt"], r["sum_pred"],
                        r["sum_found"], r["phantom"], r["recall"],
                        f"{int(r['sum_found'])/int(r['sum_gt']):.3f}",
                        r["precision"], r["mean_iou"], BASIS2, SRC2])
    print(f"[存檔] {OUT2}  ({len(tot)} 列)")
    return tot


def notes(t1, t2):
    L = ["# 報告兩張總體表 —— 分母 / 基準 / provenance / 排除項", "",
         f"產生者:`srp/gen_report_tables.py`(唯讀,所有數字當場從來源 CSV 重算)", "",
         "## 表1 `RESULT_table_cluster_mixing.csv` — 語意分群混群程度", "",
         f"- **分母**:群 {t1['n_cl']} 個 / 實例 {t1['n_inst']} 個 / GT 物體 {t1['n_obj']} 個;"
         "純度類指標以 `n_labeled`(有 GT 標籤的遮罩數)加權。",
         f"- **基準**:{BASIS1}",
         f"- **provenance**:{SRC1}",
         "- **量了什麼**:用 GT(modal IoU>0.5)給每張 SAM 遮罩貼 GT 物體標籤後評分群。"
         "**遮罩層,不是體素層。**",
         f"- **關鍵落差**:遮罩層混群率 {t1['n_mx']}/{t1['n_cl']} = {t1['n_mx']/t1['n_cl']:.3f}"
         f",傳到實例層變 {t1['n_minst']}/{t1['n_inst']} = {t1['n_minst']/t1['n_inst']:.3f}(分母不同)。",
         "- ⚠ **未排除 GLOBAL_EXCLUDE**(skillet_lid / windex / colored_wood_blocks / dice)。",
         "- ⚠ **舊資料集 367 場,不是平衡資料集**(nb/occb/stkb 共 4898 場);平衡資料集沒有此量測。",
         "", "## 表2 `RESULT_table_hull_accuracy.csv` — hull 準度(recall@3D-IoU 0.5 / mIoU)", "",
         f"- **分母**:GT 物體 {t2[0]['sum_gt']} 個 / {t2[0]['n_scene']} 場。",
         f"- **基準**:{BASIS2}",
         f"- **provenance**:{SRC2}",
         "- **量了什麼**:預測 instance ↔ GT 物體以 3D IoU 做 Hungarian 最佳配對"
         "(`srp/stage2_instances/eval.py`)。`recall` = 配對 IoU ≥ 0.50 的 GT 數 / GT 總數;"
         "`precision` = 命中數 / 預測實例數;`mean_iou` = 配對 mIoU;`phantom` = 過檢實例數。",
         "- `recall`/`precision`/`mean_iou` 是**場平均**;`recall_sum_ratio` 欄為總數比,兩者差 <0.01(已斷言)。",
         "- ⚠ **未排除 GLOBAL_EXCLUDE**。",
         "- ⚠ **舊資料集 364 場(無 n1),不是平衡資料集**;平衡資料集沒有任何 3D IoU 評估。",
         "- ⚠ 這是 **semcluster 未經 GNN/GBM 合併**的結果。",
         "- ⚠ **provenance 缺口**:來源彙總檔(2026-08-03)grep 全 repo 找不到產生腳本、"
         "per-scene 明細亦不存在 → **無法重建**,也無法確認各方法讀的是哪個 root、"
         "是否都已 `fill_solid.py` 填實心。欄位組與 `eval.py` 輸出完全相同是唯一佐證。", ""]
    OUTN.write_text("\n".join(L), encoding="utf-8")
    print(f"[存檔] {OUTN}")


if __name__ == "__main__":
    t1 = table1()
    t2 = table2()
    notes(t1, t2)
    print("✓ 一致性檢查全過")
