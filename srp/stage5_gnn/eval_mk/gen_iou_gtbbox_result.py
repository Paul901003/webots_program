#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_iou_gtbbox_result.py — 讀 data/eval/srp_iou_gtbbox/<tag>_<stage>_meta.json,寫 RESULT_iou_gtbbox_occmalisBCEmpdp005.md(新檔,2026-12-12)。
數字全部來自 eval_iou_gtbbox.py 的 meta;本檔只排版。
"""
import json
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
D = REPO / "data" / "eval" / "srp_iou_gtbbox"
OUT = Path(__file__).resolve().parent / "RESULT_iou_gtbbox_occmalisBCEmpdp005.md"
TAGS = [("occmalisBCEmpdp005", "0"), ("occmalisBCEmpdp005s1", "1"), ("occmalisBCEmpdp005s2", "2")]
STAGES = [("merge", "模型直接的結果(網路合併 p>0.9)", "srp_hull_divB_t101_{tag}p9_{{g}}", "預測有群號(>0)的 voxel"),
          ("final", "後處理完的結果(長框→清 <50→重長框;下游用)", "srp_hull_predbboxgrow_{tag}p9_drop50_{{g}}", "hull occupancy")]
G = ("stkb", "occb", "nb")

L = ["# 網路實例 vs 訓練用 GT 長框:3D IoU 一對一評估(正式模型三個 seed)", "",
     f"- 產生:`srp/stage5_gnn/eval_mk/gen_iou_gtbbox_result.py`,{datetime.now().isoformat(timespec='seconds')};數據 `data/eval/srp_iou_gtbbox/<tag>_<段>_{{obj,inst,scene}}.csv` 與 `_meta.json`(`eval_iou_gtbbox.py` 產)。",
     "- 場景:`srp/stage5_gnn/scenes_mk_4350.txt`(4,350 場);GEX 物體在此資料 0 個;無其他排除。預測皆為 5-fold 交叉驗證輸出(每場由沒訓練過它的 fold 模型打分)。",
     "- GT:`srp_hull_gtbboxgrow_am1`(訓練標籤同一份);GT 的 0/重疊/邊界不算任何物體;GT 物體數 = labelmap 數(該段 voxel 集合內 0 voxel 的物體仍算分母,計為漏)。",
     "- IoU = |實例 ∩ 物體| / |實例 ∪ 物體|(voxel);Hungarian 一對一(IoU 總和最大),IoU ≥ 門檻才算對;門檻 0.5、0.25 取自 ScanNet 官方評估程式 `evaluate_semantic_instance.py`。",
     "- ⚠ 與 ScanNet 的差別:我們的實例沒有信心分數,所以不算 AP、不用依分數貪婪配對,改報 recall/precision/F1;不設最小尺寸(流程本身已清掉 <50 voxel 的實例)。",
     "- 後處理段的預測重疊 voxel 給 overlap_members 成員中 inst_zc 最高者(同下游夾取規則,使用者 11-27);邊界與未涵蓋不算任何實例。使用者 2026-12-12 定:兩段都報、後處理用此規則。",
     "- 一致性:每場斷言 grid/shape/occupancy 相同、實例數與物體數 = labelmap;每組斷言 對+漏 = 物體、對+多 = 實例;自我測試(預測 = GT)15 場 recall/precision = 1.0;模型直接段 stkb3_scene0001 IoU 矩陣用集合法獨立重算相同。", ""]
for st, title, root, vox in STAGES:
    L += [f"## {title}", "", f"- 預測 root:`{root.format(tag='<tag>')}`;評估 voxel 集合:{vox}。", ""]
    for th in ("@0.5", "@0.25"):
        L += [f"### IoU 門檻 {th[1:]}", "",
              "| seed | tag | 組 | 場 | GT 物體 | 預測實例 | 評估 voxel | 重疊改派 voxel | 預測其他 voxel | GT 其他 voxel | 段內 0 voxel 的 GT 物體 | 對 | 漏 | 多 | recall | precision | F1 | 平均 IoU(對的) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for tag, sd in TAGS:
            m = json.loads((D / f"{tag}_{st}_meta.json").read_text())
            if m["stage"] != st or m["n_scenes"] != 4350: raise ValueError(f"{tag} {st}: meta 不符")
            for g in G:
                v = m["summary"][g]; t = v[th]
                L.append(f"| {sd} | {tag} | {g} | {v['scenes']:,} | {v['gt']:,} | {v['pred']:,} | {v['occ_vox']:,} | {v['overlap_resolved_vox']:,} | {v['pred_other_vox']:,} | {v['gt_other_vox']:,} | {v['gt_zero_obj']:,} | {t['tp']:,} | {t['fn']:,} | {t['fp']:,} | {t['recall']:.4f} | {t['precision']:.4f} | {t['f1']:.4f} | {t['mean_iou_tp']:.4f} |")
        L.append("")
L += ["## 欄位說明", "",
      "- 對 = 一對一配對且 IoU ≥ 門檻;漏 = GT 物體沒有配到 IoU ≥ 門檻的實例;多 = 預測實例沒有配到 IoU ≥ 門檻的物體。",
      "- 重疊改派 voxel:後處理段標成重疊、依夾取規則改給最高成員的 voxel 數。預測其他 voxel:預測端不屬於任何實例的 voxel(未涵蓋、邊界)。",
      "- GT 其他 voxel:GT 端 0/重疊/邊界。段內 0 voxel 的 GT 物體:該物體在此段評估 voxel 集合內一個 GT voxel 都沒有(必為漏)。"]
OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
print(OUT)
