#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_gtbbox_support_height.py — 若網路完美學會長框真值,支撐物還會不會被鬼影撐高?

★ 新檔(2026-11-25,使用者確認規格)。唯讀;arm worktree 的檔只讀不改。
拿什麼:
  arm  closedform/diag_pp_grasp_height.json、diag_pp_grasp_block.json(題目、被夾物/支撐物節點、GT 頂高)
       closedform/diag_surface_labels_all.json(arm 算好的 c4 數字,本檔重算後逐列斷言相同)
       sg_pred_common_c4.py(INST_ROOTS、scenes();import 只讀)
       data/eval/llm_label_pp_shapes_c4/<場>/shapes.json(節點 → c4 群號)
  c4   srp_hull_divB_t101_{c4pbnlr1e490,occbc4pbnlr1e490,nbc4pbnlr1e490}/<場>/instances.npz
  真值 srp_hull_gtbboxgrow_am1/<場>/instances.npz(labelmap 由 GT 物體名對標籤;N+1/N+2 不屬任何物體)
  hull srp_hull_mv2_v12_am1/<場>/hull.npz(surface)
做什麼(逐題逐支撐物;篩選與迴圈照 arm diag_surface_labels_all.py 一字不改):
  三種 voxel 集合:c4(表面標籤,同 arm)/ 真值·表面 / 真值·全部(含內部)。每種算 arm 的四個量:
    上緣 = grid_min_z + (最高層 + 1) × voxel_size
    支撐物上緣 − 支撐物 GT 頂(mm)、支撐物上緣 − 被夾物 GT 頂(mm)
    支撐物 voxel 中心高於 GT 頂的比例、被夾物 voxel 落在支撐物外框內的比例(被夾物用同一種集合)
一致性檢查(raise):c4 重算值與 arm json 逐列完全相同、列數相同;GT 名在 labelmap;網格相同。
輸出:srp/stage4_probe/RESULT_gtbbox_support_height.md、diag_gtbbox_support_height_rows.csv
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARMX = Path("/home/cho/webots_program_arm/llm_label/experiments/task_design_20261115")
CF = ARMX / "closedform"
sys.path.insert(0, str(ARMX))
import sg_pred_common_c4 as C4            # noqa: E402

EVAL = REPO / "data" / "eval"
GT = "srp_hull_gtbboxgrow_am1"
HULL = "srp_hull_mv2_v12_am1"


def metrics(si, ti, gmin, vs, sup_top, obj_top):
    top = float(gmin[2] + (si[:, 2].max() + 1) * vs); lo, hi = si.min(0), si.max(0)
    return dict(n_sup=int(len(si)), n_tgt=int(len(ti)),
                above=int((gmin[2] + (si[:, 2] + 0.5) * vs > sup_top).sum()),
                top_minus_gt_mm=round((top - sup_top) * 1000, 1),
                top_minus_obj_mm=round((top - obj_top) * 1000, 1),
                tgt_in_box=int(np.all((ti >= lo) & (ti <= hi), 1).sum()) if len(ti) else 0)


def main():
    Hr = json.loads((CF / "diag_pp_grasp_height.json").read_text())["rows"]
    Br = json.loads((CF / "diag_pp_grasp_block.json").read_text())["rows"]
    ARM = json.loads((CF / "diag_surface_labels_all.json").read_text())["rows"]
    if [(r["key"], r["scene"]) for r in Hr] != [(r["key"], r["scene"]) for r in Br]:
        raise RuntimeError("兩檔列順序不符")
    allsc = C4.scenes(); rows = []
    for h, b in zip(Hr, Br):
        if not (h["group"] == "lift_fail" or (h["group"] == "成功" and h["pp_backoff_cat"] == "support")):
            continue
        sc = h["scene"]
        z = np.load(C4.EVAL / C4.INST_ROOTS[allsc[sc]] / sc / "instances.npz")
        lab, gmin, vs = z["labels"], z["grid_min"].astype(float), float(z["voxel_size"])
        shp = {n["id"]: n for n in json.loads((C4.EVAL / "llm_label_pp_shapes_c4" / sc / "shapes.json").read_text())["nodes"]}
        gz = np.load(EVAL / GT / sc / "instances.npz"); gl = gz["labels"]
        hz = np.load(EVAL / HULL / sc / "hull.npz"); surf = hz["surface"].astype(bool)
        if gl.shape != lab.shape or surf.shape != lab.shape or not np.allclose(gz["grid_min"], gmin) \
                or not np.allclose(hz["grid_min"], gmin) or float(gz["voxel_size"]) != vs:
            raise ValueError(f"{sc}: 網格不一致")
        n2i = {v: int(k) for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
        if h["obj"] not in n2i:
            raise KeyError(f"{sc}: 被夾物 {h['obj']} 不在真值 labelmap")
        ti_c4 = np.argwhere(lab == shp[b["pp_x"]]["label"])
        tg = gl == n2i[h["obj"]]
        ti_gs, ti_ga = np.argwhere(tg & surf), np.argwhere(tg)
        for s in h["pp_sup"]:
            if s["gt"] is None:
                continue
            if s["gt"] not in n2i:
                raise KeyError(f"{sc}: 支撐物 {s['gt']} 不在真值 labelmap")
            si_c4 = np.argwhere(lab == shp[s["pred"]]["label"])
            sg = gl == n2i[s["gt"]]
            r = dict(group=h["group"], key=h["key"], scene=sc, obj=h["obj"], sup=s["gt"])
            for tag, si, ti in (("c4", si_c4, ti_c4), ("gt_surf", np.argwhere(sg & surf), ti_gs), ("gt_all", np.argwhere(sg), ti_ga)):
                if not len(si):
                    raise RuntimeError(f"{sc} {tag}: 支撐物無 voxel")
                for k, v in metrics(si, ti, gmin, vs, s["gt_top"], h["obj_top"]).items():
                    r[f"{tag}_{k}"] = v
            rows.append(r)
    if len(rows) != len(ARM):
        raise AssertionError(f"列數 {len(rows)} != arm {len(ARM)}")
    for r, a in zip(rows, ARM):
        pairs = (("c4_n_sup", "n_sup_surface"), ("c4_n_tgt", "n_tgt_surface"), ("c4_above", "n_sup_surface_above_gt"),
                 ("c4_top_minus_gt_mm", "sup_surface_top_minus_gt_mm"), ("c4_top_minus_obj_mm", "sup_surface_top_minus_obj_top_mm"),
                 ("c4_tgt_in_box", "tgt_surface_in_sup_box"))
        if (r["key"], r["sup"]) != (a["key"], a["sup"]) or any(r[x] != a[y] for x, y in pairs):
            raise AssertionError(f"c4 重算與 arm 不同:{r['scene']} {r['key']} {r['sup']}")
    with open(HERE / "diag_gtbbox_support_height_rows.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    L = ["# 長框真值下的支撐物高度(若網路完美學會真值,支撐物還會不會被撐高)\n",
         f"- 產生:`srp/stage4_probe/diag_gtbbox_support_height.py`,{datetime.now().isoformat(timespec='seconds')}。數字從來源重算。",
         "- 題目與 GT 頂高:arm `closedform/diag_pp_grasp_height.json` / `diag_pp_grasp_block.json`;篩選與公式照 arm `diag_surface_labels_all.py`。",
         f"- c4 重算值與 arm `diag_surface_labels_all.json` **逐列完全相同**({len(rows)} 列,已斷言)。",
         f"- 真值:`{GT}`(框內鬼影算該物體);hull:`{HULL}`;c4:`srp_hull_divB_t101_*c4pbnlr1e490`。",
         "- 三種集合:c4 = c4 表面標籤(同 arm);真值·表面 = 真值標籤 ∩ hull 表面;真值·全部 = 真值標籤(含內部)。",
         "\n> ⚠ 排除項:支撐物沒對到 GT 的不計(同 arm;夾空組 4 個);occb6_scene0362 無支撐物不出現;真值的重疊/邊界 voxel 不屬任何物體。\n",
         "| 組 | 列數 | 集合 | 上緣−支撐物GT頂 mm 中位(25%~75%) | 上緣−被夾物GT頂 mm 中位(25%~75%) | 高於GT頂比例 中位(25%~75%) | 被夾物在支撐物外框內比例 中位(25%~75%) | 上緣高於GT頂>20mm 題數 |",
         "|---|---|---|---|---|---|---|---|"]
    for g, gn in (("lift_fail", "夾空"), ("成功", "成功但被支撐物逼退")):
        v = [r for r in rows if r["group"] == g]
        for tag, tn in (("c4", "c4"), ("gt_surf", "真值·表面"), ("gt_all", "真值·全部")):
            def qq(a, pct=False):
                a = np.asarray(a, float) * (100 if pct else 1)
                return f"{np.median(a):.1f}（{np.percentile(a,25):.1f}～{np.percentile(a,75):.1f}）" + ("%" if pct else "")
            L.append(f"| {gn} | {len(v)} | {tn} | {qq([r[tag+'_top_minus_gt_mm'] for r in v])} | {qq([r[tag+'_top_minus_obj_mm'] for r in v])} | "
                     f"{qq([r[tag+'_above']/r[tag+'_n_sup'] for r in v], True)} | {qq([r[tag+'_tgt_in_box']/max(r[tag+'_n_tgt'],1) for r in v], True)} | "
                     f"{sum(r[tag+'_top_minus_gt_mm'] > 20 for r in v)} |")
    L.append("\n## 真值·表面 上緣仍高於支撐物 GT 頂 >20 mm 的列\n")
    L.append("| 組 | 場景 | 被夾物 | 支撐物 | c4 上緣−GT頂 | 真值·表面 上緣−GT頂 | 真值·全部 上緣−GT頂 | Webots(真值) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in sorted([r for r in rows if r["gt_surf_top_minus_gt_mm"] > 20], key=lambda r: -r["gt_surf_top_minus_gt_mm"]):
        L.append(f"| {r['group']} | {r['scene']} | {r['obj']} | {r['sup']} | {r['c4_top_minus_gt_mm']} | {r['gt_surf_top_minus_gt_mm']} | "
                 f"{r['gt_all_top_minus_gt_mm']} | `SRP_VIZ_ARGS=\"{r['scene']} 1 {GT} surface grayfill bbox\"` |")
    (HERE / "RESULT_gtbbox_support_height.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
