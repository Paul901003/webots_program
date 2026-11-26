#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_maskclustering_hull.py — 在同一批場景、同一份真值上,並排比較 語意分群 / c4 / MaskClustering v1 / v2。

★ 新檔(2026-11-25)。唯讀;寫 srp/stage4_probe/RESULT_maskclustering_hull.md。
真值:srp_hull_gtbboxgrow_am1,只取 hull 表面 voxel;重疊(N+1)/邊界(N+2)當 0。
指標(群純度、逐物體洩漏%)= stack_leak_nosep.label_stats(既有定義,不改);另列:
  實例數(含真值的群)、GT 物體數、沒找到 = 不是任何群多數物體的 GT 物體數、
  過切 = Σ_物體 max(0, 以它為多數的群數 − 1)、有群號的表面 voxel 比例(分母 = 有真值的非 GEX 表面 voxel)。
排除:GEX 物體不計;多數為 GEX 的群不計純度。
用法:./eval_maskclustering_hull.py <場景清單檔> [輸出檔名,預設 RESULT_maskclustering_hull.md]
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
sys.path.insert(0, str(HERE))
import stack_leak_nosep as SL            # noqa: E402
import group_purity_gtbbox as GP         # noqa: E402

EVAL = REPO / "data" / "eval"
METHODS = [("語意分群(合併前)", lambda g: GP.PRE[g]), ("c4(GNN 合併後)", lambda g: GP.POST[g]),
           ("MaskClustering v1(照原樣)", lambda g: "srp_hull_maskclust_v1_am1"),
           ("MaskClustering v2(多遮罩歸像素多者)", lambda g: "srp_hull_maskclust_v2_am1")]


def short(n):
    return n.split("_", 1)[-1]


def main():
    scenes = Path(sys.argv[1]).read_text().split()
    RV = {m: dict(lc=[], fr=[], lk=[], un=[], ow=[], den=0) for m, _ in METHODS}   # 只取可見表面 voxel
    R = {m: dict(pur=[], w=[], leak=[], lc=[], fr=[], un=[], ow=[], n_inst=0, n_obj=0, missed=0, over=0, lab=0, tot=0) for m, _ in METHODS}
    per_scene = []
    for sc in scenes:
        g = GP.grp(sc)
        gz = np.load(EVAL / GP.GT / sc / "instances.npz"); meta = json.loads(str(gz["build_meta"]))
        i2n = {int(k): v for k, v in meta["labelmap"].items()}; N = len(i2n)
        surf = np.load(EVAL / GP.HULL / sc / "hull.npz")["surface"].astype(bool)
        gt = gz["labels"].astype(np.int32).copy(); gt[~surf] = 0; gt[(gt == N + 1) | (gt == N + 2)] = 0
        gex = [k for k, v in i2n.items() if short(v) in GP.GEX]
        objs = [o for o in np.unique(gt[gt > 0]) if o not in gex]
        row = {"scene": sc, "n_gt_obj": len(objs)}
        cz = np.load(EVAL / "srp_voxel_clipidx_am1" / sc / "clipidx.npz"); vox = np.array(np.nonzero(surf)).T
        if int(cz["n_surf"]) != len(vox):
            raise ValueError(f"{sc}: clipidx n_surf 不符")
        vis = np.zeros_like(surf); vis[tuple(vox[np.unique(cz["e_p"][(cz["e_first"] > 0) & cz["e_feat_ok"]])].T)] = True
        gtv = gt.copy(); gtv[~vis] = 0
        dens = []
        for mname, root in METHODS:
            lab = np.load(EVAL / root(g) / sc / "instances.npz")["labels"]
            if lab.shape != gt.shape:
                raise ValueError(f"{sc} {mname}: 網格不符")
            st = SL.label_stats(gt, lab, i2n)
            r = R[mname]; doms = []
            for i, d in st["dom"].items():
                if d in gex:
                    continue
                doms.append(d)
                m = (lab == i) & (gt > 0)
                r["pur"].append(st["purity"](i)); r["w"].append(int(m.sum()))
            r["n_inst"] += len(doms); r["n_obj"] += len(objs)
            r["missed"] += sum(1 for o in objs if o not in doms)
            r["over"] += sum(max(0, doms.count(o) - 1) for o in objs)
            for o in objs:
                pp = st["per"][o]
                r["leak"].append(pp["leak_frac"]); r["lc"].append(pp["largest_correct_frac"])
                r["fr"].append(pp["fragment_frac"]); r["un"].append(pp["unassigned_frac"]); r["ow"].append(pp["tot"])
            sv = SL.label_stats(gtv, lab, i2n); dv = 0
            for o, pp in sv["per"].items():
                if o in gex:
                    continue
                q = RV[mname]; q["lc"].append(pp["largest_correct_frac"]); q["fr"].append(pp["fragment_frac"])
                q["lk"].append(pp["leak_frac"]); q["un"].append(pp["unassigned_frac"]); q["ow"].append(pp["tot"]); dv += pp["tot"]
            RV[mname]["den"] += dv; dens.append((sum(r["ow"][-len(objs):]) if objs else 0, dv))
            ng = (gt > 0) & ~np.isin(gt, gex)
            r["lab"] += int((ng & (lab > 0)).sum()); r["tot"] += int(ng.sum())
            row[mname] = (len(doms), sum(1 for o in objs if o not in doms))
        if len(set(dens)) != 1:
            raise AssertionError(f"{sc}: 各方法分母不同 {dens}")
        per_scene.append(row)
    L = ["# MaskClustering 套到免深度 visual hull:與語意分群 / c4 並排比較\n",
         f"- 產生:`srp/stage4_probe/eval_maskclustering_hull.py`,{datetime.now().isoformat(timespec='seconds')};場景清單 {len(scenes)} 場"
         "(stkb3_scene0001~0020、occb 前 10、nb 前 10)。",
         "- MaskClustering 移植:`srp/stage4_probe/maskclustering_hull.py`(PKU-EPIC/MaskClustering @ eb2d41c;分群與後處理函式直接 import 不改、md5 記在 build_meta;"
         "遮罩→點改用 z-buffer 最前表面 voxel,見該檔 docstring 與 `srp/stage5_gnn/NOTES_maskclustering_code_walkthrough_20261125.md`)。",
         "- v1 = 照原樣(同視角多遮罩的 voxel 算 boundary point 全域排除);v2 = 本專案改動(多遮罩時歸給像素最多那張)。",
         f"- 真值:`{GP.GT}`,只取 hull 表面;指標 `stack_leak_nosep.label_stats`。",
         "\n> ⚠ 排除項:GEX 物體不計;多數為 GEX 的群不計純度。MaskClustering 只給可見表面 voxel 群號,內部與不可見表面一律沒有標籤(讀程式碼已知)。\n",
         "| 方法 | 實例數(有真值的群) | GT 物體數 | 沒找到 | 過切 | 有群號的表面 voxel 比例 | 純度 p5 | p10 | p25 | 中位 | voxel 加權平均 | 洩漏 p75 | p90 | p95 | 平均 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for mname, _ in METHODS:
        r = R[mname]; p = np.array(r["pur"]); w = np.array(r["w"]); l = np.array(r["leak"])
        qp = np.percentile(p, [5, 10, 25, 50]); ql = np.percentile(l, [75, 90, 95])
        L.append(f"| {mname} | {r['n_inst']} | {r['n_obj']} | {r['missed']} | {r['over']} | {r['lab']/r['tot']:.3f} | "
                 + " | ".join(f"{x:.3f}" for x in qp) + f" | {(p*w).sum()/w.sum():.3f} | " + " | ".join(f"{x:.3f}" for x in ql) + f" | {l.mean():.3f} |")
    L.append("\n## 主指標:每個物體的表面 voxel 分四類(加總 = 1,`label_stats` 既有定義)\n")
    L.append("最大正確群 = 落在「以它為多數、且是它最大的那一群」;碎片 = 落在其他以它為多數的群(過切);洩漏 = 落在以別物體為多數的群(混群);沒群號。"
             "**最大正確群占比同時懲罰過切、混群、沒標到**,不會因切細而變好(純度與洩漏會)。\n")
    L.append("| 方法 | 物體數 | 最大正確群 中位 | p25 | p10 | 依物體 voxel 加權 | 碎片 平均 | 洩漏 平均 | 沒群號 平均 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for mname, _ in METHODS:
        r = R[mname]; lc = np.array(r["lc"]); ow = np.array(r["ow"])
        L.append(f"| {mname} | {len(lc)} | {np.median(lc):.3f} | {np.percentile(lc,25):.3f} | {np.percentile(lc,10):.3f} | {(lc*ow).sum()/ow.sum():.3f} | "
                 f"{np.mean(r['fr']):.3f} | {np.mean(r['leak']):.3f} | {np.mean(r['un']):.3f} |")
    L.append("\n### 同一指標,只取可見表面 voxel(可見 = 12 視角至少一次為最前且落在有效遮罩內 = clipidx 有特徵)\n")
    L.append(f"分母:{RV[METHODS[0][0]]['den']} 個 voxel,四種方法相同(逐場斷言)。多數物體也只用可見 voxel 判定。\n")
    L.append("| 方法 | 物體數 | 最大正確群 中位 | p25 | p10 | 依物體 voxel 加權 | 碎片 平均 | 洩漏 平均 | 沒群號 平均 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for mname, _ in METHODS:
        q = RV[mname]; lc = np.array(q["lc"]); ow = np.array(q["ow"])
        L.append(f"| {mname} | {len(lc)} | {np.median(lc):.3f} | {np.percentile(lc,25):.3f} | {np.percentile(lc,10):.3f} | {(lc*ow).sum()/ow.sum():.3f} | "
                 f"{np.mean(q['fr']):.3f} | {np.mean(q['lk']):.3f} | {np.mean(q['un']):.3f} |")
    L.append("\n- ⚠ 表面版的「沒群號」含不可見表面(本專案約 29%),所有方法都被同樣扣分;上表的純度/洩漏欄單獨看會偏好切細的方法。\n")
    L.append("\n- 沒找到 = 不是任何群多數物體的 GT 物體;過切 = 以同一物體為多數的群,超過 1 個的部分。分母都是上面的 GT 物體數。\n")
    L.append("## 逐場:實例數 / 沒找到\n")
    L.append("| 場景 | GT 物體 | " + " | ".join(m for m, _ in METHODS) + " |")
    L.append("|---|---|" + "---|" * len(METHODS))
    for row in per_scene:
        L.append(f"| {row['scene']} | {row['n_gt_obj']} | " + " | ".join(f"{row[m][0]} / {row[m][1]}" for m, _ in METHODS) + " |")
    L.append("\nWebots(v1 / v2):`SRP_VIZ_ARGS=\"<場> 1 srp_hull_maskclust_v1_am1 surface grayfill\"`,"
             "從主 repo 完整路徑開 `webots /home/cho/webots_program/worlds/hull_viz.wbt`(先完全關閉 Webots)。")
    (HERE / (sys.argv[2] if len(sys.argv) > 2 else "RESULT_maskclustering_hull.md")).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
