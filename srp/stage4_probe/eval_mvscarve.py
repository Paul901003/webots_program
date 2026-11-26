#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_mvscarve.py — 比較原 hull 與「MVSAnywhere 挖鬼影」後的 hull:鬼影/誤挖、語意分群混群、各階段時間。

★ 新檔(2026-11-25)。唯讀;寫 srp/stage4_probe/RESULT_mvscarve_hull.md。
GT 實體:eval_mesh.solid_mesh_occ(use_cache=False,只在評估用)。鬼影 = hull 佔據但不在任何 GT 實體內(使用者定義:落在 GT 網格外)。
混群:各 hull 的語意分群(同參數)對「各自 hull 的長框真值」;只取表面 voxel;stack_leak_nosep.label_stats 的
  最大正確群/碎片/洩漏/沒群號(加總 = 1),以及群純度。重疊/邊界標籤當 0;GEX 物體不計。兩邊分母不同,皆列出。
時間:mvscarve_timing.csv(mvscarve_pipeline.py 寫入)。
用法:./eval_mvscarve.py <場> [...]
"""
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); sys.path.insert(0, str(HERE))
import eval_mesh as EM                    # noqa: E402
import stack_leak_nosep as SL             # noqa: E402

EVAL = REPO / "data" / "eval"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
SETS = {"原 hull": ("srp_hull_mv2_v12_am1", "srp_hull_gtbboxgrow_am1", "srp_hull_semcluster_reNNfpSd_am1_stkb"),
        "MVS 挖鬼影 hull": ("srp_hull_mvscarve_am1", "srp_hull_gtbboxgrow_mvscarve_am1", "srp_hull_semcluster_mvscarve_am1_stkb")}


def main():
    scenes = sys.argv[1:]
    H = {k: dict(occ=0, ghost=0, true=0, gts=0, cover=0) for k in SETS}
    mis = dict(carved=0, carved_ghost=0, carved_true=0)
    M = {k: dict(lc=[], fr=[], lk=[], un=[], w=[], pur=[], pw=[], den=0, ngroups=0) for k in SETS}
    for sc in scenes:
        hz0 = np.load(EVAL / SETS["原 hull"][0] / sc / "hull.npz"); occ0 = hz0["occupancy"].astype(bool)
        g = EM.solid_mesh_occ(sc, hz0["grid_min"], float(hz0["voxel_size"]), occ0.shape, use_cache=False)
        gs = np.zeros_like(occ0)
        for m in g.values():
            gs |= m
        occs = {}
        for k, (hr, gr, sr) in SETS.items():
            hz = np.load(EVAL / hr / sc / "hull.npz"); occ = hz["occupancy"].astype(bool); occs[k] = occ
            if occ.shape != occ0.shape or not np.allclose(hz["grid_min"], hz0["grid_min"]):
                raise ValueError(f"{sc} {k}: 網格不一致")
            h = H[k]; h["occ"] += int(occ.sum()); h["ghost"] += int((occ & ~gs).sum()); h["true"] += int((occ & gs).sum())
            h["gts"] += int(gs.sum()); h["cover"] += int((gs & occ).sum())
            surf = hz["surface"].astype(bool) & occ
            gz = np.load(EVAL / gr / sc / "instances.npz"); i2n = {int(a): b for a, b in json.loads(str(gz["build_meta"]))["labelmap"].items()}
            N = len(i2n); gt = gz["labels"].astype(np.int32).copy(); gt[~surf] = 0; gt[(gt == N + 1) | (gt == N + 2)] = 0
            lab = np.load(EVAL / sr / sc / "instances.npz")["labels"]
            st = SL.label_stats(gt, lab, i2n); mm = M[k]
            for o, p in st["per"].items():
                if p["name"].split("_", 1)[-1] in GEX:
                    continue
                mm["lc"].append(p["largest_correct_frac"]); mm["fr"].append(p["fragment_frac"]); mm["lk"].append(p["leak_frac"])
                mm["un"].append(p["unassigned_frac"]); mm["w"].append(p["tot"]); mm["den"] += p["tot"]
            for i, d in st["dom"].items():
                if i2n[d].split("_", 1)[-1] in GEX:
                    continue
                mm["pur"].append(st["purity"](i)); mm["pw"].append(int(((lab == i) & (gt > 0)).sum())); mm["ngroups"] += 1
        car = occs["原 hull"] & ~occs["MVS 挖鬼影 hull"]
        mis["carved"] += int(car.sum()); mis["carved_ghost"] += int((car & ~gs).sum()); mis["carved_true"] += int((car & gs).sum())
    T = [r for r in csv.DictReader(open(HERE / "mvscarve_timing.csv")) if r["scene"] in scenes]
    L = ["# MVSAnywhere 估計深度挖 hull 鬼影:鬼影、誤挖、語意分群混群、各階段時間\n",
         f"- 產生:`srp/stage4_probe/eval_mvscarve.py`,{datetime.now().isoformat(timespec='seconds')};{len(scenes)} 場:{scenes[0]} ~ {scenes[-1]}。",
         "- 挖法:`mvscarve_pipeline.py`(MVSAnywhere 1280×720、深度範圍=hull bbox;物體遮罩內、voxel 在估計表面前方 >10 mm 的視角 ≥2 → 挖掉)。",
         "- 鬼影 = hull 佔據但不在 GT 網格實體內(`eval_mesh.solid_mesh_occ`,只用於評估)。",
         "- 混群:兩邊各自用自己 hull 的長框真值、只取表面;語意分群程式與參數相同(舊 hull 重跑 labels 已驗證完全相同)。",
         "\n> ⚠ GEX 物體不計;重疊/邊界標籤當 0。兩邊的真值依各自 hull 建,**分母不同**(列於表中)。**本表沒有 GNN 合併**(新 hull 未訓練)。\n",
         "## 1. hull:鬼影與誤挖\n",
         "| hull | 佔據 voxel | 其中鬼影(GT 實體外) | 其中真實(GT 實體內) | GT 實體 voxel | GT 實體被涵蓋 | 涵蓋率 |",
         "|---|---|---|---|---|---|---|"]
    for k, h in H.items():
        L.append(f"| {k} | {h['occ']} | {h['ghost']} | {h['true']} | {h['gts']} | {h['cover']} | {h['cover']/h['gts']:.3f} |")
    L.append(f"\n挖掉 {mis['carved']} 個:鬼影 {mis['carved_ghost']}({mis['carved_ghost']/max(mis['carved'],1):.3f}),"
             f"**真實(誤挖){mis['carved_true']}**({mis['carved_true']/max(mis['carved'],1):.3f})。"
             f"鬼影去除率 {mis['carved_ghost']/H['原 hull']['ghost']:.3f};真實被誤挖率 {mis['carved_true']/H['原 hull']['true']:.3f}。\n")
    L.append("## 2. 語意分群混群(表面)\n")
    L.append("| hull | 物體數 | 分母(有真值表面 voxel) | 最大正確群 中位 | p25 | p10 | 依物體 voxel 加權 | 碎片 平均 | 洩漏 平均 | 沒群號 平均 | 群數 | 純度 p5 | p10 | p25 | 加權純度 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k, mm in M.items():
        lc = np.array(mm["lc"]); w = np.array(mm["w"]); p = np.array(mm["pur"]); pw = np.array(mm["pw"])
        L.append(f"| {k} | {len(lc)} | {mm['den']} | {np.median(lc):.3f} | {np.percentile(lc,25):.3f} | {np.percentile(lc,10):.3f} | {(lc*w).sum()/w.sum():.3f} | "
                 f"{np.mean(mm['fr']):.3f} | {np.mean(mm['lk']):.3f} | {np.mean(mm['un']):.3f} | {mm['ngroups']} | "
                 f"{np.percentile(p,5):.3f} | {np.percentile(p,10):.3f} | {np.percentile(p,25):.3f} | {(p*pw).sum()/pw.sum():.3f} |")
    L.append("\n## 3. 各階段時間(秒,逐場;不含直譯器啟動;MVSAnywhere 模型載入一次約 5 秒另計)\n")
    L.append("| 場景 | MVSAnywhere 推論(12 視角) | 挖 hull(含 surface、寫檔) | 長框真值 | 語意分群 | 合計 | 原 hull 佔據 | 挖掉 |")
    L.append("|---|---|---|---|---|---|---|---|")
    tot = np.zeros(4)
    for r in T:
        v = np.array([float(r[c]) for c in ("mvsa_infer_sec", "carve_sec", "gtbbox_sec", "semcluster_sec")]); tot += v
        L.append(f"| {r['scene']} | {v[0]:.2f} | {v[1]:.2f} | {v[2]:.2f} | {v[3]:.2f} | {v.sum():.2f} | {r['n_occ_src']} | {r['n_carved']} |")
    n = max(len(T), 1)
    L.append(f"| **平均** | {tot[0]/n:.2f} | {tot[1]/n:.2f} | {tot[2]/n:.2f} | {tot[3]/n:.2f} | {tot.sum()/n:.2f} | — | — |")
    L.append("\n- 長框真值只用於評估與訓練標籤,不屬於推論流程;推論流程 = MVSAnywhere + 挖 hull + 語意分群(+ 合併)。")
    L.append("\n## Webots\n")
    L.append("`SRP_VIZ_ARGS=\"<場> 1 srp_hull_semcluster_mvscarve_am1_stkb surface grayfill\"`(新)/ `srp_hull_semcluster_reNNfpSd_am1_stkb`(舊);"
             "真值:`srp_hull_gtbboxgrow_mvscarve_am1 surface grayfill bbox`。先完全關閉 Webots,`cd /home/cho/webots_program && ... webots /home/cho/webots_program/worlds/hull_viz.wbt`。")
    (HERE / "RESULT_mvscarve_hull.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
