#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_v3_compare.py — 合併 GNN v3 vs mk vs c4:GT-bbox 四分帳(端到端 + 只看有群號 voxel)。DESIGN_merge_gnn_v3_20261127.md §7。

★ 新檔(2026-11-27)。唯讀;寫本目錄 RESULT_v3_compare.md。
版本(合併前 → 合併後):
  c4      srp_hull_semcluster_reNNfpSd_am1_<g>  → srp_hull_divB_t101_{,occb,nb}c4pbnlr1e490
  合併前(mk 上游)srp_hull_semclusterMKks_r640f16_am1_<g>(不合併,= 網路做之前)
  mk      同上 → srp_hull_divB_t101_mk90_<g>(conn3d + 接觸點雲 GNN,p 0.9)
  v3 p0.5 同上 → srp_hull_divB_t101_v3p5_<g>(Voronoi + 節點/邊特徵 GNN)
  v3 p0.9 同上 → srp_hull_divB_t101_v3p9_<g>
真值:srp_hull_gtbboxgrow_am1(重疊/邊界當 0);範圍:表面、可見(clipidx 有特徵)。指標:stack_leak_nosep.label_stats 四分帳。GEX 物體不計。
兩種分母:
  A. 端到端:物體在該範圍的全部 voxel(含沒群號)——上游 + 網路一起。
  B. 只看有群號:另把真值限制在「合併前有群號的 voxel」——網路不改變哪些 voxel 有群號,所以同一上游的各版本分母相同,差異只來自合併。
     (c4 的上游不同,B 的分母也不同,c4 只能和自己的合併前比。)
逐場斷言:同一上游的版本,A、B 分母都相同。
用法:./eval_v3_compare.py [場景清單,預設 scenes_mk_4350.txt]
"""
import json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; EVAL = REPO / "data" / "eval"
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); import stack_leak_nosep as SL   # noqa: E402
HULL = "srp_hull_mv2_v12_am1"; GT = "srp_hull_gtbboxgrow_am1"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
C4M = {"stkb": "srp_hull_divB_t101_c4pbnlr1e490", "occb": "srp_hull_divB_t101_occbc4pbnlr1e490", "nb": "srp_hull_divB_t101_nbc4pbnlr1e490"}
V = [("c4 合併前", "c4", lambda g: f"srp_hull_semcluster_reNNfpSd_am1_{g}"),
     ("c4", "c4", lambda g: C4M[g]),
     ("mk/v3 合併前", "mk", lambda g: f"srp_hull_semclusterMKks_r640f16_am1_{g}"),
     ("mk(conn3d+接觸點雲,p0.9)", "mk", lambda g: f"srp_hull_divB_t101_mk90_{g}"),
     ("v3 p0.5", "mk", lambda g: f"srp_hull_divB_t101_v3p5_{g}"),
     ("v3 p0.9", "mk", lambda g: f"srp_hull_divB_t101_v3p9_{g}")]
BASE = {"c4": lambda g: f"srp_hull_semcluster_reNNfpSd_am1_{g}", "mk": lambda g: f"srp_hull_semclusterMKks_r640f16_am1_{g}"}


def main():
    scenes = Path(sys.argv[1] if len(sys.argv) > 1 else REPO / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split()
    A = defaultdict(lambda: defaultdict(list))
    for sc in scenes:
        g = re.match(r"([a-z]+)\d_", sc).group(1)
        gz = np.load(EVAL / GT / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
        N = len(i2n); gex = {k for k, v in i2n.items() if v.split("_", 1)[-1] in GEX}
        hz = np.load(EVAL / HULL / sc / "hull.npz"); surf = hz["surface"].astype(bool) & hz["occupancy"].astype(bool)
        vox = np.array(np.nonzero(hz["surface"])).T
        cz = np.load(EVAL / "srp_voxel_clipidx_am1" / sc / "clipidx.npz")
        if int(cz["n_surf"]) != len(vox):
            raise ValueError(f"{sc}: clipidx 不符")
        vis = np.zeros_like(surf); vis[tuple(vox[np.unique(cz["e_p"][(cz["e_first"] > 0) & cz["e_feat_ok"]])].T)] = True
        gall = gz["labels"].astype(np.int32)
        haslab = {u: np.load(EVAL / f(g) / sc / "instances.npz")["labels"] > 0 for u, f in BASE.items()}
        den = defaultdict(set)
        for name, up, f in V:
            lab = np.load(EVAL / f(g) / sc / "instances.npz")["labels"]
            if ((lab > 0) != haslab[up]).any():
                raise AssertionError(f"{sc} {name}: 有群號的 voxel 和上游合併前不同(合併不該改變)")
            for rng, keep in (("表面", surf), ("可見", vis)):
                for mode, kk in (("A 端到端", keep), ("B 只看有群號", keep & haslab[up])):
                    t = gall.copy(); t[~kk] = 0; t[(t == N + 1) | (t == N + 2)] = 0
                    st = SL.label_stats(t, lab, i2n); a = A[(g, name, rng, mode)]; dv = 0
                    for o, p in st["per"].items():
                        if o in gex:
                            continue
                        a["lc"].append(p["largest_correct_frac"]); a["fr"].append(p["fragment_frac"]); a["lk"].append(p["leak_frac"])
                        a["un"].append(p["unassigned_frac"]); a["w"].append(p["tot"]); dv += p["tot"]
                    den[(up, rng, mode)].add(dv)
            A[(g, name, "", "")]["inst"].append(len(np.unique(lab[lab > 0])))
        for k, s in den.items():
            if len(s) != 1:
                raise AssertionError(f"{sc} {k}: 同上游版本分母不同 {s}")
    L = ["# 合併 GNN v3 vs mk vs c4:GT-bbox 四分帳\n",
         f"- 產生:`srp/stage5_gnn/eval_mk/eval_v3_compare.py`,{datetime.now().isoformat(timespec='seconds')};{len(scenes)} 場。",
         f"- 真值 `{GT}`(重疊/邊界當 0);hull `{HULL}`;指標 stack_leak_nosep.label_stats(每物體四項加總 = 1)。GEX 物體不計。",
         "- A 端到端 = 物體在該範圍全部 voxel;B 只看有群號 = 再限制在合併前有群號的 voxel(網路只影響這部分)。",
         "- mk/v3 共用同一上游(srp_hull_semclusterMKks_r640f16_am1_*),A、B 分母逐場斷言相同;c4 上游不同,只和 c4 合併前比。\n",
         "| 組 | 版本 | 範圍 | 分母 | 物體 | 最大正確群 中位 | 平均 | 依物體 voxel 加權 | 碎片 平均 | 洩漏 平均 | 沒群號 平均 | 實例/場 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in ("stkb", "occb", "nb"):
        for rng in ("表面", "可見"):
            for mode in ("A 端到端", "B 只看有群號"):
                for name, _, _ in V:
                    a = A[(g, name, rng, mode)]; lc = np.array(a["lc"]); w = np.array(a["w"]); ip = np.mean(A[(g, name, "", "")]["inst"])
                    L.append(f"| {g} | {name} | {rng} | {mode} | {len(lc)} | {np.median(lc):.3f} | {lc.mean():.3f} | {(lc*w).sum()/max(w.sum(),1):.3f} | "
                             f"{np.mean(a['fr']):.3f} | {np.mean(a['lk']):.3f} | {np.mean(a['un']):.3f} | {ip:.2f} |")
    (HERE / "RESULT_v3_compare.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
