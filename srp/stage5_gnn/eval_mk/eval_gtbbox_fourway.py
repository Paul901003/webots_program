#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_gtbbox_fourway.py — 用 GT-bbox 長框標籤評估合併後實例(新版 mk vs c4),沒有候選邊的群改成無標籤。

★ 新檔(2026-11-26,使用者:「沒有候選邊不就是無標籤嗎?那就是看 bbox 框給誰」)。唯讀;寫本目錄 RESULT_gtbbox_fourway.md。
規則(推論時可用、不需 GT):合併前的語意群若在候選邊表(= merge 用的分數檔 key = conn3d 全集)中**沒有任何邊**,
  它在合併結果中必為單獨實例(斷言)→ 改成 0(無標籤);voxel 仍在 hull 內,不刪。新版與 c4 套同一規則。
真值:srp_hull_gtbboxgrow_am1(重疊 N+1/邊界 N+2 當 0)。範圍:hull 表面 voxel;可見 = srp_voxel_clipidx_am1 有特徵者。
指標(既有):stack_leak_nosep.label_stats 每物體四分帳 —— 最大正確群/碎片/洩漏/沒群號(加總 = 1)。GEX 物體不計。
另列:被改成無標籤的群數與 voxel 數,依長框標籤分「落在某物體框內」/「不在任何框(未框)」/「重疊或邊界」。
場景:srp/stage5_gnn/scenes_mk_4350.txt。逐場斷言兩版分母相同。
用法:./eval_gtbbox_fourway.py(NOEDGE_RULE=0 → 不套規則,寫 RESULT_gtbbox_fourway_norule.md)
⚠ 2026-11-26 實測:規則會把「完整且與他群分開」的物體也改成無標籤(c4 occb/nb 各約 150 萬 voxel),規則版結果已改名 RESULT_gtbbox_fourway_noedge_to_unlabeled.md,不可當成績。
"""
import csv, json, os, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[2]; EVAL = REPO / "data" / "eval"; S2 = REPO / "srp" / "stage2_instances"
sys.path.insert(0, str(S2)); import stack_leak_nosep as SL   # noqa: E402
HULL = "srp_hull_mv2_v12_am1"; GT = "srp_hull_gtbboxgrow_am1"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
V = {"新版": dict(base="srp_hull_semclusterMKks_r640f16_am1_{g}", merged="srp_hull_divB_t101_mk90_{g}", score="pair_score_mk_pbn_lr1e4_{g}.csv"),
     "c4": dict(base="srp_hull_semcluster_reNNfpSd_am1_{g}", merged={"stkb": "srp_hull_divB_t101_c4pbnlr1e490", "occb": "srp_hull_divB_t101_occbc4pbnlr1e490",
                                                                      "nb": "srp_hull_divB_t101_nbc4pbnlr1e490"}, score="pair_score_c4pbnlr1e4_{g}.csv")}


def edges_by_scene(f):
    d = defaultdict(set)
    for r in csv.DictReader(open(S2 / f)):
        d[r["scene"]] |= {int(r["gid_x"]), int(r["gid_y"])}
    return d


def main():
    scenes = (REPO / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split()
    E = {(v, g): edges_by_scene(c["score"].format(g=g)) for v, c in V.items() for g in ("stkb", "occb", "nb")}
    A = defaultdict(lambda: defaultdict(list)); Z = defaultdict(lambda: defaultdict(int))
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
        gts = {}
        for rng, keep in (("表面", surf), ("可見", vis)):
            t = gall.copy(); t[~keep] = 0; t[(t == N + 1) | (t == N + 2)] = 0; gts[rng] = t
        den = defaultdict(set)
        for v, c in V.items():
            base = np.load(EVAL / c["base"].format(g=g) / sc / "instances.npz")["labels"]
            mr = c["merged"][g] if isinstance(c["merged"], dict) else c["merged"].format(g=g)
            lab = np.load(EVAL / mr / sc / "instances.npz")["labels"].astype(np.int32).copy()
            has = E[(v, g)].get(sc, set())
            for k in (np.unique(base[base > 0]) if os.environ.get("NOEDGE_RULE", "1") == "1" else []):
                if int(k) in has:
                    continue
                m = base == k; ml = np.unique(lab[m])
                if len(ml) != 1 or int(((lab == ml[0]) & ~m).sum()) != 0:
                    raise AssertionError(f"{sc} {v}: 無候選邊的群 {k} 在合併結果不是單獨實例")
                lab[m] = 0
                a = Z[(v, g)]; a["群"] += 1; a["voxel"] += int(m.sum())
                gl = gall[m]; a["落在物體框"] += int(((gl >= 1) & (gl <= N)).sum()); a["未框"] += int((gl == 0).sum()); a["重疊或邊界"] += int((gl > N).sum())
            for rng in ("表面", "可見"):
                st = SL.label_stats(gts[rng], lab, i2n); dv = 0; a = A[(v, g, rng)]
                for o, p in st["per"].items():
                    if o in gex:
                        continue
                    a["lc"].append(p["largest_correct_frac"]); a["fr"].append(p["fragment_frac"]); a["lk"].append(p["leak_frac"])
                    a["un"].append(p["unassigned_frac"]); a["w"].append(p["tot"]); dv += p["tot"]
                den[rng].add(dv)
            A[(v, g, "表面")]["inst"].append(len(np.unique(lab[lab > 0])))
        for rng, s in den.items():
            if len(s) != 1:
                raise AssertionError(f"{sc} {rng}: 兩版分母不同 {s}")
        A[("n", g, "")]["sc"].append(1)
    L = ["# GT-bbox 長框標籤評估:新版(mk)vs c4,沒有候選邊的群改成無標籤\n",
         f"- 產生:`srp/stage5_gnn/eval_mk/eval_gtbbox_fourway.py`,{datetime.now().isoformat(timespec='seconds')};{len(scenes)} 場(scenes_mk_4350.txt)。",
         f"- 真值 `{GT}`(重疊/邊界當 0);hull `{HULL}`;指標 = stack_leak_nosep.label_stats 每物體四分帳(加總 = 1)。",
         "- 新版:合併前 `srp_hull_semclusterMKks_r640f16_am1_*` → 合併 `srp_hull_divB_t101_mk90_*`;c4:`srp_hull_semcluster_reNNfpSd_am1_*` → `srp_hull_divB_t101_{,occb,nb}c4pbnlr1e490`。",
         ("- 規則:合併前群在 merge 分數檔中沒有任何邊 → 改成無標籤(兩版同規則;斷言該群在合併結果是單獨實例)。" if os.environ.get("NOEDGE_RULE", "1") == "1" else "- **不套規則**:合併結果原樣評估(NOEDGE_RULE=0)。"),
         "\n> ⚠ GEX 物體不計。兩版分母逐場斷言相同。\n",
         "## 1. 被改成無標籤的群\n",
         "| 組 | 版本 | 群數 | voxel | 落在物體框 | 未框 | 重疊或邊界 |", "|---|---|---|---|---|---|---|"]
    for g in ("stkb", "occb", "nb"):
        for v in V:
            a = Z[(v, g)]
            L.append(f"| {g} | {v} | {a['群']} | {a['voxel']} | {a['落在物體框']} | {a['未框']} | {a['重疊或邊界']} |")
    L += ["\n## 2. 每物體四分帳\n",
          "| 組 | 版本 | 範圍 | 物體 | 最大正確群 中位 | 平均 | 依物體 voxel 加權 | 碎片 平均 | 洩漏 平均 | 沒群號 平均 | 實例/場 |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in ("stkb", "occb", "nb"):
        for rng in ("表面", "可見"):
            for v in V:
                a = A[(v, g, rng)]; lc = np.array(a["lc"]); w = np.array(a["w"]); ip = np.mean(A[(v, g, "表面")]["inst"])
                L.append(f"| {g} | {v} | {rng} | {len(lc)} | {np.median(lc):.3f} | {lc.mean():.3f} | {(lc*w).sum()/max(w.sum(),1):.3f} | "
                         f"{np.mean(a['fr']):.3f} | {np.mean(a['lk']):.3f} | {np.mean(a['un']):.3f} | {ip:.2f} |")
    (HERE / ("RESULT_gtbbox_fourway.md" if os.environ.get("NOEDGE_RULE", "1") == "1" else "RESULT_gtbbox_fourway_norule.md")).write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
