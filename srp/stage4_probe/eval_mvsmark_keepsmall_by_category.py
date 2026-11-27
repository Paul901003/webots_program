#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_mvsmark_keepsmall_by_category.py — (複製自 eval_mvsmark_by_category.py,加第三版 keepsmall;2026-11-26)依場景類別(stkb/occb/nb × 3~6 物體)比較 原語意分群 vs MVS 標記投票語意分群。

★ 新檔(2026-11-26,使用者同意每類抽 20 場)。唯讀;寫 srp/stage4_probe/RESULT_mvsmark_fill_by_category.md。
比較對象(同 hull srp_hull_mv2_v12_am1、同真值 srp_hull_gtbboxgrow_am1,分母相同、逐場斷言):
  原本 = srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}
  新版 = srp_hull_semcluster_mvsmark0_r640_am1_{stkb,occb,nb}(MVSAnywhere 640×480、深度範圍=hull bbox;標記=只算落點、≥2 視角)
指標(皆合併前,沒有 GNN):
  (1) 混群比例:群純度 < 1 / 0.9 / 0.75 / 0.6 的群佔比(門檻只描述分布)
  (2) 每物體表面 voxel 四分帳(stack_leak_nosep.label_stats):最大正確群(主指標)、碎片、洩漏、沒群號;表面與可見兩種範圍
  (3) 沒找到 = 不是任何群多數物體的 GT 物體數
  (4) 代表群(以該物體為多數、voxel 最多的群)與真值該物體全部 voxel 的 上緣/下緣/高度質心 差(a1_rule.entity_geom)
排除:GEX 物體不計;多數為 GEX 的群、完全沒真值的群不計純度;真值重疊/邊界當 0。
用法:./eval_mvsmark_by_category.py <場景清單檔>
"""
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); sys.path.insert(0, str(HERE))
import stack_leak_nosep as SL       # noqa: E402
import a1_rule as A1                # noqa: E402

EVAL = REPO / "data" / "eval"
HULL = "srp_hull_mv2_v12_am1"; GT = "srp_hull_gtbboxgrow_am1"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
ROOTS = {"原本": "srp_hull_semcluster_reNNfpSd_am1_{g}", "MVS標記": "srp_hull_semcluster_mvsmark0_r640_am1_{g}", "MVS標記+保留碎塊": "srp_hull_semclusterMKks_r640_am1_{g}", "MVS標記+保留碎塊+補群號": "srp_hull_semclusterMKks_r640_am1Fill_{g}"}
TH = (1.0, 0.9, 0.75, 0.6)


def new_acc():
    return dict(scenes=0, pur=[], obj=0, missed=0, dtop=[], dbot=[], dcz=[],
                **{f"{k}_{rng}": [] for k in ("lc", "fr", "lk", "un", "w") for rng in ("s", "v")})


def main():
    scenes = Path(sys.argv[1]).read_text().split()
    A = defaultdict(new_acc)
    for sc in scenes:
        m = re.match(r"([a-z]+)(\d)_", sc); g, n = m.group(1), m.group(2)
        gz = np.load(EVAL / GT / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
        N = len(i2n); gex = {k for k, v in i2n.items() if v.split("_", 1)[-1] in GEX}
        hz = np.load(EVAL / HULL / sc / "hull.npz"); surf = hz["surface"].astype(bool) & hz["occupancy"].astype(bool)
        gm = hz["grid_min"].astype(float); vs = float(hz["voxel_size"]); vox = np.array(np.nonzero(hz["surface"])).T
        cz = np.load(EVAL / "srp_voxel_clipidx_am1" / sc / "clipidx.npz")
        if int(cz["n_surf"]) != len(vox):
            raise ValueError(f"{sc}: clipidx 不符")
        vis = np.zeros_like(surf); vis[tuple(vox[np.unique(cz["e_p"][(cz["e_first"] > 0) & cz["e_feat_ok"]])].T)] = True
        gall = gz["labels"].astype(np.int32)
        gts = {}
        for rng, keep in (("s", surf), ("v", vis)):
            t = gall.copy(); t[~keep] = 0; t[(t == N + 1) | (t == N + 2)] = 0; gts[rng] = t
        dens = defaultdict(set)
        for mname, rt in ROOTS.items():
            lab = np.load(EVAL / rt.format(g=g) / sc / "instances.npz")["labels"]
            if lab.shape != gall.shape:
                raise ValueError(f"{sc} {mname}: 網格不符")
            a = A[(mname, g, n)]; a["scenes"] += 1
            for rng in ("s", "v"):
                st = SL.label_stats(gts[rng], lab, i2n); dv = 0
                for o, p in st["per"].items():
                    if o in gex:
                        continue
                    for k, f in (("lc", "largest_correct_frac"), ("fr", "fragment_frac"), ("lk", "leak_frac"), ("un", "unassigned_frac")):
                        a[f"{k}_{rng}"].append(p[f])
                    a[f"w_{rng}"].append(p["tot"]); dv += p["tot"]
                dens[rng].add(dv)
                if rng == "s":
                    for i, d in st["dom"].items():
                        if d not in gex:
                            a["pur"].append(st["purity"](i))
                    doms = st["dom"]
                    for o in i2n:
                        if o in gex:
                            continue
                        a["obj"] += 1
                        gs = [i for i, d in doms.items() if d == o]
                        if not gs:
                            a["missed"] += 1; continue
                        rep = max(gs, key=lambda i: int((lab == i).sum()))
                        P = A1.entity_geom(lab == rep, gm, vs); G = A1.entity_geom(gall == o, gm, vs)
                        a["dtop"].append(P["top"] - G["top"]); a["dbot"].append(P["bot"] - G["bot"]); a["dcz"].append(P["cenz"] - G["cenz"])
        for rng, s in dens.items():
            if len(s) != 1:
                raise AssertionError(f"{sc} {rng}: 兩版分母不同 {s}")
    cats = sorted({(g, n) for (_, g, n) in A}, key=lambda x: ({"stkb": 0, "occb": 1, "nb": 2}[x[0]], x[1]))
    L = ["# 依場景類別比較:原語意分群 vs MVS 標記投票 vs MVS 標記+保留小碎塊 vs +補群號(合併前)\n",
         f"- 產生:`srp/stage4_probe/eval_mvsmark_keepsmall_by_category.py`,{datetime.now().isoformat(timespec='seconds')};每類取該類排序後前 20 場,共 {len(scenes)} 場。",
         f"- 同 hull `{HULL}`、同真值 `{GT}`(只取表面或可見);四版分母逐場斷言相同。",
         "- 原本 = `srp_hull_semcluster_reNNfpSd_am1_*`;新版 = `srp_hull_semcluster_mvsmark0_r640_am1_*`(MVSAnywhere 640×480、深度範圍 = hull bbox;標記 = 只算落點、≥2 視角;未標記表面 voxel 不拿票);MVS標記+保留碎塊 = `srp_hull_semclusterMKks_r640_am1_*`(同 MVS 標記,唯一差別:<50 voxel 小塊只併進同語意群的相鄰大實例,否則自成實例不丟);+補群號 = `srp_hull_semclusterMKks_r640_am1Fill_*`(fill_unlabeled_samegroup.py:可見但沒群號的表面 voxel 依自己的語意群票,逐層併入 26 鄰接且同語意群的實例)。",
         "\n> ⚠ GEX 物體不計;多數為 GEX 的群、完全沒真值的群不計純度;真值重疊/邊界當 0。**沒有 GNN 合併**。\n",
         "## 1. 混群比例(群純度低於門檻的群佔比;門檻只描述分布)\n",
         "| 類別 | 物體數 | 版本 | 場數 | 群數 | 純度<1 | <0.9 | <0.75 | <0.6 |", "|---|---|---|---|---|---|---|---|---|"]
    for g, n in cats:
        for mname in ROOTS:
            a = A[(mname, g, n)]; p = np.array(a["pur"])
            L.append(f"| {g} | {n} | {mname} | {a['scenes']} | {len(p)} | " + " | ".join(f"{(p < t).mean():.3f}" for t in TH) + " |")
    L += ["\n## 2. 每物體四分帳(最大正確群為主指標;同時懲罰過切/混群/沒標到)\n",
          "| 類別 | 物體數 | 版本 | 範圍 | 物體 | 最大正確群 中位 | 依物體 voxel 加權 | 碎片 平均 | 洩漏 平均 | 沒群號 平均 |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for g, n in cats:
        for rng, rn in (("s", "表面"), ("v", "可見")):
            for mname in ROOTS:
                a = A[(mname, g, n)]; lc = np.array(a[f"lc_{rng}"]); w = np.array(a[f"w_{rng}"])
                L.append(f"| {g} | {n} | {mname} | {rn} | {len(lc)} | {np.median(lc):.3f} | {(lc*w).sum()/max(w.sum(),1):.3f} | "
                         f"{np.mean(a[f'fr_{rng}']):.3f} | {np.mean(a[f'lk_{rng}']):.3f} | {np.mean(a[f'un_{rng}']):.3f} |")
    L += ["\n## 3. 沒找到的物體與代表群幾何誤差(mm;中位 / 絕對值 p90)\n",
          "| 類別 | 物體數 | 版本 | GT 物體 | 沒找到 | 上緣差 | 下緣差 | 高度質心差 |", "|---|---|---|---|---|---|---|---|"]
    for g, n in cats:
        for mname in ROOTS:
            a = A[(mname, g, n)]
            f = lambda x: f"{np.median(x)*1000:+.1f} / {np.percentile(np.abs(x),90)*1000:.1f}" if len(x) else "—"
            L.append(f"| {g} | {n} | {mname} | {a['obj']} | {a['missed']} | {f(a['dtop'])} | {f(a['dbot'])} | {f(a['dcz'])} |")
    (HERE / "RESULT_mvsmark_fill_by_category.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
