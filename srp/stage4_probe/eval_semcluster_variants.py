#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_semcluster_variants.py — 同一 hull、同一份長框真值下,並排比較多個分群結果 root(混群四分帳 + 純度)。

★ 新檔(2026-11-25)。唯讀;寫 srp/stage4_probe/<輸出檔>。
真值:srp_hull_gtbboxgrow_am1(只取表面;重疊/邊界當 0);可見 = srp_voxel_clipidx_am1 中有特徵(12 視角至少一次最前且在有效遮罩內)。
指標:stack_leak_nosep.label_stats —— 每物體表面 voxel 分「最大正確群/碎片/洩漏/沒群號」(加總 = 1);群純度。
分母各方法相同(同 hull 同真值),逐場斷言。GEX 物體不計;多數為 GEX 的群不計純度。
用法:./eval_semcluster_variants.py --scenes <場...> --roots <root1> <root2> ... --out <RESULT 檔名>
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import stack_leak_nosep as SL            # noqa: E402

EVAL = REPO / "data" / "eval"
HULL = "srp_hull_mv2_v12_am1"
GT = "srp_hull_gtbboxgrow_am1"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    R = {(r, rng): dict(lc=[], fr=[], lk=[], un=[], w=[], pur=[], pw=[], ng=0, den=0) for r in a.roots for rng in ("表面", "可見")}
    for sc in a.scenes:
        gz = np.load(EVAL / GT / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
        N = len(i2n); hz = np.load(EVAL / HULL / sc / "hull.npz"); surf = hz["surface"].astype(bool) & hz["occupancy"].astype(bool)
        vox = np.array(np.nonzero(hz["surface"])).T
        cz = np.load(EVAL / "srp_voxel_clipidx_am1" / sc / "clipidx.npz")
        if int(cz["n_surf"]) != len(vox):
            raise ValueError(f"{sc}: clipidx 不符")
        vis = np.zeros_like(surf); vis[tuple(vox[np.unique(cz["e_p"][(cz["e_first"] > 0) & cz["e_feat_ok"]])].T)] = True
        for rng, keep in (("表面", surf), ("可見", vis)):
            gt = gz["labels"].astype(np.int32).copy(); gt[~keep] = 0; gt[(gt == N + 1) | (gt == N + 2)] = 0
            dens = []
            for r in a.roots:
                lab = np.load(EVAL / r / sc / "instances.npz")["labels"]
                if lab.shape != gt.shape:
                    raise ValueError(f"{sc} {r}: 網格不符")
                st = SL.label_stats(gt, lab, i2n); q = R[(r, rng)]; dv = 0
                for o, p in st["per"].items():
                    if p["name"].split("_", 1)[-1] in GEX:
                        continue
                    q["lc"].append(p["largest_correct_frac"]); q["fr"].append(p["fragment_frac"]); q["lk"].append(p["leak_frac"])
                    q["un"].append(p["unassigned_frac"]); q["w"].append(p["tot"]); dv += p["tot"]
                for i, d in st["dom"].items():
                    if i2n[d].split("_", 1)[-1] in GEX:
                        continue
                    q["pur"].append(st["purity"](i)); q["pw"].append(int(((lab == i) & (gt > 0)).sum())); q["ng"] += 1
                q["den"] += dv; dens.append(dv)
            if len(set(dens)) != 1:
                raise AssertionError(f"{sc} {rng}: 各方法分母不同 {dens}")
    L = [f"# 分群結果並排比較(同 hull `{HULL}`、同真值 `{GT}`)\n",
         f"- 產生:`srp/stage4_probe/eval_semcluster_variants.py`,{datetime.now().isoformat(timespec='seconds')};{len(a.scenes)} 場:{a.scenes[0]} ~ {a.scenes[-1]}。",
         "- 指標:`stack_leak_nosep.label_stats`;**最大正確群占比同時懲罰過切(碎片)、混群(洩漏)、沒標到(沒群號)**,是主指標;純度只當輔助(切細會變好)。",
         "- 可見 = 12 視角至少一次為最前且落在有效遮罩內(clipidx 有特徵)。分母各方法相同,逐場斷言。\n",
         "> ⚠ GEX 物體不計;多數為 GEX 的群不計純度;真值重疊/邊界標籤當 0。\n",
         "| 範圍 | 分群 root | 物體數 | 分母 voxel | 最大正確群 中位 | p25 | p10 | 依物體 voxel 加權 | 碎片 平均 | 洩漏 平均 | 沒群號 平均 | 群數 | 純度 p5 | p10 | p25 | 加權純度 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rng in ("表面", "可見"):
        for r in a.roots:
            q = R[(r, rng)]; lc = np.array(q["lc"]); w = np.array(q["w"]); p = np.array(q["pur"]); pw = np.array(q["pw"])
            L.append(f"| {rng} | {r} | {len(lc)} | {q['den']} | {np.median(lc):.3f} | {np.percentile(lc,25):.3f} | {np.percentile(lc,10):.3f} | "
                     f"{(lc*w).sum()/w.sum():.3f} | {np.mean(q['fr']):.3f} | {np.mean(q['lk']):.3f} | {np.mean(q['un']):.3f} | {q['ng']} | "
                     f"{np.percentile(p,5):.3f} | {np.percentile(p,10):.3f} | {np.percentile(p,25):.3f} | {(p*pw).sum()/pw.sum():.3f} |")
    (HERE / a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
