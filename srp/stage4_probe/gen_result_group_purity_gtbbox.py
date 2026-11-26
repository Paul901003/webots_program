#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_result_group_purity_gtbbox.py — 產 RESULT_group_purity_gtbbox.md(數字每次從來源重算)。

★ 新檔(2026-11-25)。唯讀。
拿什麼:
  srp/stage4_probe/group_purity_gtbbox_groups.csv / _objects.csv(group_purity_gtbbox.py 全量 4898 場輸出)
  另外逐場重讀(算「合併改不了的下限」與可見/不可見切分):
    data/eval/srp_hull_gtbboxgrow_am1/<場>/instances.npz   真值(只取表面;N+1/N+2 當 0)
    data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz           surface
    data/eval/srp_voxel_clipidx_am1/<場>/clipidx.npz        可見 = 12 視角中至少一次是最前(f_p)
    合併前 semcluster / 合併後 c4 labels(同 group_purity_gtbbox.py 的 PRE/POST)
定義:
  群純度 = 群內真值多數物體 voxel ÷ 群內有真值 voxel(stack_leak_nosep.label_stats)
  逐物體洩漏% = 該物體表面 voxel 落在「以別物體為主」的群(同上)
  下限①「群內少數」= Σ_群 (群內有真值 voxel − 多數物體 voxel):一群最後整個進同一實例,少數物體必錯
  下限②「沒群號」= 有真值(非 GEX)但 labels=0 的表面 voxel:合併只改群號,永遠沒標籤
  可見 = clipidx 的 f_p 有出現(12 視角至少一次最前);不可見 = 表面但從未最前
排除:dom 為 GEX 的群不計純度/下限①;GEX 物體不計洩漏/下限②;nogt 群另計;
  nb6_scene0111 / nb6_scene0056 無 c4 輸出,只有合併前。
用法:./gen_result_group_purity_gtbbox.py
"""
import csv
import json
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import group_purity_gtbbox as GP          # noqa: E402

EVAL = REPO / "data" / "eval"
GCSV = HERE / "group_purity_gtbbox_groups.csv"
OCSV = HERE / "group_purity_gtbbox_objects.csv"
OUT = HERE / "RESULT_group_purity_gtbbox.md"
GRPS = ("stkb", "occb", "nb")


def q(a, ps=(0, 5, 10, 25, 50)):
    a = np.asarray(a, float)
    return [float(np.percentile(a, p)) if len(a) else float("nan") for p in ps]


def short(n):
    return n.split("_", 1)[-1]


def bounds_scan(scenes):
    """逐場重算下限①②,並依可見/不可見切。回 {(g,stage,in_train): Counter}。"""
    train = {r["scene"] for r in csv.DictReader(open(REPO / "srp/stage2_instances/pair_feats_pooled.csv"))} - GP.TRAIN_EXCLUDE
    acc = defaultdict(lambda: defaultdict(int))
    for sc in scenes:
        g = GP.grp(sc)
        gz = np.load(EVAL / GP.GT / sc / "instances.npz"); meta = json.loads(str(gz["build_meta"]))
        idx2name = {int(k): v for k, v in meta["labelmap"].items()}; N = len(idx2name)
        gex_ids = [k for k, v in idx2name.items() if short(v) in GP.GEX]
        hz = np.load(EVAL / GP.HULL / sc / "hull.npz")
        surf = hz["surface"].astype(bool) & hz["occupancy"].astype(bool)
        gt = gz["labels"].astype(np.int32).copy(); gt[~surf] = 0; gt[(gt == N + 1) | (gt == N + 2)] = 0
        cz = np.load(EVAL / "srp_voxel_clipidx_am1" / sc / "clipidx.npz")
        vox = np.array(np.nonzero(hz["surface"])).T
        if int(cz["n_surf"]) != len(vox):
            raise ValueError(f"{sc}: clipidx n_surf 不符")
        vis = np.zeros(surf.shape, bool); vp = np.unique(cz["f_p"]); vis[tuple(vox[vp].T)] = True
        stages = [("pre", np.load(EVAL / GP.PRE[g] / sc / "instances.npz")["labels"])]
        pp = EVAL / GP.POST[g] / sc / "instances.npz"
        if pp.is_file():
            stages.append(("post", np.load(pp)["labels"]))
        elif sc not in GP.TRAIN_EXCLUDE:
            raise FileNotFoundError(pp)
        tr = int(sc in train)
        nongex = (gt > 0) & ~np.isin(gt, gex_ids)
        for st, lab in stages:
            a = acc[(g, st, tr)]
            a["scenes"] += 1
            a["gt_surf"] += int(nongex.sum()); a["gt_surf_vis"] += int((nongex & vis).sum())
            ung = nongex & (lab == 0)
            a["ungrouped"] += int(ung.sum()); a["ungrouped_vis"] += int((ung & vis).sum())
            for i in np.unique(lab[lab > 0]):
                m = (lab == i) & (gt > 0)
                if not m.any():
                    continue
                vals, cnts = np.unique(gt[m], return_counts=True)
                dom = int(vals[cnts.argmax()])
                if dom in gex_ids:
                    continue
                mino = m & (gt != dom)
                a["grouped_gt"] += int(m.sum()); a["grouped_gt_vis"] += int((m & vis).sum())
                a["minority"] += int(mino.sum()); a["minority_vis"] += int((mino & vis).sum())
    return acc


def main():
    G = list(csv.DictReader(open(GCSV))); O = list(csv.DictReader(open(OCSV)))
    scenes = sorted({r["scene"] for r in G})
    if len(scenes) != 4898:
        raise ValueError(f"場數 {len(scenes)} != 4898")
    cnt = {g: sum(1 for s in scenes if s.startswith(g)) for g in GRPS}
    if cnt != {"stkb": 1562, "occb": 1640, "nb": 1696}:
        raise ValueError(f"各組場數 {cnt}")
    acc = bounds_scan(scenes)
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    L = []
    L.append("# 群純度(GT bbox 長框真值):語意分群(GNN 訓練資料)與 c4 合併後\n")
    L.append(f"- 產生:`srp/stage4_probe/gen_result_group_purity_gtbbox.py`,{datetime.now().isoformat(timespec='seconds')},repo HEAD `{sha}`(程式檔可能未 commit)。數字每次從來源重算。")
    L.append("- 逐群/逐物體來源:`group_purity_gtbbox.py`(指標 import `stack_leak_nosep.label_stats`,原檔未改)→ `group_purity_gtbbox_groups.csv`、`_objects.csv`。")
    L.append("- 真值:`data/eval/srp_hull_gtbboxgrow_am1`(`gt_bbox_grow_labels.py`;GT 網格 bbox 往外長,碰到別框整面停、完全離開自己 26 連通 hull 塊才停;框內鬼影算該物體,使用者定)。**只取表面 voxel**;重疊(N+1)/邊界(N+2)當 0。")
    L.append("- hull:`srp_hull_mv2_v12_am1`;合併前:`srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}`;合併後:`srp_hull_divB_t101_{c4pbnlr1e490,occbc4pbnlr1e490,nbc4pbnlr1e490}`(GNN c4,p=0.90)。")
    L.append("- 「表面」= hull 幾何表面(occupied 且 6 鄰居至少一空,`add_surface_mask.py`),**不是可見**;「可見」= `srp_voxel_clipidx_am1` 中 12 視角至少一次是最前。")
    L.append("- 訓練場 = `pair_feats_pooled.csv` 的場,扣 train_cv4 排除的 nb6_scene0111 / nb6_scene0056。")
    L.append("\n> ⚠ **排除項**:(1) 多數物體為 GEX(skillet_lid / windex_bottle / colored_wood_blocks / dice)的群不計純度與下限①;GEX 物體不計洩漏與下限②。"
             "(2) 群內完全沒有真值表面 voxel 的群(nogt)不計純度,另列數量。(3) nb6_scene0111 / nb6_scene0056 無 c4 輸出,只有合併前。\n")
    L.append("## 1. 群純度\n")
    L.append("| 組 | 階段 | 進訓練 | 場數 | 群數(全部) | nogt 群 | 多數為GEX群 | 計入群數 | 純度 min | p5 | p10 | p25 | 中位 | voxel加權平均 | 訓練標籤錯群數 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in GRPS + ("all",):
        for st in ("pre", "post"):
            for tr in ("1", "0", "*"):
                rr = [r for r in G if (g == "all" or r["group"] == g) and r["stage"] == st and (tr == "*" or r["in_train"] == tr)]
                if not rr:
                    continue
                ok = [r for r in rr if r["nogt"] == "0" and r["dom_gex"] == "0"]
                p = np.array([float(r["purity"]) for r in ok]); w = np.array([int(r["n_gt"]) for r in ok])
                mm = sum(1 for r in ok if r["train_mismatch"] == "1") if st == "pre" else "—"
                ns = len({r["scene"] for r in rr})
                qq = q(p)
                L.append(f"| {g} | {'合併前' if st=='pre' else '合併後'} | {'是' if tr=='1' else ('否' if tr=='0' else '全部')} | {ns} | {len(rr)} | "
                         f"{sum(r['nogt']=='1' for r in rr)} | {sum(r['dom_gex']=='1' for r in rr)} | {len(ok)} | "
                         + " | ".join(f"{x:.3f}" for x in qq) + f" | {(p*w).sum()/max(w.sum(),1):.3f} | {mm} |")
    L.append("\n- 訓練標籤錯 = 訓練身分(`diag_nest_signal.obj_of_groups`,遮罩 12 視角 IoU 加總 argmax)≠ 真值多數物體。只有合併前有訓練身分。\n")
    L.append("## 2. 逐物體洩漏%(表面)\n")
    L.append("| 組 | 階段 | 進訓練 | 物體數(非GEX) | 洩漏 p50 | p75 | p90 | p95 | max | 平均 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for g in GRPS + ("all",):
        for st in ("pre", "post"):
            for tr in ("1", "0", "*"):
                oo = [o for o in O if (g == "all" or o["group"] == g) and o["stage"] == st and o["gex"] == "0" and (tr == "*" or o["in_train"] == tr)]
                if not oo:
                    continue
                l = np.array([float(o["leak_frac"]) for o in oo])
                qq = q(l, (50, 75, 90, 95, 100))
                L.append(f"| {g} | {'合併前' if st=='pre' else '合併後'} | {'是' if tr=='1' else ('否' if tr=='0' else '全部')} | {len(oo)} | "
                         + " | ".join(f"{x:.3f}" for x in qq) + f" | {l.mean():.3f} |")
    L.append("\n## 3. 合併改不了的錯誤下限(表面,依可見/不可見切)\n")
    L.append("| 組 | 階段 | 進訓練 | 場數 | 有真值表面voxel(非GEX) | 其中可見 | ②沒群號 | ②沒群號(可見) | ②沒群號(不可見) | ②比例 | 有群號且有真值 | ①群內少數 | ①(可見) | ①(不可見) | ①比例 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in GRPS + ("all",):
        for st in ("pre", "post"):
            for tr in (1, 0, "*"):
                keys = [k for k in acc if (g == "all" or k[0] == g) and k[1] == st and (tr == "*" or k[2] == tr)]
                if not keys:
                    continue
                s = defaultdict(int)
                for k in keys:
                    for f, v in acc[k].items():
                        s[f] += v
                L.append(f"| {g} | {'合併前' if st=='pre' else '合併後'} | {'是' if tr==1 else ('否' if tr==0 else '全部')} | {s['scenes']} | "
                         f"{s['gt_surf']} | {s['gt_surf_vis']} | {s['ungrouped']} | {s['ungrouped_vis']} | {s['ungrouped']-s['ungrouped_vis']} | "
                         f"{s['ungrouped']/max(s['gt_surf'],1):.4f} | {s['grouped_gt']} | {s['minority']} | {s['minority_vis']} | "
                         f"{s['minority']-s['minority_vis']} | {s['minority']/max(s['grouped_gt'],1):.4f} |")
    L.append("\n- ① 分母 = 有群號且有真值的表面 voxel(多數為 GEX 的群除外);② 分母 = 有真值的非 GEX 表面 voxel。")
    L.append("- 合併後的①可能比合併前大(GNN 併錯會讓少數變多);②合併前後相同(合併只改群號,已在 group_purity_gtbbox.py 逐 voxel 斷言)")
    L.append("- 表中「①(不可見)」全為 0,且「有群號且有真值」= 「其中可見」−「②沒群號(可見)」逐列成立 → **語意分群的群號只落在可見表面 voxel 上**;不可見表面 voxel 全部沒群號。\n")
    L.append("## 4. 合併前純度最低 30 群\n")
    L.append("| 場景 | 群號 | 有真值voxel | 純度 | 真值多數物體 | 訓練身分 | 組成 | Webots(語意分群) |")
    L.append("|---|---|---|---|---|---|---|---|")
    ok = sorted([r for r in G if r["stage"] == "pre" and r["nogt"] == "0" and r["dom_gex"] == "0"], key=lambda r: (float(r["purity"]), -int(r["n_gt"])))
    for r in ok[:30]:
        root = GP.PRE[r["group"]]
        L.append(f"| {r['scene']} | {r['gid']} | {r['n_gt']} | {float(r['purity']):.3f} | {r['dom']} | {r['train_obj']} | {r['comp']} | "
                 f"`SRP_VIZ_ARGS=\"{r['scene']} 1 {root} surface grayfill\"` |")
    L.append("\n真值對照:把 root 換成 `srp_hull_gtbboxgrow_am1` 並加 `bbox`。Webots 要先完全關閉,從主 repo 完整路徑開 `webots /home/cho/webots_program/worlds/hull_viz.wbt`。")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"寫入 {OUT}")


if __name__ == "__main__":
    main()
