#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""group_purity_gtbbox.py — 用 GT bbox 長框真值,量語意分群(GNN 訓練資料)與 c4 合併後每群混了多少別的物體。

★ 新檔(2026-11-24,使用者確認規格)。唯讀,不改任何既有檔;指標直接 import
  stack_leak_nosep.label_stats(既有定義,原檔不改),只把真值從 gtlabel 換成 gtbboxgrow。

拿什麼:
  真值   data/eval/srp_hull_gtbboxgrow_am1/<場>/instances.npz   (gt_bbox_grow_labels.py 產;全 occupancy 有標)
  hull   data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz            surface / 網格
  合併前 data/eval/srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}/<場>/instances.npz   (GNN 訓練資料)
  合併後 data/eval/srp_hull_divB_t101_{c4pbnlr1e490,occbc4pbnlr1e490,nbc4pbnlr1e490}/<場>/instances.npz
  訓練身分 diag_nest_signal.obj_of_groups(遮罩 12 視角 IoU 加總 argmax;只當對照,不當真值)
  訓練場   srp/stage2_instances/pair_feats_pooled.csv 的 scene,扣 train_cv4 排除的 nb6_scene0111 / nb6_scene0056
做什麼:
  真值只取表面 voxel(群只存在表面);重疊(N+1)、邊界(N+2)當 0 並另計。
  label_stats(真值表面, 群 labels) → 每群 dom(真值多數物體)、purity;每物體 leak_frac。
  合併前另算:訓練身分 vs 真值多數物體 是否不同(train_mismatch)。
排除(結果檔顯著標註):train_cv4 排除的 nb6_scene0111/nb6_scene0056 無 c4 輸出 → 只算合併前;dom 為 GEX 的群不計;GEX 物體不計逐物體洩漏;群內無任何真值標籤 → 另計(nogt)。
一致性檢查(raise):
  真值 / hull / 群 網格相同;真值物體數 == annotations 物體數;
  合併前後「有沒有群號」逐 voxel 相同(合併只改群號);群標籤全落在表面內;
  訓練身分的物體名必須在真值 labelmap 內。
輸出:<out>_groups.csv(逐群)、<out>_objects.csv(逐物體)
用法:./group_purity_gtbbox.py --scenes <檔或場名...> --out <前綴>
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
sys.path.insert(0, str(REPO / "srp" / "io"))
import stack_leak_nosep as SL                 # noqa: E402
import diag_nest_signal as DN                 # noqa: E402
import eval_mesh as EM                        # noqa: E402

EVAL = REPO / "data" / "eval"
HULL = "srp_hull_mv2_v12_am1"
GT = "srp_hull_gtbboxgrow_am1"
PRE = {"stkb": "srp_hull_semcluster_reNNfpSd_am1_stkb", "occb": "srp_hull_semcluster_reNNfpSd_am1_occb",
       "nb": "srp_hull_semcluster_reNNfpSd_am1_nb"}
POST = {"stkb": "srp_hull_divB_t101_c4pbnlr1e490", "occb": "srp_hull_divB_t101_occbc4pbnlr1e490",
        "nb": "srp_hull_divB_t101_nbc4pbnlr1e490"}
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
TRAIN_EXCLUDE = {"nb6_scene0111", "nb6_scene0056"}


def grp(sc):
    for g in ("stkb", "occb", "nb"):
        if sc.startswith(g):
            return g
    raise ValueError(sc)


def short(n):
    return n.split("_", 1)[-1]


def same_grid(a, b, what):
    if a["labels"].shape != b["labels"].shape or not np.allclose(a["grid_min"], b["grid_min"]) \
            or float(a["voxel_size"]) != float(b["voxel_size"]):
        raise ValueError(f"網格不一致:{what}")


def run_scene(sc, train_set):
    g = grp(sc)
    gz = np.load(EVAL / GT / sc / "instances.npz")
    meta = json.loads(str(gz["build_meta"]))
    if meta["hull_root"] != HULL:
        raise ValueError(f"{sc}: 真值 hull_root={meta['hull_root']}")
    idx2name = {int(k): v for k, v in meta["labelmap"].items()}
    N = len(idx2name)
    if N != len(EM.gt_objects(sc)):
        raise ValueError(f"{sc}: 真值物體數 {N} != annotations")
    hz = np.load(EVAL / HULL / sc / "hull.npz")
    surf = hz["surface"].astype(bool) & hz["occupancy"].astype(bool)
    hzl = {"labels": surf, "grid_min": hz["grid_min"], "voxel_size": hz["voxel_size"]}
    same_grid(gz, hzl, f"{sc} 真值 vs hull")
    gt = gz["labels"].astype(np.int32).copy()
    gt[~surf] = 0
    special = (gt == N + 1) | (gt == N + 2)
    gt[special] = 0
    pre = np.load(EVAL / PRE[g] / sc / "instances.npz"); same_grid(gz, pre, f"{sc} 真值 vs 合併前")
    pp = EVAL / POST[g] / sc / "instances.npz"
    if not pp.is_file():
        # ★ 2026-11-25:c4 nb 目錄實測 1694 場,缺的正好是 train_cv4 排除的 nb6_scene0111 / nb6_scene0056
        #   → 這兩場只算合併前;其他場缺檔一律 raise(不靜默跳過)。
        if sc not in TRAIN_EXCLUDE:
            raise FileNotFoundError(pp)
        post = None
    else:
        post = np.load(pp); same_grid(gz, post, f"{sc} 真值 vs 合併後")
    lp = pre["labels"]; lq = post["labels"] if post is not None else lp
    if ((lp > 0) & ~surf).any() or ((lq > 0) & ~surf).any():
        raise ValueError(f"{sc}: 群標籤落在表面外")
    if post is not None and not np.array_equal(lp > 0, lq > 0):
        raise ValueError(f"{sc}: 合併前後有群號的 voxel 不同 "
                         f"(前有後無 {int(((lp>0)&(lq==0)).sum())}, 前無後有 {int(((lp==0)&(lq>0)).sum())})")
    g2o, _, _ = DN.obj_of_groups(PRE[g], HULL, sc)
    Z = np.load(EVAL / HULL / sc / "vis_index_12v_v2.npz")
    cid2name = {int(o): str(n) for o, n in zip(Z["objs"], Z["obj_names"])}
    names = set(idx2name.values())
    rows, orows = [], []
    for stage, lab in (("pre", lp),) + ((("post", lq),) if post is not None else ()):
        st = SL.label_stats(gt, lab, idx2name)
        for i in sorted(int(k) for k in np.unique(lab) if k > 0):
            m = lab == i
            vals, cnts = np.unique(gt[m & (gt > 0)], return_counts=True)
            comp = {idx2name[int(v)]: int(c) for v, c in zip(vals, cnts)}
            dom = idx2name[st["dom"][i]] if i in st["dom"] else ""
            tr = ""
            if stage == "pre" and g2o is not None and i in g2o:
                tr = cid2name[int(g2o[i])]
                if tr not in names:
                    raise ValueError(f"{sc}: 訓練身分 {tr} 不在真值 labelmap")
            rows.append(dict(scene=sc, group=g, stage=stage, gid=i, in_train=int(sc in train_set),
                             n_vox=int(m.sum()), n_gt=int(sum(comp.values())),
                             n_special=int((m & special).sum()), n_uncovered=int((m & (gz["labels"] == 0)).sum()),
                             dom=dom, purity=round(st["purity"](i), 6) if dom else "",
                             dom_gex=int(bool(dom) and short(dom) in GEX), nogt=int(not dom),
                             train_obj=tr, train_mismatch=(int(tr != dom) if (tr and dom) else ""),
                             comp=json.dumps(comp, ensure_ascii=False)))
        for o, p in st["per"].items():
            orows.append(dict(scene=sc, group=g, stage=stage, in_train=int(sc in train_set), obj=p["name"],
                              gex=int(short(p["name"]) in GEX), tot=p["tot"],
                              leak_frac=round(p["leak_frac"], 6), unassigned_frac=round(p["unassigned_frac"], 6),
                              fragment_frac=round(p["fragment_frac"], 6),
                              leak_by_obj=json.dumps({idx2name[q]: round(v, 6) for q, v in p["leak_by_obj_frac"].items()},
                                                     ensure_ascii=False)))
    return rows, orows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    scenes = []
    for s in a.scenes:
        p = Path(s)
        scenes += [l.strip() for l in open(p) if l.strip()] if p.is_file() else [s]
    train = {r["scene"] for r in csv.DictReader(open(REPO / "srp/stage2_instances/pair_feats_pooled.csv"))} - TRAIN_EXCLUDE
    R, O = [], []
    for k, sc in enumerate(scenes):
        r, o = run_scene(sc, train); R += r; O += o
        if (k + 1) % 50 == 0:
            print(f"  {k+1}/{len(scenes)}", flush=True)
    for suf, rows in (("_groups.csv", R), ("_objects.csv", O)):
        with open(a.out + suf, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"場數 {len(scenes)}  群列 {len(R)}  物體列 {len(O)} → {a.out}_*.csv")


if __name__ == "__main__":
    main()
