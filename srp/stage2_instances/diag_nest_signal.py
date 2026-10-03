#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_nest_signal.py — 檢驗假設:「遮罩嵌套關係(有方向+跨視角一致)比現有 span 訊號更能
區分『同物體的部件群』與『兩個相觸物體』」。

★ 新檔,唯讀,不產生任何 root。
★ span_frac / adj / conn3d 直接呼叫 eval_merge_rules.signals()(原封不動,保證與 div 用的完全同一份)。
★ gmask(群→該視角遮罩聯集)的建構程式碼複製自 eval_merge_rules.signals():90-103。
★ 群→物體指派的程式碼複製自 match_eval_v2.scene_stats():69-112。

背景:RESULT_donut_ab.md 證實 donut 是分離的必要手段(關掉後找到率 98.2%→79.2%),
  而損失 100% 發生在 div 合併。span 訊號是對稱覆蓋率(「有沒有第三張遮罩同時蓋住你們」),
  同物體部件(物體本身的遮罩蓋住兩者)與相觸物體(整疊遮罩蓋住兩者)**都會觸發** → 分不開。

本檔量三個訊號對「該不該併」的區分力(AUC):
  span_frac   = 現有訊號(對照組)
  nest_or     = 任一方向嵌套(|X∩Y|/min_area ≥ NEST_THR)的視角比例
  nest_dir    = 單一方向嵌套一致的最大視角比例(有方向性)
  cont_med    = 跨視角 max(|X∩Y|/|X|, |X∩Y|/|Y|) 的中位數(連續版)
標籤:一對相鄰群 (X,Y) 的 obj_of 相同 → 該併(正);不同 → 不該併(負)。

用法: ./diag_nest_signal.py [--limit N]
env : BASE_ROOT HULL_ROOT_NAME MV2_ROOT CAPTURES_ROOT NEST_THR(0.8)
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(HERE))
import eval_mask_grouping as G          # noqa: E402
import eval_merge_methods as M          # noqa: E402
import eval_merge_rules as RU           # noqa: E402
import masks as MK                      # noqa: E402
import viewpoints as VP                 # noqa: E402

EVAL = REPO / "data" / "eval"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}
NEST_THR = float(os.environ.get("NEST_THR", "0.8"))


def obj_of_groups(inst_root, hull_root, sc):
    """回 {群id: GT物體索引} + {群id: 'rep'/'extra'}。
    ★ 複製 match_eval_v2.scene_stats():69-122,只多回傳 obj_of 對照。"""
    hp = EVAL / hull_root / sc / "hull.npz"
    ip = EVAL / inst_root / sc / "instances.npz"
    xp = EVAL / hull_root / sc / "vis_index_12v_v2.npz"
    if not (hp.is_file() and ip.is_file() and xp.is_file()):
        return None, None, None
    Z = np.load(xp, allow_pickle=False)
    meta = json.loads(str(Z["build_meta"]))
    hz = np.load(hp); surf = hz["surface"]
    vox = np.array(np.nonzero(surf)).T; Mv = len(vox)
    if meta["hull_root"] != hull_root or int(Z["n_surf"]) != Mv:
        raise ValueError(f"{sc}: vis_index 與 hull 不符")
    labels = np.load(ip)["labels"]
    if labels.shape != surf.shape:
        raise ValueError(f"{sc}: labels shape 不符")
    labv = labels[tuple(vox.T)]
    ks = [int(k) for k in np.unique(labv) if k > 0]
    objs = [int(o) for o in Z["objs"]]
    onames = {int(o): str(n) for o, n in zip(Z["objs"], Z["obj_names"])}
    short = lambda cid: onames[cid].split("_", 1)[-1]
    nV, nO = len(Z["views"]), len(objs)
    if not ks or nO == 0:
        return None, None, None
    kpos = {k: i for i, k in enumerate(ks)}
    grp = np.full(Mv, -1, np.int32)
    for k in ks:
        grp[labv == k] = kpos[k]
    A = np.zeros((len(ks), nV))
    tsel = grp[Z["tot_p"]] >= 0
    np.add.at(A, (grp[Z["tot_p"]][tsel], Z["tot_v"][tsel]), Z["tot_c"][tsel])
    I = np.zeros((len(ks), nV, nO))
    gsel = grp[Z["gtc_p"]] >= 0
    np.add.at(I, (grp[Z["gtc_p"]][gsel], Z["gtc_v"][gsel], Z["gtc_o"][gsel]), Z["gtc_c"][gsel])
    Ga = Z["gtarea"].astype(np.float64)[None, :, :]
    U = A[:, :, None] + Ga - I
    IOU = np.where(U > 0, I / np.maximum(U, 1e-9), 0.0)
    obj_of = IOU.sum(axis=1).argmax(axis=1)
    nvox = np.array([int((labv == k).sum()) for k in ks])
    g2o = {ks[i]: objs[obj_of[i]] for i in range(len(ks))}
    S = defaultdict(list)
    for i in range(len(ks)):
        S[objs[obj_of[i]]].append(i)
    cls = {}
    for o, lst in S.items():
        if short(o) in GEX:
            for i in lst:
                cls[ks[i]] = "gex"
            continue
        rep = lst[int(np.argmax(nvox[lst]))]
        for i in lst:
            cls[ks[i]] = "rep" if i == rep else "extra"
    gexobj = {o for o in objs if short(o) in GEX}
    return g2o, cls, gexobj


def nest_signals(sc, views, bg, ker):
    """回 {pair: (nest_or, nest_dir, cont_med, covis)}。
    ★ gmask 建構複製自 eval_merge_rules.signals():90-103(同一套 kept 遮罩、同 >30 像素門檻)。"""
    hit_or = defaultdict(int); hit_ab = defaultdict(int); hit_ba = defaultdict(int)
    conts = defaultdict(list); covis = defaultdict(int)
    for vn in views:
        km = MK.kept_object_masks(G.MV2 / sc / vn)
        n2m = {n: m for m, n in km}
        gmask = {}
        for gid, pairs in bg.items():
            mm = None
            for (v, nm) in pairs:
                if v != vn:
                    continue
                m = n2m.get(nm)
                if m is not None:
                    mm = m if mm is None else (mm | m)
            if mm is not None and int(mm.sum()) > 30:
                gmask[gid] = mm
        gids = list(gmask)
        if len(gids) < 2:
            continue
        mu = {g: gmask[g].astype(np.uint8) for g in gids}
        area = {g: int(gmask[g].sum()) for g in gids}
        for i in range(len(gids)):
            for j in range(i + 1, len(gids)):
                a, b = gids[i], gids[j]
                if (cv2.dilate(mu[a], ker).astype(bool) & gmask[b]).sum() < 30:
                    continue                               # 與 signals() 同一個相鄰判定
                key = (min(a, b), max(a, b))
                covis[key] += 1
                inter = int((gmask[a] & gmask[b]).sum())
                ra = inter / max(area[a], 1); rb = inter / max(area[b], 1)
                conts[key].append(max(ra, rb))
                ab = ra >= NEST_THR      # a 被 b 包含
                ba = rb >= NEST_THR      # b 被 a 包含
                if ab or ba:
                    hit_or[key] += 1
                if key[0] == a:
                    hit_ab[key] += int(ab); hit_ba[key] += int(ba)
                else:
                    hit_ab[key] += int(ba); hit_ba[key] += int(ab)
    out = {}
    for k, c in covis.items():
        if c == 0:
            continue
        out[k] = (hit_or[k] / c, max(hit_ab[k], hit_ba[k]) / c,
                  float(np.median(conts[k])) if conts[k] else 0.0, c)
    return out


def auc(pos, neg):
    """Mann-Whitney U / ROC-AUC;平手算 0.5。"""
    if not pos or not neg:
        return float("nan")
    allv = np.concatenate([np.asarray(pos, float), np.asarray(neg, float)])
    r = allv.argsort().argsort().astype(float)
    # 平手取平均 rank
    order = np.argsort(allv); s = allv[order]
    i = 0
    rr = np.empty(len(s))
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        rr[i:j + 1] = (i + j) / 2.0
        i = j + 1
    r = np.empty(len(allv)); r[order] = rr
    n1 = len(pos); n2 = len(neg)
    return (r[:n1].sum() - n1 * (n1 - 1) / 2) / (n1 * n2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst-root", default="srp_hull_semcluster_reNNfpSd_am1_stkb")
    ap.add_argument("--hull-root", default="srp_hull_mv2_v12_am1")
    ap.add_argument("--scenes", default=str(REPO / "srp" / "nk_lowel" / "scenes_common294.txt"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default="base")
    a = ap.parse_args()
    scenes = [l.strip() for l in open(a.scenes) if l.strip()]
    if a.limit:
        scenes = scenes[:a.limit]
    views = sorted(VP.selected_view_names(12))
    Rd = 3; offs = [(dx, dy) for dx in range(-Rd, Rd + 1) for dy in range(-Rd, Rd + 1) if dx * dx + dy * dy <= Rd * Rd]
    ker = np.ones((RU.KB, RU.KB), np.uint8)
    rows = []
    n_rep = n_extra = n_gex = 0
    n_c3 = n_skip_gex = 0
    for si, sc in enumerate(scenes):
        g2o, cls, gexobj = obj_of_groups(a.inst_root, a.hull_root, sc)
        if g2o is None:
            continue
        for v in cls.values():
            n_rep += v == "rep"; n_extra += v == "extra"; n_gex += v == "gex"
        bg = M.baseline_groups(sc, views)
        adj, pm, sf, c3 = RU.signals(sc, views, bg, offs, ker)     # ★原封不動呼叫
        ns = nest_signals(sc, views, bg, ker)
        n_c3 += len(c3)
        for key in c3:
            x, y = key
            if x not in g2o or y not in g2o:
                continue
            if g2o[x] in gexobj or g2o[y] in gexobj:
                n_skip_gex += 1; continue
            same = int(g2o[x] == g2o[y])
            nor, ndir, cmed, cov = ns.get(key, (0.0, 0.0, 0.0, 0))
            rows.append((sc, x, y, same, round(sf.get(key, 0.0), 4),
                         round(nor, 4), round(ndir, 4), round(cmed, 4), cov))
        if (si + 1) % 30 == 0:
            print(f"  {si+1}/{len(scenes)}  累計相鄰對={len(rows)}", flush=True)

    out = HERE / f"diag_nest_signal_{a.tag}_pairs.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "gid_x", "gid_y", "same_obj", "span_frac", "nest_or", "nest_dir", "cont_med", "covis"])
        w.writerows(rows)

    P = [r for r in rows if r[3] == 1]; N = [r for r in rows if r[3] == 0]
    print("\n" + "=" * 78)
    print(f"## 分母 / 一致性")
    print(f"場數={len(scenes)}  inst_root={a.inst_root}  hull={a.hull_root}  MV2={G.MV2.name}  NEST_THR={NEST_THR}")
    print(f"群分類:代表群={n_rep}  過切群={n_extra}  GEX群={n_gex}   (對照 match_eval_v2:1455 / 1335 / 0)")
    print(f"3D 連通相鄰對(conn3d)總數={n_c3}  納入分析={len(rows)}  因 GEX 排除={n_skip_gex}")
    print(f"  同物體對(該併,正類)={len(P)}   不同物體對(不該併,負類)={len(N)}")
    print("\n## 區分力 AUC(1.0=完美,0.5=無區分力)")
    print("| 訊號 | 說明 | AUC | 正類平均 | 負類平均 |")
    print("|---|---|---|---|---|")
    for idx, (nm, desc) in enumerate([(4, ("span_frac", "現有訊號:有第三張遮罩同時覆蓋兩群≥60% 的視角比例")),
                                      (5, ("nest_or", "任一方向嵌套(交集/較小面積≥0.8)的視角比例")),
                                      (6, ("nest_dir", "單一方向嵌套一致的最大視角比例(有方向性)")),
                                      (7, ("cont_med", "跨視角 max(交集/各自面積) 的中位數(連續版)"))]):
        col = nm; name, d = desc
        pv = [r[col] for r in P]; nv = [r[col] for r in N]
        print(f"| `{name}` | {d} | **{auc(pv, nv):.4f}** | {np.mean(pv):.4f} | {np.mean(nv):.4f} |")
    print("\n## 各訊號掃門檻(判定『該併』的 precision / recall)")
    for col, name in [(4, "span_frac"), (5, "nest_or"), (6, "nest_dir"), (7, "cont_med")]:
        print(f"\n### {name}")
        print("| 門檻 | 判該併對數 | TP | FP | precision | recall |")
        print("|---|---|---|---|---|---|")
        for th in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
            sel = [r for r in rows if r[col] > th]
            tp = sum(1 for r in sel if r[3] == 1); fp = len(sel) - tp
            pr = tp / len(sel) if sel else float("nan")
            rc = tp / len(P) if P else float("nan")
            print(f"| >{th} | {len(sel)} | {tp} | {fp} | {pr:.4f} | {rc:.4f} |")
    print(f"\n[存檔] {out.name}")


if __name__ == "__main__":
    main()
