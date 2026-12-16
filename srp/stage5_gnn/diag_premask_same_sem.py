#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_premask_same_sem.py — 實驗前分析:兩群「挖洞前落在同一張遮罩裡」的情況下,單純語意(CLIP cosine)
與單純遮罩(同一遮罩視角比例)各自能否分出同/不同物體(只描述分佈,不代表 3D 實例分割)。

★ 新檔(2026-12-17,使用者同意規格,加速選 B)。唯讀既有資料,只寫新 root。
一條邊 (群 a, 群 b)、一個視角:
  1. 遮罩 = kept_object_masks(mobilesamv2_fast,同分群的背景/地板過濾),再丟 ≥ARM_DROP_THR(0.5) 落在手臂剪影的遮罩
     (同 voxel_sem_cluster_mvssurf.py:101-106);挖洞 = donut_masks(thr=0.8)(同 :107)。
  2. 群位置 = instances.json instances[].masks 記的該群在此視角來源遮罩之【挖洞後】版本聯集(投票用的就是挖洞後)。
     兩群都有來源遮罩才算此視角(= 共同視角)。記名但不在過濾後清單 → raise(不該發生)。
  3. 同一遮罩 = 存在任一張【挖洞前】遮罩 M,|pos_a∩M| ≥ 0.8|pos_a| 且 |pos_b∩M| ≥ 0.8|pos_b|(門檻同挖洞)。
  4. 每條邊:same_frac = 同一遮罩視角數 / 共同視角數;n_covis = 共同視角數;clip_cos = gnn_graph_mvssurf_occ e_feat[:,8]。
重疊數用 srp/stage2_instances/mask_overlap_fast.py(多格編號);--verify 另以原版 donut_masks 與逐像素 AND 重算,
  逐視角比對挖洞輸出、逐邊比對 same/covis 計數,不同即 raise。
用法: ./diag_premask_same_sem.py --group {stkb,occb,nb} (--first N | all | <scene ...>) [--verify]  ;  --summary --out md
輸出: data/eval/diag_premask_<group>/<scene>.npz(12-17 起支援 occb/nb;stkb 輸出不變)
"""
import argparse, json, os, sys, datetime as _dt
from pathlib import Path
import numpy as np, cv2

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import masks as MK, viewpoints as VP   # noqa: E402
from voxel_sem_cluster_donut import donut_masks   # noqa: E402
from mask_overlap_fast import overlap_counts, donut_masks_slots   # noqa: E402

EV = REPO / "data" / "eval"
GROUPS = ("stkb", "occb", "nb")
INST_FMT = "srp_hull_semclusterMVSSe2_r640f16_am1_{g}"
GRAPH_ROOT = "gnn_graph_mvssurf_occ"
MV2 = EV / "mobilesamv2_fast"; ARM = EV / "srp_arm_masks"
OUT_FMT = "diag_premask_{g}"
THR, ARM_DROP_THR, N_VIEWS = 0.8, 0.5, 12


def view_masks(sc, vn):
    km = MK.kept_object_masks(MV2 / sc / vn); ms = [m for m, _ in km]; names = [n for _, n in km]
    ap = ARM / sc / f"{vn}_arm.png"
    if ap.is_file() and ms:
        arm = cv2.imread(str(ap), 0) > 127
        keep = [k for k, m in enumerate(ms) if (m & arm).sum() / max(int(m.sum()), 1) < ARM_DROP_THR]
        ms = [ms[k] for k in keep]; names = [names[k] for k in keep]
    return ms, names


def edge_counts(ms, names, srcv, pairs, fast):
    """回 (donut 輸出 list, {pair: (covis 0/1, same 0/1)})。srcv: {gid: [名稱]}(此視角)。"""
    don = donut_masks_slots(ms, THR) if fast else donut_masks(ms, thr=THR)
    idx = {n: k for k, n in enumerate(names)}
    pos = {}
    for g, fs in srcv.items():
        miss = [f for f in fs if f not in idx]
        if miss: raise ValueError(f"來源遮罩不在過濾後清單:{miss}")
        u = None
        for f in fs: u = don[idx[f]] if u is None else (u | don[idx[f]])
        pos[g] = u
    gl = sorted(pos); n0 = len(ms)
    if fast:
        I = overlap_counts(list(ms) + [pos[g] for g in gl])
        cov = {g: I[n0 + k, :n0] for k, g in enumerate(gl)}; ar = {g: I[n0 + k, n0 + k] for k, g in enumerate(gl)}
    else:
        cov = {g: np.array([int((pos[g] & m).sum()) for m in ms]) for g in gl}; ar = {g: int(pos[g].sum()) for g in gl}
    res = {}
    for a, b in pairs:
        if a not in pos or b not in pos: continue
        if ar[a] == 0 or ar[b] == 0:
            res[(a, b)] = (1, 0); continue
        ok = (cov[a] >= THR * ar[a]) & (cov[b] >= THR * ar[b])
        res[(a, b)] = (1, int(ok.any()))
    return don, res


def run(sc, verify, grp):
    INST_ROOT = INST_FMT.format(g=grp); OUT = EV / OUT_FMT.format(g=grp)
    g = np.load(EV / GRAPH_ROOT / f"{sc}.npz")
    gid = g["n_gid"]; es, ed = g["e_src"], g["e_dst"]
    pairs = [(int(gid[a]), int(gid[b])) for a, b in zip(es, ed)]
    src = {int(r["instance"]): r["masks"] for r in json.loads((EV / INST_ROOT / sc / "instances.json").read_text())["instances"]}
    views = sorted(VP.selected_view_names(N_VIEWS))
    if len(views) != N_VIEWS: raise ValueError(f"{sc}: 視角數 {len(views)}")
    covis = np.zeros(len(pairs), np.int32); same = np.zeros(len(pairs), np.int32)
    for vn in views:
        ms, names = view_masks(sc, vn)
        srcv = {gg: fs for gg, d in src.items() for v, fs in d.items() if v == vn}
        if not ms or not srcv: continue
        don, res = edge_counts(ms, names, srcv, pairs, fast=True)
        if verify:
            don0, res0 = edge_counts(ms, names, srcv, pairs, fast=False)
            if any(not np.array_equal(x, y) for x, y in zip(don, don0)): raise AssertionError(f"{sc}/{vn}: 挖洞輸出不同")
            if res != res0: raise AssertionError(f"{sc}/{vn}: 逐邊結果不同")
        for k, p in enumerate(pairs):
            if p in res: covis[k] += res[p][0]; same[k] += res[p][1]
    frac = np.where(covis > 0, same / np.maximum(covis, 1), np.nan)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(script="srp/stage5_gnn/diag_premask_same_sem.py", when=_dt.datetime.now().isoformat(timespec="seconds"), scene=sc,
                inst=INST_ROOT, graph=GRAPH_ROOT, masks="mobilesamv2_fast kept_object_masks", arm=f"srp_arm_masks drop≥{ARM_DROP_THR}",
                donut_thr=THR, same_thr=THR, views=views, overlap="mask_overlap_fast(多格編號)", verified=bool(verify))
    np.savez_compressed(OUT / f"{sc}.npz", e_src=es, e_dst=ed, e_y=g["e_y"], n_gid=gid, clip_cos=g["e_feat"][:, 8],
                        n_covis=covis, n_same=same, same_frac=frac, build_meta=json.dumps(meta, ensure_ascii=False))


def _load(grp):
    fs = sorted((EV / OUT_FMT.format(g=grp)).glob("*.npz"))
    Y, F, C = [], [], []; ex = {-1: 0, -2: 0}; sub = {}
    for f in fs:
        z = np.load(f); y = z["e_y"]
        for k in ex: ex[k] += int((y == k).sum())
        m = y >= 0; Y.append(y[m]); F.append(z["same_frac"][m]); C.append(z["clip_cos"][m])
        g = f.stem.split("_")[0]; sub[g] = sub.get(g, 0) + 1
    if not fs: raise ValueError(f"{grp}: 沒有輸出")
    return np.concatenate(Y), np.concatenate(F), np.concatenate(C), ex, sub, len(fs)


def _pct(a, b):
    return f"{a:,}({a / b:.1%})" if b else f"{a:,}"


def _tables(name, Y, F, C, ex, sub, n):
    has = ~np.isnan(F); P = has & (Y == 1); N = has & (Y == 0); nP, nN = int(P.sum()), int(N.sum())
    L = [f"## {name}({n:,} 場;{', '.join(f'{k} {v}' for k, v in sorted(sub.items()))})", "",
         "**分母與排除**", "", "| 項目 | 邊數 | 同物體 | 不同物體 |", "|---|---|---|---|",
         f"| e_y∈{{0,1}} | {len(Y):,} | {int((Y==1).sum()):,} | {int((Y==0).sum()):,} |",
         f"| 有共同視角(下表分母) | {int(has.sum()):,} | {nP:,} | {nN:,} |",
         f"| 無共同視角(不列入分佈) | {int((~has).sum()):,} | {int((~has&(Y==1)).sum()):,} | {int((~has&(Y==0)).sum()):,} |", "",
         f"另排除 e_y=-1(無物體){ex[-1]:,} 條、e_y=-2(GEX){ex[-2]:,} 條。", "",
         "**單純遮罩:同一遮罩視角比例**(括號 = 佔該類有共同視角邊)", "", "| 同一遮罩視角比例 | 同物體 | 不同物體 |", "|---|---|---|"]
    for nm, sel in (("= 0", F == 0), ("(0, 0.5)", (F > 0) & (F < .5)), ("[0.5, 1)", (F >= .5) & (F < 1)), ("= 1", F == 1)):
        L.append(f"| {nm} | {_pct(int((P&sel).sum()), nP)} | {_pct(int((N&sel).sum()), nN)} |")
    for title, sel in (("同一遮罩視角比例 > 0", has & (F > 0)), ("同一遮罩視角比例 = 1", has & (F == 1))):
        sp, sn = int((sel&(Y==1)).sum()), int((sel&(Y==0)).sum())
        L += ["", f"**單純語意:{title} 的邊的 CLIP cosine**(括號 = 佔本表該類合計)", "", "| CLIP cosine | 同物體 | 不同物體 |", "|---|---|---|"]
        edges = [-1, .5, .6, .7, .8, .9, 1.0001]
        for lo, hi in zip(edges[:-1], edges[1:]):
            r = sel & (C >= lo) & (C < hi)
            L.append(f"| [{lo:.1f}, {min(hi,1):.1f}{']' if hi > 1 else ')'} | {_pct(int((r&(Y==1)).sum()), sp)} | {_pct(int((r&(Y==0)).sum()), sn)} |")
        L.append(f"| 合計 | {sp:,} | {sn:,} |")
    return L + [""]


def summary(out_md):
    D = {g: _load(g) for g in GROUPS}
    L = ["# 挖洞前同一遮罩 × 單純語意/單純遮罩的同異物分佈(stkb / occb / nb 各自與合計)", "",
         "> ⚠ 只描述邊的分佈,**不代表 3D 實例分割結果**,不可當方法好壞的依據。", "",
         "**用途(使用者 2026-12-17)**:記錄「遮罩與 CLIP 特徵都不能單獨用來分實例,所以需要訓練網路」的數據依據。", "",
         f"- 產生:`srp/stage5_gnn/diag_premask_same_sem.py --summary`({_dt.datetime.now().isoformat(timespec='seconds')});"
         "資料 `data/eval/diag_premask_{stkb,occb,nb}/`(各場 build_meta 記來源;挖洞用 `mask_overlap_fast`,已驗證與原版相同)。", "",
         "## 圖例", "",
         "- **邊** = 一對相鄰語意分群實例(`gnn_graph_mvssurf_occ` 的邊);**同物體/不同物體** = `e_y` 1/0(長框多數決,正式模型訓練標籤)。",
         "- **共同視角** = 兩群在該視角都有來源遮罩。**同一遮罩視角比例** = 有某張挖洞前遮罩同時蓋住兩群位置各 ≥80% 的視角數 ÷ 共同視角數,0～1。",
         "- **CLIP cosine** = 正式網路邊特徵第 9 維(兩群 CLIP 特徵 cosine),-1～1。表內數字 = 邊數。", ""]
    for g in GROUPS: L += _tables(g, *D[g])
    cat = [np.concatenate([D[g][i] for g in GROUPS]) for i in range(3)]
    ex = {k: sum(D[g][3][k] for g in GROUPS) for k in (-1, -2)}
    sub = {k: v for g in GROUPS for k, v in D[g][4].items()}
    L += _tables("合計(stkb + occb + nb)", *cat, ex, sub, sum(D[g][5] for g in GROUPS))
    Path(out_md).write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="*"); ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--verify", action="store_true"); ap.add_argument("--summary", action="store_true"); ap.add_argument("--out"); ap.add_argument("--group", default="stkb")
    a = ap.parse_args()
    if a.summary:
        if not a.out: raise SystemExit("--summary 需 --out")
        summary(a.out); return
    if a.group not in GROUPS: raise SystemExit(f"--group 需為 {GROUPS}")
    OUT = EV / OUT_FMT.format(g=a.group); inst = EV / INST_FMT.format(g=a.group)
    sc = a.scenes
    if a.first or a.scenes == ["all"]:
        have = {p.stem for p in (EV / GRAPH_ROOT).glob(f"{a.group}[0-9]*.npz")}
        sc = sorted(s for s in os.listdir(inst) if s in have)
        if a.first: sc = sc[:a.first]
    for s in sc:
        if not s.startswith(a.group) or not s[len(a.group)].isdigit(): raise ValueError(f"{s} 不屬於 {a.group}")
        if (OUT / f"{s}.npz").is_file() and os.environ.get("FORCE") != "1": continue
        run(s, a.verify, a.group); print(s, flush=True)


if __name__ == "__main__":
    main()
