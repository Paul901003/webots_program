#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""merge_gbm_guard_partition.py — 複製自 merge_gbm_guard.py(原檔不改),給新管線群(srp_hull_semclsPart_bgonly_am1_<g>)用。
★ 新檔(2026-12-18,使用者同意規格)。守衛 / union-find / div / 寫出邏輯逐字相同,只改三處:
  1. 群來源讀 instances.json 的 "regions"(新群沒有 "masks");寫出的 instances.json 欄位仍叫 masks,內容為 (視角, 區域編號)。
  2. 不在分數檔的場:改用 data/eval/<GRAPH_DIR,預設 gnn_graph_partition>/<場>.npz 的邊數 == 0 驗證(原檔用 RU.signals 讀舊 SAM 遮罩重算)。
  3. 任一場出錯 → raise(原檔 try/except 只印 [fail] 跳過)。
--- 原 docstring ---
merge_gbm_guard.py — 階段 B-2:把 divB 的候選邊門檻從 span_frac 換成 GBM 機率。

★ 由 merge_div_guard.py 程式化複製。改動只有五處(守衛與寫出邏輯一字未動):
  1. 候選邊:span_edges = [k for k in c3 if span_frac[k] > SPAN_THR]
       → [k for k in c3 if prob[k] > PROB_THR],prob 讀 pair_score_gbm_oof.csv(out-of-fold)
  2. c3(3D 連通相鄰對)不再呼叫 eval_merge_rules.signals(),直接取 CSV 的 key。
     ★ 這是合法的:diag_nest_signal.py 就是迭代 signals() 回的 c3 產出那個 CSV,
       且 stkb 的 GEX 排除數實測為 0 → CSV 的 key = conn3d 全集,無遺漏。
     好處:signals() 佔原流程 75% 時間,省掉後本腳本很快。
  3. union-find 的 order_key 從 span_frac 改 prob(強邊先併,語意相同)
  4. 不寫 divA(本實驗不評估 divA,省 50% 的 npz 寫入;divA 的定義與 SPAN_THR 無關)
  5. build_meta 記 method="GBM_guard" / prob_thr / feature_set / oof

守衛 guarded_union_find 完全保留 —— 它是【傳遞性約束】(防兩個完整物經碎片橋接),
不是單對特徵,所以不該被 GBM 取代;θ 仍然掃。

依據:RESULT_pair_learnability_stageA.md(配對層級 AUC 0.9007→0.9740,四判準全過)
      gbm_pair_score.py 的 OOF 機率(P>0.3 時 precision 0.9276/recall 0.9800,
      皆優於 span_frac>0.99 的 0.9079/0.9578)
⚠ 配對 AUC ≠ 端到端;合併有傳遞性,必須掃完整 θ 曲線在可比操作點比才算兌現。

env:PROB_THR(預設 0.5) PAIR_SCORE(預設 pair_score_gbm_oof.csv) THETAS OUT_SUFFIX
    BASE_ROOT HULL_ROOT_NAME
輸出:srp_hull_divB_t{int(θ*100)}{OUT_SUFFIX}
"""
import sys
import os
import json
import glob
from pathlib import Path

import numpy as np

SUFFIX = os.environ.get("OUT_SUFFIX", "")   # 區分不同 base(如 _mv20)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_mask_grouping as G
import eval_merge_methods as M
import eval_merge_rules as RU
import viewpoints as VP

THETAS = [float(x) for x in os.environ.get("THETAS", "0.4,0.5,0.6").split(",")]
PROB_THR = float(os.environ.get("PROB_THR", "0.5"))
PAIR_SCORE = os.environ.get("PAIR_SCORE", "pair_score_gbm_oof.csv")


def load_prob():
    """回 {scene: {(x,y): prob}}。key 即 conn3d 全集(見檔首說明)。"""
    import csv as _csv
    from collections import defaultdict as _dd
    p = Path(__file__).resolve().parent / PAIR_SCORE
    if not p.is_file():
        raise FileNotFoundError(f"{p} 不存在;先跑 gbm_pair_score.py")
    out = _dd(dict)
    for r in _csv.DictReader(open(p)):
        x, y = int(r["gid_x"]), int(r["gid_y"])
        out[r["scene"]][(min(x, y), max(x, y))] = float(r["prob"])
    return dict(out)


def group_div(occ, labels, gids):
    g0, g1, g2 = np.gradient(occ.astype(float))
    out = {}
    for k in gids:
        m = (labels == k)
        grad = np.stack([g0[m], g1[m], g2[m]], 1)
        mag = np.linalg.norm(grad, axis=1); keep = mag > 1e-6
        if keep.sum() < 20:
            out[k] = 0.0; continue
        u = grad[keep] / mag[keep, None]
        # ★ 2026-10-04:clip 到 [0,1]。法向完全同向時 ‖mean‖ 浮點上可能算成
        #   1.0000000000000011 → 1-它 = -1.11e-15 → `div >= 0.0` 為 False
        #   → θ=0 時該群不被判 complete、守衛不拒絕 → 「θ=0 = 完全不合併」失效
        #   (實測 occb4_scene0288 群3;occb 1640 場中 1 場)。
        #   只影響 div ∈ [-1e-15, 0) 的群,且只在 θ=0 改變行為(θ≥0.2 時兩者都 < θ),
        #   所以對既有 root 在實際操作點的可重現性無影響。
        out[k] = float(min(1.0, max(0.0, 1 - np.linalg.norm(u.mean(0)))))
    return out


def guarded_union_find(nodes, edges, complete, order_key=None):
    """完整度守衛版 union-find:每個 component 記「是否已含原始完整群」;
    若一條邊要合併的兩個 component 都已含完整群 → 拒絕(不讓兩個完整物經碎片橋接串起)。
    碎片(不含完整群)仍可黏到某完整物。edges 依 order_key 由大到小處理(強 span 先),
    保證『兩完整物不同群』與順序無關,順序只影響碎片黏哪邊。"""
    par = {n: n for n in nodes}
    has = {n: bool(complete.get(n, False)) for n in nodes}   # 該 root 的 component 是否含完整群
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    es = sorted(edges, key=order_key, reverse=True) if order_key else list(edges)
    for a, b in es:
        if a not in par or b not in par:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if has[ra] and has[rb]:          # ★兩塊都已含完整群 → 拒絕橋接
            continue
        par[ra] = rb
        has[rb] = has[ra] or has[rb]
    return {n: find(n) for n in nodes}


def baseline_groups_regions(scene, views):
    """同 eval_merge_methods.baseline_groups,但讀 "regions"。回 {gid: set((view, 區域編號))}。"""
    d = json.loads((G.EVAL / M.BASE / scene / "instances.json").read_text())
    vset = set(views); out = {}
    for it in d["instances"]:
        out[it["instance"]] = {(vn, int(r)) for vn, rs in it["regions"].items() if vn in vset for r in rs}
    return out


def write_root(scene, bg, g2comp, out_root, meta):
    bp = G.EVAL / M.BASE / scene / "instances.npz"
    z = np.load(bp); labels = z["labels"].astype(np.int32); new = np.zeros_like(labels)
    reps = {}; g2c = {}
    for g in bg:
        r = g2comp[g]
        if r not in reps:
            reps[r] = len(reps) + 1
        g2c[g] = reps[r]
    for g, c in g2c.items():
        new[labels == g] = c
    save = {"labels": new, "grid_min": z["grid_min"], "voxel_size": z["voxel_size"],
            "build_meta": json.dumps(meta, ensure_ascii=False)}
    if "occupancy" in z.files:
        save["occupancy"] = z["occupancy"]
    out = G.EVAL / out_root / scene; out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "instances.npz", **save)
    # instances.json(遮罩無損聯集,供其他工具)
    from collections import defaultdict
    cm = defaultdict(lambda: defaultdict(set))
    for g, c in g2c.items():
        for (vn, nm) in bg[g]:
            cm[c][vn].add(nm)
    insts = [{"instance": c, "n_vox": int((new == c).sum()),
              "masks": {vn: sorted(s) for vn, s in sorted(cm[c].items())}} for c in sorted(set(g2c.values()))]
    (out / "instances.json").write_text(json.dumps(
        {"scene": scene, "n_instances": len(insts), "meta": meta, "instances": insts}, indent=2, ensure_ascii=False))


def main():
    scenes = sys.argv[1:]
    if not scenes:
        scenes = []
        for grp in G.GROUPS:
            scenes += sorted(Path(p).name for p in glob.glob(str(G.MV2 / f"{grp}_scene*")))
    views = sorted(VP.selected_view_names(12))
    Rd = 3; offs = [(dx, dy) for dx in range(-Rd, Rd + 1) for dy in range(-Rd, Rd + 1) if dx * dx + dy * dy <= Rd * Rd]
    ker = np.ones((RU.KB, RU.KB), np.uint8)
    PROB = load_prob()
    # ★ 場景不在 CSV = 該場「0 個 3D 相鄰對」(所有群在 3D 上都分開,本來就不需合併)。
    #   這是合法狀態,不是錯誤:實測 294 場中有 1 場(stkb4_scene0170,3 群全分開)。
    #   但必須【計數回報】,否則若哪天是真的缺資料就會被默默吃掉。
    nopair = [s_ for s_ in scenes if s_ not in PROB]
    print(f"場景={len(scenes)},θ={THETAS},PROB_THR={PROB_THR},配對分數={PAIR_SCORE}", flush=True)
    print(f"  其中 0 個相鄰對的場(不合併,照樣寫出)= {len(nopair)}", flush=True)
    # ★ 2026-10-04:原本是「缺的場 > 5% 就 raise」。那個 5% 是照 stkb(1/1562=0.06%)拍的,
    #   occb 有 101/1640=6.2% 的場【合法地】沒有候選邊(遮擋場,群體在 3D 上彼此分離),
    #   直接被擋下跑不動。5% 只是比例代理,不是真正要檢查的條件 ——
    #   真正該斷言的是:缺的場必須【真的】conn3d==0。所以改成對每個缺的場重算
    #   RU.signals() 並斷言 conn3d 為空;只要有一場 >0 就是 CSV 真的漏了,立刻 raise。
    #   代價只在缺的場上(occb 101 場、stkb 1 場),且無魔術常數。
    if nopair:
        print(f"  → 逐場讀新圖驗證這 {len(nopair)} 場真的 0 條邊…", flush=True)
        leak = []
        for s_ in nopair:
            ne_ = len(np.load(G.EVAL / os.environ.get("GRAPH_DIR", "gnn_graph_partition") / f"{s_}.npz")["e_src"])   # 2026-12-18 opt-in GRAPH_DIR(重訓版 gnn_graph_partition_gtb)
            if ne_ > 0:
                leak.append((s_, ne_))
        if leak:
            raise ValueError(
                f"{len(leak)}/{len(nopair)} 個不在 {PAIR_SCORE} 的場其實有候選邊 → CSV 真的不完整。"
                f"前 10 個(場, conn3d 邊數):{leak[:10]}")
        print(f"  ✓ {len(nopair)}/{len(nopair)} 場驗證通過(conn3d 全為 0)", flush=True)
    for i, sc in enumerate(scenes):
        if True:
            bg = baseline_groups_regions(sc, views)
            gids = list(bg)
            occ = np.load(G.EVAL / RU.HULL / sc / "hull.npz")["occupancy"]
            labels = np.load(G.EVAL / M.BASE / sc / "instances.npz")["labels"]
            div = group_div(occ, labels, gids)
            pr = PROB.get(sc, {})                  # 不在 CSV = 該場 0 個相鄰對(見 main 的註解)
            c3 = list(pr.keys())                       # CSV 的 key = conn3d 全集
            span_edges = [k for k in c3 if pr[k] > PROB_THR]
            for th in THETAS:
                tag = f"t{int(th*100)}"
                complete = {g: (div.get(g, 0) >= th) for g in gids}          # 原始群是否完整
                ordk = lambda e: pr.get((min(e[0], e[1]), max(e[0], e[1])), 0.0)  # 強機率先併
                # 只寫 divB(本實驗不評估 divA,見檔首改動 4)
                gB = guarded_union_find(gids, span_edges, complete, ordk)
                write_root(sc, bg, gB, f"srp_hull_divB_{tag}{SUFFIX}",
                           {"script": "merge_gbm_guard.py", "method": "GBM_guard", "theta": th,
                            "prob_thr": PROB_THR, "pair_score": PAIR_SCORE,
                            "feature_set": "B_order_invariant_11", "oof": True, "src": M.BASE,
                            "hull": RU.HULL, "script_copy": "merge_gbm_guard_partition.py"})
        if (i + 1) % 30 == 0:
            print(f"  {i+1}/{len(scenes)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
