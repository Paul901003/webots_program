#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_sampling_convergence.py — 量 GT mesh 採樣的兩件事:(c) seed 變異、(b) 點數收斂。

★ 新檔(2026-10-08)。純量測,不改任何指標定義。

【為什麼量】
eval_geom3d 的 GT 是 trimesh.sample.sample_surface 在 mesh 表面隨機撒點。原本【沒傳 seed】,
trimesh 內部用 np.random 全域狀態 → 每次跑的點不同 → 數字不是逐位元可重現
(已 commit 的 geom3d 數字受此影響)。已補 MESH_SEED(預設 0)。
但「固定 seed」只解決可重現,沒回答「50000 點夠不夠」。所以要量兩件事:
  (c) seed 變異:固定點數、換 seed,指標變動多少 → 這是採樣雜訊的量級
  (b) 點數收斂:固定 seed、加點數,指標變動多少 → 若 50k→100k 的變化【小於】(c) 的雜訊,
      則 50k 已足夠;否則量到的誤差有一部分來自採樣密度而非重建品質
(此驗證方式由外部審閱建議;我先前只做了「採樣點平均間距 0.33–0.50mm,比 5mm 方塊細 10–15 倍」
 的間距論證,那是間接的。)

【做法】直接 import eval_geom3d 並呼叫它的 process() —— 不複製任何計算邏輯,
  只在呼叫前覆寫模組層的 N_MESH_PTS / MESH_SEED,確保走的是完全同一條程式碼路徑。
【看哪三個量】B_pr@5.0(precision)、B_re_vis@5.0(recall,可見分母)、B_rmse_t2p_vis_mm
【分母 / 排除項】每組前 N 場(預設 50);GEX 三組皆 0;只用 GBM 那個 root
  (三個 root 的「有群方塊」集合實測相同,s_pred 不受 root 影響)
【限制】只量採樣,不含相對門檻的實作。

用法:HULL_ROOT_NAME=srp_hull_mv2_v12_am1 ./diag_sampling_convergence.py [--limit 50]
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "srp" / "io"))
import eval_geom3d as G

GROUPS = [("stkb(堆疊)", "scenes_stkb_heldout1268.txt", "srp_hull_divB_t101_GBMtest70"),
          ("occb(遮擋)", "scenes_occb.txt",             "srp_hull_divB_t101_occbGBM70"),
          ("nb(單純)",   "scenes_nb.txt",               "srp_hull_divB_t101_nbGBM70")]
KEYS = [("B_pr@5.0", "precision@5mm", 4), ("B_re_vis@5.0", "recall(可見)@5mm", 4),
        ("B_rmse_t2p_vis_mm", "RMSE 真實→預測(可見,mm)", 3)]
SEEDS = (0, 1, 2, 3, 4)
NPTS = (25000, 50000, 100000, 200000)
TAUS_M = [t / 1000.0 for t in G.TAUS_MM]


def run(scenes, root, npts, seed, tag=None):
    """跑一組設定,回 {key: 逐場陣列}。直接用 eval_geom3d.process,不複製邏輯。
    ★ tag 給定時,把【逐場原始值】存成 CSV(使用者要求:100k/200k 與各 seed 的結果都要留)。"""
    G.N_MESH_PTS = npts
    G.MESH_SEED = seed
    rows = [G.process(sc, root, TAUS_M) for sc in scenes]
    out = {}
    for k, _lbl, _nd in KEYS:
        out[k] = np.array([float(r[k]) for r in rows])
    out["_n_perobj"] = np.array([float(r["n_perobj"]) for r in rows])
    if tag is not None:
        cols = (["scene", "n_perobj", "n_mesh_pts", "mesh_seed"]
                + [k for k, _l, _n in KEYS] + ["n_gt", "n_gt_pts", "n_gt_pts_vis", "n_gex"])
        f = HERE / f"sampling_{tag}_npts{npts}_seed{seed}_perscene.csv"
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
    return out


def wavg(v, w):
    return float((v * w).sum() / w.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=50)
    a = ap.parse_args()
    L = ["# GT mesh 採樣:seed 變異與點數收斂\n",
         f"腳本:`srp/stage2_instances/diag_sampling_convergence.py`  hull:`{G.HULL_ROOT.name}`\n",
         f"每組取場景清單的前 **{a.limit}** 場。GEX 排除三組皆 0。"
         f"池化用該場 `n_perobj` 加權。\n"]
    for gname, scf, root in GROUPS:
        scenes = [l.strip() for l in open(REPO / "srp" / "nk_lowel" / scf) if l.strip()][:a.limit]
        print(f"===== {gname} =====", flush=True)

        # ---- (c) seed 變異:固定 50000 點 ----
        res_s = {}
        for sd in SEEDS:
            res_s[sd] = run(scenes, root, 50000, sd, tag=gname.split("(")[0])
            print(f"  seed={sd} 完成", flush=True)
        L.append(f"\n## {gname} —— (c) seed 變異(固定 50000 點,`{root}`,{len(scenes)} 場)\n")
        L.append("| 量 | " + " | ".join(f"seed={s}" for s in SEEDS)
                 + " | 5 個 seed 的全距 | 逐場標準差(對場平均) |")
        L.append("|---|" + "---|" * (len(SEEDS) + 2))
        seed_spread = {}
        for k, lbl, nd in KEYS:
            w = res_s[0]["_n_perobj"]
            pooled = [wavg(res_s[s][k], w) for s in SEEDS]
            per_scene = np.stack([res_s[s][k] for s in SEEDS])      # (5, 場)
            sd_scene = float(per_scene.std(axis=0).mean())
            rng = max(pooled) - min(pooled)
            seed_spread[k] = (rng, sd_scene)
            L.append(f"| {lbl} | " + " | ".join(f"{v:.{nd}f}" for v in pooled)
                     + f" | **{rng:.{nd}f}** | {sd_scene:.{nd}f} |")

        # ---- (b) 點數收斂:固定 seed=0 ----
        res_n = {}
        for n in NPTS:
            res_n[n] = run(scenes, root, n, 0, tag=gname.split("(")[0])
            print(f"  npts={n} 完成", flush=True)
        L.append(f"\n## {gname} —— (b) 點數收斂(固定 seed=0,`{root}`,{len(scenes)} 場)\n")
        L.append("| 量 | " + " | ".join(f"{n//1000}k" for n in NPTS)
                 + " | 50k→100k 的變化 | 對照:seed 變異的全距 | 50k 夠嗎 |")
        L.append("|---|" + "---|" * (len(NPTS) + 3))
        for k, lbl, nd in KEYS:
            w = res_n[50000]["_n_perobj"]
            pooled = {n: wavg(res_n[n][k], w) for n in NPTS}
            d = abs(pooled[100000] - pooled[50000])
            rng = seed_spread[k][0]
            verdict = "**夠**(變化 < seed 雜訊)" if d < rng else "**不夠**(變化 ≥ seed 雜訊)"
            L.append(f"| {lbl} | " + " | ".join(f"{pooled[n]:.{nd}f}" for n in NPTS)
                     + f" | **{d:.{nd}f}** | {rng:.{nd}f} | {verdict} |")

    L.append("\n## 判讀依據\n")
    L.append("- **seed 變異**是採樣雜訊的量級(同樣的點數,只換隨機種子)")
    L.append("- **50k→100k 的變化**若小於 seed 變異 → 50k 已在雜訊之內,夠用")
    L.append("- 若大於 → 量到的誤差有一部分來自採樣密度,不是重建品質 → 必須提高點數")
    L.append("\n## 逐場原始數據(本腳本一併存檔)\n")
    L.append("| 檔名樣式 | 內容 |")
    L.append("|---|---|")
    L.append("| `sampling_<組>_npts50000_seed{0,1,2,3,4}_perscene.csv` | (c) seed 變異的逐場值,5 個 seed |")
    L.append("| `sampling_<組>_npts{25000,50000,100000,200000}_seed0_perscene.csv` | (b) 點數收斂的逐場值,4 種點數 |")
    L.append("\n每份 CSV 的欄:`scene, n_perobj, n_mesh_pts, mesh_seed, "
             + ", ".join(k for k, _l, _n in KEYS) + ", n_gt, n_gt_pts, n_gt_pts_vis, n_gex`")
    L.append("\n## 定案\n")
    L.append("**維持 50000 點**(使用者 2026-10-08 決定)。已知偏差必須隨指標一起報告:")
    L.append("- `precision` 隨 GT 採樣點數**單調上升**(stkb:25k 0.6629 → 50k 0.6639 → "
             "100k 0.6646 → 200k 0.6649,到 200k 仍未收斂)。機制:precision 的分母是預測方塊數"
             "(固定),GT 點越密則每個預測方塊的最近 GT 點越近 → `dP` 單調下降 → precision 上升。"
             "**這是系統性偏差,不是雜訊。**")
    L.append("- 量級:50k→100k 差 **0.0004–0.0007**;25k→200k 共差 **0.0020**(stkb)。"
             "對照三方法的 precision 差距 **0.0137**(stkb) → 偏差是方法差距的約 **15%**,"
             "方向對所有方法一致,**排序不受影響**。")
    L.append("- `recall` 與 `RMSE` 的 50k→100k 變化都**小於** seed 雜訊 → 50k 對這兩項已足夠。")
    L.append("- seed 變異極小(precision 全距 ≤ 0.0003、recall ≤ 0.0015、RMSE ≤ 0.018mm)→ "
             "先前未固定 seed 所產生的已 commit 數字,數值差異在第三至第四位小數,不影響結論。"
             "`eval_geom3d.py` 已加 `MESH_SEED`(預設 0),之後可重現。")
    p = HERE / "RESULT_sampling_convergence.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"\n[存檔] {p}")


if __name__ == "__main__":
    main()
