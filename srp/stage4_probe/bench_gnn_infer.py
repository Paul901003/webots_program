#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""bench_gnn_infer.py — 量「GNN 對一個場景做合併預測」要多久。唯讀,只印/存報告。

★ 新檔(2026-10-12)。

拆成三段分別計時(避免把一次性成本攤進單場):
  A 模型載入      載 ckpt_lr3e4_fold0.pt + 建 EdgeGNN(一次性,不該攤到每場)
  B 樣本建置      從 hull + instances 取每條候選邊的鄰域點雲
                  (= build_edge_dataset.scene_sample;正式跑是先建快取)
  C 前向推論      collate + net(d) 兩個方向各一次取平均(與 train.py 的推論一致)

⚠ 量的是**推論**,不是訓練。訓練時間見 srp/stage5_gnn/train_meta_lr3e4.json 的 secs。
⚠ GPU 與他人共用時數字會變動;每場重複 --reps 次取中位。
用法: ./srp/stage4_probe/bench_gnn_infer.py [--n 30] [--reps 3]
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "srp" / "stage5_gnn"))
import build_edge_dataset as BED       # noqa: E402
from model import EdgeGNN              # noqa: E402
from train import load_scene, collate, CACHE, PAIRS   # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30, help="抽幾個場景")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()

    # ---- A 模型載入 ----
    ck = REPO / "srp" / "stage5_gnn" / "ckpt_lr3e4_fold0.pt"
    if not ck.is_file():
        raise SystemExit(f"[FAIL] 缺 {ck}")
    t0 = time.perf_counter()
    blob = torch.load(ck, map_location=DEV, weights_only=False)
    net = EdgeGNN(dim=blob.get("dim", 128), layers=blob.get("layers", 2)).to(DEV)
    net.load_state_dict(blob["state_dict"])
    net.eval()
    if DEV == "cuda":
        torch.cuda.synchronize()
    t_load = time.perf_counter() - t0

    # ---- 場景清單(有快取的)----
    R = list(csv.DictReader(open(PAIRS)))
    bys, grp_of = {}, {}
    for r in R:
        bys[r["scene"]] = bys.get(r["scene"], 0) + 1
        grp_of[r["scene"]] = r["group"]      # ★ 用 CSV 的 group 欄(stkb/occb/nb),不是場景名前綴
    scenes = sorted(s for s in bys if (CACHE / f"{s}.npz").is_file())
    rng = np.random.default_rng(0)
    pick = [scenes[i] for i in rng.choice(len(scenes), min(a.n, len(scenes)), replace=False)]

    # ---- 暖機 ----
    d0 = collate([load_scene(pick[0])], None)
    with torch.no_grad():
        for _ in range(3):
            net(d0)
    if DEV == "cuda":
        torch.cuda.synchronize()

    rows = []
    for sc in pick:
        grp = grp_of[sc]
        edges = [(int(r["gid_x"]), int(r["gid_y"]), int(r["y"])) for r in R if r["scene"] == sc]
        # B 樣本建置
        tb = []
        for _ in range(a.reps):
            t = time.perf_counter()
            BED.scene_sample(sc, grp, edges, 5, 0, 0, np.random.default_rng(0))
            tb.append(time.perf_counter() - t)
        # C 前向(含 collate,兩向平均)
        d = load_scene(sc)
        tc = []
        for _ in range(a.reps):
            if DEV == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            with torch.no_grad():
                bb = collate([d], None)
                pa = torch.sigmoid(net(bb)).cpu().numpy()
                d2 = dict(d); c = d["e_cat"].copy()
                c[d["e_cat"] == 0] = 1; c[d["e_cat"] == 1] = 0
                d2["e_cat"] = c
                pb = torch.sigmoid(net(collate([d2], None))).cpu().numpy()
                _ = (pa + pb) / 2
            if DEV == "cuda":
                torch.cuda.synchronize()
            tc.append(time.perf_counter() - t)
        rows.append((sc, len(edges), int(len(d["n_gid"])), np.median(tb), np.median(tc)))

    L = ["# GNN 單場推論耗時\n",
         f"腳本:`srp/stage4_probe/bench_gnn_infer.py`  裝置 {DEV}  "
         f"抽樣 {len(rows)} 場 × 每場重複 {a.reps} 次取中位\n",
         "⚠ 量的是**推論**,不是訓練(訓練 1705 s 見 `train_meta_lr3e4.json`)。\n",
         "| 段 | 內容 | 時間 |", "|---|---|---|",
         f"| **A 模型載入** | 讀 `ckpt_lr3e4_fold0.pt` + 建 `EdgeGNN` + `.to({DEV})`(**一次性**,不攤到每場) | "
         f"**{t_load*1000:.0f} ms** |"]
    B = np.array([r[3] for r in rows]); C = np.array([r[4] for r in rows])
    L += [f"| **B 樣本建置** | 每條候選邊取鄰域點雲(`build_edge_dataset.scene_sample`) | "
          f"中位 **{np.median(B)*1000:.0f} ms/場**(p25 {np.percentile(B,25)*1000:.0f} / "
          f"p75 {np.percentile(B,75)*1000:.0f} / max {B.max()*1000:.0f}) |",
          f"| **C 前向推論** | collate + 兩方向各一次 forward 取平均 | "
          f"中位 **{np.median(C)*1000:.1f} ms/場**(p25 {np.percentile(C,25)*1000:.1f} / "
          f"p75 {np.percentile(C,75)*1000:.1f} / max {C.max()*1000:.1f}) |",
          f"| **B + C 合計** | 一場從 hull+語意群到合併機率 | "
          f"中位 **{(np.median(B)+np.median(C))*1000:.0f} ms/場** |", "",
          f"正式跑時 B 是**先全量建快取**:`data/eval/gnn_edge_cache/build_meta.json` 記 "
          f"{json.loads((REPO/'data/eval/gnn_edge_cache/build_meta.json').read_text())['secs']:.0f} s / "
          f"{json.loads((REPO/'data/eval/gnn_edge_cache/build_meta.json').read_text())['n_scenes']} 場 "
          f"= 364 ms/場(含寫檔)。\n",
          "## 逐場明細\n", "| 場景 | 候選邊 | 語意群 | B 樣本建置 (ms) | C 前向 (ms) |",
          "|---|---|---|---|---|"]
    for sc, ne, ng, tb, tc in sorted(rows, key=lambda r: -r[1]):
        L.append(f"| `{sc}` | {ne} | {ng} | {tb*1000:.0f} | {tc*1000:.1f} |")
    out = REPO / "srp" / "stage4_probe" / "RESULT_bench_gnn_infer.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L[:16]))
    print(f"\n[存檔] {out}")


if __name__ == "__main__":
    main()
