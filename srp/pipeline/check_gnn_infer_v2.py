#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""check_gnn_infer_v2.py — 由 check_gnn_infer.py 複製，檢查 gnn_infer_v2（model_v2）。差別：
  ① 機率對照改為 pair_score_gnn_<tag>_es.csv、權重 ckpt_<tag>_fold{i}_es.pt（train_cv4 輸出）；
  ② fold 切分照 train_cv4：先扣排除場景（nb6_scene0111、nb6_scene0056）再 GroupKFold(5)；排除場景不可檢查。
用法：./check_gnn_infer_v2.py <組> <tag> <scene ...>
以下為原檔說明（(c) 的檔名以上方為準）：
check_gnn_infer.py — gnn_infer.py 的正確性檢查（使用者 2026-11-17 確認的串接規格 B，一致性檢查 1）。
對給定場景（每組可多場），三項都要成立，否則 raise：
  (a) 候選邊：gnn_infer.candidate_edges(sc) ＝ pair_feats_pooled.csv 該場的 (gid_x, gid_y) 集合。
  (b) 邊特徵：gnn_infer.scene_sample(sc, 現行 hull／分群根目錄, CSV 的邊與標籤) 與 data/eval/gnn_edge_cache/<sc>.npz 每個鍵完全相同。
  (c) 機率：用該場所屬測試 fold 的權重（GroupKFold 切分重算，同 train.py）經 gnn_infer.predict，
      與 pair_score_gnn_lr3e4.csv 的 prob_V0 逐邊差 ≤ 5e-6（CSV 存 6 位小數）。
環境變數（import gnn_infer 前設定）：HULL_ROOT_NAME=srp_hull_mv2_v12_am1、BASE_ROOT=srp_hull_semcluster_reNNfpSd_am1_<組>、
  MV2_ROOT=mobilesamv2_fast、CAPTURES_ROOT=<repo>/data/captures_fast。一次只檢查同一組的場景（BASE_ROOT 依組）。
輸出：印每場結果；不寫檔。
用法：./check_gnn_infer.py <組> <scene ...>
"""
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
grp, tag, scenes = sys.argv[1], sys.argv[2], sys.argv[3:]
EXCL = {"nb6_scene0111", "nb6_scene0056"}
if EXCL & set(scenes):
    raise SystemExit("排除場景不可檢查")
os.environ.update(HULL_ROOT_NAME="srp_hull_mv2_v12_am1", BASE_ROOT=f"srp_hull_semcluster_reNNfpSd_am1_{grp}",
                  MV2_ROOT="mobilesamv2_fast", CAPTURES_ROOT=str(REPO / "data" / "captures_fast"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gnn_infer_v2 as GI                          # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

R = [r for r in csv.DictReader(open(REPO / "srp/stage2_instances/pair_feats_pooled.csv")) if r["scene"] not in EXCL]
key = [(r["scene"], int(r["gid_x"]), int(r["gid_y"])) for r in R]
y_all = np.array([int(r["y"]) for r in R]); sc_arr = np.array([k[0] for k in key])
fold_of = {}
for fi, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(key)), y_all, groups=sc_arr)):
    for s in set(sc_arr[te]):
        fold_of[s] = fi
oof = {(r["scene"], int(r["gid_x"]), int(r["gid_y"])): float(r["prob_V0"])
       for r in csv.DictReader(open(REPO / f"srp/stage2_instances/pair_score_gnn_{tag}_es.csv"))}
nets = {}
for sc in scenes:
    if not sc.startswith(grp):
        raise SystemExit(f"{sc} 不屬於組 {grp}")
    rows = [(int(r["gid_x"]), int(r["gid_y"]), int(r["y"])) for r in R if r["scene"] == sc]
    t0 = time.time()
    c3 = GI.candidate_edges(sc)
    if sorted((x, y) for x, y, _ in rows) != c3:
        raise SystemExit(f"[FAIL a] {sc}: 候選邊 {len(c3)} 與 CSV {len(rows)} 不同")
    t1 = time.time()
    d = GI.scene_sample(sc, "srp_hull_mv2_v12_am1", f"srp_hull_semcluster_reNNfpSd_am1_{grp}", rows)
    z = np.load(REPO / "data/eval/gnn_edge_cache" / f"{sc}.npz")
    if set(z.files) != set(d):
        raise SystemExit(f"[FAIL b] {sc}: 鍵不同")
    for k in z.files:
        if z[k].shape != d[k].shape or not np.array_equal(z[k], d[k]):
            raise SystemExit(f"[FAIL b] {sc}: {k} 不同")
    t2 = time.time()
    fi = fold_of[sc]
    if fi not in nets:
        nets[fi] = GI.load_net(REPO / f"srp/stage5_gnn/ckpt_{tag}_fold{fi}_es.pt")[0]
    p = GI.predict(nets[fi], d)
    diff = max(abs(float(p[j]) - oof[(sc, int(g[0]), int(g[1]))]) for j, g in enumerate(d["e_gid"]))
    if diff > 5e-6:
        raise SystemExit(f"[FAIL c] {sc}: 機率最大差 {diff}")
    print(f"[OK] {sc} fold{fi} 邊 {len(rows)}  (a) 候選邊相同 {t1-t0:.2f}s  (b) 特徵相同 {t2-t1:.2f}s  (c) 機率最大差 {diff:.2e}", flush=True)
