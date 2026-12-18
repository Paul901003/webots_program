#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""score_edges_ckpt_partition.py — 複製自 score_edges_ckpt.py(原檔不改),唯一差別:圖目錄 = data/eval/gnn_graph_partition(新管線,build_graph_partition.py 產)。
★ 新檔(2026-12-18,使用者同意規格)。
--- 原 docstring ---
score_edges_ckpt.py — 用指定 GNN 權重檔,對 data/eval/gnn_graph_mvssurf_occ 的場景打邊分數,寫成 merge_gbm_guard.py 讀的格式。

★ 新檔(2026-12-09,使用者:「正式模型跟交叉驗證的都量一下」→ 最終權重沒有分數檔,需推論一次)。
推論邏輯由 llm_label/experiments/e2e_single_session_20261209/e2e_score_edges.py(arm repo)搬入,只改圖目錄與輸出位置:
  直接呼叫 train_v3_malis 的 predict(同一份前處理/collate);模型類別、dim、layers、norm 統計全從權重檔讀;
  NORM=bn、DROPOUT=0、DROPOUT_MP=0.05 同 run_formal_pipeline.sh 正式訓練設定(eval 模式下 dropout 不作用)。
拿什麼:權重檔(--ckpt)、data/eval/gnn_graph_mvssurf_occ/<場>.npz。
輸出(已存在 raise):srp/stage2_instances/pair_score_<DST>_{stkb,occb,nb}.csv(scene,gid_x,gid_y,same_obj,prob;同 split_pair_score.py 格式)+ 同名 .meta.json。
用法:score_edges_ckpt.py --ckpt <pt> --dst <標籤> [--scenes 清單檔(預設 scenes_mk_4350.txt)]
"""
import argparse, csv, json, os, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; OUTD = REPO / "srp" / "stage2_instances"
os.environ["GNN_GRAPH_DIR"] = "gnn_graph_partition"
sys.path.insert(0, str(HERE))
import train_v3_malis as T   # noqa: E402
assert T.G == REPO / "data" / "eval" / "gnn_graph_partition", T.G
GRP = lambda s: s.split("_")[0].rstrip("0123456789")


def score(ckpt, scenes):
    """回 ({(scene,gx,gy): (prob, same_obj)}, ck);與 e2e_score_edges.py 同一段推論。"""
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    T.ARCH = T.MODELS[{"model_v4.MergeGNN4": "v4", "model_v3.MergeGNN3": "v3"}[ck["model"]]]
    T.M0.NORM = "bn"; T.M0.DROPOUT = 0.0; T.M0.DROPOUT_MP = 0.05
    sd = {k: v.to(T.DEV) for k, v in ck["state_dict"].items()}
    D = {}
    for s in scenes:
        z = np.load(T.G / f"{s}.npz"); d = {k: z[k] for k in z.files if k != "build_meta"}
        d["n_obj"] = np.full(len(d["n_gid"]), -1, np.int64); D[s] = d
    args = argparse.Namespace(dim=ck["dim"], layers=ck["layers"], batch_scenes=16)
    p = T.predict(args, sd, D, scenes, ck["norm"])
    ne = sum(len(D[s]["e_y"]) for s in scenes)
    if len(p) != ne: raise SystemExit(f"分數筆數 {len(p)} != 邊數 {ne}")
    return p, ck


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--scenes", default=str(HERE / "scenes_mk_4350.txt")); a = ap.parse_args()
    scenes = Path(a.scenes).read_text().split()
    outs = {g: OUTD / f"pair_score_{a.dst}_{g}.csv" for g in sorted({GRP(s) for s in scenes})}
    for f in outs.values():
        if f.exists() or f.with_suffix(".meta.json").exists(): raise FileExistsError(f)
    p, ck = score(a.ckpt, scenes)
    for g, f in outs.items():
        n = 0
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["scene", "gid_x", "gid_y", "same_obj", "prob"])
            for (sc, gx, gy), (pp, yy) in sorted(p.items()):
                if GRP(sc) == g: w.writerow([sc, min(gx, gy), max(gx, gy), yy, f"{pp:.6f}"]); n += 1
        f.with_suffix(".meta.json").write_text(json.dumps(dict(script="srp/stage5_gnn/score_edges_ckpt_partition.py", when=datetime.now().isoformat(timespec="seconds"),
            ckpt=str(a.ckpt), ckpt_fold=ck.get("fold"), ckpt_rule=ck.get("rule"), graph_dir=str(T.G), scenes_file=a.scenes, n_scenes=len(scenes), n_edges_group=n), ensure_ascii=False, indent=1))
        print(f, n, flush=True)


if __name__ == "__main__":
    main()
