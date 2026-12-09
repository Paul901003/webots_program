#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""e2e_score_edges.py — 讀一個 GNN 權重檔，對 E2E_RUN 的圖打邊分數。★ 新檔（2026-12-09，SPEC_stage2_perception.md 第 8 步）。
舊流程沒有單獨打分程式（分數是 train_v3_malis.py 交叉驗證時順便產的 OOF）；這裡**直接呼叫** train_v3_malis 的 load 前處理同款資料、
collate、predict（同一份程式碼），模型類別／dim／layers／正規化（norm）全從權重檔讀，不另設。
  權重：預設 fold1_es（nb3_scene0094 所在折，GroupKFold(sorted scenes_mk_4350)）；--ckpt 可換（之後換最終權重 full_es）。
  n_obj（只給 MALIS 損失用，推論不用）填 −1。
輸出：E2E_RUN/data/eval/pair_score/pair_score_<tag>_<組>.csv（scene,gid_x,gid_y,same_obj,prob；同 split_pair_score.py 格式、prob 6 位小數）＋ .meta.json。
用法：e2e_score_edges.py <場...> [--ckpt PATH] [--tag 名]"""
import argparse, csv, json, os, sys
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
RUN = Path(os.environ["E2E_RUN"]).resolve(); EV = RUN / "data" / "eval"
os.environ["GNN_GRAPH_DIR"] = str(EV / "gnn_graph_mvssurf_occ")   # train_v3_malis 的 G＝data/eval/<此值>；絕對路徑時 Path / 絕對＝絕對
SRC = Path("/home/cho/webots_program/srp/stage5_gnn"); sys.path.insert(0, str(SRC))
import train_v3_malis as T   # noqa: E402
assert T.G == EV / "gnn_graph_mvssurf_occ", T.G
CKPT = SRC / "ckpt_occmalisBCEmpdp005_pbn_lr1e4_fold1_es.pt"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="+"); ap.add_argument("--ckpt", default=str(CKPT)); ap.add_argument("--tag", default="occmalisBCEmpdp005_pbn_lr1e4")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    T.ARCH = T.MODELS[{"model_v4.MergeGNN4": "v4", "model_v3.MergeGNN3": "v3"}[ck["model"]]]
    T.M0.NORM = "bn"                                     # 正式設定 --norm 預設 bn（run_formal_pipeline.sh 未傳 --norm）
    T.M0.DROPOUT = 0.0; T.M0.DROPOUT_MP = 0.05           # 同正式訓練 env（eval 模式下 dropout 不作用，只為結構一致）
    sd = {k: v.to(T.DEV) for k, v in ck["state_dict"].items()}
    nrm = ck["norm"]
    D = {}
    for s in a.scenes:
        z = np.load(T.G / f"{s}.npz"); d = {k: z[k] for k in z.files if k != "build_meta"}
        d["n_obj"] = np.full(len(d["n_gid"]), -1, np.int64); D[s] = d
    args = argparse.Namespace(dim=ck["dim"], layers=ck["layers"], batch_scenes=16)
    p = T.predict(args, sd, D, a.scenes, nrm)
    ne = sum(len(D[s]["e_y"]) for s in a.scenes)
    if len(p) != ne: raise SystemExit(f"分數筆數 {len(p)} != 邊數 {ne}")
    out = EV / "pair_score"; out.mkdir(parents=True, exist_ok=True)
    for g in sorted({s.split("_")[0].rstrip("0123456789") for s in a.scenes}):
        f = out / f"pair_score_{a.tag}_{g}.csv"
        if f.exists(): raise FileExistsError(f)
        with open(f, "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["scene", "gid_x", "gid_y", "same_obj", "prob"])
            for (sc, gx, gy), (pp, yy) in sorted(p.items()):
                if sc.split("_")[0].rstrip("0123456789") == g: w.writerow([sc, min(gx, gy), max(gx, gy), yy, f"{pp:.6f}"])
        f.with_suffix(".meta.json").write_text(json.dumps(dict(script="e2e_score_edges.py", when=datetime.now().isoformat(timespec="seconds"),
            ckpt=str(a.ckpt), ckpt_fold=ck["fold"], ckpt_rule=ck["rule"], ckpt_info=ck["info"], graph_dir=str(T.G), n_edges=ne), ensure_ascii=False, indent=1))
        print(f, ne, flush=True)


if __name__ == "__main__":
    main()
