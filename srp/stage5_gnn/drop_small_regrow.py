#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""drop_small_regrow.py — 第一次長框後 < T voxel 的實例,在合併結果中清成無群號,供 pred_bbox_grow.py 再長一次框。

★ 新檔(2026-11-29,使用者:「小於 50 的實例重框」)。不改 pred_bbox_grow.py、不改輸入 root。
拿什麼:合併結果 <IN>_<g>/<場>/instances.npz(labels)、第一次長框 <BBOX>_<g>/<場>/instances.npz(labels 1..N = 依 sorted 實例號的第 i+1 個)。
做什麼:實例大小 = 第一次長框後 labels == i+1 的 voxel 數(不含重疊 N+1、邊界 N+2);< T 者在合併結果的 labels 清成 0;其餘原樣。
輸出(已存在 raise):<IN>_drop<T>_<g>/<場>/instances.npz(labels、grid_min、voxel_size、build_meta:dropped 實例號與大小)。
用法:drop_small_regrow.py <IN 前綴> <BBOX 前綴> <T> <場...>
"""
import json, re, sys
from datetime import datetime
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; EV = R / "data" / "eval"
IN, BB, T = sys.argv[1], sys.argv[2], int(sys.argv[3])
for sc in sys.argv[4:]:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    out = EV / f"{IN}_drop{T}_{g}" / sc
    if out.exists(): raise FileExistsError(out)
    z = np.load(EV / f"{IN}_{g}" / sc / "instances.npz", allow_pickle=True); lab = z["labels"].astype(np.int32)
    bz = np.load(EV / f"{BB}_{g}" / sc / "instances.npz", allow_pickle=True); bl = bz["labels"]; bm = json.loads(str(bz["build_meta"]))
    ids = [int(k) for k in np.unique(lab[lab > 0])]; N = len(bm["labelmap"])
    if N != len(ids) or [bm["labelmap"][str(i + 1)] for i in range(N)] != [f"inst_{k}" for k in ids]: raise AssertionError(f"{sc}: 長框 labelmap 與合併實例不符")
    size = {k: int((bl == i + 1).sum()) for i, k in enumerate(ids)}
    drop = [k for k in ids if size[k] < T]
    if len(drop) == len(ids): raise AssertionError(f"{sc}: 全部實例都 < {T}")
    new = lab.copy(); new[np.isin(new, drop)] = 0
    meta = dict(script="srp/stage5_gnn/drop_small_regrow.py", when=datetime.now().isoformat(timespec="seconds"), in_root=f"{IN}_{g}", bbox_root=f"{BB}_{g}",
                threshold=T, size_def="第一次長框後 labels==i+1 的 voxel 數(不含重疊/邊界)", dropped={str(k): size[k] for k in drop}, n_kept=len(ids) - len(drop))
    out.mkdir(parents=True)
    np.savez_compressed(out / "instances.npz", labels=new, grid_min=z["grid_min"], voxel_size=z["voxel_size"], build_meta=json.dumps(meta, ensure_ascii=False))
    print(json.dumps({"scene": sc, "dropped": len(drop), "kept": len(ids) - len(drop)}), flush=True)
