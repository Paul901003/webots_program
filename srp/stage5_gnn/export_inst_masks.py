#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""export_inst_masks.py — 匯出長框(drop50 重長框)後每個實例由哪些 SAM 遮罩組成,格式同 c4 的 instances.json(供 arm P-P 的 CLIP 名稱對齊)。

★ 新檔(2026-11-30,arm session 依使用者 11-30 指示請求)。唯讀上游;寫 data/eval/<OUT>_<g>/<場>/instances.json(已存在 raise)。
來源與對應:
  合併結果 <MERGE>_<g>/<場>/instances.json(merge_gbm_guard.write_root 寫:instances[c].masks = 成員語意群遮罩的逐視角聯集)
  drop50 合併 <MERGE>_drop50_<g>/<場>/instances.npz(清掉 <50 的實例號;其餘實例號不變)
  重長框 <BBOX>_<g>/<場>/instances.npz:labels k(1..N)↔ build_meta.labelmap[k] = "inst_<c>",c = drop50 合併結果的實例號(sorted)。
輸出 instances[i]:instance = 長框 label k;merged_instance = c;n_vox = 合併結果中 labels==c 的 voxel 數(長框前,同 c4 json 的 n_vox 語意);
  n_vox_bbox = 長框後 labels==k 的 voxel 數(不含重疊/邊界);masks = 合併結果 instances[c].masks(不變)。
build_meta 說明 a/b/c(遮罩何時記下、合併/切開怎麼分、drop50 與長框怎麼處理)。
用法:export_inst_masks.py <MERGE 前綴> <BBOX 前綴> <OUT 前綴> <場...>
"""
import json, re, sys
from datetime import datetime
from pathlib import Path
import numpy as np
R = Path(__file__).resolve().parents[2]; EV = R / "data" / "eval"
MERGE, BBOX, OUT = sys.argv[1:4]
NOTE = {
    "a_遮罩何時記下": "語意分群 A(voxel_sem_cluster_mvssurf.py,MASK_ERODE=2)的投票步驟:每個 MVS 點落入修正殼 voxel 時,記下該像素所屬遮罩的檔名"
                  "(mobilesamv2_fast/<場>/<視角>/masks/mask_XXX.png,即原始 SAM 遮罩 id,不是挖甜甜圈或內縮後的新檔)。"
                  "只有內縮 2 像素後仍在甜甜圈遮罩內的像素會投票,所以只有『有像素參與投票』的遮罩會被記下;每群只保留屬於該群語意類別的遮罩(imask)。",
    "b_合併與切開": "merge_gbm_guard.py write_root:合併後實例 c 的 masks = 所有成員語意群 masks 的逐視角聯集(無損)。"
                 "divB θ=1.01 時守衛不擋任何合併、沒有切開步驟,所以不存在切開時的遮罩分配。",
    "c_drop50與長框": "drop50(drop_small_regrow.py)清掉的實例不輸出(其遮罩一併不列);保留實例的 masks 原樣沿用合併結果。"
                   "pred_bbox_grow.py 只新增 voxel 歸屬、不改遮罩;長框新增 voxel 不對應任何遮罩紀錄。",
}
for sc in sys.argv[4:]:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    out = EV / f"{OUT}_{g}" / sc / "instances.json"
    if out.exists(): raise FileExistsError(out)
    mj = json.load(open(EV / f"{MERGE}_{g}" / sc / "instances.json")); mi = {int(x["instance"]): x for x in mj["instances"]}
    ml = np.load(EV / f"{MERGE}_{g}" / sc / "instances.npz")["labels"]
    dl = np.load(EV / f"{MERGE}_drop50_{g}" / sc / "instances.npz")["labels"]
    bz = np.load(EV / f"{BBOX}_{g}" / sc / "instances.npz", allow_pickle=True); bl = bz["labels"]; lm = json.loads(str(bz["build_meta"]))["labelmap"]
    kept = [int(c) for c in np.unique(dl[dl > 0])]
    if [lm[str(i + 1)] for i in range(len(lm))] != [f"inst_{c}" for c in kept]: raise AssertionError(f"{sc}: 長框 labelmap 與 drop50 實例不符")
    insts = []
    for i, c in enumerate(kept):
        if c not in mi: raise AssertionError(f"{sc}: 合併 json 沒有實例 {c}")
        if not np.array_equal(dl == c, ml == c): raise AssertionError(f"{sc}: drop50 實例 {c} 的 voxel 與合併結果不同")
        insts.append({"instance": i + 1, "merged_instance": c, "n_vox": int((ml == c).sum()), "n_vox_bbox": int((bl == i + 1).sum()), "masks": mi[c]["masks"]})
    meta = dict(script="srp/stage5_gnn/export_inst_masks.py", when=datetime.now().isoformat(timespec="seconds"), merge_root=f"{MERGE}_{g}", drop50_root=f"{MERGE}_drop50_{g}",
                bbox_root=f"{BBOX}_{g}", id_map="instance = 長框 labels 的 k(1..N);labelmap[k]='inst_<c>',c = merged_instance(合併結果與 drop50 的實例號)", **NOTE)
    out.parent.mkdir(parents=True)
    out.write_text(json.dumps({"scene": sc, "n_instances": len(insts), "build_meta": meta, "instances": insts}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(sc, len(insts), flush=True)
