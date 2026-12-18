#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""stage_records_owner.py — 複製自 stage_records.py(原檔不改),唯一差別:真值 root 與輸出 root 由 env 指定
(OWNER_ROOT,預設 srp_hull_meshowner_am1;OUT_ROOT,預設 srp_stage_records_mvssurf)。★ 新檔(2026-12-18,使用者同意規格)。判定逐字相同。
--- 原 docstring ---
stage_records.py — 逐段記錄(SPEC_mvssurf_pipeline_20261128.md §3):每個 GT 物體在某一段的洩漏 %、碎成幾塊、最大塊佔比、有沒有被找到。

★ 新檔(2026-11-28,使用者確認規格:不設門檻,記連續值)。唯讀上游;寫 data/eval/srp_stage_records_mvssurf/<段名>.csv 與 <段名>_groups.csv、<段名>.json(build_meta)。
真值 = GT 網格歸屬 srp_hull_meshowner_am1(0 鬼影、1..N 物體、N+1 接觸面;接觸面不算任何物體)。
輸入 root 的 labels:1..K = 群/實例;長框版另有 K+1 重疊、K+2 邊界(只取 1..K,K = build_meta labelmap 長度;沒有 labelmap 就取全部 >0)。
逐物體欄位:real_vox(該物體在此段有群號 voxel 中的真實 voxel 數)、leak_pct(其中落在「主物體 ≠ 自己」的群/實例的比例)、leak_to(洩漏最多到哪個物體)、
  n_parts(以自己為主物體的群/實例數)、largest_share(其中最大者佔自己真實 voxel 比例)、found(n_parts ≥ 1)。
逐群欄位:n_vox、n_real、n_ghost、n_contact、main_obj、main_share(主物體佔真實 voxel)、n_objs(含幾個物體的真實 voxel)。
用法:stage_records.py <段名> <root 前綴(會接 _<g>)> [場景清單檔,預設 scenes_mk_4350.txt]
"""
import csv, json, re, sys
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"; import os
OWNER = os.environ.get("OWNER_ROOT", "srp_hull_meshowner_am1"); OUT = EV / os.environ.get("OUT_ROOT", "srp_stage_records_mvssurf")
stage, root = sys.argv[1], sys.argv[2]
S = (Path(sys.argv[3]) if len(sys.argv) > 3 else R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split()
OUT.mkdir(parents=True, exist_ok=True)
fo, fg = OUT / f"{stage}.csv", OUT / f"{stage}_groups.csv"
if fo.exists() or fg.exists(): raise FileExistsError(fo)
rows, grows = [], []
for sc in S:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    z = np.load(EV / f"{root}_{g}" / sc / "instances.npz", allow_pickle=True); lab = z["labels"]
    K = len(json.loads(str(z["build_meta"])).get("labelmap", {})) if "build_meta" in z.files else 0
    oz = np.load(EV / OWNER / sc / "owner.npz"); ow = oz["owner"]; lm = json.loads(str(oz["build_meta"]))["labelmap"]; N = len(lm)
    if ow.shape != lab.shape: raise AssertionError(f"{sc}: 網格不符")
    m = (lab >= 1) & (lab <= K) if K else lab > 0
    l = lab[m]; o = ow[m]
    if (o < 0).any(): raise AssertionError(f"{sc}: 有群號 voxel 不在 occupancy")
    real = (o >= 1) & (o <= N)
    main = {}
    for k in np.unique(l):
        sel = l == k; rr = o[sel & real]; c = np.bincount(rr, minlength=N + 1) if rr.size else np.zeros(N + 1, int)
        mo = int(c.argmax()) if rr.size else 0; main[int(k)] = mo
        grows.append(dict(scene=sc, group=g, gid=int(k), n_vox=int(sel.sum()), n_real=int(rr.size), n_ghost=int((o[sel] == 0).sum()), n_contact=int((o[sel] == N + 1).sum()),
                          main_obj=mo, main_share=(round(float(c[mo] / rr.size), 4) if rr.size else ""), n_objs=int((c[1:] > 0).sum())))
    gm = np.array([main[int(k)] for k in l])
    for k in range(1, N + 1):
        sel = real & (o == k); n = int(sel.sum())
        parts = sorted([int(((l == q) & sel).sum()) for q, mo in main.items() if mo == k], reverse=True)
        lk = sel & (gm != k); lt = Counter(gm[lk].tolist()).most_common(1)
        rows.append(dict(scene=sc, group=g, obj_id=k, obj_name=lm[str(k)], real_vox=n, leak_pct=(round(float(lk.sum() / n), 4) if n else ""),
                         leak_to=(lm.get(str(lt[0][0]), "無物體群") if lt else ""), n_parts=len(parts), largest_share=(round(parts[0] / n, 4) if parts and n else ""),
                         found=int(len(parts) > 0)))
for f, rs in ((fo, rows), (fg, grows)):
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
(OUT / f"{stage}.json").write_text(json.dumps(dict(script="srp/stage5_gnn/eval_mk/stage_records_owner.py", when=datetime.now().isoformat(timespec="seconds"), stage=stage, root=root,
                                                   owner=OWNER, n_scenes=len(S), n_objects=len(rows), n_groups=len(grows)), ensure_ascii=False, indent=2), encoding="utf-8")
print(stage, "物體", len(rows), "群", len(grows))
