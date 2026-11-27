#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_pairs_gtbbox.py — GNN 訓練用候選邊 + 3D GT-bbox 標籤(SPEC_train_gnn_mk_20261126.md §4)。

★ 新檔(2026-11-26,使用者決定標籤改 3D GT-bbox 多數決)。唯讀上游,只寫新 CSV。
候選邊:**與現行完全同一套**——eval_merge_rules.signals() 的 conn3d(2D 相鄰:群遮罩膨脹後重疊 ≥30 像素,且 3D 6 鄰接相連),
        群遮罩來自 eval_merge_methods.baseline_groups(instances.json 的 instances[].masks)。原封不動呼叫。
標籤:群 → 物體 = 群的 voxel 在 srp_hull_gtbboxgrow_am1 長框標籤中最多的物體(只計 1..N;重疊 N+1/邊界 N+2/未框 0 不計)。
      y = 兩群對到同一物體。
不計的邊(另寫 _skipped.csv,含原因):
  - 任一群在長框標籤中沒有物體(no_object)→ 依使用者決定不算進損失
  - 任一群對到 GEX 物體(gex)→ 同現行 diag_nest_signal.py(GEX 不計)
輸出:srp/stage5_gnn/<out>.csv(scene, group, gid_x, gid_y, y, n_pairs_scene)+ <out>_skipped.csv + <out>.meta.json
一致性檢查(raise):場景清單每場都有 instances.npz/json;每場 conn3d 內的群都在 labels 裡;輸出場數記錄。
用法:./build_pairs_gtbbox.py --inst-prefix srp_hull_semclusterMKks_r640f16_am1 --scenes <清單> --out pair_feats_mk
"""
import argparse, csv, json, os, re, sys
from collections import Counter
from datetime import datetime
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]; EVAL = REPO / "data" / "eval"
HULL = "srp_hull_mv2_v12_am1"
os.environ.setdefault("HULL_ROOT_NAME", HULL)
os.environ.setdefault("CAPTURES_ROOT", str(REPO / "data" / "captures_fast"))
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import eval_merge_methods as M     # noqa: E402
import eval_merge_rules as RU      # noqa: E402
import viewpoints as VP            # noqa: E402
GT = "srp_hull_gtbboxgrow_am1"
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst-prefix", required=True); ap.add_argument("--scenes", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if RU.HULL != HULL:
        raise ValueError(f"eval_merge_rules.HULL = {RU.HULL},應為 {HULL}")
    scenes = Path(a.scenes).read_text().split(); views = sorted(VP.selected_view_names(12))
    Rd = 3; offs = [(dx, dy) for dx in range(-Rd, Rd + 1) for dy in range(-Rd, Rd + 1) if dx * dx + dy * dy <= Rd * Rd]
    ker = np.ones((RU.KB, RU.KB), np.uint8)
    rows, skipped, cnt = [], [], Counter()
    for si, sc in enumerate(scenes):
        g = re.match(r"([a-z]+)\d_", sc).group(1); root = f"{a.inst_prefix}_{g}"
        if not (EVAL / root / sc / "instances.npz").is_file() or not (EVAL / root / sc / "instances.json").is_file():
            raise FileNotFoundError(f"{sc}: 缺 {root} 的 instances")
        M.BASE = root
        lab = np.load(EVAL / root / sc / "instances.npz")["labels"]
        gz = np.load(EVAL / GT / sc / "instances.npz"); i2n = {int(k): v for k, v in json.loads(str(gz["build_meta"]))["labelmap"].items()}
        N = len(i2n); gl = gz["labels"]
        g2o = {}
        for k in np.unique(lab[lab > 0]):
            t = gl[lab == k]; t = t[(t >= 1) & (t <= N)]
            g2o[int(k)] = i2n[int(np.bincount(t).argmax())] if t.size else None
        bg = M.baseline_groups(sc, views)
        _, _, _, c3 = RU.signals(sc, views, bg, offs, ker)
        sc_rows = []
        for x, y in sorted(c3):
            if x not in g2o or y not in g2o:
                raise KeyError(f"{sc}: conn3d 群 {(x, y)} 不在 labels")
            ox, oy = g2o[x], g2o[y]
            if ox is None or oy is None:
                skipped.append((sc, g, x, y, "no_object")); cnt["no_object"] += 1; continue
            if ox.split("_", 1)[-1] in GEX or oy.split("_", 1)[-1] in GEX:
                skipped.append((sc, g, x, y, "gex")); cnt["gex"] += 1; continue
            sc_rows.append([sc, g, x, y, int(ox == oy)])
        for r in sc_rows:
            rows.append(r + [len(sc_rows)])
        cnt["scenes"] += 1; cnt["c3"] += len(c3)
        if (si + 1) % 50 == 0:
            print(f"  {si+1}/{len(scenes)} 邊={len(rows)} 不計={len(skipped)}", flush=True)
    out = HERE / f"{a.out}.csv"
    if out.exists():
        raise FileExistsError(f"{out} 已存在,不覆蓋")
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scene", "group", "gid_x", "gid_y", "y", "n_pairs_scene"]); w.writerows(rows)
    with open(HERE / f"{a.out}_skipped.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["scene", "group", "gid_x", "gid_y", "reason"]); w.writerows(skipped)
    meta = dict(script="build_pairs_gtbbox.py", when=datetime.now().isoformat(timespec="seconds"), inst_prefix=a.inst_prefix,
                hull_root=HULL, gt_root=GT, scenes_file=a.scenes, n_scenes=cnt["scenes"], n_c3=cnt["c3"], n_rows=len(rows),
                n_pos=sum(r[4] for r in rows), skipped=dict(no_object=cnt["no_object"], gex=cnt["gex"]),
                candidate="eval_merge_rules.signals conn3d(與現行相同)", label="3D GT-bbox 長框多數決(1..N)")
    (HERE / f"{a.out}.meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False))


if __name__ == "__main__":
    main()
