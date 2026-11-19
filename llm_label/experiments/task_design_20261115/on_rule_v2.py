#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""on_rule_v2.py — on 規則改版實測（TASK_SPEC.md §16.9，使用者 2026-11-17 確認）。a1_rule.py、gt_relations.py 不動。
規則：X 在 Y 上 ⟺ (1) X 質心 z > Y 質心 z（佔據體素中心平均）；(2) xy 投影（occ.any(z)）交集格數 > 0。
  --gt：GT 實心佔據（eval_mesh.solid_mesh_occ(use_cache=False)，網格＝srp_hull_mv2_v12_am1 hull.npz）套新規則，與 relations.json 的 on 逐條比。
  --pred：預測實例（GNL390）套新規則；用 objmap_v2 的 obj(k)：兩端都是代表群才換成 GT 名比，否則該條算 FP（同 §16.5）。
輸出：本目錄 on_v2_runs/<out>.jsonl（每場一行，已存在 raise），完成後最後一行 {"done": true, ...}。
用法：on_rule_v2.py --mode gt|pred --out NAME (<scene ...> | --all)
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(HERE))
import eval_mesh as EM            # noqa: E402
from labels import label_dir      # noqa: E402
import sg_pred_common as C        # noqa: E402
import objmap_v2 as OM            # noqa: E402

MIN_OVERLAP = 0                   # 交集格數 > 0


def on_v2(occs, gm, vs):
    """occs: {key: bool 3D}；回傳 [(X, Y, overlap_cells)]。"""
    cz = {k: gm[2] + (np.nonzero(o)[2].mean() + 0.5) * vs for k, o in occs.items()}
    fp = {k: o.any(axis=2) for k, o in occs.items()}
    out = []
    for x in occs:
        for y in occs:
            if x == y or not cz[x] > cz[y]:
                continue
            ov = int((fp[x] & fp[y]).sum())
            if ov > MIN_OVERLAP:
                out.append((x, y, ov))
    return out


def gt_on(sc):
    return sorted({(r["x"], r["y"]) for r in json.loads((label_dir(sc) / "relations.json").read_text())["relations"] if r["type"] == "on"})


def run_gt(sc):
    h = np.load(C.EVAL / C.HULL_ROOT / sc / "hull.npz")
    gm, vs, shape = h["grid_min"], float(h["voxel_size"]), h["occupancy"].shape
    occ = EM.solid_mesh_occ(sc, gm, vs, shape, use_cache=False)
    occ = {n: o for n, o in occ.items() if o.any()}
    new = on_v2(occ, gm, vs)
    newp = {(x, y) for x, y, _ in new}; old = set(gt_on(sc))
    return dict(scene=sc, n_obj=len(occ), old=sorted(old), new=[list(t) for t in new],
                extra=sorted(newp - old), missing=sorted(old - newp))


def run_pred(sc, sub):
    ir = C.INST_ROOTS[sub]
    z = np.load(C.EVAL / ir / sc / "instances.npz"); L, gm, vs = z["labels"], z["grid_min"], float(z["voxel_size"])
    ks = [int(k) for k in np.unique(L) if k > 0]
    new = on_v2({k: L == k for k in ks}, gm, vs)
    m = OM.objmap(ir, C.HULL_ROOT, sc)
    gt = set(gt_on(sc)); tp, fp = [], []
    for x, y, ov in new:
        ix, iy = m["inst"][x], m["inst"][y]
        if ix["role"] == "rep" and iy["role"] == "rep" and (ix["obj"], iy["obj"]) in gt:
            tp.append([ix["obj"], iy["obj"], ov])
        else:
            fp.append(dict(x=x, y=y, overlap=ov, x_map=[ix["obj"], ix["role"]], y_map=[iy["obj"], iy["role"]]))
    fn = sorted(gt - {(a, b) for a, b, _ in tp})
    found = set(m["found"])
    return dict(scene=sc, subset=sub, n_inst=len(ks), gt=sorted(gt), tp=tp, fn=[[a, b, a in found and b in found] for a, b in fn], fp=fp)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--mode", choices=["gt", "pred"], required=True); ap.add_argument("--out", required=True)
    ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    out = HERE / "on_v2_runs" / f"{a.out}.jsonl"
    if out.exists():
        raise FileExistsError(out)
    allsc = C.scenes()
    scs = sorted(allsc) if a.all else a.scenes
    if not scs or set(scs) - set(allsc):
        raise ValueError(f"場景不在平衡資料集或為空：{set(scs) - set(allsc)}")
    out.parent.mkdir(exist_ok=True)
    with out.open("w") as f:
        f.write(json.dumps(dict(build_meta=dict(script="llm_label/experiments/task_design_20261115/on_rule_v2.py", mode=a.mode,
                                               built=datetime.datetime.now().isoformat(timespec="seconds"), n=len(scs), min_overlap=MIN_OVERLAP,
                                               rule="質心 z 較高 且 xy 投影交集格數 > MIN_OVERLAP", grid=C.HULL_ROOT)), ensure_ascii=False) + "\n")
        for i, sc in enumerate(scs):
            r = run_gt(sc) if a.mode == "gt" else run_pred(sc, allsc[sc])
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            if a.mode == "gt":
                print(f"[{i + 1}/{len(scs)}] {sc} old={len(r['old'])} new={len(r['new'])} extra={r['extra']} missing={r['missing']}", flush=True)
            else:
                print(f"[{i + 1}/{len(scs)}] {sc} TP={len(r['tp'])} FN={len(r['fn'])} FP={len(r['fp'])}", flush=True)
        f.write(json.dumps(dict(done=True, n=len(scs))) + "\n")


if __name__ == "__main__":
    main()
