#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""on_flow.py — on 規則實測的共用流程；規則以參數 on_fn 傳入（ARCHITECTURE_RULES.md §4.2，不改寫別的模組）。
流程抄自 on_rule_v2.py（2026-11-17 版）的 run_gt／run_pred／main，差別：
  (a) on_fn 由呼叫端傳入：on_fn(occs:{key: bool 3D}, gm, vs) → [(X, Y, info)]；
  (b) GT on 改取放置紀錄（TASK_SPEC.md §16.9，使用者 2026-11-17 確認）：stkb／stkbX＝data/scene_plans/stkb_scene_plan.json 的 pairs（[底, 頂] → on(頂, 底)），
      nb／occb＝空。不再讀 relations.json；(c) 每場後 gc.collect()（trimesh 循環參照，見 on_rule_v3.py docstring）。
輸入：GT 實心佔據 eval_mesh.solid_mesh_occ(use_cache=False)（網格＝srp_hull_mv2_v12_am1 hull.npz）；預測實例＝sg_pred_common.INST_ROOTS；對應＝objmap_v2。
2026-11-17 加選用參數 pred_prep（預設 None＝行為不變）：預測端先對 labels 做前處理（on_rule_v5_solid.py 用來填實心）。
輸出：本目錄 on_v2_runs/<out>.jsonl（已存在 raise），首行 build_meta、末行 done。
"""
import argparse
import datetime
import gc
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "srp" / "stage2_instances")); sys.path.insert(0, str(HERE))
import eval_mesh as EM            # noqa: E402
import sg_pred_common as C        # noqa: E402
import objmap_v2 as OM            # noqa: E402

PLAN = REPO / "data" / "scene_plans" / "stkb_scene_plan.json"
_pairs = None


def gt_on(sc, sub):
    """放置紀錄的 on：[(頂, 底)]。nb／occb 為空；stkb 場景不在紀錄內則 raise。"""
    global _pairs
    if sub in ("nb", "occb"):
        return []
    if _pairs is None:
        _pairs = {s["scene_name"]: sorted((t, b) for b, t in s["pairs"]) for s in json.loads(PLAN.read_text())["scenes"]}
    return _pairs[sc]


def run_gt(sc, sub, on_fn):
    h = np.load(C.EVAL / C.HULL_ROOT / sc / "hull.npz")
    gm, vs, shape = h["grid_min"], float(h["voxel_size"]), h["occupancy"].shape
    occ = {n: o for n, o in EM.solid_mesh_occ(sc, gm, vs, shape, use_cache=False).items() if o.any()}
    new = on_fn(occ, gm, vs)
    newp = {(x, y) for x, y, _ in new}; gt = set(gt_on(sc, sub))
    if not {n for p in gt for n in p} <= set(occ):
        raise RuntimeError(f"{sc} 放置紀錄的物體不在 GT 實心佔據：{gt} vs {sorted(occ)}")
    return dict(scene=sc, subset=sub, n_obj=len(occ), gt=sorted(gt), new=[list(t) for t in new], extra=sorted(newp - gt), missing=sorted(gt - newp))


def run_pred(sc, sub, on_fn, pred_prep=None):
    ir = C.INST_ROOTS[sub]
    z = np.load(C.EVAL / ir / sc / "instances.npz"); L, gm, vs = z["labels"], z["grid_min"], float(z["voxel_size"])
    if pred_prep is not None:     # 例：表面標籤填實心；傳入 (labels, hull occupancy)，回傳新 labels
        occ = np.load(C.EVAL / C.HULL_ROOT / sc / "hull.npz")["occupancy"].astype(bool)
        if occ.shape != L.shape or (L > 0)[~occ].any():
            raise RuntimeError(f"{sc} 實例標籤與 hull 佔據不一致")
        L = pred_prep(L, occ)
    ks = [int(k) for k in np.unique(L) if k > 0]
    new = on_fn({k: L == k for k in ks}, gm, vs)
    m = OM.objmap(ir, C.HULL_ROOT, sc)
    gt = set(gt_on(sc, sub)); tp, fp = [], []
    for x, y, info in new:
        ix, iy = m["inst"][x], m["inst"][y]
        if ix["role"] == "rep" and iy["role"] == "rep" and (ix["obj"], iy["obj"]) in gt:
            tp.append([ix["obj"], iy["obj"], info])
        else:
            fp.append(dict(x=x, y=y, info=info, x_map=[ix["obj"], ix["role"]], y_map=[iy["obj"], iy["role"]]))
    fn = sorted(gt - {(a, b) for a, b, _ in tp}); found = set(m["found"])
    return dict(scene=sc, subset=sub, n_inst=len(ks), gt=sorted(gt), tp=tp, fn=[[a, b, a in found and b in found] for a, b in fn], fp=fp)


def main(on_fn, rule_text, script, pred_prep=None, prep_text=None):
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
    with out.open("w") as f:
        f.write(json.dumps(dict(build_meta=dict(script=str(Path(script).resolve().relative_to(REPO)), flow="on_flow.py", mode=a.mode,
                                               built=datetime.datetime.now().isoformat(timespec="seconds"), n=len(scs), rule=rule_text,
                                               gt="放置紀錄 stkb_scene_plan.json pairs；nb/occb 空", grid=C.HULL_ROOT, pred_prep=prep_text)), ensure_ascii=False) + "\n")
        for i, sc in enumerate(scs):
            r = run_gt(sc, allsc[sc], on_fn) if a.mode == "gt" else run_pred(sc, allsc[sc], on_fn, pred_prep)
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); gc.collect()
            if a.mode == "gt":
                print(f"[{i + 1}/{len(scs)}] {sc} gt={len(r['gt'])} new={len(r['new'])} extra={r['extra']} missing={r['missing']}", flush=True)
            else:
                print(f"[{i + 1}/{len(scs)}] {sc} TP={len(r['tp'])} FN={len(r['fn'])} FP={len(r['fp'])}", flush=True)
        f.write(json.dumps(dict(done=True, n=len(scs))) + "\n")
