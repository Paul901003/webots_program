#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_sg_pred_bbox.py — SPEC_sg_pred_bbox_eval.md §2（使用者 2026-11-29「好」）：長框版預測場景圖 vs GT 場景圖（llm_label_sg_gt_v2）。★ 新檔。
判定與指標＝eval_sg_pred.run_scene／summarize 一字不改（呼叫原函式）；只換兩個模組屬性：
  E.C  → 本檔的 _C（INST_ROOTS＝srp_hull_predbboxgrow_<TAG>_{g}、HULL_ROOT、EVAL、ncount）；
  E.OM → 本檔的 _OM（objmap＝GT 網格歸屬多數決，取代 objmap_v2 的 2D 重投影 IoU）。
GT 網格歸屬多數決（使用者 11-29：真實資料照網格算、鬼影就是鬼影）：
  真值＝srp_hull_meshowner_am1/<場>/owner.npz 的 owner（1..G 物體實體內；0 鬼影；G+1 ≥2 物體；−1 不在 hull）。
  obj(k)＝實例 k 原始 labels==k 的 voxel 中 owner∈1..G 者的多數決（bincount argmax，同票取編號小）；鬼影、G+1 不投票。
  代表群＝同一 GT 物體的實例中 (labels==k voxel 數, k) 最大者；其餘＝frag。沒有任何 1..G voxel 的實例＝role "ghost_only"（關係全算 FP，
  run_scene 歸在 fp_frag 欄；個數本檔另記 n_ghost_only）。沒有實例對到的 GT 物體＝miss。
斷言：owner labelmap＝gtbboxgrow labelmap；物體名集合＝GT 場景圖節點名集合；owner 網格＝hull 網格；場景集合同 build_sg_pred_bbox.scenes()。
輸出：eval_sg_pred_runs/<--out>.jsonl＋<--out>_summary.json（已存在 raise）。--verbose 逐場印節點對應與三元組。
用法：eval_sg_pred_bbox.py --tag TAG --out NAME [--pred-suffix _sub12] [--verbose] (<場 ...> | --all)
"""
import argparse
import datetime
import gc
import json
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_sg_pred as E           # noqa: E402
import build_sg_pred_bbox as B     # noqa: E402

OWNER_ROOT = "srp_hull_meshowner_am1"
GTBOX = "srp_hull_gtbboxgrow_am1"
GT_ROOT = "llm_label_sg_gt_v2"
SCRIPT = "llm_label/experiments/task_design_20261115/eval_sg_pred_bbox.py"


def mesh_objmap(inst_root, hull_root, sc):
    o = np.load(B.EVAL / OWNER_ROOT / sc / "owner.npz"); om = json.loads(str(o["build_meta"]))
    h = np.load(B.EVAL / hull_root / sc / "hull.npz")
    if om["hull_root"] != hull_root or not np.array_equal(o["grid_min"], h["grid_min"]) or float(o["voxel_size"]) != float(h["voxel_size"]):
        raise RuntimeError(f"{sc}: owner 網格與 hull 不符")
    lm = om["labelmap"]
    if lm != json.loads(str(np.load(B.EVAL / GTBOX / sc / "instances.npz")["build_meta"]))["labelmap"]:
        raise RuntimeError(f"{sc}: owner labelmap ≠ gtbboxgrow labelmap")
    G = len(lm); names = {int(k): v for k, v in lm.items()}
    if sorted(names) != list(range(1, G + 1)):
        raise RuntimeError(f"{sc}: labelmap 不是 1..G")
    gn = {n["name"] for n in json.loads((B.EVAL / GT_ROOT / sc / "scene_graph.json").read_text())["nodes"]}
    if set(names.values()) != gn:
        raise RuntimeError(f"{sc}: owner 物體名 ≠ GT 場景圖節點名")
    ow = o["owner"]
    z = np.load(B.EVAL / inst_root / sc / "instances.npz"); L = z["labels"]; N = len(json.loads(str(z["build_meta"]))["labelmap"])
    if ow.shape != L.shape:
        raise RuntimeError(f"{sc}: owner 與 labels 形狀不同")
    by, inst, votes = {}, {}, {}
    for k in range(1, N + 1):
        t = ow[L == k]; nv = int(t.size); t = t[(t >= 1) & (t <= G)]
        if nv == 0:
            raise RuntimeError(f"{sc}: 實例 {k} 沒有 labels==k voxel")
        votes[k] = dict(n_vox=nv, n_obj_vox=int(t.size))
        if t.size:
            g = int(np.bincount(t).argmax()); by.setdefault(g, []).append((nv, k)); votes[k]["obj_vox"] = int((t == g).sum())
        else:
            inst[k] = dict(obj=None, role="ghost_only", zero_iou=False)
    found, miss, extra = [], [], 0
    for g in range(1, G + 1):
        lst = sorted(by.get(g, []), reverse=True)
        if not lst:
            miss.append(names[g]); continue
        found.append(names[g]); extra += len(lst) - 1
        for j, (_, k) in enumerate(lst):
            inst[k] = dict(obj=names[g], role="rep" if j == 0 else "frag", zero_iou=False)
    for k in inst:
        inst[k].update(votes[k])
    return dict(inst=inst, found=found, miss=miss, n_obj=G, n_found=len(found), n_miss=len(miss), n_extra=N - len(found), n_inst=N,
                n_ghost_only=sum(v["role"] == "ghost_only" for v in inst.values()))


def verbose(sc, pred_root, m):
    g = json.loads((B.EVAL / GT_ROOT / sc / "scene_graph.json").read_text()); p = json.loads((B.EVAL / pred_root / sc / "scene_graph.json").read_text())
    gn = [n["name"] for n in g["nodes"]]; lab = [n["label"] for n in p["nodes"]]
    print(f"== {sc}：GT {len(gn)} 物體，預測 {len(lab)} 節點；沒找到 {m['miss']}")
    for n in p["nodes"]:
        v = m["inst"][n["label"]]
        print(f"   O{n['id']} label{n['label']} 歸屬後 {n['n_vox']} vox（labels==k {v['n_vox']}，在物體實體內 {v['n_obj_vox']}"
              f"{'，投給 ' + str(v['obj']) + ' ' + str(v.get('obj_vox')) if v['obj'] else ''}）→ {v['role']}")
    gt = E.triples(g, lambda i: gn[i]); pr = E.triples(p, lambda i: lab[i])
    for r in E.RELS:
        mp = []
        for a, b in sorted(pr[r]):
            ia, ib = m["inst"][a], m["inst"][b]
            if ia["role"] == "rep" and ib["role"] == "rep":
                t = (ia["obj"], ib["obj"]); mp.append(t); print(f"   {r} 預測 {a}->{b} = {t} {'TP' if t in gt[r] else 'FP(代表之間)'}")
            else:
                print(f"   {r} 預測 {a}->{b} FP(涉及 {ia['role']}/{ib['role']})")
        for t in sorted(gt[r] - set(mp)):
            print(f"   {r} GT {t} FN")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True, choices=B.TAGS); ap.add_argument("--out", required=True)
    ap.add_argument("--pred-suffix", default=""); ap.add_argument("--verbose", action="store_true")
    ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    od = HERE / "eval_sg_pred_runs"; od.mkdir(exist_ok=True)
    out, outs = od / f"{a.out}.jsonl", od / f"{a.out}_summary.json"
    if out.exists() or outs.exists():
        raise FileExistsError(out)
    allsc = B.scenes(a.tag)
    scs = sorted(allsc) if a.all else a.scenes
    if not scs or set(scs) - set(allsc):
        raise ValueError(f"場景不合法：{set(scs) - set(allsc)}")
    roots = {s: f"srp_hull_predbboxgrow_{a.tag}_{'stkb' if s == 'stkbX' else s}" for s in ("stkb", "stkbX", "occb", "nb")}
    E.C = types.SimpleNamespace(EVAL=B.EVAL, INST_ROOTS=roots, HULL_ROOT=B.HULL_ROOT, ncount=lambda sc: int(sc.split("_")[0].lstrip("abcdefghijklmnopqrstuvwxyz")))
    cache = {}

    def om(inst_root, hull_root, sc):
        cache[sc] = mesh_objmap(inst_root, hull_root, sc); return cache[sc]
    E.OM = types.SimpleNamespace(objmap=om)
    pred_root = f"llm_label_sg_pred_{a.tag}_bbox{a.pred_suffix}"
    meta = dict(script=SCRIPT, base="eval_sg_pred.run_scene／summarize（未改；E.C、E.OM 換成本檔）", built=datetime.datetime.now().isoformat(timespec="seconds"),
                tag=a.tag, pred_root=pred_root, gt_root=GT_ROOT, inst_roots=roots, owner_root=OWNER_ROOT, gt_on="斷言＝放置紀錄",
                objmap="GT 網格歸屬多數決（owner∈1..G 投票；鬼影、≥2 物體不投；無票＝ghost_only）", n=len(scs), n_dataset=len(allsc),
                scenes_list=str(B.SCENES), excluded=sorted(B.E2.load_excluded()))
    rows = []
    with out.open("w") as f:
        f.write(json.dumps(dict(build_meta=meta), ensure_ascii=False) + "\n")
        for i, sc in enumerate(scs):
            r = E.run_scene(sc, allsc[sc], pred_root, GT_ROOT); m = cache.pop(sc)
            r.update(n_ghost_only=m["n_ghost_only"], n_extra=m["n_extra"])
            if a.verbose:
                verbose(sc, pred_root, m)
            rows.append(r); f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush(); gc.collect()
            if (i + 1) % 200 == 0 or i + 1 == len(scs):
                print(f"[{i + 1}/{len(scs)}] {sc}", flush=True)
        f.write(json.dumps(dict(done=True, n=len(scs))) + "\n")
    groups = E.summarize(rows)
    for d in groups:
        rs = [r for r in rows if (d["subset"] == "all" or r["subset"] == d["subset"]) and (d["n"] == "all" or r["n"] == d["n"])]
        if len(rs) != d["scenes"]:
            raise RuntimeError("分組場數不符")
        d["n_ghost_only"] = sum(r["n_ghost_only"] for r in rs); d["n_extra"] = sum(r["n_extra"] for r in rs)
    outs.write_text(json.dumps(dict(build_meta=meta, groups=groups), indent=1, ensure_ascii=False))
    print("寫入", outs)


if __name__ == "__main__":
    main()
