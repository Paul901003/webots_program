#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_sg_pred.py — §16.5：預測場景圖 vs GT 場景圖的關係評估（TASK_SPEC.md §16.5、§16.9，使用者 2026-11-17 確認）。
輸入：預測＝data/eval/<--pred-root>/<scene>/scene_graph.json（預設 llm_label_sg_pred_gnl390_v5）；
  GT＝data/eval/llm_label_sg_gt_balanced_world/<scene>/scene_graph.json；斷言 GT 的 on ＝放置紀錄（on_flow.gt_on），不符 raise。
  對應＝objmap_v2.objmap（obj(k)、代表群／碎片／no_surface，照 match_eval_v2.scene_stats）。
三元組：on (A,B)＝on[A][B]=1；front (A,B)＝front_back[A][B]=1（A 在 B 前；=2 是同一條的反向，不重複計）；left (A,B)＝left_right[A][B]=1。
判定：預測三元組兩端都是代表群 → 換成 (obj(k1), obj(k2)) 與 GT 比，在 GT 內＝TP，否則＝FP（代表群之間）；任一端是碎片／沒配到 → FP（涉及碎片）。
指標（每種關係）：GT 數、預測數、TP、FP 兩欄、recall＝TP／GT 數、precision＝TP／預測數、F1、
  recall｜雙方都找到＝TP／（兩端 GT 物體都找到的 GT 三元組數）。另列物體數、找到數、沒找到數、碎片數、no_surface 數、zero_iou 數。
2026-11-17 加 --gt-root（預設 llm_label_sg_gt_balanced_world＝行為不變）。
輸出：本目錄 eval_sg_pred_runs/<out>.jsonl（每場一行，已存在 raise）＋ <out>_summary.json（分組彙總）。
用法：eval_sg_pred.py --out NAME [--pred-root R] (<scene ...> | --all)
"""
import argparse
import datetime
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sg_pred_common as C        # noqa: E402
import objmap_v2 as OM            # noqa: E402
import on_flow as F               # noqa: E402

GT_ROOT = "llm_label_sg_gt_balanced_world"
RELS = ("on", "front", "left")
KEYS = ("gt", "pred", "tp", "fp_rep", "fp_frag", "gt_bothfound")


def triples(sg, name_of):
    """{rel: set((a, b))}；name_of(i) 給節點代號。"""
    N = len(sg["nodes"]); out = {r: set() for r in RELS}
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            if sg["on"][i][j] == 1:
                out["on"].add((name_of(i), name_of(j)))
            if sg["front_back"][i][j] == 1:
                out["front"].add((name_of(i), name_of(j)))
            if sg["left_right"][i][j] == 1:
                out["left"].add((name_of(i), name_of(j)))
    return out


def run_scene(sc, sub, pred_root, gt_root=GT_ROOT):
    g = json.loads((C.EVAL / gt_root / sc / "scene_graph.json").read_text())
    p = json.loads((C.EVAL / pred_root / sc / "scene_graph.json").read_text())
    gn = [n["name"] for n in g["nodes"]]
    if len(set(gn)) != len(gn):
        raise RuntimeError(f"{sc} GT 節點名稱重複")
    gt = triples(g, lambda i: gn[i])
    if sorted(gt["on"]) != sorted(F.gt_on(sc, sub)):
        raise RuntimeError(f"{sc} GT 場景圖 on 與放置紀錄不符")
    m = OM.objmap(C.INST_ROOTS[sub], C.HULL_ROOT, sc)
    lab = [n["label"] for n in p["nodes"]]
    if set(lab) != set(m["inst"]):
        raise RuntimeError(f"{sc} 預測場景圖節點與 objmap 實例不一致")
    pr = triples(p, lambda i: lab[i])
    found = set(m["found"])
    if not found <= set(gn) or set(m["miss"]) - set(gn):
        raise RuntimeError(f"{sc} objmap 物體名不在 GT 場景圖")
    roles = [v["role"] for v in m["inst"].values()]
    res = dict(scene=sc, subset=sub, n=C.ncount(sc), n_obj=len(gn), n_found=len(found), n_miss=len(m["miss"]), n_inst=len(lab),
               n_frag=roles.count("frag"), n_no_surface=roles.count("no_surface"), n_zero_iou=sum(1 for v in m["inst"].values() if v["zero_iou"]))
    for r in RELS:
        tp, fp_rep, fp_frag = set(), 0, 0
        for a, b in pr[r]:
            ia, ib = m["inst"][a], m["inst"][b]
            if ia["role"] == "rep" and ib["role"] == "rep":
                t = (ia["obj"], ib["obj"])
                if t in gt[r]:
                    if t in tp:
                        raise RuntimeError(f"{sc} 同一 GT 三元組被兩條預測命中：{t}")
                    tp.add(t)
                else:
                    fp_rep += 1
            else:
                fp_frag += 1
        res[r] = dict(gt=len(gt[r]), pred=len(pr[r]), tp=len(tp), fp_rep=fp_rep, fp_frag=fp_frag,
                      gt_bothfound=sum(1 for a, b in gt[r] if a in found and b in found))
    return res


def summarize(rows):
    """分組：(subset, N) 與各 subset 合計、全體合計。"""
    grp = defaultdict(list)
    for r in rows:
        grp[(r["subset"], r["n"])].append(r); grp[(r["subset"], "all")].append(r); grp[("all", "all")].append(r)
    out = []
    for (sub, n), rs in sorted(grp.items(), key=lambda x: (x[0][0], str(x[0][1]))):
        d = dict(subset=sub, n=n, scenes=len(rs), **{k: sum(r[k] for r in rs) for k in ("n_obj", "n_found", "n_miss", "n_inst", "n_frag", "n_no_surface", "n_zero_iou")})
        for rel in RELS:
            s = {k: sum(r[rel][k] for r in rs) for k in KEYS}
            rec = s["tp"] / s["gt"] if s["gt"] else None; pre = s["tp"] / s["pred"] if s["pred"] else None
            s.update(recall=rec, precision=pre, f1=(2 * rec * pre / (rec + pre) if rec and pre else (0.0 if rec is not None and pre is not None else None)),
                     recall_bothfound=s["tp"] / s["gt_bothfound"] if s["gt_bothfound"] else None)
            d[rel] = s
        out.append(d)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--pred-root", default="llm_label_sg_pred_gnl390_v5"); ap.add_argument("--gt-root", default=GT_ROOT)
    ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    od = HERE / "eval_sg_pred_runs"; od.mkdir(exist_ok=True)
    out, outs = od / f"{a.out}.jsonl", od / f"{a.out}_summary.json"
    if out.exists() or outs.exists():
        raise FileExistsError(out)
    allsc = C.scenes()
    scs = sorted(allsc) if a.all else a.scenes
    if not scs or set(scs) - set(allsc):
        raise ValueError(f"場景不在平衡資料集或為空：{set(scs) - set(allsc)}")
    meta = dict(script="llm_label/experiments/task_design_20261115/eval_sg_pred.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                pred_root=a.pred_root, gt_root=a.gt_root, gt_on="斷言＝放置紀錄", objmap="objmap_v2（match_eval_v2.scene_stats）", n=len(scs))
    rows = []
    with out.open("w") as f:
        f.write(json.dumps(dict(build_meta=meta), ensure_ascii=False) + "\n")
        for i, sc in enumerate(scs):
            r = run_scene(sc, allsc[sc], a.pred_root, a.gt_root); rows.append(r); gc.collect()
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            print(f"[{i + 1}/{len(scs)}] {sc} " + " ".join(f"{k}:tp{r[k]['tp']}/gt{r[k]['gt']}/pred{r[k]['pred']}" for k in RELS), flush=True)
        f.write(json.dumps(dict(done=True, n=len(scs))) + "\n")
    outs.write_text(json.dumps(dict(build_meta=meta, groups=summarize(rows)), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
