#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""clipnames_bbox.py — SPEC_pp_llm_bbox.md §2／§3（使用者 2026-11-30「先請 GNN session 匯出每個實例的遮罩紀錄」「a」）：
新管線 P-P 的 CLIP 名稱對齊。★ 新檔；clipnames_c4.py、clipnames_final.py 不改。
兩步，做法都一字不改（直接呼叫原函式）：
  1. 節點特徵＝clipnames_c4.run_scene（遮罩聯集裁切、前 5 視角、ViT-B-32 openai、遮罩外灰）。只換模組屬性：
     PRED＝llm_label_pp_sg_bbox_<TAG>（節點 label 1..N）；C4.INST_ROOTS＝srp_instmasks_<TAG>_{g}（GNN session 匯出的遮罩紀錄；
     instance＝長框 labels 的 k）；OM.objmap＝eval_sg_pred_bbox.mesh_objmap（讀 srp_hull_predbboxgrow_<TAG>_{g}；判對與 purity 只供評估）；
     TASKS＝k10_v5；OUT＝llm_label_clipnames_c4_bbox_<TAG>。
  2. 名稱＝clipnames_final_v5 同一做法：名詞原文文字特徵 × 節點特徵 → argmax → clipnames_final.resolve（撞同節點處理）。
     輸出 llm_label_clipnames_bbox_<TAG>/<場>/names.json（plan_formal_pp_* 讀的格式）。
斷言：遮罩紀錄 instance 集合＝1..N＝場景圖節點 label；n_vox_bbox＝(labels==k) 數；遮罩紀錄 build_meta.script＝export_inst_masks.py。
場景＝pp_bbox_build.task_scenes()（209 場）。
用法：clipnames_bbox.py --tag TAG (<場 ...> | --all)
"""
import argparse
import datetime
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import clipnames_c4 as CC            # noqa: E402
import clipnames_final as CF         # noqa: E402  (resolve)
import pp_bbox_build as PB           # noqa: E402
import build_sg_pred_bbox as B       # noqa: E402
import eval_sg_pred_bbox as EB       # noqa: E402

EV = B.EVAL
SCRIPT = "llm_label/experiments/task_design_20261115/clipnames_bbox.py"


def check_masks(tag, sc):
    g = B.group(sc)
    d = json.loads((EV / f"srp_instmasks_{tag}_{g}" / sc / "instances.json").read_text())
    if not d["build_meta"]["script"].endswith("export_inst_masks.py"):
        raise RuntimeError(f"{sc}: 遮罩紀錄來源 {d['build_meta']['script']}")
    L = np.load(B.inst_path(tag, sc))["labels"]
    ids = [x["instance"] for x in d["instances"]]
    psg = json.loads((EV / f"llm_label_pp_sg_bbox_{tag}" / sc / "scene_graph.json").read_text())
    if ids != [n["label"] for n in psg["nodes"]] or ids != list(range(1, len(ids) + 1)):
        raise RuntimeError(f"{sc}: 遮罩紀錄實例 ≠ 場景圖節點 1..N")
    for x in d["instances"]:
        if x["n_vox_bbox"] != int((L == x["instance"]).sum()):
            raise RuntimeError(f"{sc}: 實例 {x['instance']} n_vox_bbox 不符")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True, choices=PB.TAGS)
    ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    allsc = PB.task_scenes()
    scs = allsc if a.all else a.scenes
    if not scs or set(scs) - set(allsc):
        raise ValueError(f"不在題目場景內：{set(scs) - set(allsc)}")
    out1, out2 = f"llm_label_clipnames_c4_bbox_{a.tag}", EV / f"llm_label_clipnames_bbox_{a.tag}"
    for sc in scs:
        if (EV / out1 / sc).exists() or (out2 / sc).exists():
            raise FileExistsError(sc)
    sub = B.scenes(a.tag)
    CC.TASKS = PB.TASKS; CC.PRED = f"llm_label_pp_sg_bbox_{a.tag}"; CC.OUT = out1
    iroots = {s: f"srp_instmasks_{a.tag}_{'stkb' if s == 'stkbX' else s}" for s in ("stkb", "stkbX", "occb", "nb")}
    CC.C4 = types.SimpleNamespace(EVAL=EV, INST_ROOTS=iroots, HULL_ROOT=B.HULL_ROOT)
    CC.OM = types.SimpleNamespace(objmap=lambda inst_root, hull_root, sc: EB.mesh_objmap(
        B.inst_path(a.tag, sc).parent.parent.name, hull_root, sc))
    T = json.loads(PB.TASKS.read_text())["tasks"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, pre = CC.open_clip.create_model_and_transforms(CC.ARCH, pretrained=CC.PRETRAINED); model = model.to(dev).eval()
    tokz = CC.open_clip.get_tokenizer(CC.ARCH)
    n_ok = n_all = 0
    for i, sc in enumerate(scs):
        check_masks(a.tag, sc)
        tasks = [t for t in T if t["scene"] == sc]
        CC.run_scene(sc, sub[sc], tasks, model, pre, tokz, dev)
        src = EV / out1 / sc
        gp = src / "grounding.json"; g = json.loads(gp.read_text())
        g["build_meta"]["wrapper"] = SCRIPT; g["build_meta"]["objmap"] = "eval_sg_pred_bbox.mesh_objmap（GT 網格歸屬）"
        g["build_meta"]["mask_records"] = iroots[sub[sc]]; gp.write_text(json.dumps(g, indent=1, ensure_ascii=False))
        NF = np.load(src / "node_feats.npz")["node_feat"]
        gt = {x["key"]: x for x in g["tasks"]}; out = []
        for t in tasks:
            gtk = gt[t["key"]]
            with torch.no_grad():
                Tx = torch.nn.functional.normalize(model.encode_text(tokz([x["noun"] for x in gtk["items"]]).to(dev)).float(), dim=-1).cpu().numpy()
            S = Tx @ NF.T
            final, log = CF.resolve([int(s.argmax()) for s in S], S.tolist())
            items = []
            for x, s, p in zip(gtk["items"], S, final):
                nd = g["nodes"][p] if p is not None else None
                ok = bool(nd is not None and nd["obj"] == x["gt_name"] and nd["role"] == "rep")
                items.append(dict(noun=x["noun"], gt_index=x["gt_index"], gt_name=x["gt_name"], gt_found=x["gt_found"], node=p,
                                  node_obj=None if nd is None else nd["obj"], node_role=None if nd is None else nd["role"],
                                  scores=[round(float(v), 4) for v in s], correct=ok))
                n_ok += ok; n_all += 1
            out.append(dict(key=t["key"], cell=t["cell"], rank=t["rank"], type=t["type"], instruction=t["instruction"], items=items, clash_log=log))
        (out2 / sc).mkdir(parents=True)
        (out2 / sc / "names.json").write_text(json.dumps(dict(scene=sc, tasks=out, build_meta=dict(
            script=SCRIPT, built=datetime.datetime.now().isoformat(timespec="seconds"), grounding_src=str(src.relative_to(EV)),
            method="＝clipnames_final_v5（resolve、名詞原文、ViT-B-32 openai）；節點特徵＝clipnames_c4.run_scene")), indent=1, ensure_ascii=False))
        print(f"[{i + 1}/{len(scs)}] {sc} 節點 {len(g['nodes'])} 題 {len(out)} 名詞對（累計）{n_ok}/{n_all}", flush=True)
    print(f"合計 名詞對 {n_ok}/{n_all}")


if __name__ == "__main__":
    main()
