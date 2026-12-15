#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""clipnames_c4.py — 指令名詞 ↔ 預測場景圖節點的 CLIP 名稱對齊（TASK_SPEC §16.6；使用者 2026-11-19「好」）。★ 新檔。
範圍：正式題目 v3（llm_label_tasks_formal_k20_v3）540 題所在 432 場；預測場景圖＝llm_label_sg_pred_c4pbnlr1e4_v6a（新 GNN OOF 實例）。
每題要對齊的名詞＝named_nodes(t)（逐字抄自 sp_names_formal）（B、描述錨點、name 型的 A；同 G-G 帶名稱規則），名詞文字＝plan_llava.gt_noun(GT 名)。
節點影像（每個預測節點，含碎片；照 10-11 GT 版 prep_gt_node_views.py＋node_clip_feats.py，只換遮罩與影像來源）：
  遮罩＝該實例 instances.json 記的 SAM 遮罩（data/eval/mobilesamv2_fast/<scene>/<view>/masks/），同一視角多張取聯集；
  影像＝data/captures_fast/multi_<組N>/<scene>/<view>.png；依聯集面積降冪取前 K=5 視角（不足照實記）；
  裁切＝prep_gt_node_views.masked_crop（外擴 10%、遮罩外灰 128、補正方形、336×336）。
特徵：open_clip ViT-B-32 openai；每張 L2 正規化 → 平均 → 再正規化；文字模板 "a photo of a {noun}"（同 ground_target.py）。每次從影像重算。
指派：每題每名詞取 cosine 最高節點；兩名詞撞同一節點 → 該題改 Hungarian 一對一（scipy linear_sum_assignment，最大化總分；§16.6 我加的規則，另記 collision）。
判對：名詞對到的節點＝該 GT 物體在 obj(k)（objmap_v2，新 GNN 實例）下的代表群；GT 物體沒找到或對到碎片／別的物體＝錯。
汙染檢查（只記錄，不篩選、不改做法）：每張選中裁切的聯集遮罩落在該節點 obj(k) 的 GT modal 遮罩（labels/actual/annotations.json RLE）內的比例 purity；
  節點沒有 obj(k)（no_surface）記 None。另記該 GT 物體在同視角 GT 遮罩與聯集遮罩的 IoU（對齊檢查）。
輸出：data/eval/llm_label_clipnames_c4/<scene>/{crops/, node_feats.npz, grounding.json}（<scene> 已存在 raise）。
用法：clipnames_c4.py <scene ...> | --all
"""
import argparse
import ast
import datetime
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open_clip
import pycocotools.mask as mu
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "srp" / "io"))
import sg_pred_common_c4 as C4    # noqa: E402
import objmap_v2 as OM            # noqa: E402
import prep_gt_node_views as PG   # noqa: E402


def named_nodes(t):
    """逐字抄自 sp_names_formal.named_nodes（該模組會 import LLaVA 相關模組，本環境載不起來）。"""
    d = t["desc"]
    anc = d.get("anchor")
    anc = [] if anc is None else ([anc] if isinstance(anc, int) else list(anc))
    s = {t["b"], *anc}
    if t["type"] == "name":
        s.add(t["a"])
    return s


def gt_noun(full):
    """逐字抄自 plan_llava.gt_noun。"""
    return full.split("_", 1)[-1].replace("_", " ")
from labels import label_dir      # noqa: E402

EVAL = C4.EVAL
TASKS = EVAL / "llm_label_tasks_formal_k20_v3" / "tasks.json"
PRED = "llm_label_sg_pred_c4pbnlr1e4_v6a"
GT_SG = "llm_label_sg_gt_v2"
OUT = "llm_label_clipnames_c4"
SAM = EVAL / "mobilesamv2_fast"
CAP = EVAL.parent / "captures_fast"
K, ARCH, PRETRAINED, TMPL = 5, "ViT-B-32", "openai", "a photo of a {}"


def gt_masks(sc):
    ann = json.loads((label_dir(sc) / "actual" / "annotations.json").read_text())
    cats = {str(c["id"]): c["name"] for c in ann["categories"]}
    views = {str(i["id"]): Path(i["file_name"]).stem for i in ann["images"]}
    seg = {}
    for a in ann["annotations"]:
        s = a["segmentation"]
        seg[(cats[str(a["category_id"])], views[str(a["image_id"])])] = ast.literal_eval(s) if isinstance(s, str) else s
    return seg


def run_scene(sc, sub, tasks, model, pre, tokz, dev):
    out = EVAL / OUT / sc
    if out.exists():
        raise FileExistsError(out)
    psg = json.loads((EVAL / PRED / sc / "scene_graph.json").read_text())
    gsg = json.loads((EVAL / GT_SG / sc / "scene_graph.json").read_text())
    inst = {d["instance"]: d for d in json.loads((EVAL / C4.INST_ROOTS[sub] / sc / "instances.json").read_text())["instances"]}
    om = OM.objmap(C4.INST_ROOTS[sub], C4.HULL_ROOT, sc)
    labs = [n["label"] for n in psg["nodes"]]
    if set(labs) != set(inst) or set(labs) != set(om["inst"]):
        raise RuntimeError(f"{sc}: 場景圖節點、instances.json、objmap 實例集合不一致")
    g = sc.split("_")[0]
    seg = gt_masks(sc)
    (out / "crops").mkdir(parents=True)
    rgb, nodes, feats = {}, [], []
    for n in psg["nodes"]:
        k = n["label"]; ob = om["inst"][k]["obj"]
        vs = []
        for v, ms in inst[k]["masks"].items():
            u = None
            for mname in ms:
                m = cv2.imread(str(SAM / sc / v / "masks" / mname), cv2.IMREAD_GRAYSCALE)
                if m is None:
                    raise FileNotFoundError(SAM / sc / v / "masks" / mname)
                u = (m > 127) if u is None else (u | (m > 127))
            if u is not None and u.any():
                vs.append((int(u.sum()), v, u))
        vs.sort(key=lambda x: -x[0])
        sel, fs = [], []
        for area, v, u in vs[:K]:
            if v not in rgb:
                im = cv2.imread(str(CAP / f"multi_{g}" / sc / f"{v}.png"))
                if im is None:
                    raise FileNotFoundError(CAP / f"multi_{g}" / sc / f"{v}.png")
                rgb[v] = im
            if rgb[v].shape[:2] != u.shape:
                raise RuntimeError(f"{sc} {v}: 影像與遮罩尺寸不同")
            crop, box = PG.masked_crop(rgb[v], u)
            cp = out / "crops" / f"node{n['id']:02d}_{v}.png"; cv2.imwrite(str(cp), crop)
            pur = iou = None
            if ob is not None and (ob, v) in seg:
                gm = mu.decode(seg[(ob, v)]).astype(bool)
                if gm.shape != u.shape:
                    raise RuntimeError(f"{sc} {v}: GT 遮罩尺寸不同")
                inter = int((u & gm).sum()); pur = inter / area; iou = inter / int((u | gm).sum())
            elif ob is not None:
                pur = iou = 0.0
            sel.append(dict(view=v, area=area, n_masks=len(inst[k]["masks"][v]), crop=str(cp.relative_to(out)), bbox=box,
                            purity=None if pur is None else round(pur, 4), gt_iou=None if iou is None else round(iou, 4)))
            fs.append(pre(Image.open(cp).convert("RGB")))
        with torch.no_grad():
            f = torch.nn.functional.normalize(model.encode_image(torch.stack(fs).to(dev)).float(), dim=-1)
        feats.append(torch.nn.functional.normalize(f.mean(0), dim=-1).cpu().numpy())
        nodes.append(dict(id=n["id"], label=k, obj=ob, role=om["inst"][k]["role"], n_views_with_mask=len(vs), n_selected=len(sel), views=sel))
    NF = np.stack(feats)
    res = []
    for t in tasks:
        named = sorted(named_nodes(t))
        names = [gsg["nodes"][i]["name"] for i in named]
        nouns = [gt_noun(x) for x in names]
        with torch.no_grad():
            T = torch.nn.functional.normalize(model.encode_text(tokz([TMPL.format(x) for x in nouns]).to(dev)).float(), dim=-1).cpu().numpy()
        S = T @ NF.T
        pick = [int(i) for i in S.argmax(1)]
        coll = len(set(pick)) < len(pick)
        if coll:
            r_, c_ = linear_sum_assignment(-S)
            if len(r_) != len(nouns):
                raise RuntimeError(f"{sc}: 名詞數 {len(nouns)} > 節點數 {len(nodes)}")
            pick = [int(c_[list(r_).index(i)]) for i in range(len(nouns))]
        items = []
        for i, (nm, nn, p) in enumerate(zip(names, nouns, pick)):
            nd = nodes[p]; ok = nd["obj"] == nm and nd["role"] == "rep"
            items.append(dict(gt_index=named[i], gt_name=nm, noun=nn, node=p, node_obj=nd["obj"], node_role=nd["role"], correct=ok,
                              gt_found=nm in om["found"], scores=[round(float(x), 4) for x in S[i]]))
        res.append(dict(key=t["key"], cell=t["cell"], rank=t["rank"], type=t["type"], instruction=t["instruction"], collision=coll, items=items))
    np.savez(out / "node_feats.npz", node_ids=np.array([n["id"] for n in nodes]), node_feat=NF)
    (out / "grounding.json").write_text(json.dumps(dict(scene=sc, subset=sub, nodes=nodes, tasks=res, build_meta=dict(
        script="llm_label/experiments/task_design_20261115/clipnames_c4.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        pred_sg=PRED, gt_sg=GT_SG, inst_root=C4.INST_ROOTS[sub], sam_root="mobilesamv2_fast", images="captures_fast", K=K, crop="prep_gt_node_views.masked_crop",
        clip=f"open_clip {ARCH} {PRETRAINED}", text_template=TMPL, assign="argmax；撞同節點改 Hungarian", correct="節點＝GT 物體的 obj(k) 代表群",
        purity="|聯集遮罩 ∩ obj(k) GT modal| / |聯集遮罩|（只記錄）")), indent=1, ensure_ascii=False))
    return res, nodes


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    T = json.loads(TASKS.read_text())["tasks"]
    by = {}
    for t in T:
        by.setdefault(t["scene"], []).append(t)
    allsc = C4.scenes()
    scs = sorted(by) if a.all else a.scenes
    if not scs or set(scs) - set(by):
        raise ValueError(f"不在題目場景內：{set(scs) - set(by)}")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, pre = open_clip.create_model_and_transforms(ARCH, pretrained=PRETRAINED); model = model.to(dev).eval()
    tokz = open_clip.get_tokenizer(ARCH)
    tot = [0, 0]
    for i, sc in enumerate(scs):
        res, nodes = run_scene(sc, allsc[sc], by[sc], model, pre, tokz, dev)
        n = sum(len(r["items"]) for r in res); c = sum(x["correct"] for r in res for x in r["items"]); tot[0] += c; tot[1] += n
        print(f"[{i + 1}/{len(scs)}] {sc} 節點 {len(nodes)} 題 {len(res)} 名詞對 {c}/{n}", flush=True)
    print(f"合計 名詞對 {tot[0]}/{tot[1]}")


if __name__ == "__main__":
    main()
