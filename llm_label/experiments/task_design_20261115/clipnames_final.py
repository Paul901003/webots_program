#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""clipnames_final.py — P-P 用的最終名稱對齊（使用者 2026-11-19 定案）。★ 新檔。
定案：
  影像端＝clipnames_c4 已存的 node_feats.npz（每節點：SAM 遮罩聯集塗灰裁切、遮罩面積前 5 視角、CLIP ViT-B-32 openai 平均再正規化）；
  文字端＝名詞原文（ConceptGraphs 檢索：查詢原文直接編碼，不加模板）；名詞＝每題帶名稱節點（B、描述錨點、name 型 A）的 gt_noun；
  指派＝每名詞取最高 cosine 節點；同題多名詞撞同節點 → 分數最高者保留，其餘取「未被本題其他名詞佔用」的最高分節點，重複到無衝突
  （使用者 2026-11-19 定；無文獻依據，報告須註明）。
  ⚠ 名詞清單目前取自題目紀錄（非由指令文字抽取）。
判對（只供評估，不給規劃）：節點＝該 GT 物體 obj(k) 代表群。
輸出：data/eval/llm_label_clipnames_final/<scene>/names.json（每題：noun → node id、分數、是否撞、判對）＋本目錄 RESULT_clipnames_final.md（已存在 raise）。
"""
import datetime
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import open_clip
import torch

HERE = Path(__file__).resolve().parent
EVAL = HERE.parents[2] / "data" / "eval"
SRC = EVAL / "llm_label_clipnames_c4"
OUT_ROOT = EVAL / "llm_label_clipnames_final"
RES = HERE / "RESULT_clipnames_final.md"


def resolve(picks, sims):
    """逐字同 cg_select.resolve：撞同節點 → 相似度最高者保留，其餘取未佔用的最高相似度節點。"""
    picks = list(picks); log = []
    for _ in range(100):
        occ = {}
        for i, p in enumerate(picks):
            if p is not None:
                occ.setdefault(p, []).append(i)
        clash = {p: ix for p, ix in occ.items() if len(ix) > 1}
        if not clash:
            return picks, log
        p, ix = sorted(clash.items())[0]
        keep = max(ix, key=lambda i: sims[i][p])
        for i in ix:
            if i == keep:
                continue
            taken = {q for j, q in enumerate(picks) if j != i and q is not None}
            cand = [n for n in sorted(range(len(sims[i])), key=lambda n: -sims[i][n]) if n not in taken]
            new = cand[0] if cand else None
            log.append(dict(noun_index=i, from_node=p, to_node=new, kept_by=keep)); picks[i] = new
    raise RuntimeError("衝突處理未收斂")


def main():
    if RES.exists():
        raise FileExistsError(RES)
    tasks = json.loads((EVAL / "llm_label_tasks_formal_k20_v3" / "tasks.json").read_text())["tasks"]
    scs = sorted({t["scene"] for t in tasks})
    for sc in scs:
        if (OUT_ROOT / sc / "names.json").exists():
            raise FileExistsError(OUT_ROOT / sc / "names.json")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai"); model = model.to(dev).eval()
    tok = open_clip.get_tokenizer("ViT-B-32")
    R, n_clash = [], 0
    for sc in scs:
        g = json.loads((SRC / sc / "grounding.json").read_text()); NF = np.load(SRC / sc / "node_feats.npz")["node_feat"]
        out = []
        for t in g["tasks"]:
            with torch.no_grad():
                T = torch.nn.functional.normalize(model.encode_text(tok([x["noun"] for x in t["items"]]).to(dev)).float(), dim=-1).cpu().numpy()
            S = T @ NF.T
            final, log = resolve([int(s.argmax()) for s in S], S.tolist())
            n_clash += bool(log)
            items = []
            for x, s, p in zip(t["items"], S, final):
                nd = g["nodes"][p] if p is not None else None
                ok = bool(nd is not None and nd["obj"] == x["gt_name"] and nd["role"] == "rep")
                items.append(dict(noun=x["noun"], gt_index=x["gt_index"], gt_name=x["gt_name"], gt_found=x["gt_found"], node=p,
                                  node_obj=None if nd is None else nd["obj"], node_role=None if nd is None else nd["role"],
                                  scores=[round(float(v), 4) for v in s], correct=ok))
                R.append(dict(key=t["key"], group=t["cell"].split("|")[0], type=t["type"], correct=ok))
            out.append(dict(key=t["key"], cell=t["cell"], rank=t["rank"], type=t["type"], instruction=t["instruction"], items=items, clash_log=log))
        (OUT_ROOT / sc).mkdir(parents=True, exist_ok=True)
        (OUT_ROOT / sc / "names.json").write_text(json.dumps(dict(scene=sc, tasks=out, build_meta=dict(
            script="llm_label/experiments/task_design_20261115/clipnames_final.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            node_feats=str((SRC / sc / "node_feats.npz").relative_to(EVAL)), clip="open_clip ViT-B-32 openai", text="名詞原文（CG 檢索做法）",
            assign="最高分；撞同節點→最高分者保留、其餘取未佔用最高分（使用者定，無文獻依據）", nouns_from="題目紀錄 named_nodes（非指令抽取）")),
            indent=1, ensure_ascii=False))

    def row(rs):
        by = defaultdict(list)
        for r in rs:
            by[r["key"]].append(r["correct"])
        c = sum(r["correct"] for r in rs)
        return f"| {len(by)} | {len(rs)} | {c} | {c / len(rs):.1%} | {sum(all(v) for v in by.values())} |"
    L = ["# CLIP 名稱對齊：最終版（P-P 用）", "", "腳本：`clipnames_final.py`；輸出 `data/eval/llm_label_clipnames_final/<scene>/names.json`。",
         "影像特徵＝clipnames_c4（遮罩塗灰、前 5 視角平均）；文字＝名詞原文（ConceptGraphs 檢索做法）；撞同節點規則＝使用者自訂（無文獻依據）。",
         "⚠ 名詞清單取自題目紀錄，非由指令文字抽取。判對＝obj(k) 代表群。", "",
         "| 範圍 | 題數 | 名詞數 | 名詞對 | 正確率 | 整題全對 |", "|---|---|---|---|---|---|", "| 全部 " + row(R)]
    for gname in ("nb", "occb", "stkb"):
        L.append(f"| {gname} " + row([r for r in R if r["group"] == gname]))
    for ty in ("name", "support", "direction", "conj", "neg"):
        L.append(f"| {ty} " + row([r for r in R if r["type"] == ty]))
    L += ["", f"有撞同節點而重新指派的題數：{n_clash}。"]
    RES.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
