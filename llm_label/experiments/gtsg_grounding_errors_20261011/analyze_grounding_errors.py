#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""analyze_grounding_errors.py — 目標比對（ground_target.py）錯誤的描述統計：每類正確率、混淆對、錯誤分數差

只讀 data/eval/llm_label_gtsg_clipb32_top5/<scene>/{grounding.json, targets.json}，不寫 data。
條件固定用 gt（GT 名詞直給；nb/occb/stkb 中 llava 條件每句預測與 gt 相同，已驗證）。

定義（每句指令 = 一個目標節點）：
  目標類別 = 目標節點的 GT 完整名；預測類別 = 預測節點的 GT 完整名。
  同名名詞節點 = 同場景另有節點 GT 名詞（objects_full 去編號）相同 → 指令無法唯一指定 → 排除於 (a)(b)(c)，另列。
  (a) 每類：n_target = 以該類為目標的指令數（分母），n_correct，acc = n_correct / n_target。
  (b) 混淆對 (目標類 t → 預測類 p)：n_err = 錯成 p 的句數；n_cooccur = 以 t 為目標且同場有 p 節點的句數；
      rate = n_err / n_cooccur。
  (c) 錯誤句 margin = cos(預測節點) − cos(目標節點)（> 0）。只描述分佈。

輸出（--out 目錄）：per_class.csv、confusion_pairs.csv、margin.csv；終端印摘要。
用法：llm_label/analyze_grounding_errors.py --out llm_label/experiments/gtsg_grounding_errors_20261011
"""
import argparse
import collections
import csv
import json
import re
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data" / "eval" / "llm_label_gtsg_clipb32_top5"
GROUPS = ("nb", "occb", "stkb")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = REPO / a.out
    out.mkdir(parents=True, exist_ok=True)

    cls = collections.defaultdict(lambda: [0, 0])          # (grp, class) -> [n_target, n_correct]
    err = collections.Counter()                             # (grp, t, p)
    cooc = collections.Counter()                            # (grp, t, p)
    margins = []                                            # (grp, scene, t, p, margin)
    amb = collections.defaultdict(lambda: [0, 0])           # grp -> [n, correct]
    n_scene = collections.Counter()
    for f in sorted(ROOT.glob("*/grounding.json")):
        sc = f.parent.name
        g = re.match(r"([a-z]+)\d+_scene", sc).group(1)
        if g not in GROUPS:
            raise ValueError(f"非預期場景組 {sc}")
        n_scene[g] += 1
        d = json.loads(f.read_text())
        tj = json.loads((f.parent / "targets.json").read_text())
        names = d["node_names"]
        nouns = {t["node"]: t["gt_noun"] for t in tj["targets"]}
        cnt = collections.Counter(nouns.values())
        for r in d["results"]:
            G = r["gt"]
            t, p = names[r["node"]], names[G["pred"]]
            for gg in (g, "ALL"):
                if cnt[nouns[r["node"]]] > 1:
                    amb[gg][0] += 1; amb[gg][1] += G["correct"]
                    continue
                cls[(gg, t)][0] += 1; cls[(gg, t)][1] += G["correct"]
                for i, other in enumerate(names):
                    if i != r["node"]:
                        cooc[(gg, t, other)] += 1
                if not G["correct"]:
                    err[(gg, t, p)] += 1
                    if gg == g:
                        margins.append((g, sc, t, p, G["scores"][G["pred"]] - G["scores"][r["node"]]))

    tot = {g: sum(v[0] for (gg, _), v in cls.items() if gg == g) for g in GROUPS + ("ALL",)}
    print("場景數", dict(n_scene), "；扣同名後指令數", tot, "；同名(排除)", {k: tuple(v) for k, v in amb.items()})

    classes = sorted({c for (_, c) in cls})
    with open(out / "per_class.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["class"] + [f"{g}_{k}" for g in GROUPS + ("ALL",) for k in ("n_target", "n_correct", "acc")])
        for c in classes:
            row = [c]
            for g in GROUPS + ("ALL",):
                n, k = cls.get((g, c), [0, 0])
                row += [n, k, f"{k / n:.4f}" if n else ""]
            w.writerow(row)
    with open(out / "confusion_pairs.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "target", "pred", "n_err", "n_cooccur", "rate"])
        for (g, t, p), n in sorted(err.items(), key=lambda x: (x[0][0] != "ALL", -x[1])):
            w.writerow([g, t, p, n, cooc[(g, t, p)], f"{n / cooc[(g, t, p)]:.4f}"])
    with open(out / "margin.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "scene", "target", "pred", "margin"])
        w.writerows(margins)

    m = np.array([x[4] for x in margins])
    print("錯誤句數", len(m), "margin 分位數 p10/p25/p50/p75/p90/max:",
          np.round(np.percentile(m, [10, 25, 50, 75, 90, 100]), 4).tolist())
    for g in GROUPS:
        mg = np.array([x[4] for x in margins if x[0] == g])
        print(f"  {g}: n={len(mg)} median={np.median(mg):.4f}  <0.01: {(mg < 0.01).mean():.3f}  <0.02: {(mg < 0.02).mean():.3f}")


if __name__ == "__main__":
    main()
