#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""height_vs_nosep.py — 檢驗「矮物體因低仰角視角少而分不開」的假設。

★ 新檔,不動任何既有腳本。純讀已存結果,不重算任何東西。

假設(使用者 2026-09-30 提出):A-3 的 12 視角中只有 4 個是 el30(最低仰角),
  矮物體缺乏側面影像 → 語意/幾何上分不出來 → 堆疊對沒分開。
  本檔比較【沒分開】與【有分開】兩群 on 對的物體高度分佈。
  ⚠ 只是相關性分析,不能證明因果。

輸入
  match_eval_v2_<root>_perscene.csv           逐場景 n_pair / n_nosep / miss(漏掉的物體完整名)
  data/labels/.../relations.json              relations[type=="on"] 的 x(上物) y(下物),完整名
  controllers/ycb_supervisor/ycb_geometries.json   每物體 size.z = 物體【自身】高度
判定
  一個 on 對「沒分開」= 上物或下物出現在該場的 miss 清單裡(與 match_eval_v2 同定義)
⚠ size.z 是物體自身高度,不是場景中的離地高度;物體若旋轉(躺倒)實際高度會不同,
  relations.json 未存旋轉,本檔不處理。
用法: ./height_vs_nosep.py [--root srp_hull_divB_t50_reNNfpSd_am1_stkb]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "srp" / "io"))
from labels import label_dir            # noqa: E402

HERE = Path(__file__).resolve().parent
GEO = json.loads((REPO / "controllers" / "ycb_supervisor" / "ycb_geometries.json").read_text())


def hz(name):
    g = GEO.get(name)
    return None if g is None else g["size"]["z"] * 100.0        # cm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="srp_hull_divB_t50_reNNfpSd_am1_stkb")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(HERE / f"match_eval_v2_{a.root}_perscene.csv")))
    pairs = []
    for r in rows:
        miss = set(x for x in r["miss"].split("|") if x)
        rel = json.loads((label_dir(r["scene"]) / "relations.json").read_text())
        for q in rel.get("relations", []):
            if q.get("type") != "on":
                continue
            u, l = q["x"], q["y"]
            hu, hl = hz(u), hz(l)
            if hu is None or hl is None:
                raise ValueError(f"{r['scene']}: ycb_geometries 缺 {u if hu is None else l}")  # fail loud
            pairs.append(dict(scene=r["scene"], u=u, l=l, hu=hu, hl=hl, hs=hu + hl,
                              nosep=(u in miss or l in miss)))
    P = [p for p in pairs if p["nosep"]]; Q = [p for p in pairs if not p["nosep"]]
    print(f"root={a.root}")
    print(f"GT on 對 = {len(pairs)};沒分開 {len(P)} ({len(P)/len(pairs):.1%});有分開 {len(Q)}\n")

    def stat(key, lab):
        x = np.array([p[key] for p in P]); y = np.array([p[key] for p in Q])
        print(f"### {lab}(cm)")
        print("| 群 | n | 平均 | p10 | p25 | 中位 | p75 | p90 |")
        print("|---|---|---|---|---|---|---|---|")
        for nm, v in (("沒分開", x), ("有分開", y)):
            q = np.percentile(v, [10, 25, 50, 75, 90])
            print(f"| {nm} | {len(v)} | {v.mean():.1f} | {q[0]:.1f} | {q[1]:.1f} | {q[2]:.1f} | {q[3]:.1f} | {q[4]:.1f} |")
        print()

    stat("hu", "上物高度"); stat("hl", "下物高度"); stat("hs", "整疊高度(上+下)")

    for key, lab, edges in (("hl", "下物高度", [0, 3, 5, 8, 12, 18, 99]),
                            ("hu", "上物高度", [0, 3, 5, 8, 12, 18, 99]),
                            ("hs", "整疊高度", [0, 8, 12, 16, 22, 30, 99])):
        print(f"### 依{lab}分箱的沒分開率")
        print(f"| {lab}(cm) | on對 | 沒分開 | 沒分開率 |")
        print("|---|---|---|---|")
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = [p for p in pairs if lo <= p[key] < hi]
            if not sel:
                continue
            ns = sum(1 for p in sel if p["nosep"])
            print(f"| {lo}–{hi if hi < 99 else '∞'} | {len(sel)} | {ns} | {ns/len(sel)*100:.1f}% |")
        print()

    print("### 沒分開率最高的下物(on 對 ≥ 20 的物體)")
    from collections import defaultdict
    d = defaultdict(lambda: [0, 0])
    for p in pairs:
        d[p["l"]][0] += 1; d[p["l"]][1] += p["nosep"]
    out = [(v[1] / v[0], v[0], v[1], k) for k, v in d.items() if v[0] >= 20]
    print("| 下物 | 高度cm | on對 | 沒分開 | 沒分開率 |")
    print("|---|---|---|---|---|")
    for rate, n, ns, k in sorted(out, reverse=True)[:12]:
        print(f"| {k} | {hz(k):.1f} | {n} | {ns} | {rate*100:.1f}% |")


if __name__ == "__main__":
    main()
