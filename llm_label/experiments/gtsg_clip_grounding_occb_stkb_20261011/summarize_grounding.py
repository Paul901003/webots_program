#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_grounding.py — 彙總 ground_target.py 的 grounding.json：top-1 正確率（依物體數 n 分組）

只讀，不寫 data。對每個場景每句指令（= 每個 GT 場景圖節點）：
  正確 = grounding.json 的 [cond].correct（cond ∈ llava, gt）。
  同名名詞節點 = 同場景內有其他節點的 GT 名詞（objects_full 去編號）與它相同 → 指令本身無法唯一指定。
報表：每組 n 與全體，三種分母——全部節點 / 扣除同名名詞節點 / 只看同名名詞節點；附隨機基準 1/n。
另列 GEX 節點（skillet_lid/windex_bottle/colored_wood_blocks/dice；srp 方法不處理者）的正確數，僅標註、不從分母扣除。
另列 llava 抽出名詞 ≠ GT 名詞的句數。

用法：llm_label/summarize_grounding.py <scene 前綴 glob，例 'nb*_scene*'> [--root llm_label_gtsg_clipb32_top5]
"""
import argparse
import collections
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}  # = match_eval_v2.GEX


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("--root", default="llm_label_gtsg_clipb32_top5")
    a = ap.parse_args()
    files = sorted((REPO / "data" / "eval" / a.root).glob(f"{a.pattern}/grounding.json"))
    if not files:
        raise FileNotFoundError(f"{a.root}/{a.pattern}/grounding.json 0 筆")
    acc = collections.defaultdict(lambda: collections.defaultdict(lambda: [0, 0]))
    n_scene = collections.Counter()
    noun_mismatch = 0
    gex = {"llava": [0, 0], "gt": [0, 0]}
    for f in files:
        d = json.loads(f.read_text())
        tj = json.loads((f.parent / "targets.json").read_text())
        nouns = {t["node"]: t["gt_noun"] for t in tj["targets"]}
        cnt = collections.Counter(nouns.values())
        n = len(d["node_names"])
        n_scene[n] += 1
        for t in tj["targets"]:
            noun_mismatch += t["target"] != t["gt_noun"]
        for r in d["results"]:
            amb = cnt[nouns[r["node"]]] > 1
            is_gex = r["gt_name"].split("_", 1)[-1] in GEX
            for cond in ("llava", "gt"):
                ok = bool(r[cond]["correct"])
                if is_gex:
                    gex[cond][0] += ok; gex[cond][1] += 1
                for key in ((n, "all"), ("ALL", "all"),
                            (n, "amb" if amb else "unamb"), ("ALL", "amb" if amb else "unamb")):
                    acc[(key[0], cond)][key[1]][0] += ok
                    acc[(key[0], cond)][key[1]][1] += 1
    print(f"場景數 {len(files)}（依 n：{dict(sorted(n_scene.items()))}）；llava 抽出名詞 ≠ GT 名詞：{noun_mismatch} 句")
    print("| n | 條件 | 全部 正確/總數 | 全部 % | 扣同名 正確/總數 | 扣同名 % | 同名 正確/總數 | 同名 % | 隨機 1/n |")
    print("|---|---|---|---|---|---|---|---|---|")
    for n in sorted([k for k in n_scene]) + ["ALL"]:
        for cond in ("llava", "gt"):
            row = acc[(n, cond)]
            cells = []
            for k in ("all", "unamb", "amb"):
                c, t = row[k]
                cells += [f"{c}/{t}", f"{100 * c / t:.1f}" if t else "—"]
            print(f"| {n} | {cond} | " + " | ".join(cells) + f" | {'—' if n == 'ALL' else f'{100 / n:.1f}'} |")
    print("GEX 節點（已含在上表分母內）：" + "；".join(
        f"{c} {k}/{t}" + (f" ({100 * k / t:.1f}%)" if t else "") for c, (k, t) in gex.items()))


if __name__ == "__main__":
    main()
