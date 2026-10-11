#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""ground_target.py — 指令目標名詞的 CLIP 文字特徵 ↔ 節點 CLIP 影像特徵，cosine 取最高者為目標節點

用途（2026-10-11，arm-ros2-capture 題目：目標物比對）：
  每句指令在「自己場景」的全部節點中比對；兩個條件：
    llava : 名詞 = extract_target_noun.py 由 LLaVA 抽出的 target
    gt    : 名詞 = GT 名詞直給（對照組，跳過 LLaVA，用來分離「抽錯」與「比對錯」）
  文字特徵：open_clip ViT-B-32 openai，模板 `a photo of a {noun}`（CLIP 論文標準模板），L2 正規化。
  節點特徵：node_feats.npz 的 node_feat（前 5 張裁切影像特徵平均再正規化）。
  正確 = argmax 節點 == 該指令對應的節點。top-1 正確率分母 = 該條件下全部指令數（抽取失敗算錯）。

輸入：data/eval/llm_label_gtsg_clipb32_top5/<scene>/{node_feats.npz, targets.json}
輸出：同目錄 grounding.json（已存在則 raise）——每句兩條件的各節點分數、預測、對錯；build_meta。

用法：llm_label/ground_target.py nb3_scene0001 occb3_scene0001 stkb3_scene0001
"""
import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import open_clip
import torch

REPO = Path(__file__).resolve().parents[1]
ROOT = REPO / "data" / "eval" / "llm_label_gtsg_clipb32_top5"
ARCH, PRETRAINED = "ViT-B-32", "openai"
TEXT_TMPL = "a photo of a {}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    for sc in a.scenes:
        if (ROOT / sc / "grounding.json").exists():
            raise FileExistsError(f"{ROOT / sc / 'grounding.json'} 已存在，不覆蓋")
    model, _, _ = open_clip.create_model_and_transforms(ARCH, pretrained=PRETRAINED)
    model = model.eval()
    tokz = open_clip.get_tokenizer(ARCH)

    def text_feat(noun):
        with torch.no_grad():
            f = model.encode_text(tokz([TEXT_TMPL.format(noun)])).float()
        return torch.nn.functional.normalize(f, dim=-1)[0].numpy()

    tot = {"llava": [0, 0], "gt": [0, 0]}
    for sc in a.scenes:
        z = np.load(ROOT / sc / "node_feats.npz")
        meta_nf = json.loads(str(z["build_meta"]))
        if meta_nf["clip"] != f"open_clip {ARCH} {PRETRAINED}":
            raise ValueError(f"{sc}: 節點特徵 CLIP {meta_nf['clip']} 與文字端不同")
        nf, ids, names = z["node_feat"], z["node_ids"].tolist(), z["gt_names"].tolist()
        tj = json.loads((ROOT / sc / "targets.json").read_text())
        if [t["node"] for t in tj["targets"]] != ids:
            raise ValueError(f"{sc}: targets 節點與 node_feats 不符")
        recs = []
        for t in tj["targets"]:
            r = dict(node=t["node"], gt_name=t["gt_name"], instruction=t["instruction"])
            for cond, noun in (("llava", t["target"]), ("gt", t["gt_noun"])):
                if noun is None:
                    r[cond] = dict(noun=None, scores=None, pred=None, correct=False)
                else:
                    s = nf @ text_feat(noun)
                    p = ids[int(np.argmax(s))]
                    r[cond] = dict(noun=noun, scores=[round(float(x), 4) for x in s], pred=p, correct=p == t["node"])
                tot[cond][0] += r[cond]["correct"]; tot[cond][1] += 1
            recs.append(r)
            print(f"{sc} node{t['node']} {t['gt_name']}: "
                  + "  ".join(f"{c}:{r[c]['noun']!r} scores={r[c]['scores']} pred={r[c]['pred']} ok={r[c]['correct']}"
                              for c in ("llava", "gt")), flush=True)
        res = dict(scene=sc, node_names=names, results=recs, build_meta=dict(
            script="llm_label/ground_target.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
            clip=f"open_clip {ARCH} {PRETRAINED}", text_template=TEXT_TMPL, similarity="cosine (both L2-normalized)",
            candidates="同場景全部 GT 場景圖節點", node_feats_meta=meta_nf, targets_meta=tj["build_meta"]))
        (ROOT / sc / "grounding.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    for c, (k, n) in tot.items():
        print(f"top-1 [{c}] {k}/{n}")


if __name__ == "__main__":
    main()
