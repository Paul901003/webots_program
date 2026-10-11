#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""node_clip_feats.py — GT 場景圖節點的 CLIP 語意特徵（前 5 張遮罩裁切）

用途（2026-10-11，arm-ros2-capture 題目：指令目標名詞 ↔ 節點語意特徵比對的節點端）：
  每節點讀 prep_gt_node_views.py 已產的前 5 張裁切（遮罩外灰 128、336×336、無全景），
  各過 open_clip ViT-B-32（openai）影像編碼器 → 各自 L2 正規化（5×512）→ 平均再正規化（1×512）。

輸入：data/eval/llm_label_gtsg_llava_next8b_top5/<scene>/{node_views.json, crops/}
  斷言：節點順序 == gt.json objects_full；每節點恰 5 張已選裁切。
輸出（新 root，<scene> 已存在則 raise）：
  data/eval/llm_label_gtsg_clipb32_top5/<scene>/node_feats.npz
    node_ids (N,)、gt_names (N,)、crop_paths (N,5)、view_feats (N,5,512)、node_feat (N,512)、build_meta(json 字串)

用法：llm_label/node_clip_feats.py nb3_scene0001 occb3_scene0001 stkb3_scene0001
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "srp" / "io"))
from labels import label_dir  # noqa: E402

EVAL = REPO / "data" / "eval"
IN_ROOT = "llm_label_gtsg_llava_next8b_top5"
OUT_ROOT = "llm_label_gtsg_clipb32_top5"
ARCH, PRETRAINED = "ViT-B-32", "openai"      # 同 srp/stage2_instances/mask_clip_cluster.py
K = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scenes", nargs="+")
    a = ap.parse_args()
    for sc in a.scenes:
        if (EVAL / OUT_ROOT / sc).exists():
            raise FileExistsError(f"{EVAL / OUT_ROOT / sc} 已存在，不覆蓋")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, pre = open_clip.create_model_and_transforms(ARCH, pretrained=PRETRAINED)
    model = model.to(dev).eval()
    for sc in a.scenes:
        nv = json.loads((EVAL / IN_ROOT / sc / "node_views.json").read_text())
        objs = json.loads((label_dir(sc) / "scene_graph_gt" / "gt.json").read_text())["objects_full"]
        if [n["gt_name"] for n in nv["nodes"]] != list(objs) or [n["node"] for n in nv["nodes"]] != list(range(len(objs))):
            raise ValueError(f"{sc}: node_views 節點順序與 gt.json objects_full 不符")
        crops, feats = [], []
        for n in nv["nodes"]:
            cs = [v["crop"] for v in n["views"] if v["selected"]]
            if len(cs) != K:
                raise ValueError(f"{sc} node{n['node']}: 已選裁切 {len(cs)} != {K}")
            x = torch.stack([pre(Image.open(EVAL / IN_ROOT / sc / c).convert("RGB")) for c in cs]).to(dev)
            with torch.no_grad():
                f = model.encode_image(x).float()
            feats.append(torch.nn.functional.normalize(f, dim=-1).cpu().numpy())
            crops.append(cs)
        vf = np.stack(feats)                                   # (N,5,512)
        nf = vf.mean(1)
        nf /= np.linalg.norm(nf, axis=1, keepdims=True)
        out = EVAL / OUT_ROOT / sc
        out.mkdir(parents=True)
        meta = dict(script="llm_label/node_clip_feats.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                    clip=f"open_clip {ARCH} {PRETRAINED}", open_clip=open_clip.__version__,
                    input=f"{IN_ROOT}/{sc}/node_views.json (prep_gt_node_views.py, top-{K} by GT mask area)",
                    node_feat="mean of L2-normalized per-crop image feats, re-normalized",
                    node_views_meta=nv["build_meta"])
        np.savez(out / "node_feats.npz", node_ids=np.arange(len(objs)), gt_names=np.array(objs),
                 crop_paths=np.array(crops), view_feats=vf.astype(np.float32), node_feat=nf.astype(np.float32),
                 build_meta=json.dumps(meta, ensure_ascii=False))
        print(f"{sc}: nodes={len(objs)} view_feats={vf.shape} -> {out / 'node_feats.npz'}")


if __name__ == "__main__":
    main()
