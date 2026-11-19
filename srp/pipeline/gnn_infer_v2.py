"""gnn_infer_v2.py — gnn_infer.py 的新模型版（使用者 2026-11-18「先改新模型」）。
★ 新檔；gnn_infer.py 不動。唯一差別：load_net 改用 srp/stage5_gnn/model_v2.EdgeGNN（修正 edge_index／邊特徵配對 bug，
  見 srp/stage5_gnn/FINDING_edge_feature_pairing_20261117.md），並斷言 checkpoint 的 model 欄位＝"model_v2.EdgeGNN"。
candidate_edges、scene_sample、predict（兩向平均，swap 與 train_cv4.swap 相同）直接沿用 gnn_infer。
環境變數要求同 gnn_infer（import 前設 HULL_ROOT_NAME、BASE_ROOT、MV2_ROOT、CAPTURES_ROOT）。
"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gnn_infer import candidate_edges, scene_sample, predict, TR, REPO   # noqa: E402,F401
from model_v2 import EdgeGNN                                              # noqa: E402


def load_net(ckpt):
    ck = torch.load(ckpt, map_location=TR.DEV)
    if ck.get("model") != "model_v2.EdgeGNN":
        raise ValueError(f"{ckpt}: model 欄位 {ck.get('model')!r}，不是 model_v2.EdgeGNN")
    net = EdgeGNN(dim=ck["dim"], layers=ck["layers"]).to(TR.DEV)
    net.load_state_dict(ck["state_dict"]); net.eval()
    return net, {k: v for k, v in ck.items() if k != "state_dict"}
