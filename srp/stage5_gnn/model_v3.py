"""model_v3.py — 合併 GNN v3(DESIGN_merge_gnn_v3_20261127.md §2–§4)。新檔(2026-11-27),不改 model.py / model_v2.py。

節點 = 群:PointNet(群表面 voxel 相對座標,3 維)128 維 ⊕ MLP(CLIP 512→128→64)⊕ 2 純量(log voxel 數、直徑)→ 線性 + 正規化 + ReLU → 128。
  依據:SPG §3.3(PointNet 嵌入 + 直徑);CLIP 為零樣本語意(使用者 11-27 選加權平均)。
訊息傳遞:NNConv(edge-conditioned,濾波器由 9 維邊特徵經 MLP 產生)× layers,mean 聚合。依據:SPG §3.4、Hui §3.1、plan Stage 4。
  edge_index 逐邊正反交錯(2k = u→v、2k+1 = v→u),邊特徵以 repeat_interleave(2) 對齊(同 model_v2 修正)。
邊分數:MLP([h_u + h_v, |h_u − h_v|, MLP(邊特徵)]) → logit。對稱(u、v 交換不變;邊特徵本身已對稱化)。形式參考 Hui Eq.(3)。
"""
import torch
import torch.nn as nn
from torch_geometric.nn import NNConv

from model import SetEncoder, mlp, _norm

EDGE_F = 9
CLIP_D = 512


class MergeGNN3(nn.Module):
    def __init__(self, dim=128, layers=2):
        super().__init__()
        self.enc_pts = SetEncoder(3, dout=dim)
        self.enc_clip = mlp([CLIP_D, 128, 64])
        self.fuse = nn.Sequential(nn.Linear(dim + 64 + 2, dim), _norm(dim), nn.ReLU())
        self.convs = nn.ModuleList(); self.bns = nn.ModuleList()
        for _ in range(layers):
            self.convs.append(NNConv(dim, dim, nn=nn.Sequential(nn.Linear(EDGE_F, 64), nn.ReLU(), nn.Linear(64, dim * dim)), aggr="mean"))
            self.bns.append(_norm(dim))
        self.enc_e = mlp([EDGE_F, 64, 64])
        self.head = nn.Sequential(nn.Linear(2 * dim + 64, dim), _norm(dim), nn.ReLU(),
                                  nn.Linear(dim, dim // 2), _norm(dim // 2), nn.ReLU(), nn.Linear(dim // 2, 1))

    def forward(self, d):
        hp = self.enc_pts(d["n_x"], d["n_batch"], d["n_nodes"])
        h = self.fuse(torch.cat([hp, self.enc_clip(d["n_clip"]), d["n_scalar"]], 1))
        ea = d["e_feat"].repeat_interleave(2, 0)
        for cv, bn in zip(self.convs, self.bns):
            h = torch.relu(bn(cv(h, d["edge_index"], ea)))
        hu, hv = h[d["e_src"]], h[d["e_dst"]]
        return self.head(torch.cat([hu + hv, (hu - hv).abs(), self.enc_e(d["e_feat"])], 1)).squeeze(1)
