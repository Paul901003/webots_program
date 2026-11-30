"""model_v4.py — 合併 GNN v4 = v3 拿掉節點的 CLIP 向量(2026-11-27,使用者:「只保留 1 才能確保零樣本」)。新檔;model_v3.py 不改。

與 model_v3.MergeGNN3 唯一差別:節點 = PointNet(群表面 voxel 相對座標)128 維 ⊕ 2 純量 → 線性 + 正規化 + ReLU → 128;
不使用 n_clip。語意只經由邊特徵第 9 維(兩群 CLIP cosine)進入網路——只比相似度、看不到 CLIP 向量本身
(依據:OpenScene / UnScene3D / OpenMask3D 皆不把高維 2D 特徵當 3D 網路輸入,只用於相似度/分群/蒸餾目標;
 RESEARCH_clip_feature_3d_grouping_20261125.md)。其餘(NNConv × layers、mean 聚合、對稱邊分數頭)同 v3。
"""
import torch
import torch.nn as nn
from torch_geometric.nn import NNConv

from model import SetEncoder, mlp, _norm

EDGE_F = 9


class MergeGNN4(nn.Module):
    def __init__(self, dim=128, layers=2):
        super().__init__()
        self.enc_pts = SetEncoder(3, dout=dim)
        self.fuse = nn.Sequential(nn.Linear(dim + 2, dim), _norm(dim), nn.ReLU())
        self.convs = nn.ModuleList(); self.bns = nn.ModuleList()
        for _ in range(layers):
            self.convs.append(NNConv(dim, dim, nn=nn.Sequential(nn.Linear(EDGE_F, 64), nn.ReLU(), nn.Linear(64, dim * dim)), aggr="mean"))
            self.bns.append(_norm(dim))
        self.enc_e = mlp([EDGE_F, 64, 64])
        import model as _M
        self.mp_drop = nn.Dropout(getattr(_M, "DROPOUT_MP", 0.0)) if getattr(_M, "DROPOUT_MP", 0.0) > 0 else None   # 2026-11-30 opt-in,預設無
        import model as _M                     # 2026-11-30 opt-in:model.DROPOUT > 0 時輸出頭兩個隱藏層後加 dropout;預設 0 = 原結構
        _dp = [nn.Dropout(_M.DROPOUT)] if _M.DROPOUT > 0 else []
        self.head = nn.Sequential(nn.Linear(2 * dim + 64, dim), _norm(dim), nn.ReLU(), *_dp,
                                  nn.Linear(dim, dim // 2), _norm(dim // 2), nn.ReLU(), *_dp, nn.Linear(dim // 2, 1))

    def forward(self, d):
        hp = self.enc_pts(d["n_x"], d["n_batch"], d["n_nodes"])
        h = self.fuse(torch.cat([hp, d["n_scalar"]], 1))
        ea = d["e_feat"].repeat_interleave(2, 0)
        for cv, bn in zip(self.convs, self.bns):
            h = torch.relu(bn(cv(h, d["edge_index"], ea)))
            if self.mp_drop is not None: h = self.mp_drop(h)          # 2026-11-30 opt-in:訊息傳遞層後 dropout(model.DROPOUT_MP)
        hu, hv = h[d["e_src"]], h[d["e_dst"]]
        return self.head(torch.cat([hu + hv, (hu - hv).abs(), self.enc_e(d["e_feat"])], 1)).squeeze(1)
