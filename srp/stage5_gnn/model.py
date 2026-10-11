#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""model.py — GNN 最小版的網路:PointNet 式編碼器 + PyG NNConv 圖層 + 逐邊 head。

★ 新檔(2026-10-10)。只定義模型,不含訓練邏輯(訓練在 train.py)。

為什麼是這個架構:
  Hui et al., "Learning Superpoint Graph Cut for 3D Instance Segmentation", NeurIPS 2022
  (已讀 PDF 原文)的邊分數網路 = 骨幹取特徵 → 池化到節點 → 圖上傳訊息 → 逐邊 sigmoid + BCE。
  本檔照這個形狀,但有三處**刻意的差異**,各有理由:
  1. 骨幹用 PointNet 式(共享 MLP + max-pool),不是論文的 submanifold sparse convolution ——
     因為環境沒有 spconv/MinkowskiEngine/torchsparse(實測 import 全失敗),而 torch 2.6 + PyG 2.8 有。
     ⚠ 論文沒有「PointNet 骨幹 vs sparse conv 骨幹」的消融,**骨幹差異帶來多少損失無法預估**。
  2. **不用語意類別**。論文的 Algorithm 1 外層是逐類別迴圈,並明寫
     "we remove the edge between two superpoint nodes with different semantics" ——
     那依賴監督式 18/13 類 softmax。本管線 class-agnostic / 零樣本,沒有類別,也不要。
     去掉類別後論文的 graph cut 退化成「對 a<0.5 的邊做 BFS」= 我們現有的 union-find。
  3. **只有逐邊 BCE**,不含論文的 geometry-aware edge loss(L_area + L_feat)。
     ⚠ 那是論文邊側最大的單一增益(消融:只有 L_edge → AP 47.8;加 L_area → 51.7;
       兩者都加 → 52.2)。L_area 需要「每個群屬於哪個 GT 物體」與該物體的中心,
       目前沒有檔案存著(match_eval_v2.scene_stats 算完就丟)。**所以最小版打不過 GBM
       不代表這條路不行,只代表不加幾何損失時不行。**

輸入(來自 build_edge_dataset.py 的快取):
  邊點雲  每點 8 維 = 3 個相對座標(單位 = voxel)+ 5 個類別 one-hot
          類別 0 屬群 x / 1 屬群 y / 2 surface 無標籤 / 3 內部(surface=0)/ 4 surface 屬其他群
          ★ 類別 2+3+4 就是那 73.6%~86.1% 無標籤體積進模型的通道(實測 12 場);
            11/19 個手工特徵一個都沒碰過內部。
  節點點雲 每點 3 維 = 相對該群質心的座標
  圖      節點 = 該場的語意群(3~25,中位 9);邊 = conn3d 候選對(每場 1~27,中位 5~7)

順序不變(x/y 誰先誰後不可影響輸出):
  - 邊 head 吃 [h_x + h_y, |h_x − h_y|, e_xy] → 對 x/y 交換天然對稱
  - 但邊點雲的類別 0/1 不對稱 → 由 train.py 在訓練時隨機交換、推論時取兩向平均
用法:由 train.py import,不單獨執行
"""
import torch
import torch.nn as nn
from torch_geometric.nn import NNConv

N_CAT = 5
EDGE_IN = 3 + N_CAT          # 8
NODE_IN = 3


# ★ 2026-10-11:正規化層與 dropout 改成可選,供 diag_sweep_gnn.py 診斷。
#   預設 'bn' = BatchNorm1d(原行為,既有結果可重現)。
#   'ln' = LayerNorm:逐樣本正規化,不依賴 batch 大小 —— 本模型一個 batch 的邊數在
#   73~127 之間浮動(54% 變異,實測),BatchNorm 的 batch 統計會跟著晃,是驗證 loss
#   劇烈跳動的嫌疑之一。
NORM = "bn"
DROPOUT = 0.0


def _norm(d):
    return nn.BatchNorm1d(d) if NORM == "bn" else nn.LayerNorm(d)


def mlp(dims, final_act=True):
    L = []
    for i in range(len(dims) - 1):
        L.append(nn.Linear(dims[i], dims[i + 1]))
        if final_act or i < len(dims) - 2:
            L += [_norm(dims[i + 1]), nn.ReLU()]
            if DROPOUT > 0:
                L.append(nn.Dropout(DROPOUT))
    return nn.Sequential(*L)


class SetEncoder(nn.Module):
    """PointNet 式:共享 MLP → 依 ptr 做 segment max-pool。吃不等長點集,不補零。"""

    def __init__(self, din, dh=(64, 128), dout=128):
        super().__init__()
        self.f = mlp([din, *dh])
        self.g = mlp([dh[-1], dout], final_act=False)

    def forward(self, x, batch, n_seg):
        # x (P, din);batch (P,) 每點屬於哪個樣本
        h = self.f(x)
        out = torch.full((n_seg, h.shape[1]), float("-inf"), device=h.device, dtype=h.dtype)
        out = out.index_reduce(0, batch, h, "amax", include_self=True)
        out = torch.where(torch.isinf(out), torch.zeros_like(out), out)   # 空樣本(不該發生)
        return self.g(out)


class EdgeGNN(nn.Module):
    def __init__(self, dim=128, layers=2):
        super().__init__()
        self.enc_e = SetEncoder(EDGE_IN, dout=dim)
        self.enc_n = SetEncoder(NODE_IN, dout=dim)
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        # NNConv(edge-conditioned,plan/ Stage 4 指定的層之一):邊特徵經一個 MLP
        # 生成 dim_in×dim_out 的權重矩陣。dim=128 時那個 MLP 的輸出層是 64→16384
        # = 約 105 萬參數/層,是本模型參數量的主要來源。先照論文形狀用 NNConv;
        # 若參數量成為問題,PyG 的 TransformerConv(plan/ 也列了)是較省的替代,屬消融軸。
        for _ in range(layers):
            self.convs.append(NNConv(
                dim, dim,
                nn=nn.Sequential(nn.Linear(dim, 64), nn.ReLU(), nn.Linear(64, dim * dim)),
                aggr="mean"))
            self.bns.append(_norm(dim))
        hd = [nn.Linear(3 * dim, dim), _norm(dim), nn.ReLU()]
        if DROPOUT > 0:
            hd.append(nn.Dropout(DROPOUT))
        hd += [nn.Linear(dim, dim // 2), _norm(dim // 2), nn.ReLU()]
        if DROPOUT > 0:
            hd.append(nn.Dropout(DROPOUT))
        hd.append(nn.Linear(dim // 2, 1))
        self.head = nn.Sequential(*hd)

    def forward(self, d):
        """d: dict,鍵見 train.py 的 collate。回 (E,) 的 logit。"""
        e = self.enc_e(d["e_x"], d["e_batch"], d["n_edges"])          # (E, dim)
        h = self.enc_n(d["n_x"], d["n_batch"], d["n_nodes"])          # (V, dim)
        ei = d["edge_index"]                                          # (2, 2E) 雙向
        ea = torch.cat([e, e], 0)                                     # 雙向共用邊特徵
        for cv, bn in zip(self.convs, self.bns):
            h = torch.relu(bn(cv(h, ei, ea)))
        hx, hy = h[d["e_src"]], h[d["e_dst"]]
        z = torch.cat([hx + hy, (hx - hy).abs(), e], dim=1)           # 對 x/y 交換對稱
        return self.head(z).squeeze(1)
