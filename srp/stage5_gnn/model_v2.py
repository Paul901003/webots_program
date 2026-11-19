"""model_v2.py — 修正 model.py 的邊特徵配對錯位（使用者 2026-11-17 確認；model.py 不改）。
問題（FINDING_edge_feature_pairing_20261117.md）：train.collate 的 edge_index 逐邊正反交錯（第 2k 欄＝邊 k 正向、2k+1＝反向），
  model.EdgeGNN.forward 卻用 ea = cat([e, e])（區塊排列）→ NNConv 每則訊息配到別條邊（批次中甚至別場）的特徵。
修正：ea = e.repeat_interleave(2, 0)，與 edge_index 逐欄對齊。其餘（__init__ 架構、參數名、encoder、head）全部繼承 model.EdgeGNN，
  state_dict 格式相同。驗證（2026-11-17，48 場 × 3 種分批）：單場 vs 批次 logit 最大差 原版 2.59 → 本版 8.6e-6。
"""
import torch

from model import EdgeGNN as _EdgeGNN, N_CAT, NORM, DROPOUT   # noqa: F401  （N_CAT/NORM/DROPOUT 供訓練檔記錄）


class EdgeGNN(_EdgeGNN):
    def forward(self, d):
        e = self.enc_e(d["e_x"], d["e_batch"], d["n_edges"])
        h = self.enc_n(d["n_x"], d["n_batch"], d["n_nodes"])
        ei = d["edge_index"]
        ea = e.repeat_interleave(2, 0)          # ★ 唯一改動：與 collate 的正反交錯 edge_index 對齊
        for cv, bn in zip(self.convs, self.bns):
            h = torch.relu(bn(cv(h, ei, ea)))
        hx, hy = h[d["e_src"]], h[d["e_dst"]]
        z = torch.cat([hx + hy, (hx - hy).abs(), e], dim=1)
        return self.head(z).squeeze(1)
