#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plot_arch.py — 畫 EdgeGNN 架構圖。維度與參數量全部從 model.py 實際建出來的網路讀,不手寫。

★ 新檔(2026-10-12)。唯讀,只輸出圖。
用法: ./srp/stage5_gnn/plot_arch.py [--out PATH]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import model as M                                   # noqa: E402

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

net = M.EdgeGNN(dim=128, layers=2)
P = {n: sum(p.numel() for p in getattr(net, n).parameters())
     for n in ("enc_e", "enc_n", "convs", "bns", "head")}
TOT = sum(p.numel() for p in net.parameters())

C = {"in": "#e8eef7", "enc": "#cfe0f3", "gnn": "#f6d9c0", "head": "#d9ead3", "out": "#f4cccc"}


def box(ax, x, y, w, h, text, c, fs=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012",
                                fc=c, ec="#555", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, linespacing=1.45)


def arrow(ax, p, q, txt="", rad=0.0, fs=8.5):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=13,
                                 lw=1.3, color="#444",
                                 connectionstyle=f"arc3,rad={rad}"))
    if txt:
        ax.text((p[0] + q[0]) / 2, (p[1] + q[1]) / 2 + 0.018, txt, ha="center",
                va="bottom", fontsize=fs, color="#333")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(H / "fig_gnn_arch.png"))
    a = ap.parse_args()
    fig, ax = plt.subplots(figsize=(14.5, 7.6))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

    ax.text(0.5, 0.965, "EdgeGNN —— 合併決策網路", ha="center", fontsize=15, weight="bold")
    ax.text(0.5, 0.925,
            f"輸入:一個場景的語意群(節點)與 3D 相鄰的群對(邊)  |  "
            f"輸出:每條邊一個 logit → sigmoid = 「兩群是同一物體」的機率  |  "
            f"總參數 {TOT/1e6:.2f} M",
            ha="center", fontsize=10, color="#333")

    # ── 輸入 ──
    box(ax, 0.02, 0.70, 0.19, 0.145,
        f"邊點雲  (N, {M.EDGE_IN})\n接觸面 25 mm 內的佔據 voxel\n"
        f"3 座標(減 rim 質心/voxel)\n+ {M.N_CAT} 類 one-hot\nN:中位 968 / p95 2319", C["in"])
    box(ax, 0.02, 0.50, 0.19, 0.115,
        f"節點點雲  (M, {M.NODE_IN})\n該語意群的表面 voxel\n3 座標(減群質心)\nM:50~3468,中位 296",
        C["in"])
    box(ax, 0.02, 0.30, 0.19, 0.115,
        "場景圖\n節點 = 語意群(3~25)\n邊 = conn3d 候選對\n(每場 1~27,中位 5~7)", C["in"])

    # ── 編碼器 ──
    box(ax, 0.26, 0.695, 0.195, 0.155,
        f"SetEncoder(邊)\nMLP {M.EDGE_IN}→64→128\n每層 Linear+BN+ReLU\n"
        f"→ segment max-pool\n→ Linear 128→128\n{P['enc_e']:,} 參數", C["enc"])
    box(ax, 0.26, 0.485, 0.195, 0.145,
        f"SetEncoder(節點)\nMLP {M.NODE_IN}→64→128\n每層 Linear+BN+ReLU\n"
        f"→ segment max-pool\n→ Linear 128→128\n{P['enc_n']:,} 參數", C["enc"])

    # ── NNConv ──
    box(ax, 0.505, 0.44, 0.215, 0.33,
        f"NNConv × 2  (edge-conditioned)\n\n每層:\n"
        f"  nn = Linear(128→64) + ReLU\n       + Linear(64→128×128)\n"
        f"  aggr = \"mean\"\n  後接 BatchNorm + ReLU\n\n"
        f"邊特徵 e_xy 生成 128×128 權重\n→ {P['convs']:,} 參數\n"
        f"= 全網路的 {100*P['convs']/TOT:.1f} %", C["gnn"], fs=9.5)

    # ── head ──
    box(ax, 0.775, 0.50, 0.205, 0.235,
        f"逐邊 head\n\n輸入 (384) =\n[ h'_x + h'_y ,  |h'_x − h'_y| ,  e_xy ]\n"
        f"← 對 x/y 交換天然對稱\n\n384→128→64→1\n(Linear+BN+ReLU ×2,末層 Linear)\n"
        f"{P['head']:,} 參數", C["head"], fs=9.2)
    box(ax, 0.775, 0.345, 0.205, 0.105,
        "logit z  →  σ(z)\n每條邊一個「同物體」機率\n下游:PROB_THR + union-find", C["out"])

    # ── 箭頭 ──
    arrow(ax, (0.21, 0.772), (0.26, 0.772), "每邊一組點")
    arrow(ax, (0.21, 0.557), (0.26, 0.557), "每節點一組點")
    arrow(ax, (0.455, 0.772), (0.612, 0.772), "")
    ax.annotate("", xy=(0.612, 0.772), xytext=(0.612, 0.772))
    ax.plot([0.612, 0.612], [0.772, 0.77], color="#444")
    arrow(ax, (0.612, 0.772), (0.612, 0.772 - 0.002), "")
    arrow(ax, (0.455, 0.557), (0.505, 0.60), "h_g (128)", rad=0.0)
    arrow(ax, (0.21, 0.357), (0.505, 0.49), "edge_index(雙向)", rad=-0.12)
    arrow(ax, (0.72, 0.60), (0.775, 0.60), "h'_x, h'_y")
    arrow(ax, (0.877, 0.50), (0.877, 0.45), "")
    # e_xy 直接旁路到 head
    arrow(ax, (0.4575, 0.85), (0.8775, 0.735), "e_xy (128) 旁路直接進 head", rad=-0.22, fs=9)

    ax.text(0.505, 0.26,
            "損失:逐邊 BCEWithLogitsLoss(reduction='mean'),單位 nats/邊\n"
            "       無 L_area / 無 L_feat / 無語意類別\n"
            "訓練:AdamW lr 3e-4、cosine T_max=100 常數、100 epoch 跑滿後還原驗證 loss 最低的權重\n"
            "       5-fold GroupKFold(groups=scene);推論時 x/y 兩個方向各一次取平均",
            ha="center", va="top", fontsize=9.6, linespacing=1.6,
            bbox=dict(boxstyle="round,pad=0.5", fc="#fafafa", ec="#bbb"))

    fig.tight_layout()
    fig.savefig(a.out, dpi=160, bbox_inches="tight")
    print(f"[存檔] {a.out}")
    print("參數:", {k: f"{v:,}" for k, v in P.items()}, f"總 {TOT:,}")


if __name__ == "__main__":
    main()
