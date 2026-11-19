#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plot_loss_compare_v1v2.py — 舊（model.py，邊特徵錯位）vs v2（model_v2.py）GNN 訓練／驗證損失曲線（使用者 2026-11-17 要求存檔）。
輸入：loss_curve_lr3e4.csv、loss_curve_lr3e4_v2.csv（5 fold）、loss_curve_lr3e4_full.csv、loss_curve_lr3e4_full_v2.csv（最終權重）。
每格標兩種選 epoch 規則：黑點＝全程驗證最佳（train.py 現行，patience 0）；綠三角＝早停 P=10
  （Goodfellow et al. 2016 §7.8 Algorithm 7.1：驗證損失連續 P 次未創新低即停，取停前最佳）。
輸出：fig_loss_compare_v1v2_log.png（對數縱軸）、fig_loss_compare_v1v2_linear.png（線性縱軸 0–0.3）；已存在則 raise。
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib import font_manager as fm            # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS = (("lr3e4", "lr3e4_full", "舊（錯位）"), ("lr3e4_v2", "lr3e4_full_v2", "v2（修正）"))
OUTS = {"log": HERE / "fig_loss_compare_v1v2_log.png", "linear": HERE / "fig_loss_compare_v1v2_linear.png"}


def pick(v, P):
    best, be, bad = 1e9, 0, 0
    for e, l in v:
        if l < best - 1e-6:
            best, be, bad = l, e, 0
        else:
            bad += 1
            if P and bad >= P:
                return be
    return be


def main():
    for p in OUTS.values():
        if p.exists():
            raise FileExistsError(p)
    fs = [f.fname for f in fm.fontManager.ttflist if any(k in f.name for k in ("Noto Sans CJK", "Noto Sans TC", "WenQuanYi", "Droid Sans Fallback", "AR PL"))]
    if fs:
        plt.rcParams["font.family"] = fm.FontProperties(fname=fs[0]).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    for mode, out in OUTS.items():
        fig, ax = plt.subplots(2, 6, figsize=(26, 8.5), sharey=True)
        for r, (tag, ftag, title) in enumerate(RUNS):
            R = list(csv.DictReader(open(HERE / f"loss_curve_{tag}.csv")))
            for f in range(6):
                rr = [x for x in R if int(x["fold"]) == f] if f < 5 else list(csv.DictReader(open(HERE / f"loss_curve_{ftag}.csv")))
                name = f"{title} fold {f}" if f < 5 else f"{title} 最終權重(全資料)"
                ep = [int(x["epoch"]) for x in rr]; tr = [float(x["train_loss"]) for x in rr]; va = [float(x["val_loss"]) for x in rr]
                a = ax[r, f]
                a.plot(ep, tr, label="訓練損失", color="#1f77b4"); a.plot(ep, va, label="驗證損失", color="#d62728")
                v = list(zip(ep, va)); g = pick(v, 0); p10 = pick(v, 10)
                a.plot(g, dict(v)[g], "ko", ms=7, label=f"全程最佳 ep{g}")
                a.plot(p10, dict(v)[p10], "g^", ms=9, label=f"早停P=10 ep{p10}")
                if mode == "log":
                    a.set_yscale("log")
                else:
                    a.set_ylim(0, 0.3)
                a.set_title(name, fontsize=11); a.set_xlabel("epoch"); a.grid(alpha=.3); a.legend(fontsize=8)
            ax[r, 0].set_ylabel("BCE 損失（對數軸）" if mode == "log" else "BCE 損失（線性軸，0–0.3）")
        fig.suptitle(f"GNN 訓練／驗證損失（{'對數' if mode == 'log' else '線性'}縱軸；驗證＝該次訓練切出的 10% 場景；lr 3e-4 cosine T_max 100）", fontsize=14)
        fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
        print("寫入", out)


if __name__ == "__main__":
    main()
