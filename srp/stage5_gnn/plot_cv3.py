#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plot_cv3.py — train_cv3.py 各組的訓練／驗證損失與學習率曲線（使用者 2026-11-18 要求）。
輸入：loss_curve_v2cv3_<組>.csv（5 fold）、loss_curve_v2cv3_<組>_full.csv（最終權重）、train_meta_v2cv3_<組>[_full].json（選到的 epoch）。
每列一組、每格一次訓練（fold 0–4＋最終權重）；左軸線性損失（0–0.3），右軸學習率（對數）。
標記：黑點＝全程最佳、綠三角＝早停 P=10（取自 train_meta，不重算）。
輸出：fig_cv3_<組串>.png（已存在 raise）。用法：./plot_cv3.py A B；不給參數＝自動找已跑完（5-fold 與最終權重的 meta 都在）的組，有幾組畫幾組。
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib import font_manager as fm            # noqa: E402

HERE = Path(__file__).resolve().parent
DESC = {"A": "A cosine lr3e-4", "B": "B plateau(N=5) lr3e-4", "C": "C cosine lr1e-4＋裁剪1.0", "D": "D cosine lr3e-4＋裁剪1.0"}


def available():
    return [g for g in DESC if (HERE / f"train_meta_v2cv3_{g}.json").exists() and (HERE / f"train_meta_v2cv3_{g}_full.json").exists()]


def main():
    groups = sys.argv[1:] or available()
    if not groups:
        raise SystemExit("沒有已跑完的組")
    out = HERE / f"fig_cv3_{''.join(groups)}.png"
    if out.exists():
        raise FileExistsError(out)
    fs = [f.fname for f in fm.fontManager.ttflist if any(k in f.name for k in ("Noto Sans CJK", "Noto Sans TC", "WenQuanYi", "Droid Sans Fallback", "AR PL"))]
    if fs:
        plt.rcParams["font.family"] = fm.FontProperties(fname=fs[0]).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(len(groups), 6, figsize=(26, 4.3 * len(groups)), sharey=True, squeeze=False)
    for r, g in enumerate(groups):
        R = list(csv.DictReader(open(HERE / f"loss_curve_v2cv3_{g}.csv"))) + list(csv.DictReader(open(HERE / f"loss_curve_v2cv3_{g}_full.csv")))
        runs = json.loads((HERE / f"train_meta_v2cv3_{g}.json").read_text())["runs"] + json.loads((HERE / f"train_meta_v2cv3_{g}_full.json").read_text())["runs"]
        for c, fold in enumerate(["0", "1", "2", "3", "4", "full"]):
            rr = [x for x in R if x["fold"] == fold]
            run = [x for x in runs if str(x["fold"]) == fold][0]
            ep = [int(x["epoch"]) for x in rr]; tr = [float(x["train_loss"]) for x in rr]; va = [float(x["val_loss"]) for x in rr]
            lr = [float(x["lr"]) for x in rr]; vd = dict(zip(ep, va))
            a = ax[r, c]
            a.plot(ep, tr, color="#1f77b4", label="訓練損失"); a.plot(ep, va, color="#d62728", label="驗證損失")
            b, e = run["best"]["epoch"], run["es"]["epoch"]
            a.plot(b, vd[b], "ko", ms=7, label=f"全程最佳 ep{b}"); a.plot(e, vd[e], "g^", ms=9, label=f"早停P=10 ep{e}")
            a.set_ylim(0, 0.3); a.grid(alpha=.3); a.set_xlabel("epoch")
            a.set_title(f"{DESC[g]}  {'fold ' + fold if fold != 'full' else '最終權重(全資料)'}", fontsize=10)
            a2 = a.twinx(); a2.plot(ep, lr, color="#7f7f7f", ls=":", lw=1.5, label="學習率"); a2.set_yscale("log"); a2.set_ylim(1e-8, 1e-3)
            if c == 5:
                a2.set_ylabel("學習率（對數，灰點線）")
            else:
                a2.set_yticklabels([])
            h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
            a.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
        ax[r, 0].set_ylabel("BCE 損失（線性，0–0.3）")
    fig.suptitle("v2 模型 4667 場：訓練／驗證損失與學習率（驗證＝各次訓練切出的 10% 場景）", fontsize=13)
    fig.tight_layout(); fig.savefig(out, dpi=110); print("寫入", out)


if __name__ == "__main__":
    main()
