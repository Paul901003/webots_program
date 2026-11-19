#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plot_cv4b.py — 由 plot_cv4.py 複製；只換組與輸出檔名：B_lr1e4／pbn(1e-3)／pbn_lr1e4 三組（使用者 2026-11-18 要損失圖）。畫法完全相同。
以下為原檔說明（組清單以本檔 G 為準）：
plot_cv4.py — 訓練方法比較（run_methods_queue.py 第 1–3 項）的損失與學習率曲線（使用者 2026-11-18 同意）。
組（全部 lr 1e-3、plateau N=5、早停 P=10；5 fold，無最終權重）：
  v2cv3_B_lr1e3＝BCE、無 precise BN（train_cv3，跑滿 100 epoch）
  v2cv4_pbn＝BCE＋precise BN；v2cv4_abce＝α 加權 BCE＋precise BN；v2cv4_focal＝focal(γ2,α_neg0.25)＋precise BN
  （各組都跑滿 100 epoch；早停只決定存哪個權重）
輸入：loss_curve_<tag>.csv、train_meta_<tag>.json（選點取自 meta，不重算）。
圖 1 fig_cv4_curves.png：每列一組、每格一 fold；訓練損失（藍）、驗證損失＝該組自己的損失（紅）、
  驗證 BCE（紅虛線，只有 train_cv4 組有；BCE 組兩條重疊）、學習率（灰點線，右軸對數）；綠三角＝早停選點。
  ⚠ 各組損失定義不同，紅實線刻度不可跨組比；跨組比請看圖 2。
圖 2 fig_cv4_valbce.png：每格一 fold，四組的驗證 BCE 疊在一起（同一定義，可跨組比）。
輸出已存在 raise。
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib import font_manager as fm            # noqa: E402

HERE = Path(__file__).resolve().parent
G = [("v2cv3_B_lr1e4", "lr1e-4 BCE 無 precise BN"), ("v2cv4_pbn", "lr1e-3 BCE＋precise BN"), ("v2cv4_pbn_lr1e4", "lr1e-4 BCE＋precise BN")]
COL = ["#7f7f7f", "#1f77b4", "#ff7f0e", "#2ca02c"]


def load(tag):
    R = list(csv.DictReader(open(HERE / f"loss_curve_{tag}.csv")))
    runs = {str(r["fold"]): r for r in json.loads((HERE / f"train_meta_{tag}.json").read_text())["runs"]}
    out = {}
    for f in "01234":
        rr = [x for x in R if x["fold"] == f]
        assert rr and f in runs, (tag, f)
        out[f] = dict(ep=[int(x["epoch"]) for x in rr], tr=[float(x["train_loss"]) for x in rr], va=[float(x["val_loss"]) for x in rr],
                      vb=[float(x.get("val_bce") or x["val_loss"]) for x in rr], lr=[float(x["lr"]) for x in rr], es=runs[f]["es"]["epoch"])
    return out


def main():
    o1, o2 = HERE / "fig_cv4b_curves.png", HERE / "fig_cv4b_valbce.png"
    for o in (o1, o2):
        if o.exists():
            raise FileExistsError(o)
    fs = [f.fname for f in fm.fontManager.ttflist if any(k in f.name for k in ("Noto Sans CJK", "Noto Sans TC", "WenQuanYi", "Droid Sans Fallback", "AR PL"))]
    if fs:
        plt.rcParams["font.family"] = fm.FontProperties(fname=fs[0]).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    D = {t: load(t) for t, _ in G}
    fig, ax = plt.subplots(len(G), 5, figsize=(24, 4.2 * len(G)), sharey=True, squeeze=False)
    for r, (t, desc) in enumerate(G):
        for c, f in enumerate("01234"):
            d = D[t][f]; a = ax[r, c]; vd = dict(zip(d["ep"], d["va"]))
            a.plot(d["ep"], d["tr"], color="#1f77b4", label="訓練損失")
            a.plot(d["ep"], d["va"], color="#d62728", label="驗證損失（本組損失）")
            if t.startswith("v2cv4"):
                a.plot(d["ep"], d["vb"], color="#d62728", ls="--", lw=1, label="驗證 BCE")
            a.plot(d["es"], vd[d["es"]], "g^", ms=9, label=f"早停 P=10 ep{d['es']}")
            a.set_ylim(0, 0.3); a.set_xlim(0, 101); a.grid(alpha=.3); a.set_xlabel("epoch"); a.set_title(f"{desc}  fold {f}", fontsize=10)
            a2 = a.twinx(); a2.plot(d["ep"], d["lr"], color="#7f7f7f", ls=":", lw=1.5, label="學習率"); a2.set_yscale("log"); a2.set_ylim(1e-6, 2e-3)
            if c < 4:
                a2.set_yticklabels([])
            h1, l1 = a.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels(); a.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
        ax[r, 0].set_ylabel("損失（線性 0–0.3）")
    fig.suptitle("學習率×precise BN（plateau N=5、BCE、4667 場；排除 nb6_scene0111、nb6_scene0056）", fontsize=13)
    fig.tight_layout(); fig.savefig(o1, dpi=100); print("寫入", o1)
    fig, ax = plt.subplots(1, 5, figsize=(24, 4.5), sharey=True)
    for c, f in enumerate("01234"):
        a = ax[c]
        for (t, desc), col in zip(G, COL):
            d = D[t][f]; vb = dict(zip(d["ep"], d["vb"]))
            a.plot(d["ep"], d["vb"], color=col, label=desc); a.plot(d["es"], vb[d["es"]], "^", color=col, ms=8)
        a.set_ylim(0, 0.3); a.set_xlim(0, 101); a.grid(alpha=.3); a.set_xlabel("epoch"); a.set_title(f"fold {f}  驗證 BCE（三角＝早停選點）", fontsize=10)
        a.legend(fontsize=8, loc="upper right")
    ax[0].set_ylabel("驗證 BCE（線性 0–0.3）")
    fig.tight_layout(); fig.savefig(o2, dpi=100); print("寫入", o2)


if __name__ == "__main__":
    main()
