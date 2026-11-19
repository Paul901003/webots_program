#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plot_single_var.py — 三張單一變因表（RESULT_methods_summary_v2.md 表 3）的驗證 BCE 曲線（使用者 2026-11-18 同意）。★ 新檔。
中心＝v2cv4_pbn_lr1e4（plateau、lr1e-4、precise BN、BCE），每列只換一項、各 3 組：
  列 1 排程：plateau（中心）／cosine（v2cv5_cos_pbn_lr1e4）／固定（v2cv5_const_pbn_lr1e4）
  列 2 正規化：BN 無 precise BN（v2cv3_B_lr1e4）／BN＋precise BN（中心）／LayerNorm（v2cv5_ln_lr1e4）
  列 3 起始 lr：1e-3（v2cv4_pbn）／1e-4（中心）／3e-5（v2cv4_pbn_lr3e5）
每格一 fold（GroupKFold(5) 依場景），y＝驗證 BCE（train_cv3 組取 val_loss，本身即 BCE；其餘取 val_bce），線性 0–0.3；
三角＝早停 P=10 選點（取自 train_meta 的 runs[fold].es.epoch，不重算）。各組都跑滿 100 epoch。
斷言：每組每 fold epoch 1..100 齊全、meta 的 args 與上列設定相符。
母體：訓練 4667 場／29074 對；排除 nb6_scene0111、nb6_scene0056。⚠ 每組 1 個種子。
輸出：fig_single_var_valbce.png（已存在 raise）。
"""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib import font_manager as fm            # noqa: E402

HERE = Path(__file__).resolve().parent
C = "v2cv4_pbn_lr1e4"
ROWS = [("排程（lr1e-4、precise BN、BCE）", [(C, "plateau（中心）", ("plateau", 1e-4, True, "bn")),
                                        ("v2cv5_cos_pbn_lr1e4", "cosine", ("cosine", 1e-4, True, "bn")),
                                        ("v2cv5_const_pbn_lr1e4", "固定 lr", ("const", 1e-4, True, "bn"))]),
        ("正規化（plateau、lr1e-4、BCE）", [("v2cv3_B_lr1e4", "BN 無 precise BN", ("plateau", 1e-4, False, "bn")),
                                       (C, "BN＋precise BN（中心）", ("plateau", 1e-4, True, "bn")),
                                       ("v2cv5_ln_lr1e4", "LayerNorm", ("plateau", 1e-4, False, "ln"))]),
        ("起始 lr（plateau、precise BN、BCE）", [("v2cv4_pbn", "1e-3", ("plateau", 1e-3, True, "bn")),
                                           (C, "1e-4（中心）", ("plateau", 1e-4, True, "bn")),
                                           ("v2cv4_pbn_lr3e5", "3e-5", ("plateau", 3e-5, True, "bn"))])]
COL = ["#1f77b4", "#d62728", "#2ca02c"]


def load(tag, want):
    m = json.loads((HERE / f"train_meta_{tag}.json").read_text()); a = m["args"]
    got = (a["sched"], a["lr"], bool(a.get("precise_bn")), a.get("norm", "bn"))
    assert got[0] == want[0] and abs(got[1] - want[1]) < 1e-12 and got[2:] == want[2:], (tag, got, want)
    assert a.get("loss", "bce") == "bce" and m.get("args", {}).get("exclude", "nb6_scene0111,nb6_scene0056") == "nb6_scene0111,nb6_scene0056", tag
    R = list(csv.DictReader(open(HERE / f"loss_curve_{tag}.csv")))
    runs = {str(r["fold"]): r for r in m["runs"]}
    out = {}
    for f in "01234":
        v = {int(x["epoch"]): float(x.get("val_bce") or x["val_loss"]) for x in R if x["fold"] == f}
        assert sorted(v) == list(range(1, 101)), (tag, f, len(v))
        out[f] = (v, runs[f]["es"]["epoch"])
    return out


def main():
    o = HERE / "fig_single_var_valbce.png"
    if o.exists():
        raise FileExistsError(o)
    fs = [f.fname for f in fm.fontManager.ttflist if any(k in f.name for k in ("Noto Sans CJK", "Noto Sans TC", "WenQuanYi", "Droid Sans Fallback", "AR PL"))]
    if fs:
        plt.rcParams["font.family"] = fm.FontProperties(fname=fs[0]).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(3, 5, figsize=(24, 13), sharey=True)
    for r, (title, G) in enumerate(ROWS):
        for (tag, desc, want), col in zip(G, COL):
            D = load(tag, want)
            for c, f in enumerate("01234"):
                v, es = D[f]; a = ax[r, c]; ep = sorted(v)
                a.plot(ep, [v[i] for i in ep], color=col, lw=1.3, label=f"{desc}（早停 ep{es}）")
                a.plot(es, v[es], "^", color=col, ms=9, mec="k")
        for c, f in enumerate("01234"):
            a = ax[r, c]; a.set_ylim(0, 0.3); a.set_xlim(0, 101); a.grid(alpha=.3)
            a.set_title(f"{title}  fold {f}", fontsize=10); a.legend(fontsize=8, loc="upper right")
            if r == 2:
                a.set_xlabel("epoch")
        ax[r, 0].set_ylabel("驗證 BCE（線性 0–0.3）")
    fig.suptitle("單一變因：驗證 BCE（中心＝plateau、lr1e-4、precise BN、BCE；三角＝早停 P=10 選點；4667 場，排除 nb6_scene0111、nb6_scene0056；每組 1 種子）", fontsize=13)
    fig.tight_layout(); fig.savefig(o, dpi=100); print("寫入", o)


if __name__ == "__main__":
    main()
