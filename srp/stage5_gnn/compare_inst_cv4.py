#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""compare_inst_cv4.py — 訓練方法的實例層級比較（run_inst_eval_cv4.sh 的彙整；使用者 2026-11-18 同意規格）。
輸入：srp/stage2_instances/match_eval_v2_srp_hull_divB_t101_{,occb,nb}<tag><PP>_perscene.csv（match_eval_v2.py 逐場輸出）。
指標（match_eval_v2 定義，此處只做加總，不改判定）：
  找到率＝Σn_found/Σn_obj；過切/物體＝Σn_extra/Σn_obj；沒分開率＝Σn_nosep/Σn_pair（只有 stkb 有 on 對）。
  分組加總後與 match_eval_v2 印的「| all |」列逐項比對（不一致即 raise）。
母體：stkb 1562、occb 1640、nb 1694 場（排除 nb6_scene0111、nb6_scene0056）；GEX 由 match_eval_v2 排除。
比較方式（照 RESULT_merge_ladder5_full.md）：stkb 畫 過切/物體 vs 沒分開率 曲線（p=0.5~0.9 五點）；occb/nb 無 on 對，比過切與找到率。
輸出：RESULT_inst_eval_cv4.md、fig_inst_eval_cv4.png（已存在 raise）。
"""
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt                      # noqa: E402
from matplotlib import font_manager as fm            # noqa: E402

HERE = Path(__file__).resolve().parent
S2 = HERE.parents[0] / "stage2_instances"
LOGD = HERE / "logs_inst_eval_cv4"
T = [("c4lr1e4", "lr1e-4 BCE 無pBN"), ("c4lr3e4", "lr3e-4 BCE 無pBN"), ("c4lr1e3", "lr1e-3 BCE 無pBN"),
     ("c4pbn", "lr1e-3 BCE＋pBN"), ("c4abce", "lr1e-3 α加權BCE＋pBN"), ("c4focal", "lr1e-3 focal＋pBN")]
PPS = [50, 60, 70, 80, 90]
NSC = {"": 1562, "occb": 1640, "nb": 1694}
GN = {"": "stkb", "occb": "occb", "nb": "nb"}


def agg(root, nsc):
    R = list(csv.DictReader(open(S2 / f"match_eval_v2_{root}_perscene.csv")))
    assert len(R) == nsc, (root, len(R))
    s = lambda k: sum(int(r[k]) for r in R)
    d = dict(obj=s("n_obj"), found=s("n_found"), extra=s("n_extra"), pair=s("n_pair"), nosep=s("n_nosep"))
    row = [l for l in open(LOGD / f"eval_{root}.log") if l.startswith("| all |")][0].split("|")
    c = [x.strip() for x in row]
    assert int(c[2]) == nsc and int(c[3]) == d["obj"] and int(c[4]) == d["found"] and int(c[7]) == d["extra"] and int(c[12]) == d["nosep"], (root, c, d)
    return d


def main():
    out, fig_p = HERE / "RESULT_inst_eval_cv4.md", HERE / "fig_inst_eval_cv4.png"
    for o in (out, fig_p):
        if o.exists():
            raise FileExistsError(o)
    D = {(t, g, pp): agg(f"srp_hull_divB_t101_{g}{t}{pp}", NSC[g]) for t, _ in T for g in NSC for pp in PPS}
    L = ["# 訓練方法的實例層級比較（找到／過切／沒分開）", "",
         "腳本：`srp/stage5_gnn/compare_inst_cv4.py`；建置：`run_inst_eval_cv4.sh`（merge_gbm_guard θ=1.01 → match_eval_v2）。",
         "固定：hull srp_hull_mv2_v12_am1、src srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}、mobilesamv2_fast、12 視角 A-3。",
         "機率：各組 OOF（早停 P=10 權重）。母體：stkb 1562、occb 1640、nb 1694 場；**排除 nb6_scene0111、nb6_scene0056**；GEX 物體排除。",
         "⚠ 每組 1 個種子。", ""]
    for g in NSC:
        L += [f"## {GN[g]}", "", "| 方法 | p | 物體 | 找到 | 找到率 | 過切群 | 過切/物體 | on 對 | 沒分開 | 沒分開率 |", "|---|---|---|---|---|---|---|---|---|---|"]
        for t, desc in T:
            for pp in PPS:
                d = D[(t, g, pp)]
                ns = f"{d['nosep'] / d['pair']:.1%}" if d["pair"] else "–"
                L.append(f"| {desc} | 0.{pp} | {d['obj']} | {d['found']} | {d['found'] / d['obj']:.1%} | {d['extra']} | {d['extra'] / d['obj']:.3f} | {d['pair']} | {d['nosep']} | {ns} |")
        L.append("")
    fs = [f.fname for f in fm.fontManager.ttflist if any(k in f.name for k in ("Noto Sans CJK", "Noto Sans TC", "WenQuanYi", "Droid Sans Fallback", "AR PL"))]
    if fs:
        plt.rcParams["font.family"] = fm.FontProperties(fname=fs[0]).get_name()
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(1, 3, figsize=(20, 6))
    for t, desc in T:
        x = [D[(t, "", pp)]["extra"] / D[(t, "", pp)]["obj"] for pp in PPS]; y = [D[(t, "", pp)]["nosep"] / D[(t, "", pp)]["pair"] for pp in PPS]
        ax[0].plot(x, y, "o-", label=desc)
        for pp, xx, yy in zip(PPS, x, y):
            ax[0].annotate(f".{pp}", (xx, yy), fontsize=7)
        for k, g in ((1, "occb"), (2, "nb")):
            ax[k].plot(PPS, [D[(t, g, pp)]["extra"] / D[(t, g, pp)]["obj"] for pp in PPS], "o-", label=desc)
    ax[0].set_xlabel("過切/物體"); ax[0].set_ylabel("沒分開率"); ax[0].set_title("stkb 1562 場：過切 vs 沒分開（點旁＝p）")
    for k, g in ((1, "occb"), (2, "nb")):
        ax[k].set_xlabel("合併門檻 p（×100）"); ax[k].set_ylabel("過切/物體"); ax[k].set_title(f"{g}：過切/物體")
    for a in ax:
        a.grid(alpha=.3); a.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(fig_p, dpi=110)
    out.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L)); print("寫入", out, fig_p)


if __name__ == "__main__":
    main()
