#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_methods.py — 所有修 bug 後（model_v2）、排除 2 場的 GNN 訓練方法總表（使用者 2026-11-18：變因一張表、評估一張表）。
★ 新檔；只讀既有輸出，不重算訓練或實例。
表 1 變因：排程、起始 lr、梯度裁剪、precise BN、損失（取自 train_meta_<tag>.json 的 args，不手填）。
表 2 評估（都用早停 P=10 權重）：
  OOF AUC 平均＝5 fold 測試 AUC 平均（GroupKFold(5) 依場景，同 run_methods_queue.fold_auc）——僅參考（各組 0.99 附近，分不出好壞）。
  實例 @p=0.9：match_eval_v2 逐場 CSV 加總（stkb 1562／occb 1640／nb 1694 場），與評估 log 的「| all |」列逐項斷言一致。
  穩定度（驗證 BCE；train_cv3 組的 val_loss 本來就是 BCE，train_cv4 組用 val_bce 欄，定義相同）：
    選點前跳動＝第 2 epoch 到早停 epoch 相鄰差絕對值平均；選點後跳動＝早停後至多 30 epoch 同量；
    末段回升＝第 81–100 epoch 平均 − 全程最低；早停＝最佳＝早停與全程最低同 epoch 的 fold 數；5 fold 平均（括號為範圍）。
母體：4667 場／29074 對（訓練）、實例 4896 場；**排除 nb6_scene0111、nb6_scene0056**；GEX 物體由 match_eval_v2 排除。⚠ 每組 1 個種子。
輸出：RESULT_methods_summary.md（已存在 raise）＋印出。
"""
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
S2 = HERE.parent / "stage2_instances"
G = [("A", "v2cv3_A", "c3A", "logs_inst_eval_cv3ACD"), ("C", "v2cv3_C", "c3C", "logs_inst_eval_cv3ACD"),
     ("D", "v2cv3_D", "c3D", "logs_inst_eval_cv3ACD"), ("B", "v2cv3_B", "c4lr3e4", "logs_inst_eval_cv4"),
     ("B_lr1e4", "v2cv3_B_lr1e4", "c4lr1e4", "logs_inst_eval_cv4"), ("B_lr1e3", "v2cv3_B_lr1e3", "c4lr1e3", "logs_inst_eval_cv4"),
     ("pbn", "v2cv4_pbn", "c4pbn", "logs_inst_eval_cv4"), ("abce", "v2cv4_abce", "c4abce", "logs_inst_eval_cv4"),
     ("focal", "v2cv4_focal", "c4focal", "logs_inst_eval_cv4"), ("pbn_lr1e4", "v2cv4_pbn_lr1e4", "c4pbnlr1e4", "logs_inst_eval_pbnlr1e4"),
     ("pbn_lr3e5", "v2cv4_pbn_lr3e5", "c4pbnlr3e5", "logs_inst_eval_pbnlr3e5")]
NSC = {"": 1562, "occb": 1640, "nb": 1694}


def inst(tag, logd, g):
    root = f"srp_hull_divB_t101_{g}{tag}90"
    R = list(csv.DictReader(open(S2 / f"match_eval_v2_{root}_perscene.csv")))
    assert len(R) == NSC[g], (root, len(R))
    s = lambda k: sum(int(r[k]) for r in R)
    d = dict(obj=s("n_obj"), found=s("n_found"), extra=s("n_extra"), pair=s("n_pair"), nosep=s("n_nosep"))
    c = [x.strip() for x in [l for l in open(HERE / logd / f"eval_{root}.log") if l.startswith("| all |")][0].split("|")]
    assert (int(c[3]), int(c[4]), int(c[7]), int(c[12])) == (d["obj"], d["found"], d["extra"], d["nosep"]), (root, c, d)
    return d


def main():
    out = HERE / "RESULT_methods_summary.md"
    if out.exists():
        raise FileExistsError(out)
    L = ["# GNN 訓練方法總表（model_v2、排除 nb6_scene0111／nb6_scene0056）", "",
         "腳本：`srp/stage5_gnn/summarize_methods.py`。定義見檔首 docstring。⚠ 每組 1 個種子；全部用早停（P=10）權重。", "",
         "## 表 1 變因", "", "| 組 | tag | 排程 | 起始 lr | 梯度裁剪 | precise BN | 損失 |", "|---|---|---|---|---|---|---|"]
    T2 = []
    for n, t, it, logd in G:
        m = json.loads((HERE / f"train_meta_{t}.json").read_text()); a = m["args"]
        sched = a["sched"] + (f"（N={a.get('plateau_patience', 5)}，×0.5）" if a["sched"] == "plateau" else "（T_max=100）")
        L.append(f"| {n} | {t} | {sched} | {a['lr']:g} | {a.get('clip', 0) or '無'} | {'有' if a.get('precise_bn') else '無'} | {a.get('loss', 'bce')} |")
        P = list(csv.DictReader(open(S2 / f"pair_score_gnn_{t}_es.csv")))
        y = np.array([int(x["same_obj"]) for x in P]); p = np.array([float(x["prob_V0"]) for x in P]); sc = np.array([x["scene"] for x in P])
        assert len(P) == 29074
        auc = [roc_auc_score(y[te], p[te]) for _, te in GroupKFold(5).split(np.zeros(len(y)), y, groups=sc)]
        Rc = list(csv.DictReader(open(HERE / f"loss_curve_{t}.csv"))); runs = m["runs"][:5]
        pre, post, ovf, agree, eps, mn = [], [], [], 0, [], []
        for r in runs:
            v = {int(x["epoch"]): float(x.get("val_bce") or x["val_loss"]) for x in Rc if x["fold"] == str(r["fold"])}
            e = r["es"]["epoch"]; eps.append(e); agree += e == r["best"]["epoch"]
            pre.append(st.mean(abs(v[i] - v[i - 1]) for i in range(2, e + 1)) if e > 1 else 0.0)
            post.append(st.mean(abs(v[i] - v[i - 1]) for i in range(e + 1, min(max(v) + 1, e + 31))))
            vl = [v[i] for i in sorted(v)]; ovf.append(st.mean(vl[80:]) - min(vl)); mn.append(min(vl))
        I = {g: inst(it, logd, g) for g in NSC}
        T2.append((n, np.mean(auc), I, pre, post, ovf, agree, eps, mn))
    f = lambda a, k=4: f"{st.mean(a):.{k}f}（{min(a):.{k}f}–{max(a):.{k}f}）"
    L += ["", "## 表 2 評估", "",
          "| 組 | OOF AUC 平均（參考） | stkb 找到 /7564 | stkb 過切群（/物體） | stkb 沒分開 /2562 | occb 過切群（/物體） | nb 過切群（/物體） | 選點前跳動 | 選點後跳動 | 末段回升 | 早停＝最佳 | 早停 epoch（fold 0–4） | 最低驗證 BCE |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for n, auc, I, pre, post, ovf, agree, eps, mn in T2:
        s, o, b = I[""], I["occb"], I["nb"]
        L.append(f"| {n} | {auc:.4f} | {s['found']} | {s['extra']}（{s['extra']/s['obj']:.3f}） | {s['nosep']}（{s['nosep']/s['pair']:.1%}） | "
                 f"{o['extra']}（{o['extra']/o['obj']:.3f}） | {b['extra']}（{b['extra']/b['obj']:.3f}） | {f(pre)} | {f(post)} | {f(ovf)} | {agree}/5 | "
                 f"{', '.join(map(str, eps))} | {f(mn)} |")
    out.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
