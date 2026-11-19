#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""summarize_methods_v2.py — summarize_methods.py 的新版（★ 新檔，原檔不動）：加入 run_cv5.sh 的 3 組，並出單一變因表。
新增組（train_cv5.py；全部 lr 1e-4、BCE、早停 P=10、5 fold）：
  cos_pbn_lr1e4＝cosine（T_max=100）＋precise BN；const_pbn_lr1e4＝固定 lr＋precise BN；ln_lr1e4＝plateau＋LayerNorm（無 BN，故無 precise BN）。
與原版差異：
  1. 排程欄照 args['sched'] 分三種寫（原版把非 plateau 一律寫成 T_max=100，const 會寫錯）。
  2. 新增「正規化」欄，讀 args['norm']；train_cv3/cv4 組沒有此欄＝BN（model.NORM 預設）。
  3. 表 3 單一變因：以 pbn_lr1e4（plateau、lr1e-4、precise BN、BCE）為中心，每次只換一項，各 3 水準。
指標定義、母體、斷言與 summarize_methods.py 完全相同（直接 import 其 inst()、G、NSC）。
母體：訓練 4667 場／29074 對、實例 4896 場；**排除 nb6_scene0111、nb6_scene0056**；GEX 物體排除。⚠ 每組 1 個種子。
輸出：RESULT_methods_summary_v2.md（已存在 raise）＋印出。
"""
import csv
import json
import statistics as st
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

import summarize_methods as SM

HERE = Path(__file__).resolve().parent
S2 = HERE.parent / "stage2_instances"
G = SM.G + [("cos_pbn_lr1e4", "v2cv5_cos_pbn_lr1e4", "c5cos", "logs_inst_eval_cv5"),
            ("const_pbn_lr1e4", "v2cv5_const_pbn_lr1e4", "c5const", "logs_inst_eval_cv5"),
            ("ln_lr1e4", "v2cv5_ln_lr1e4", "c5ln", "logs_inst_eval_cv5")]
SINGLE = [("排程（lr1e-4、precise BN、BCE）", ["pbn_lr1e4", "cos_pbn_lr1e4", "const_pbn_lr1e4"]),
          ("正規化（plateau、lr1e-4、BCE）", ["B_lr1e4", "pbn_lr1e4", "ln_lr1e4"]),
          ("起始 lr（plateau、precise BN、BCE）", ["pbn", "pbn_lr1e4", "pbn_lr3e5"])]


def sched_s(a):
    return {"plateau": f"plateau（N={a.get('plateau_patience', 5)}，×0.5）", "cosine": "cosine（T_max=100）", "const": "固定"}[a["sched"]]


def norm_s(a):
    n = a.get("norm", "bn")
    return "LayerNorm" if n == "ln" else ("BN＋precise BN" if a.get("precise_bn") else "BN")


def main():
    out = HERE / "RESULT_methods_summary_v2.md"
    if out.exists():
        raise FileExistsError(out)
    L = ["# GNN 訓練方法總表 v2（model_v2、排除 nb6_scene0111／nb6_scene0056）", "",
         "腳本：`srp/stage5_gnn/summarize_methods_v2.py`。定義見檔首 docstring 與 summarize_methods.py。⚠ 每組 1 個種子；全部用早停（P=10）權重。", "",
         "## 表 1 變因", "", "| 組 | tag | 排程 | 起始 lr | 梯度裁剪 | 正規化 | 損失 |", "|---|---|---|---|---|---|---|"]
    R = {}
    for n, t, it, logd in G:
        m = json.loads((HERE / f"train_meta_{t}.json").read_text()); a = m["args"]
        L.append(f"| {n} | {t} | {sched_s(a)} | {a['lr']:g} | {a.get('clip', 0) or '無'} | {norm_s(a)} | {a.get('loss', 'bce')} |")
        P = list(csv.DictReader(open(S2 / f"pair_score_gnn_{t}_es.csv")))
        assert len(P) == 29074, (t, len(P))
        y = np.array([int(x["same_obj"]) for x in P]); p = np.array([float(x["prob_V0"]) for x in P]); sc = np.array([x["scene"] for x in P])
        auc = [roc_auc_score(y[te], p[te]) for _, te in GroupKFold(5).split(np.zeros(len(y)), y, groups=sc)]
        Rc = list(csv.DictReader(open(HERE / f"loss_curve_{t}.csv"))); runs = m["runs"][:5]
        pre, post, ovf, agree, eps, mn = [], [], [], 0, [], []
        for r in runs:
            v = {int(x["epoch"]): float(x.get("val_bce") or x["val_loss"]) for x in Rc if x["fold"] == str(r["fold"])}
            assert sorted(v) == list(range(1, 101)), (t, r["fold"], len(v))
            e = r["es"]["epoch"]; eps.append(e); agree += e == r["best"]["epoch"]
            pre.append(st.mean(abs(v[i] - v[i - 1]) for i in range(2, e + 1)) if e > 1 else 0.0)
            post.append(st.mean(abs(v[i] - v[i - 1]) for i in range(e + 1, min(max(v) + 1, e + 31))))
            vl = [v[i] for i in sorted(v)]; ovf.append(st.mean(vl[80:]) - min(vl)); mn.append(min(vl))
        R[n] = (np.mean(auc), {g: SM.inst(it, logd, g) for g in SM.NSC}, pre, post, ovf, agree, eps, mn)
    f = lambda a, k=4: f"{st.mean(a):.{k}f}（{min(a):.{k}f}–{max(a):.{k}f}）"
    hdr = ["| 組 | OOF AUC 平均（參考） | stkb 找到 /7564 | stkb 過切群（/物體） | stkb 沒分開 /2562 | occb 過切群（/物體） | nb 過切群（/物體） | 選點前跳動 | 選點後跳動 | 末段回升 | 早停＝最佳 | 早停 epoch（fold 0–4） | 最低驗證 BCE |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]

    def row(n, label=None):
        auc, I, pre, post, ovf, agree, eps, mn = R[n]; s, o, b = I[""], I["occb"], I["nb"]
        return (f"| {label or n} | {auc:.4f} | {s['found']} | {s['extra']}（{s['extra']/s['obj']:.3f}） | {s['nosep']}（{s['nosep']/s['pair']:.1%}） | "
                f"{o['extra']}（{o['extra']/o['obj']:.3f}） | {b['extra']}（{b['extra']/b['obj']:.3f}） | {f(pre)} | {f(post)} | {f(ovf)} | {agree}/5 | "
                f"{', '.join(map(str, eps))} | {f(mn)} |")
    L += ["", "## 表 2 評估（實例 @p=0.9）", ""] + hdr + [row(n) for n, *_ in G]
    L += ["", "## 表 3 單一變因（中心＝pbn_lr1e4：plateau、lr1e-4、precise BN、BCE）", ""]
    for title, ns in SINGLE:
        L += [f"### {title}", ""] + hdr + [row(n, f"{n}（{'中心' if n == 'pbn_lr1e4' else '變'}）") for n in ns] + [""]
    out.write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
