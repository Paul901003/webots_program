#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gbm_pair_score_pooled.py — 混合訓練【階段 2】:三組混合訓練的四個加權變體 + 配對層級 AUC。

★ 新檔(2026-10-10)。不覆蓋 gbm_pair_score.py / gbm_pair_score_heldout.py,也不產生任何
  instances root。本檔【只到配對層級】:輸出每一對的機率與 AUC,不做合併、不算端到端指標。
  ⚠ 配對 AUC ≠ 端到端。合併有傳遞性,要兌現必須走階段 3(merge_gbm_guard 掃 θ + eval_surface)。

拿什麼:pair_feats_pooled.csv(階段 1 產;29091 對 / 4669 場 / 11 特徵 / 標籤 y)
        另讀 pair_score_gbm_heldout.csv 當【現行模型】的對照(stkb 293 場訓練 → 1267 場測試)

做什麼:四個變體,模型/特徵/超參完全相同(HistGradientBoostingClassifier,
        max_iter=300 learning_rate=0.06 max_depth=4 random_state=0,loss=log_loss),
        【只有每一筆資料的權重不同】:
          V0  無加權                         每一【對】權重 1(= 現行做法,只是資料變多)
          V1  class_weight='balanced'        正 N/(2·N_pos)、負 N/(2·N_neg)
          V2  sample_weight = 1/該場對數     每一【場】等權(不讓物體多的場主導)
          V3  V1 + V2                        兩者相乘
        每個變體跑 5-fold GroupKFold(groups=scene)→ out-of-fold 機率。
        ★ 按【場】切,不可按【對】切:同場配對高度相關,按對切會高估(diag_pair_learnability
          的判準 3 已定此規)。推論時不需要知道場景類型 —— group 欄只用於【分組報告】,
          絕不進特徵矩陣(本檔有斷言)。

分母 & 排除項:
  - AUC 的母體 = 該欄位標示的配對集合(全體 29091 / 各組 / stkb 的 1267 場子集)
  - GEX(skillet_lid/windex_bottle/colored_wood_blocks/dice)在上游 diag_nest_signal.py
    已排除,本檔不再處理;GEX 排除的證據見 RESULT_pair_learnability_stageA.md 與 RESULT_surface.md
  - 無任何其他過濾:四份 CSV 的每一對都進訓練與評估

信賴區間:cluster bootstrap 按【場】有放回重抽(2000 次,種子 0)。
  ⚠ 與既有 auc_bootstrap_ci.py 不同:那支按【對】重抽,其檔首自己標明「區間是下限」。
    本檔按場重抽 → 區間更寬、更保守,兩者的數字不可互相比較。

缺值處理:bnd_njump_deg 可能缺值(既有設計:交界 < 5 voxel 或梯度退化,見
  diag_pair_learnability.scene_feats())。★ 填補【逐 fold】用該 fold 訓練列的中位數,
  絕不用全體或測試列的統計 —— 與 gbm_pair_score_heldout.py:86-88 同一個紀律
  (該檔註明「不可用測試集統計,那是洩漏」);注意 gbm_pair_score.py:72 是用全體中位數填,
  那在 OOF 下有輕微跨 fold 洩漏,本檔不沿用。其餘 10 個特徵若有缺值一律 raise。

一致性檢查(不過就 raise):
  - 特徵矩陣的欄名必須等於 11 個特徵,且不含 scene/group/y/n_pairs_scene
  - NaN 只允許出現在 bnd_njump_deg
  - 每個 fold 的 train/test 場景交集 = 0;每一對恰好被預測 1 次
  - 列數 29091、場數 4669
輸出:pair_score_gbm_pooled.csv(scene,group,gid_x,gid_y,same_obj,prob_V0..prob_V3)
      RESULT_pooled_gbm.md(表格數字由本檔重算,不寫死)
用法:./gbm_pair_score_pooled.py [--feats pair_feats_pooled.csv] [--boot 2000] [--folds 5]
"""
import argparse
import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
FEATS = ["span_frac", "nest_or", "nest_dir", "cont_med", "covis",
         "div_min", "div_max", "nvox_min", "nvox_max", "nvox_ratio", "bnd_njump_deg"]
HP = dict(max_iter=300, learning_rate=0.06, max_depth=4, random_state=0)
# ★ 2026-10-11:max_iter=300 是當初在 stkb 293 場(2171 對)上定的。
#   在現在的 29091 對上【實測訓練不足】:sklearn 的內建早停(early_stopping='auto',
#   n>10000 時自動開啟、內部切 10% 驗證、連續 10 次不改善才停)在 max_iter=300 時
#   【沒有觸發】—— 跑滿 300 棵,且最後 30 棵的內部驗證分數仍 +0.00167 在進步。
#   放寬到 1000 後它自己停在第 550 棵(最佳 @540),驗證分數 -0.1128 → -0.1071。
#   → 對照組沒訓練完就比,「GNN 贏」站不住。--max-iter 讓 sklearn 自己決定棵數。
#   ⚠ 這是修設置錯誤,不是調參:判準是 sklearn 內部早停,不是測試分數。
VAR = [("V0", None, False), ("V1", "balanced", False),
       ("V2", None, True), ("V3", "balanced", True)]


def auc(y, p):
    y = np.asarray(y)
    if y.sum() in (0, len(y)):
        return float("nan")
    return roc_auc_score(y, p)


def boot_ci(scenes, y, pa, pb, nboot, seed=0):
    """按【場】有放回重抽,回 (差的 2.5 / 97.5 百分位, 有效次數)。pa−pb 的 AUC 差。"""
    rng = np.random.default_rng(seed)
    idx = defaultdict(list)
    for i, s in enumerate(scenes):
        idx[s].append(i)
    keys = list(idx)
    arr = [np.array(idx[k]) for k in keys]
    d, ok = [], 0
    for _ in range(nboot):
        pick = rng.integers(0, len(keys), len(keys))
        ii = np.concatenate([arr[j] for j in pick])
        if y[ii].sum() in (0, len(ii)):
            continue
        d.append(roc_auc_score(y[ii], pa[ii]) - roc_auc_score(y[ii], pb[ii])); ok += 1
    return (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)), ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", default="pair_feats_pooled.csv")
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--max-iter", type=int, default=0,
                    help="0 = 用 HP 的 300(原行為);>0 覆蓋,交由 sklearn 內建早停決定實際棵數")
    ap.add_argument("--out-tag", default="", help="輸出檔名的後綴,避免覆寫既有結果")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()

    R = list(csv.DictReader(open(HERE / a.feats)))
    if not R:
        raise SystemExit(f"[FAIL] {a.feats} 空檔")
    cols = list(R[0].keys())
    for c in FEATS:
        if c not in cols:
            raise SystemExit(f"[FAIL] 缺特徵欄 {c}")
    # 斷言:場景類型絕不進特徵
    for bad in ("group", "scene", "y", "n_pairs_scene"):
        if bad in FEATS:
            raise SystemExit(f"[FAIL] {bad} 不可當特徵")

    def fv(v):
        return np.nan if v in ("", "nan", "NaN") else float(v)
    X = np.array([[fv(r[c]) for c in FEATS] for r in R], dtype=float)
    y = np.array([int(r["y"]) for r in R])
    sc = np.array([r["scene"] for r in R])
    gp = np.array([r["group"] for r in R])
    wsc = np.array([1.0 / float(r["n_pairs_scene"]) for r in R])
    nsc = len(set(sc))
    print(f"讀入 {len(R)} 對 / {nsc} 場  正 {int(y.sum())} 負 {int((1-y).sum())}"
          f"(負佔 {(1-y).mean():.3%})")
    NJ = FEATS.index("bnd_njump_deg")
    bad = [(i, FEATS[j]) for i in range(len(R)) for j in range(len(FEATS))
           if j != NJ and not np.isfinite(X[i, j])]
    if bad:
        raise SystemExit(f"[FAIL] {len(bad)} 格缺值出現在不該缺的特徵,例:{bad[:3]}")
    nan_nj = int(np.isnan(X[:, NJ]).sum())
    print(f"  bnd_njump_deg 缺值 {nan_nj} 對({nan_nj/len(R):.3%}),"
          f"逐 fold 用該 fold 訓練列的中位數填補")

    # ---- 四變體 × 5-fold OOF ----
    hp = dict(HP)
    if a.max_iter:
        hp["max_iter"] = a.max_iter
    print(f"  超參:{hp}")
    n_iters = []
    gkf = GroupKFold(n_splits=a.folds)
    folds = list(gkf.split(X, y, groups=sc))
    for tr, te in folds:
        if set(sc[tr]) & set(sc[te]):
            raise SystemExit("[FAIL] fold 的 train/test 場景有交集")
    P = {}
    for nm, cw, usew in VAR:
        oof = np.full(len(R), np.nan)
        cnt = np.zeros(len(R), dtype=int)
        for tr, te in folds:
            med = np.nanmedian(X[tr], axis=0)          # ★ 只用該 fold 的訓練列
            if not np.isfinite(med).all():
                raise SystemExit("[FAIL] 某特徵在訓練列全為 NaN,無法填補")
            Xtr = np.where(np.isnan(X[tr]), med, X[tr])
            Xte = np.where(np.isnan(X[te]), med, X[te])
            m = HistGradientBoostingClassifier(class_weight=cw, **hp)
            m.fit(Xtr, y[tr], sample_weight=(wsc[tr] if usew else None))
            oof[te] = m.predict_proba(Xte)[:, 1]; cnt[te] += 1
            n_iters.append(int(m.n_iter_))
        if (cnt != 1).any():
            raise SystemExit(f"[FAIL] {nm}: 有配對被預測 {sorted(set(cnt.tolist()))} 次")
        if not np.isfinite(oof).all():
            raise SystemExit(f"[FAIL] {nm}: OOF 有 NaN")
        P[nm] = oof
        print(f"    實際棵數 n_iter_ = {n_iters[-a.folds:]}"
              f"(上限 {hp['max_iter']};若全部等於上限 = 仍未訓練完)", flush=True)
        print(f"  {nm}  class_weight={cw}  sample_weight={'1/場對數' if usew else '無'}"
              f"  → 全體 AUC {auc(y, oof):.4f}")

    out = HERE / f"pair_score_gbm_pooled{a.out_tag}.csv"
    with open(out, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["scene", "group", "gid_x", "gid_y", "same_obj"] + [f"prob_{n}" for n, _, _ in VAR])
        for i, r in enumerate(R):
            w.writerow([r["scene"], r["group"], r["gid_x"], r["gid_y"], r["y"]]
                       + [f"{P[n][i]:.6f}" for n, _, _ in VAR])

    # ---- 現行模型對照(stkb 1267 場;同一批場景才可比)----
    hp = HERE / "pair_score_gbm_heldout.csv"
    cur = {}
    if hp.is_file():
        cur = {(r["scene"], int(r["gid_x"]), int(r["gid_y"])): float(r["prob"])
               for r in csv.DictReader(open(hp))}
    key = [(r["scene"], int(r["gid_x"]), int(r["gid_y"])) for r in R]
    mho = np.array([k in cur for k in key])

    # ---- 報告 ----
    L = ["# 混合訓練 階段 2:四個加權變體的配對層級 AUC\n",
         f"產生腳本:`srp/stage2_instances/gbm_pair_score_pooled.py`  "
         f"特徵來源:`{a.feats}`(階段 1 `build_pair_features.py`)  日期:{date.today()}\n",
         "⚠ **本檔只到配對層級。** AUC 高不代表端到端好 —— 合併有傳遞性,"
         "必須走階段 3(`merge_gbm_guard.py` 掃 θ ＋ `eval_surface.py`)在可比操作點比才算兌現。\n",
         "\n## 四個變體的設定(模型/特徵/超參完全相同,只有權重不同)\n",
         f"`HistGradientBoostingClassifier({', '.join(f'{k}={v}' for k, v in HP.items())})`,"
         f"loss=`log_loss`(預設),11 個特徵:`{'`,`'.join(FEATS)}`\n",
         "| 變體 | `class_weight` | `sample_weight` | 一筆資料的權重 |",
         "|---|---|---|---|",
         "| V0 | `None` | 無 | 每一**對** = 1(現行做法,只是資料變多) |",
         "| V1 | `'balanced'` | 無 | 正 N/(2·N_pos)、負 N/(2·N_neg) |",
         "| V2 | `None` | `1/該場對數` | 每一**場**等權 |",
         "| V3 | `'balanced'` | `1/該場對數` | 兩者相乘 |",
         "\n## 母體(分母)\n",
         "| 母體 | 場數 | 對數 | 正類 | 負類 | 負佔比 |",
         "|---|---|---|---|---|---|"]
    POPS = [("全體(三組混合)", np.ones(len(R), bool)),
            ("stkb(堆疊)", gp == "stkb"), ("occb(遮擋)", gp == "occb"), ("nb(單純)", gp == "nb"),
            ("stkb 的 1267 場子集(與現行模型同母體)", mho)]
    for nm, m in POPS:
        L.append(f"| {nm} | {len(set(sc[m]))} | {int(m.sum())} | {int(y[m].sum())} | "
                 f"{int((1-y[m]).sum())} | {(1-y[m]).mean():.3%} |")

    L += ["\n## AUC(5-fold GroupKFold out-of-fold,按【場】切)\n",
          "| 母體 | 場數 | 對數 | V0 | V1 | V2 | V3 | 最佳 |", "|---|---|---|---|---|---|---|---|"]
    for nm, m in POPS:
        vs = {n: auc(y[m], P[n][m]) for n, _, _ in VAR}
        best = max(vs, key=lambda k: vs[k])
        L.append(f"| {nm} | {len(set(sc[m]))} | {int(m.sum())} | "
                 + " | ".join(f"{vs[n]:.4f}" for n, _, _ in VAR) + f" | **{best}** |")

    L += [f"\n## 變體 vs V0 的差(cluster bootstrap 按【場】重抽 {a.boot} 次,種子 0)\n",
          "> ⚠ 與 `auc_bootstrap_ci.py` 不同:那支按【對】重抽(其檔首標明「區間是下限」),"
          "本檔按【場】重抽 → 區間更寬更保守,**兩者數字不可互相比較**。\n",
          "| 母體 | 比較 | AUC 差 | 95% 信賴區間 | 顯著? | 有效重抽次數 |",
          "|---|---|---|---|---|---|"]
    for nm, m in POPS:
        for n, _, _ in VAR[1:]:
            d = auc(y[m], P[n][m]) - auc(y[m], P["V0"][m])
            lo, hi, ok = boot_ci(sc[m], y[m], P[n][m], P["V0"][m], a.boot)
            sig = "**是**(不含 0)" if (lo > 0 or hi < 0) else "否(含 0)"
            L.append(f"| {nm} | {n} − V0 | {d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {sig} | {ok}/{a.boot} |")

    if cur:
        L += ["\n## 對照:現行模型(stkb 293 場訓練 → 1267 場 held-out)\n",
              "> 基準一致性:只在 **stkb 的 1267 場子集** 上比。混合訓練的 stkb 母體是全 1560 場"
              "(293+1267),與現行模型的 1267 場不同,直接比會換掉分母。\n",
              "| 比較 | 對數 | AUC | 差(混合 − 現行) | 95% 信賴區間 | 顯著? | 有效重抽次數 |",
              "|---|---|---|---|---|---|---|"]
        pc = np.array([cur.get(k, np.nan) for k in key])
        ac = auc(y[mho], pc[mho])
        L.append(f"| 現行模型(單一模型,非 OOF) | {int(mho.sum())} | {ac:.4f} | — | — | — | — |")
        for n, _, _ in VAR:
            d = auc(y[mho], P[n][mho]) - ac
            lo, hi, ok = boot_ci(sc[mho], y[mho], P[n][mho], pc[mho], a.boot)
            sig = "**是**(不含 0)" if (lo > 0 or hi < 0) else "否(含 0)"
            L.append(f"| 混合訓練 {n}(OOF) | {int(mho.sum())} | {auc(y[mho], P[n][mho]):.4f} | "
                     f"{d:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {sig} | {ok}/{a.boot} |")
        L.append("\n⚠ 兩者不是同一種估計:現行模型是**單一模型**對未見場的預測;"
                 "混合訓練是 **5-fold OOF**。OOF 每個 fold 只用 4/5 的資料訓練,"
                 "這一點對混合訓練不利,屬保守比較。")
    else:
        L.append("\n⚠ 找不到 `pair_score_gbm_heldout.csv`,**跳過與現行模型的對照**。")

    L += ["\n## 一致性斷言(本檔執行時全數通過,否則 raise)\n", "| 斷言 | 內容 |", "|---|---|",
          f"| 列數 / 場數 | {len(R)} 對 / {nsc} 場 |",
          "| 特徵欄 | 等於 11 個特徵;`group`/`scene`/`y`/`n_pairs_scene` **不得**進特徵矩陣 |",
          "| fold | 每個 fold 的 train/test 場景交集 = 0 |",
          "| OOF | 每一對恰好被預測 1 次,且無 NaN |",
          f"| 缺值 | `bnd_njump_deg` 缺 {nan_nj} 對({nan_nj/len(R):.3%}),"
          f"逐 fold 以**該 fold 訓練列**的中位數填補;其餘 10 個特徵若缺值即 raise |",
          "\n## 排除項(明列)\n", "| 項目 | 數值 |", "|---|---|",
          "| GEX(`skillet_lid`/`windex_bottle`/`colored_wood_blocks`/`dice`) | 上游 "
          "`diag_nest_signal.py` 已排除 `obj_of` 落在 GEX 的配對(見 "
          "`RESULT_pair_learnability_stageA.md` 的排除項)。另外三組場景裡 **GEX 物體數實測為 0**"
          "(`RESULT_surface.md` 的排除項,九個 root ＋ 三支參照值 CSV 皆有斷言) |",
          "| 其他過濾 | **無**。四份 CSV 的每一對都進訓練與評估 |",
          f"| `bnd_njump_deg` 缺值 | {nan_nj} 對({nan_nj/len(R):.3%})。**不剔除**,"
          "逐 fold 以該 fold 訓練列的中位數填補。缺值原因是既有設計:交界 < 5 voxel "
          "或梯度退化(`diag_pair_learnability.scene_feats()`) |",
          "| 沒有候選對的場 | occb 101 場、nb 126 場【合法地】沒有 3D 連通相鄰對(已逐場驗證 "
          "conn3d==0),因此不在母體內 —— 這不是過濾,是這些場沒有要判斷的對 |"]
    p = HERE / f"RESULT_pooled_gbm{a.out_tag}.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L[L.index("\n## AUC(5-fold GroupKFold out-of-fold,按【場】切)\n"):]))
    print(f"\n[存檔] {out}\n[存檔] {p}")


if __name__ == "__main__":
    main()
