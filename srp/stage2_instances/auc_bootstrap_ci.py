#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""auc_bootstrap_ci.py — pair 層級 AUC 的 bootstrap 95% 信賴區間(GBM vs span_frac 單特徵)。

★ 新檔(2026-10-07)。起因:我先前只看點估計就下結論「GBM 在 occb 沒有泛化、輸給單一特徵」,
  沒算信賴區間。occb 的負類只有 135 個,AUC 雜訊大。本檔補上這個檢查,並讓數字可重現
  (先前 occb 的 0.8297 是我在對話中手動跑的,沒存 log,只活在 RESULT 的字串裡)。

輸入(同時需要兩份,靠 (scene,gid_x,gid_y) 內接):
  pair_score_gbm_<母體>.csv          scene,gid_x,gid_y,same_obj,prob   ← GBM 的機率
  diag_nest_signal_<母體>_pairs.csv  ...,span_frac,...                 ← 手工單特徵
演算法:
  AUC 用 sklearn.roc_auc_score。span_frac 若 AUC<0.5 則取負號(方向翻正),與
  gbm_pair_score_heldout.py 的 max(auc, 1-auc) 等價。
  bootstrap:按【對】有放回重抽 n 次(n=對數),重算兩個 AUC 的差,取 2.5/97.5 百分位。
  固定隨機種子 0 → 可重現。全正或全負的重抽樣本跳過(無法算 AUC)。
⚠ 限制:bootstrap 按【對】重抽,未考慮同一場內多個對的相關性。若按【場】重抽會更保守
  (區間更寬),本檔未做 —— 所以這裡的區間是【下限】,不是上限。
輸出:印表格;數字需手動抄進 RESULT(或由呼叫端引用)。
用法:./auc_bootstrap_ci.py [--boot 2000]
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parent
SETS = [("stkb held-out 1268", "pair_score_gbm_heldout.csv", "diag_nest_signal_heldout_pairs.csv"),
        ("occb 1640",          "pair_score_gbm_occb.csv",    "diag_nest_signal_occb_pairs.csv"),
        ("nb 1696",            "pair_score_gbm_nb.csv",      "diag_nest_signal_nb_pairs.csv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    print(f"bootstrap {a.boot} 次,按【對】有放回重抽,固定種子 0")
    print("| 母體 | 對數 | 正類 | 負類 | GBM AUC | `span_frac` AUC | 差(GBM−span) | "
          "95% 信賴區間 | 差異顯著? |")
    print("|---|---|---|---|---|---|---|---|---|")
    for nm, pf, sf in SETS:
        p, q = H / pf, H / sf
        if not p.is_file() or not q.is_file():
            print(f"| {nm} | — 缺檔 {pf if not p.is_file() else sf} — | | | | | | | |"); continue
        P = {(r["scene"], int(r["gid_x"]), int(r["gid_y"])): (int(r["same_obj"]), float(r["prob"]))
             for r in csv.DictReader(open(p))}
        S = {(r["scene"], int(r["gid_x"]), int(r["gid_y"])): float(r["span_frac"])
             for r in csv.DictReader(open(q))}
        k = [x for x in P if x in S]
        if not k:
            raise SystemExit(f"[FAIL] {nm}: 兩份 CSV 內接後 0 對")
        y = np.array([P[x][0] for x in k])
        pr = np.array([P[x][1] for x in k])
        sv = np.array([S[x] for x in k])
        if roc_auc_score(y, sv) < 0.5:
            sv = -sv                                   # 方向翻正
        a1, a2 = roc_auc_score(y, pr), roc_auc_score(y, sv)
        ds = []
        n = len(y)
        for _ in range(a.boot):
            i = rng.integers(0, n, n)
            if y[i].sum() in (0, n):
                continue
            ds.append(roc_auc_score(y[i], pr[i]) - roc_auc_score(y[i], sv[i]))
        lo, hi = np.percentile(ds, [2.5, 97.5])
        sig = "**是**(不含 0)" if (lo > 0 or hi < 0) else "**否**(含 0)"
        print(f"| {nm} | {n} | {int(y.sum())} | {int((1-y).sum())} | {a1:.4f} | {a2:.4f} | "
              f"{a1-a2:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {sig} |")
    print(f"\n★ 有效 bootstrap 次數 = {len(ds)}/{a.boot}(全正/全負的重抽樣本會跳過)")
    print("⚠ 區間是按【對】重抽算的,未考慮同場內多對的相關性 → 真實區間會更寬,這裡是下限")


if __name__ == "__main__":
    main()
