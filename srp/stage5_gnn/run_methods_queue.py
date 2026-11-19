#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""run_methods_queue.py — 訓練方法比較第 1–3 項依序自動執行（使用者 2026-11-18「直接依序跑就好」）。一次只跑一支。
步驟與事先訂定的選擇規則（不事後改）：
  0（等學習率比較完成後才跑，避免兩支同時佔記憶體）train_cv4.py 小測試（--mode full --epochs 3 --precise-bn --loss focal）；失敗即停。
  1 學習率（plateau N=5、BCE）：3e-4＝v2cv3_B（已有）、1e-3＝v2cv3_B_lr1e3、1e-4＝v2cv3_B_lr1e4（run_lr_plateau.sh 產生，本檔等它完成）。
    規則：5 fold 測試 AUC（OOF 依 fold 切）平均最高者；若與 3e-4 差 < 0.0005 則用 3e-4。
  2 precise BN：train_cv4 --precise-bn（選定 lr、plateau、BCE）→ tag v2cv4_pbn。對照＝步驟 1 選定那組（無 precise BN）。
    規則：採用 ⇔ 選點後 30 epoch 驗證損失相鄰差在 ≥4/5 fold 變小，且 5 fold 測試 AUC 平均下降 ≤ 0.0005。
  3 損失：train_cv4 --loss abce、--loss focal（選定 lr、plateau、步驟 2 結論）→ tag v2cv4_abce、v2cv4_focal。不自動選，只回報。
輸出：logs_train_full/methods_queue.log（逐步決策與數字）；各訓練照 train_cv3/train_cv4 的輸出。
"""
import csv
import json
import statistics as st
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LOG = HERE / "logs_train_full" / "methods_queue.log"
EXCL = {"nb6_scene0111", "nb6_scene0056"}


def log(s):
    with open(LOG, "a") as f:
        f.write(s + "\n")
    print(s, flush=True)


def run(args, logname):
    log(f"=== {' '.join(args)} {time.strftime('%T')}")
    with open(HERE / "logs_train_full" / logname, "w") as f:
        r = subprocess.run(args, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
    if r.returncode != 0:
        log(f"FAIL {logname} rc={r.returncode}"); sys.exit(1)


def fold_auc(tag):
    R = list(csv.DictReader(open(REPO / "srp/stage2_instances" / f"pair_score_gnn_{tag}_es.csv")))
    y = np.array([int(x["same_obj"]) for x in R]); p = np.array([float(x["prob_V0"]) for x in R]); sa = np.array([x["scene"] for x in R])
    return [roc_auc_score(y[te], p[te]) for _, te in GroupKFold(5).split(np.zeros(len(y)), y, groups=sa)]


def jitter(tag):
    R = list(csv.DictReader(open(HERE / f"loss_curve_{tag}.csv"))); runs = json.loads((HERE / f"train_meta_{tag}.json").read_text())["runs"]; out = []
    for r in runs:
        v = {int(x["epoch"]): float(x["val_loss"]) for x in R if x["fold"] == str(r["fold"])}; e = r["es"]["epoch"]
        out.append(st.mean([abs(v[i] - v[i - 1]) for i in range(e + 1, min(max(v) + 1, e + 31))]))
    return out


def main():
    LOG.parent.mkdir(exist_ok=True)
    log(f"# methods queue start {time.strftime('%F %T')}")
    m = HERE / "logs_train_full" / "run_lr_plateau_master.log"
    while "ALLDONE_LR" not in (m.read_text() if m.exists() else "") and "FAIL" not in (m.read_text() if m.exists() else ""):
        time.sleep(30)
    if "FAIL" in m.read_text():
        log("學習率比較失敗，停止"); sys.exit(1)
    run(["./train_cv4.py", "--mode", "full", "--tag", "smoke_cv4", "--lr", "3e-4", "--sched", "plateau", "--epochs", "3",
         "--precise-bn", "--loss", "focal"], "smoke_cv4.log")
    cand = {"3e-4": "v2cv3_B", "1e-3": "v2cv3_B_lr1e3", "1e-4": "v2cv3_B_lr1e4"}
    au = {lr: fold_auc(t) for lr, t in cand.items()}
    for lr, v in au.items():
        log(f"[1] lr {lr}: fold AUC {' '.join(f'{x:.4f}' for x in v)} 平均 {np.mean(v):.4f}")
    best = max(au, key=lambda k: np.mean(au[k]))
    lr = best if np.mean(au[best]) - np.mean(au["3e-4"]) >= 0.0005 else "3e-4"
    log(f"[1] 選定 lr {lr}（最高 {best}；規則：與 3e-4 差 <0.0005 用 3e-4）"); base = cand[lr]
    run(["./train_cv4.py", "--mode", "cv", "--tag", "v2cv4_pbn", "--lr", lr, "--sched", "plateau", "--precise-bn"], "cv4_pbn.log")
    jb, jp = jitter(base)[:5], jitter("v2cv4_pbn")[:5]; ab, apn = fold_auc(base), fold_auc("v2cv4_pbn")
    nless = sum(p < b for p, b in zip(jp, jb)); dauc = np.mean(apn) - np.mean(ab)
    use_pbn = nless >= 4 and dauc >= -0.0005
    log(f"[2] 抖動 無/有 precise BN：{' '.join(f'{b:.4f}/{p:.4f}' for b, p in zip(jb, jp))}；變小 {nless}/5")
    log(f"[2] 測試 AUC 無 {np.mean(ab):.4f} 有 {np.mean(apn):.4f}（差 {dauc:+.4f}）→ 採用 precise BN：{use_pbn}")
    extra = ["--precise-bn"] if use_pbn else []
    for loss in ("abce", "focal"):
        run(["./train_cv4.py", "--mode", "cv", "--tag", f"v2cv4_{loss}", "--lr", lr, "--sched", "plateau", "--loss", loss] + extra, f"cv4_{loss}.log")
    ref = "v2cv4_pbn" if use_pbn else base
    for t in (ref, "v2cv4_abce", "v2cv4_focal"):
        v = fold_auc(t); log(f"[3] {t}: fold AUC {' '.join(f'{x:.4f}' for x in v)} 平均 {np.mean(v):.4f}")
    log("ALLDONE_METHODS")


if __name__ == "__main__":
    main()
