#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plot_g3_lr.py — 畫 G3(lr 3e-4)的 cosine 學習率曲線與對應的 loss。

★ 新檔(2026-10-11)。唯讀繪圖,不訓練、不產生任何 data/eval root。

資料來源:srp/stage5_gnn/diag_sweep_gnn2.csv 的 config / epoch / lr / train_loss / val_loss 欄
  (該檔由 diag_sweep_gnn2.py 於 2026-10-11 10:48 產生:fold 0、100 epoch、seed 0、確定性開)
  ⚠ 其中 lr 欄是**實際跑的時候 opt.param_groups[0]["lr"] 的值**(存成 %.3e,只有 3 位有效數字),
    不是事後用公式重算的 —— 所以圖上畫的是真的用過的學習率。

三張圖:
  左  G3 的學習率(實測點)+ 理論 cosine 曲線(eta_max 3e-4、eta_min 0、T_max 100)疊圖,
      並印出兩者的最大絕對差,用來確認排程真的是 CosineAnnealingLR 而不是別的東西。
  中  G1 / G3 / G5 三個初始學習率的 cosine 曲線(都是 T_max=100),看形狀與相對高度。
  右  G3 的訓練 / 驗證 BCE,標出驗證 loss 最低的 epoch。
輸出:srp/stage5_gnn/fig_g3_lr.png
用法:./plot_g3_lr.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.sans-serif"] = ["Noto Sans CJK JP", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

H = Path(__file__).resolve().parent
SRC = H / "diag_sweep_gnn2.csv"
T_MAX = 100          # = train.py 的 LR_T_MAX

R = list(csv.DictReader(open(SRC)))
if not R:
    raise SystemExit(f"[FAIL] {SRC} 是空的")


def take(cid):
    rows = sorted((int(r["epoch"]), float(r["lr"]), float(r["train_loss"]),
                   float(r["val_loss"])) for r in R if r["config"] == cid)
    if len(rows) != T_MAX:
        raise SystemExit(f"[FAIL] {cid} 有 {len(rows)} 個 epoch,應為 {T_MAX}")
    a = np.array(rows)
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def cosine(eta_max, t):
    """CosineAnnealingLR 的閉式:eta_min=0 時 eta_t = eta_max*(1+cos(pi*t/T_max))/2。
    t 從 0 開始(第 1 個 epoch 用的就是 eta_max)。"""
    return eta_max * (1 + np.cos(np.pi * t / T_MAX)) / 2


ep, lr3, tr3, vl3 = take("G3")
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))

# ── 左:實測 vs 理論 ───────────────────────────────────────────────
th = cosine(3e-4, ep - 1)
dmax = float(np.abs(lr3 - th).max())
ax[0].plot(ep, th, lw=3, alpha=.35, color="tab:blue", label="理論 cosine(3e-4, T=100)")
ax[0].plot(ep, lr3, lw=1.2, color="tab:red", label="G3 實測 lr(CSV)")
i = int(vl3.argmin())
ax[0].axvline(ep[i], color="k", ls=":", lw=1)
ax[0].annotate(f"驗證最低點 ep{int(ep[i])}\nlr={lr3[i]:.3e}\n= 初始的 {100*lr3[i]/3e-4:.0f}%",
               xy=(ep[i], lr3[i]), xytext=(ep[i] + 8, 2.0e-4), fontsize=8,
               arrowprops=dict(arrowstyle="->", lw=.8))
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("learning rate")
ax[0].set_title(f"G3 學習率:實測 vs 理論\n最大絕對差 {dmax:.1e}(CSV 只存 3 位有效數字)")
ax[0].legend(fontsize=8); ax[0].set_ylim(0, 3.3e-4); ax[0].grid(alpha=.25)

# ── 中:三個初始學習率 ─────────────────────────────────────────────
for cid, nm, c in [("G1", "G1 lr 1e-3", "tab:orange"),
                   ("G3", "G3 lr 3e-4", "tab:red"),
                   ("G5", "G5 lr 1e-4", "tab:green")]:
    e_, l_, _t, v_ = take(cid)
    ax[1].plot(e_, l_, lw=1.4, color=c, label=f"{nm}(最低驗證 @ep{int(e_[int(v_.argmin())])})")
    ax[1].plot(e_[int(v_.argmin())], l_[int(v_.argmin())], "o", ms=5, color=c)
ax[1].set_xlabel("epoch"); ax[1].set_ylabel("learning rate")
ax[1].set_title("三個初始值的同一條 cosine(T_max=100)\n圓點 = 各自驗證 loss 最低的 epoch")
ax[1].legend(fontsize=8); ax[1].grid(alpha=.25)

# ── 右:G3 的 loss ────────────────────────────────────────────────
ax[2].plot(ep, tr3, lw=1.2, color="tab:blue", label="訓練 BCE")
ax[2].plot(ep, vl3, lw=1.2, ls="--", color="tab:red", label="驗證 BCE")
ax[2].plot(ep[i], vl3[i], "k*", ms=12,
           label=f"驗證最低 {vl3[i]:.4f} @ep{int(ep[i])}")
ax[2].set_yscale("log")
ax[2].set_xlabel("epoch"); ax[2].set_ylabel("BCE loss(log 軸)")
ax[2].set_title("G3 的訓練 / 驗證 loss\n(驗證分母 = 374 場的全部邊)")
ax[2].legend(fontsize=8); ax[2].grid(alpha=.25, which="both")

fig.tight_layout()
out = H / "fig_g3_lr.png"
fig.savefig(out, dpi=140)
print(f"[存檔] {out}")
print(f"G3:lr 由 {lr3[0]:.3e} 退火到 {lr3[-1]:.3e};實測與理論 cosine 最大差 {dmax:.1e}")
print(f"   驗證最低 {vl3[i]:.4f} @ ep{int(ep[i])},該點 lr {lr3[i]:.3e}"
      f"(初始的 {100*lr3[i]/3e-4:.1f}%),該點訓練 loss {tr3[i]:.4f}")
print(f"   ep{int(ep[i])} 之後 {T_MAX-int(ep[i])} 個 epoch 的驗證 loss 最小值 = "
      f"{vl3[i+1:].min():.4f}(都沒再低於 {vl3[i]:.4f})")
