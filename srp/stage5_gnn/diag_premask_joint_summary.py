#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_premask_joint_summary.py — 遮罩與語意兩個判定同時判對的比例(只讀 diag_premask_same_sem.py 的輸出)。

★ 新檔(2026-12-17,使用者同意規格)。只描述邊的分佈,不代表 3D 實例分割。
判定:遮罩 同一遮罩視角比例 = 1 → 判同物體,< 1 → 判不同物體;語意 CLIP cosine ≥ t → 判同物體(t = 0.8 / 0.85 / 0.9)。
判對 = 與 e_y(1 同物體/0 不同物體)一致。分母 = e_y∈{0,1} 且有共同視角的邊;同物體/不同物體分開算。
輸入: data/eval/diag_premask_{stkb,occb,nb}/*.npz   用法: ./diag_premask_joint_summary.py --out <md>
"""
import argparse, datetime as _dt
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
EV = REPO / "data" / "eval"
GROUPS = ("stkb", "occb", "nb"); TS = (0.8, 0.85, 0.9)
CASES = ("兩個都對", "只有遮罩對", "只有語意對", "兩個都錯")


def load(g):
    fs = sorted((EV / f"diag_premask_{g}").glob("*.npz"))
    if not fs: raise ValueError(f"{g}: 沒有輸出")
    Y, F, C = [], [], []
    for f in fs:
        z = np.load(f); m = z["e_y"] >= 0
        Y.append(z["e_y"][m]); F.append(z["same_frac"][m]); C.append(z["clip_cos"][m])
    return np.concatenate(Y), np.concatenate(F), np.concatenate(C), len(fs)


def table(name, Y, F, C, n):
    has = ~np.isnan(F); Y, F, C = Y[has], F[has], C[has]
    L = [f"## {name}({n:,} 場)", "",
         f"分母(有共同視角):同物體 {int((Y==1).sum()):,}、不同物體 {int((Y==0).sum()):,};無共同視角不列入 {int((~has).sum()):,} 條。", ""]
    for cls, lab in ((1, "同物體"), (0, "不同物體")):
        s = Y == cls; N = int(s.sum())
        L += [f"**{lab}(分母 {N:,})**", "", "| CLIP 門檻 t | " + " | ".join(CASES) + " |", "|---|" + "---|" * 4]
        mk = (F == 1) == (cls == 1)
        for t in TS:
            cl = (C >= t) == (cls == 1)
            cnt = [int((s & mk & cl).sum()), int((s & mk & ~cl).sum()), int((s & ~mk & cl).sum()), int((s & ~mk & ~cl).sum())]
            if sum(cnt) != N: raise AssertionError("四種情況加總不等於分母")
            L.append(f"| {t} | " + " | ".join(f"{c:,}({c / N:.1%})" if N else "0" for c in cnt) + " |")
        L.append("")
    return L


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    D = {g: load(g) for g in GROUPS}
    L = ["# 遮罩與語意同時判對的比例(stkb / occb / nb 各自與合計)", "",
         "> ⚠ 只描述邊的分佈,**不代表 3D 實例分割結果**,不可當方法好壞的依據。", "",
         "**用途**:接續 `RESULT_premask_same_sem_all_20261217.md`,看遮罩與 CLIP 兩個判定在同一條邊上的對錯組合。", "",
         f"- 產生:`srp/stage5_gnn/diag_premask_joint_summary.py`({_dt.datetime.now().isoformat(timespec='seconds')});"
         "資料 `data/eval/diag_premask_{stkb,occb,nb}/`(diag_premask_same_sem.py 產出)。", "",
         "## 圖例", "",
         "- **遮罩判定**:同一遮罩視角比例 = 1 → 判同物體;< 1 → 判不同物體。",
         "- **語意判定**:CLIP cosine(正式網路邊特徵第 9 維)≥ t → 判同物體;< t → 判不同物體。t 列 0.8 / 0.85 / 0.9 三個值,不挑單一門檻。",
         "- **判對** = 判定與 e_y(長框多數決標籤,1 同物體/0 不同物體)一致。四欄互斥,加總 = 分母。",
         "- 表內 = 邊數(佔該類分母 %)。同物體與不同物體分開算(同物體邊約多 16 倍)。",
         "- ⚠ occb、nb 的不同物體邊很少(有共同視角 188、35 條),百分比樣本小。", ""]
    for g in GROUPS: L += table(g, *D[g])
    L += table("合計(stkb + occb + nb)", *[np.concatenate([D[g][i] for g in GROUPS]) for i in range(3)], sum(D[g][3] for g in GROUPS))
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))


if __name__ == "__main__":
    main()
