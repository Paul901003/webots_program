#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""samgraph_prompt_edge_summary.py — 彙總 samgraph_prompt_edge_probe.py 的輸出,寫 RESULT md。

讀 data/eval/samgraph_prompt_edge_stkb/<scene>.npz(build_meta 一併列出)。只算 e_y ∈ {0,1} 的邊
(e_y=-1 無物體、-2 GEX 另計)。AUC 以 sklearn roc_auc_score(正類 = 同物體 e_y=1)。
用法: ./samgraph_prompt_edge_summary.py [scene ...](空 = root 下全部) --out <md 路徑>
"""
import argparse, json, datetime as _dt
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / "data" / "eval" / "samgraph_prompt_edge_stkb"


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(set(y.tolist())) == 2 else float("nan")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scenes", nargs="*"); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    fs = [ROOT / f"{s}.npz" for s in a.scenes] if a.scenes else sorted(ROOT.glob("*.npz"))
    Y, WP, WA, MP, MA, NV = [], [], [], [], [], []
    excl = {-1: 0, -2: 0}; metas = set()
    for f in fs:
        z = np.load(f); y = z["e_y"]
        for k in excl: excl[k] += int((y == k).sum())
        m = y >= 0
        wvp, wva = z["wv_prompt"][m], z["wv_auto"][m]
        Y.append(y[m]); WP.append(z["w_prompt"][m]); WA.append(z["w_auto"][m])
        MP.append(np.array([np.nanmean(r) if (~np.isnan(r)).any() else np.nan for r in wvp]))
        MA.append(np.array([np.nanmean(r) if (~np.isnan(r)).any() else np.nan for r in wva]))
        NV.append((~np.isnan(wvp)).sum(1))
        bm = json.loads(str(z["build_meta"])); bm.pop("scene"); bm.pop("when"); metas.add(json.dumps(bm, ensure_ascii=False, sort_keys=True))
    if len(metas) != 1: raise ValueError(f"build_meta 不一致:{len(metas)} 種")
    Y, WP, WA, MP, MA, NV = map(np.concatenate, (Y, WP, WA, MP, MA, NV))
    nP, nN = int((Y == 1).sum()), int((Y == 0).sum())
    okp = ~np.isnan(WP); both = okp & ~np.isnan(WA)
    L = [f"# SAM-Graph 式點 prompt 邊分數 vs 全自動遮罩邊分數(stkb {len(fs)} 場)", "",
         f"- 產生:`srp/stage5_gnn/samgraph_prompt_edge_summary.py`({_dt.datetime.now().isoformat(timespec='seconds')});"
         f"來源 `data/eval/samgraph_prompt_edge_stkb/`(`samgraph_prompt_edge_probe.py`)。",
         f"- 場景:{', '.join(f.stem for f in fs)}", f"- build_meta(各場相同,去掉 scene/when):`{next(iter(metas))}`", "",
         "## 圖例(欄位定義)", "",
         "- **命名**:「邊分數」= 論文原名 edge weight(圖論用語:圖上這條邊帶的值),內容是同物體分數。本探測只對應論文「直接拿它判斷」的用法(表 3 w/o GNN、附錄 H Graph partition),**不回答**它當 GNN 輸入時的貢獻。",
         "- **一條邊** = 一對相鄰的語意分群實例 (a, b)(`gnn_graph_mvssurf_occ` 的邊)。",
         "- **單視角分數** = 兩實例遮罩 A、B 的重疊像素數 ÷ 較小那張的像素數(= max(|A∩B|/|A|, |A∩B|/|B|)),無單位、0～1;1 = 小的整張落在大的裡面,0 = 不重疊。",
         "- **邊分數(w)** = 兩實例都看得到的視角上,單視角分數的加權平均(各視角的平均係數 c_v——點 prompt:c_v = 2D 距離 × 兩張遮罩 iou_pred;全自動:c_v = 2D 距離)。",
         "- **w_prompt**:A、B 為實例可見區域取 5 點 → MobileSAMv2 點 prompt 新出的遮罩。**w_auto**:A、B 為 instances.json 記的該實例全自動來源遮罩聯集。",
         "- **AUC**(0.5～1):隨機抽一條同物體邊與一條不同物體邊,同物體那條分數較高的機率;0.5 = 亂猜。",
         "- **同物體平均 / 不同物體平均**:該類邊的 w 平均(0～1)。",
         "- **≥0.5 / ≥0.9 欄**:w 達門檻的邊數 / 該類邊總數。",
         "- **NaN**:兩實例沒有任何一個視角都有 ≥100 像素可見區域,依 SAM-Graph 規則不給 prompt,分數算不出來。", "",
         "## 分母與排除", "",
         "| 項目 | 邊數 | 同物體 | 不同物體 |", "|---|---|---|---|",
         f"| e_y ∈ {{0,1}} 全部 | {len(Y)} | {nP} | {nN} |",
         f"| 有 w_prompt(兩實例有共同可見視角) | {int(okp.sum())} | {int((okp & (Y == 1)).sum())} | {int((okp & (Y == 0)).sum())} |",
         f"| w_prompt 與 w_auto 都有 | {int(both.sum())} | {int((both & (Y == 1)).sum())} | {int((both & (Y == 0)).sum())} |",
         f"| 沒有 w_prompt(NaN) | {int((~okp).sum())} | {int((~okp & (Y == 1)).sum())} | {int((~okp & (Y == 0)).sum())} |", "",
         f"另外排除:e_y=-1(無物體){excl[-1]} 條、e_y=-2(GEX){excl[-2]} 條。", "",
         "## AUC(正類 = 同物體)", "",
         "| 邊集合 | 分數 | 邊數 | AUC |", "|---|---|---|---|",
         f"| 兩者都有 | w_prompt(加權平均,c=距離×iou×iou) | {int(both.sum())} | {auc(Y[both], WP[both]):.4f} |",
         f"| 兩者都有 | w_auto(加權平均,c=距離) | {int(both.sum())} | {auc(Y[both], WA[both]):.4f} |",
         f"| 兩者都有 | w_prompt 不加權平均 | {int(both.sum())} | {auc(Y[both], MP[both]):.4f} |",
         f"| 兩者都有 | w_auto 不加權平均 | {int(both.sum())} | {auc(Y[both], MA[both]):.4f} |",
         f"| 全部 e_y∈{{0,1}},NaN 記 0(論文規則) | w_prompt | {len(Y)} | {auc(Y, np.nan_to_num(WP)):.4f} |",
         f"| 全部 e_y∈{{0,1}},NaN 記 0(論文規則) | w_auto | {len(Y)} | {auc(Y, np.nan_to_num(WA)):.4f} |", "",
         "## 分佈(兩者都有的邊)", "",
         "| 分數 | 同物體平均 | 不同物體平均 | 同物體 ≥0.5 | 不同物體 ≥0.5 | 同物體 ≥0.9 | 不同物體 ≥0.9 |", "|---|---|---|---|---|---|---|"]
    for nm, W in (("w_prompt", WP), ("w_auto", WA)):
        p, n = W[both & (Y == 1)], W[both & (Y == 0)]
        L.append(f"| {nm} | {p.mean():.3f} | {n.mean():.3f} | {int((p >= .5).sum())}/{len(p)} | {int((n >= .5).sum())}/{len(n)} | "
                 f"{int((p >= .9).sum())}/{len(p)} | {int((n >= .9).sum())}/{len(n)} |")
    L += ["", f"共同可見視角數(有 w_prompt 的邊):中位數 {int(np.median(NV[okp]))}、最小 {int(NV[okp].min())}、最大 {int(NV[okp].max())}。", ""]
    Path(a.out).write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
