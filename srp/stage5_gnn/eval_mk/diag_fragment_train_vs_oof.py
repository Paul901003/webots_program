#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_fragment_train_vs_oof.py — 碎片邊:網路是「學不起來」還是「推不到新場景」。

★ 新檔(2026-11-27,使用者同意)。只做推論;寫本目錄 RESULT_fragment_train_vs_oof.md。
碎片邊 = 與 diag_fragment_ablation.py 相同定義(v3 合併後碎片的群 ↔ 該物體主實例的群,標籤「該併」、OOF 分數 ≤0.9)。
每條邊的場景:1 個 fold 當測試(OOF 分數);其餘 fold 中當「訓練場」(非驗證場)者 → 用那些 fold 模型打分 = 訓練場分數(取平均)。
fold 切分照 train_v3.py 重建(排序 → GroupKFold(5) → 每 fold 訓練場以 rng(seed*1000+fi), seed=0 抽 10% 當驗證)。
對照(同法):一般「該併」邊、「不該併」邊,各從每 20 場取 1 場的全部邊。
"""
import csv, json, re, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
H = Path(__file__).resolve().parent; R = H.parents[2]; EV = R / "data" / "eval"; S2 = R / "srp" / "stage2_instances"
sys.path.insert(0, str(R / "srp" / "stage5_gnn"))
import train_v3 as T            # noqa: E402
from model_v3 import MergeGNN3  # noqa: E402
scenes = sorted((R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split())
train_of = defaultdict(list); test_of = {}
for fi, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(scenes)), groups=np.array(scenes))):
    s_tr = sorted(np.array(scenes)[tr].tolist())
    rv = np.random.default_rng(0 * 1000 + fi); nv = max(1, int(round(len(s_tr) * 0.1)))
    pick = set(rv.choice(len(s_tr), nv, replace=False).tolist())
    for i, s in enumerate(s_tr):
        if i not in pick: train_of[s].append(fi)
    for i in te: test_of[scenes[i]] = fi
nets, nrms = {}, {}
for fi in range(5):
    ck = torch.load(H.parent / f"ckpt_v3_pbn_lr1e4_fold{fi}_es.pt", map_location=T.DEV, weights_only=False)
    n = MergeGNN3(dim=ck["dim"], layers=ck["layers"]).to(T.DEV); n.load_state_dict(ck["state_dict"]); n.eval(); nets[fi] = n; nrms[fi] = ck["norm"]
P = defaultdict(dict)
for g in ("stkb", "occb", "nb"):
    for r in csv.DictReader(open(S2 / f"pair_score_v3_pbn_lr1e4_{g}.csv")):
        x, y = int(r["gid_x"]), int(r["gid_y"]); P[r["scene"]][(min(x, y), max(x, y))] = (float(r["prob"]), int(r["same_obj"]))


def frag_keys(sc):
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    base = np.load(EV / f"srp_hull_semclusterMKks_r640f16_am1_{g}" / sc / "instances.npz")["labels"]
    post = np.load(EV / f"srp_hull_divB_t101_v3p9_{g}" / sc / "instances.npz")["labels"]
    gz = np.load(EV / "srp_hull_gtbboxgrow_am1" / sc / "instances.npz"); N = len(json.loads(str(gz["build_meta"]))["labelmap"]); gl = gz["labels"]
    comp = defaultdict(set)
    for b in np.unique(base[base > 0]): comp[int(np.unique(post[base == b])[0])].add(int(b))
    by = defaultdict(list)
    for k in comp:
        m = post == k; t = gl[m]; t = t[(t >= 1) & (t <= N)]
        if t.size: by[int(np.bincount(t).argmax())].append((int(m.sum()), k))
    out = set()
    for o, L in by.items():
        if len(L) < 2: continue
        L.sort(reverse=True); mg = comp[L[0][1]]
        for _, k in L[1:]:
            for a in comp[k]:
                for b in mg:
                    e = (min(a, b), max(a, b))
                    if e in P[sc] and P[sc][e][1] == 1 and P[sc][e][0] <= 0.9: out.add(e)
    return out


def scores(sc, fi):
    d = T.load(sc)
    with torch.no_grad():
        p = torch.sigmoid(nets[fi](T.collate([d], nrms[fi]))).cpu().numpy()
    gid = d["n_gid"]
    return {(int(min(gid[s], gid[t])), int(max(gid[s], gid[t]))): float(p[j]) for j, (s, t) in enumerate(zip(d["e_src"], d["e_dst"]))}


G = {k: dict(oof=[], tr=[]) for k in ("碎片邊", "一般該併", "不該併")}
ctrl = set(scenes[::20])
for sc in scenes:
    fk = frag_keys(sc)
    if not fk and sc not in ctrl: continue
    oof = scores(sc, test_of[sc]); trs = [scores(sc, fi) for fi in train_of[sc]]
    for e, (pr, y) in P[sc].items():
        if abs(oof[e] - pr) > 1e-4: raise AssertionError(f"{sc} {e}: OOF 重算 {oof[e]} != {pr}")
        grp = "碎片邊" if e in fk else (("一般該併" if y == 1 else "不該併" if y == 0 else None) if sc in ctrl else None)
        if grp is None: continue
        G[grp]["oof"].append(oof[e]); G[grp]["tr"].append(np.mean([t[e] for t in trs]))
L = ["# 碎片邊:訓練場分數 vs OOF 分數(學不起來?還是推不到新場景?)\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_fragment_train_vs_oof.py`,{datetime.now().isoformat(timespec='seconds')};OOF 分數重算逐條與檔案一致(≤1e-4)。",
     "- 訓練場分數 = 該場在其當訓練場的各 fold 模型分數平均;對照組取每 20 場 1 場。\n",
     "| 邊組 | 邊數 | 訓練場分數 p10 / 中位 / p90 | 訓練場 >0.9 比例 | OOF 分數 p10 / 中位 / p90 | OOF >0.9 比例 |", "|---|---|---|---|---|---|"]
for k, v in G.items():
    a, b = np.array(v["tr"]), np.array(v["oof"])
    if not len(a): continue
    q = lambda x: f"{np.percentile(x,10):.3f} / {np.median(x):.3f} / {np.percentile(x,90):.3f}"
    L.append(f"| {k} | {len(a)} | {q(a)} | {(a>0.9).mean():.3f} | {q(b)} | {(b>0.9).mean():.3f} |")
(H / "RESULT_fragment_train_vs_oof.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
