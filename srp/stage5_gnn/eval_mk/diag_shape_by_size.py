#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_shape_by_size.py — 不同大小的群,形狀向量(PointNet 輸出)對網路判斷有沒有區分力:替換測試。

★ 新檔(2026-11-27,使用者同意做法)。只做推論;寫本目錄 RESULT_shape_by_size.md。
做法:每場用 OOF fold 的 v3 es 模型(fold 切分同 train_v3.py)。群依 voxel 數分區間。
  對每個區間:把該場所有落在此區間的群,其 PointNet 形狀向量(model.enc_pts 輸出,128 維)換成「此 fold、此區間」的平均向量,
  其餘輸入(CLIP、純量、邊特徵、圖)不動,重算分數。只看至少一端在此區間的邊(標籤 0/1)。
  指標:分數平均絕對變化、分數 >0.9 判定改變的邊比例、AUC(換前 / 換後)。
  區間平均向量 = 第一輪在同一批場景上、同 fold 模型算出的該區間形狀向量平均。
場景:每 5 場取 1 場(scenes_mk_4350.txt 排序後)。
⚠ 換成平均向量的輸入訓練時沒出現過,只看相對變化。
"""
import csv, sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
H = Path(__file__).resolve().parent; R = H.parents[2]; S2 = R / "srp" / "stage2_instances"
sys.path.insert(0, str(R / "srp" / "stage5_gnn"))
import train_v3 as T            # noqa: E402
from model_v3 import MergeGNN3  # noqa: E402
BINS = [(1, 1), (2, 2), (3, 3), (4, 5), (6, 10), (11, 20), (21, 50), (51, 10**9)]
bname = lambda b: f"{b[0]}" if b[0] == b[1] else (f"{b[0]}–{b[1]}" if b[1] < 10**9 else f">{b[0]-1}")
scenes = sorted((R / "srp/stage5_gnn/scenes_mk_4350.txt").read_text().split())
test_of = {}
for fi, (tr, te) in enumerate(GroupKFold(n_splits=5).split(np.zeros(len(scenes)), groups=np.array(scenes))):
    for i in te: test_of[scenes[i]] = fi
nets, nrms = {}, {}
for fi in range(5):
    ck = torch.load(H.parent / f"ckpt_v3_pbn_lr1e4_fold{fi}_es.pt", map_location=T.DEV, weights_only=False)
    n = MergeGNN3(dim=ck["dim"], layers=ck["layers"]).to(T.DEV); n.load_state_dict(ck["state_dict"]); n.eval(); nets[fi] = n; nrms[fi] = ck["norm"]


def forward(net, d, override=None):
    hp = net.enc_pts(d["n_x"], d["n_batch"], d["n_nodes"])
    if override is not None:
        idx, vec = override; hp = hp.clone(); hp[idx] = vec
    h = net.fuse(torch.cat([hp, net.enc_clip(d["n_clip"]), d["n_scalar"]], 1))
    ea = d["e_feat"].repeat_interleave(2, 0)
    for cv, bn in zip(net.convs, net.bns):
        h = torch.relu(bn(cv(h, d["edge_index"], ea)))
    hu, hv = h[d["e_src"]], h[d["e_dst"]]
    return torch.sigmoid(net.head(torch.cat([hu + hv, (hu - hv).abs(), net.enc_e(d["e_feat"])], 1)).squeeze(1)), hp


sel = scenes[::5]
S = {}
for sc in sel:
    raw = T.load(sc); S[sc] = (raw, (np.diff(raw["n_ptr"])).astype(int))
# 第一輪:每 fold、每區間的平均形狀向量
acc = defaultdict(lambda: [None, 0])
with torch.no_grad():
    for sc in sel:
        raw, nsz = S[sc]; fi = test_of[sc]; d = T.collate([raw], nrms[fi]); _, hp = forward(nets[fi], d)
        for b in BINS:
            m = torch.as_tensor((nsz >= b[0]) & (nsz <= b[1]), device=T.DEV)
            if m.any():
                s = hp[m].sum(0); a = acc[(fi, b)]; a[0] = s if a[0] is None else a[0] + s; a[1] += int(m.sum())
MEAN = {k: v[0] / v[1] for k, v in acc.items()}
res = defaultdict(lambda: dict(y=[], p0=[], p1=[]))
with torch.no_grad():
    for sc in sel:
        raw, nsz = S[sc]; fi = test_of[sc]; d = T.collate([raw], nrms[fi]); p0, _ = forward(nets[fi], d)
        y = raw["e_y"]; es, ed = raw["e_src"], raw["e_dst"]
        for b in BINS:
            inb = (nsz >= b[0]) & (nsz <= b[1])
            if not inb.any() or (fi, b) not in MEAN: continue
            emask = (inb[es] | inb[ed]) & (y >= 0)
            if not emask.any(): continue
            p1, _ = forward(nets[fi], d, (torch.as_tensor(np.where(inb)[0], device=T.DEV), MEAN[(fi, b)]))
            r = res[b]; r["y"] += y[emask].tolist(); r["p0"] += p0.cpu().numpy()[emask].tolist(); r["p1"] += p1.cpu().numpy()[emask].tolist()
L = ["# 不同大小的群:形狀向量替換測試\n", f"- 產生:`srp/stage5_gnn/eval_mk/diag_shape_by_size.py`,{datetime.now().isoformat(timespec='seconds')};{len(sel)} 場(每 5 場取 1)。",
     "- 每區間:該區間所有群的形狀向量換成同 fold 同區間平均,其他輸入不動;只看至少一端在此區間、標籤 0/1 的邊。\n",
     "| 群大小(voxel) | 邊數 | 該併 | 不該併 | 分數平均絕對變化 | >0.9 判定改變的比例 | AUC 換前 | AUC 換後 | AUC 變化 |", "|---|---|---|---|---|---|---|---|---|"]
for b in BINS:
    r = res[b]
    if not r["y"]: continue
    y, a0, a1 = np.array(r["y"]), np.array(r["p0"]), np.array(r["p1"])
    auc = lambda p: roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")
    L.append(f"| {bname(b)} | {len(y)} | {int(y.sum())} | {int((y==0).sum())} | {np.abs(a1-a0).mean():.4f} | {((a0>0.9)!=(a1>0.9)).mean():.4f} | {auc(a0):.4f} | {auc(a1):.4f} | {auc(a1)-auc(a0):+.4f} |")
(H / "RESULT_shape_by_size.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
