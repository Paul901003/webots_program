#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_formal_model_results.py — 正式模型(occmalisBCEmpdp005,seed 0)的結果彙整:交叉驗證、損失、物體層級三段、voxel 由誰給標籤。

★ 新檔(2026-12-04,使用者:「補上」正式模型架構與結果文件)。2026-12-06 加 §5 三個 seed 比較(使用者同意補跑 seed 1、2)。唯讀;寫本目錄 RESULT_formal_model_occmalisBCEmpdp005.md。
  架構說明另見 srp/stage5_gnn/DESIGN_formal_model_occmalisBCEmpdp005_20261204.md(手寫,引用本檔數字)。
拿什麼:
  train_meta / loss_curve:srp/stage5_gnn/{train_meta,loss_curve}_occmalisBCEmpdp005_pbn_lr1e4.*
  逐段記錄:data/eval/srp_stage_records_mvssurf/{A_grouping,B_merge_occmalisBCEmpdp005,C_bbox_occmalisBCEmpdp005,C2_bbox_drop50_occmalisBCEmpdp005}{,_groups}.csv
  voxel 組成(4,350 場逐場讀):hull occupancy + 修正殼 srp_hull_mvssurf_r640f16_am1(labels==1)、分群 A srp_hull_semclusterMVSSe2_r640f16_am1_<g>(labels>0 = 進網路的群)、
    最終實例 srp_hull_predbboxgrow_occmalisBCEmpdp005p9_drop50_<g>(1..N 實例、N+1 重疊、N+2 邊界、0 未涵蓋)、GT 網格歸屬 srp_hull_meshowner_am1(owner:0 鬼影、1..K 物體、K+1 多物體接觸)。
一致性(raise):四份網格形狀相同;分群 A 的群 voxel 必在修正殼內;修正殼必在 occupancy 內;owner 在 occupancy 內 ≥ 0。
"""
import csv, json, re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; G5 = H.parent; R = G5.parents[1]; EV = R / "data" / "eval"; D = EV / "srp_stage_records_mvssurf"
TAG = "occmalisBCEmpdp005"; GR = ("stkb", "occb", "nb")
S = (G5 / "scenes_mk_4350.txt").read_text().split()
L = [f"# 正式模型 {TAG}(seed 0)結果\n",
     f"- 產生:`srp/stage5_gnn/eval_mk/gen_formal_model_results.py`,{datetime.now().isoformat(timespec='seconds')};{len(S)} 場(`scenes_mk_4350.txt`)。",
     "- 正式模型 = BCE+MALIS(λ=1)+ 訊息傳遞層 dropout 0.05,v4 5 層,occupancy 圖(使用者 11-30 決定);架構見 `DESIGN_formal_model_occmalisBCEmpdp005_20261204.md`。",
     "- 物體層級真值 = GT 網格歸屬(`srp_hull_meshowner_am1`);接觸面 voxel 不算任何物體;找到 = 寬鬆定義(有任何實例以該物體為主物體;使用者 11-29 定)。\n"]

# 1. 交叉驗證
tm = json.loads((G5 / f"train_meta_{TAG}_pbn_lr1e4.json").read_text())
L += ["## 1. 5-fold 交叉驗證(依場景切)\n", f"- 來源 `srp/stage5_gnn/train_meta_{TAG}_pbn_lr1e4.json`;OOF AUC(只算 y∈{{0,1}} 的邊)早停權重 {tm['oof_auc']['es']:.6f}。",
      f"- 邊總數 {tm['n_edges']},進損失 {tm['n_edges_in_loss']}(其餘 = 任一端無物體或 GEX,不進損失、推論照樣打分)。\n",
      "| fold | 訓練場 | 驗證場 | 測試場 | 早停選到的 epoch | 驗證損失 | 驗證 AUC | 觸發早停的 epoch |", "|---|---|---|---|---|---|---|---|"]
for r in tm["runs"]:
    e = r["es"]; L.append(f"| {r['fold']} | {r['n_train']} | {r['n_val']} | {r['n_test']} | {e['epoch']} | {e['val_loss']:.4f} | {e['val_auc']:.4f} | {e['trigger_epoch']} |")
lc = defaultdict(list)
for r in csv.DictReader(open(G5 / f"loss_curve_{TAG}_pbn_lr1e4.csv")): lc[int(r["fold"])].append((int(r["epoch"]), float(r["train_loss"]), float(r["val_loss"])))
L += ["\n## 2. 損失曲線(驗證最低點與最後一個 epoch)\n", f"- 來源 `srp/stage5_gnn/loss_curve_{TAG}_pbn_lr1e4.csv`;圖 `eval_mk/fig_loss_mpdp005_vs_s0.png`(與無 dropout 的 s0 對照)。",
      "- 訓練損失在 dropout 開啟下計算;驗證損失在 eval 模式(無 dropout)。\n",
      "| fold | 最低點 epoch | 該點訓練損失 | 該點驗證損失 | 最後 epoch | 最後訓練損失 | 最後驗證損失 | 最低點後回升 |", "|---|---|---|---|---|---|---|---|"]
for f, e in sorted(lc.items()):
    e = np.array(e); i = e[:, 2].argmin(); z = e[-1]
    L.append(f"| {f} | {int(e[i,0])} | {e[i,1]:.4f} | {e[i,2]:.4f} | {int(z[0])} | {z[1]:.4f} | {z[2]:.4f} | {z[2]-e[i,2]:+.4f} |")

# 3. 物體層級三段
ST = [("分群 A(進網路前)", "A_grouping"), ("網路合併後", f"B_merge_{TAG}"), ("第一次長框", f"C_bbox_{TAG}"), ("清掉 <50 後重長框(最終)", f"C2_bbox_drop50_{TAG}")]
L += ["\n## 3. 物體層級(逐段)\n", "- 洩漏 = 物體真實 voxel 落在主物體 ≠ 自己的群/實例的比例;>5%/>20%/>50% 只是分布刻度,不是錯誤門檻。碎片節點 = 每物體除代表外、以它為主的群/實例數加總。\n",
      "| 段 | 組 | 物體 | 群/實例 | 沒被找到 | 洩漏 >5% | 洩漏 >20% | 洩漏 >50% | 只有 1 塊的物體 | 碎片節點 | 全鬼影群/實例 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for g in GR:
    for nm, k in ST:
        O = [r for r in csv.DictReader(open(D / f"{k}.csv")) if r["group"] == g]; Q = [r for r in csv.DictReader(open(D / f"{k}_groups.csv")) if r["group"] == g]
        lk = np.array([float(r["leak_pct"]) for r in O]); npt = np.array([int(r["n_parts"]) for r in O])
        L.append(f"| {nm} | {g} | {len(O)} | {len(Q)} | {sum(r['found']=='0' for r in O)} | {int((lk>0.05).sum())} | {int((lk>0.2).sum())} | {int((lk>0.5).sum())} | "
                 f"{int((npt==1).sum())} | {int((npt-1).clip(0).sum())} | {sum(int(r['n_real'])==0 and int(r['n_contact'])==0 for r in Q)} |")

# 4. voxel 由誰給標籤
C = defaultdict(lambda: defaultdict(int)); FIN = defaultdict(lambda: defaultdict(int))
for sc in S:
    g = re.match(r"([a-z]+)\d_", sc).group(1)
    sz = np.load(EV / "srp_hull_mvssurf_r640f16_am1" / sc / "instances.npz"); occ = sz["occupancy"].astype(bool); shell = sz["labels"] == 1
    grp = np.load(EV / f"srp_hull_semclusterMVSSe2_r640f16_am1_{g}" / sc / "instances.npz")["labels"] > 0
    fz = np.load(EV / f"srp_hull_predbboxgrow_{TAG}p9_drop50_{g}" / sc / "instances.npz", allow_pickle=True); fl = fz["labels"]; N = len(json.loads(str(fz["build_meta"]))["labelmap"])
    oz = np.load(EV / "srp_hull_meshowner_am1" / sc / "owner.npz"); ow = oz["owner"]; K = len(json.loads(str(oz["build_meta"]))["labelmap"])   # K = 本場物體數(build_meta.labelmap)
    if not (occ.shape == grp.shape == fl.shape == ow.shape): raise ValueError(f"{sc}: 網格形狀不符")
    if (grp & ~shell).any() or (shell & ~occ).any() or (ow[occ] < 0).any(): raise AssertionError(f"{sc}: 包含關係不符")
    if ow.max() > K + 1: raise AssertionError(f"{sc}: owner 超出 K+1")
    cls = np.where(ow == 0, 0, np.where(ow == K + 1, 2, 1))      # 0 鬼影 1 物體(1..K) 2 接觸(K+1)
    part = {"修正殼上、有群號(進網路)": grp, "修正殼上、無群號(內縮後沒投票)": shell & ~grp, "不在修正殼(內部/鬼影/沒有 MVS 點)": occ & ~shell}
    for pn, m in part.items():
        for ci, cn in ((0, "鬼影"), (1, "物體"), (2, "接觸")): C[(g, pn)][cn] += int((m & (cls == ci)).sum())
        fm = fl[m]; FIN[(g, pn)]["實例"] += int(((fm >= 1) & (fm <= N)).sum()); FIN[(g, pn)]["重疊"] += int((fm == N + 1).sum())
        FIN[(g, pn)]["邊界"] += int((fm == N + 2).sum()); FIN[(g, pn)]["未涵蓋"] += int((fm == 0).sum())
L += ["\n## 4. 每個 voxel 的標籤由誰決定\n",
      "- 網路的節點 = 分群 A 的群(只含修正殼上、有群號的 voxel);網路只對群與群之間的邊打分,合併只改這些 voxel 的群號。其餘 occupancy voxel 的標籤全部由長框(清掉 <50 後重長框)給。",
      "- GT 類別:鬼影 = owner 0(不在任何物體網格實心內);物體 = owner 1..K;接觸 = owner K+1(同時在 ≥2 物體網格內);K = owner build_meta.labelmap 的物體數。\n",
      "| 組 | voxel 來源 | 總數 | GT 物體 | GT 鬼影 | GT 接觸 | 鬼影比例 | 最終:實例 | 最終:重疊 | 最終:邊界 | 最終:未涵蓋 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for g in GR:
    for pn in ("修正殼上、有群號(進網路)", "修正殼上、無群號(內縮後沒投票)", "不在修正殼(內部/鬼影/沒有 MVS 點)"):
        c = C[(g, pn)]; f = FIN[(g, pn)]; t = c["鬼影"] + c["物體"] + c["接觸"]
        L.append(f"| {g} | {pn} | {t} | {c['物體']} | {c['鬼影']} | {c['接觸']} | {c['鬼影']/max(t,1):.1%} | {f['實例']} | {f['重疊']} | {f['邊界']} | {f['未涵蓋']} |")
# 5. 三個 seed(2026-12-06 加;同設定只換 SEED,測試場景相同:GroupKFold 無隨機性,seed 只影響驗證場抽樣、初始化、批次順序、dropout)
SEEDS = [("s0", TAG), ("s1", TAG + "s1"), ("s2", TAG + "s2")]
L += ["\n## 5. 三個 seed 比較(seed 雜訊範圍)\n",
      "- 指令:`SEED=<k> srp/stage5_gnn/run_formal_pipeline.sh occmalisBCEmpdp005s<k>`(k = 1、2;seed 0 = 無後綴)。三份 train_meta 的參數除 seed/tag 外完全相同。",
      "- ⚠ 驗證損失不可跨 seed 比較(各 seed 抽的驗證場不同);跨 seed 只比測試場(OOF)的結果。\n",
      "| seed | OOF AUC | 各 fold 早停 epoch | 訓練分鐘 |", "|---|---|---|---|"]
for sn, t in SEEDS:
    m = json.loads((G5 / f"train_meta_{t}_pbn_lr1e4.json").read_text())
    if m["args"]["seed"] != int(sn[1]): raise AssertionError(f"{t}: seed 不符")
    L.append(f"| {sn} | {m['oof_auc']['es']:.6f} | {', '.join(str(r['es']['epoch']) for r in m['runs'])} | {m['secs']/60:.1f} |")
for stn, pre in (("網路合併後", "B_merge_"), ("清掉 <50 後重長框(最終)", "C2_bbox_drop50_")):
    L += [f"\n### {stn}\n", "| seed | 組 | 物體 | 群/實例 | 沒被找到 | 洩漏 >5% | 洩漏 >20% | 洩漏 >50% | 只有 1 塊的物體 | 碎片節點 | 全鬼影群/實例 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in GR:
        for sn, t in SEEDS:
            O = [r for r in csv.DictReader(open(D / f"{pre}{t}.csv")) if r["group"] == g]; Q = [r for r in csv.DictReader(open(D / f"{pre}{t}_groups.csv")) if r["group"] == g]
            lk = np.array([float(r["leak_pct"]) for r in O]); npt = np.array([int(r["n_parts"]) for r in O])
            L.append(f"| {sn} | {g} | {len(O)} | {len(Q)} | {sum(r['found']=='0' for r in O)} | {int((lk>0.05).sum())} | {int((lk>0.2).sum())} | {int((lk>0.5).sum())} | "
                     f"{int((npt==1).sum())} | {int((npt-1).clip(0).sum())} | {sum(int(r['n_real'])==0 and int(r['n_contact'])==0 for r in Q)} |")
(H / f"RESULT_formal_model_{TAG}.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
