# 訓練方法比較：學習率 → precise BN → 損失函數

腳本：`srp/stage5_gnn/compare_cv4.py`；訓練：`run_methods_queue.py`（train_cv3／train_cv4）；圖：`fig_cv4_curves.png`、`fig_cv4_valbce.png`（plot_cv4.py）。
資料：4667 場、29074 對（負例 4448、正例 24626）；**排除 nb6_scene0111、nb6_scene0056**。
共同設定：model_v2、plateau（N=5、factor 0.5）、早停 P=10 權重、5-fold GroupKFold（依場景）、各 fold 訓練場抽 10% 驗證；各組切分相同。⚠ 每組 1 個種子。

## 表 1 學習率（plateau、BCE、無 precise BN；逐 fold 測試 AUC）

| 學習率 | tag | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 平均 |
|---|---|---|---|---|---|---|---|
| lr 1e-4 | v2cv3_B_lr1e4 | 0.9923 | 0.9899 | 0.9881 | 0.9902 | 0.9907 | 0.9902 |
| lr 3e-4 | v2cv3_B | 0.9911 | 0.9912 | 0.9916 | 0.9914 | 0.9924 | 0.9915 |
| lr 1e-3 | v2cv3_B_lr1e3 | 0.9935 | 0.9904 | 0.9927 | 0.9931 | 0.9931 | 0.9926 |

規則（事先訂）：平均最高者；與 3e-4 差 < 0.0005 則用 3e-4 → 選 1e-3。

## 表 2 各方法逐 fold（lr 1e-3）

| 方法 | tag | 項目 | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 | 平均 |
|---|---|---|---|---|---|---|---|---|
| BCE、無 precise BN | v2cv3_B_lr1e3 | 測試 AUC | 0.9935 | 0.9904 | 0.9927 | 0.9931 | 0.9931 | 0.9926 |
| BCE、無 precise BN | v2cv3_B_lr1e3 | 早停 epoch | 24 | 15 | 17 | 17 | 35 | — |
| BCE、無 precise BN | v2cv3_B_lr1e3 | 選點驗證損失（本組損失） | 0.0676 | 0.0804 | 0.0634 | 0.0674 | 0.0497 | — |
| BCE、無 precise BN | v2cv3_B_lr1e3 | 選點後抖動（本組損失） | 0.0137 | 0.0153 | 0.0096 | 0.0061 | 0.0060 | 0.0101 |
| BCE＋precise BN（對照） | v2cv4_pbn | 測試 AUC | 0.9928 | 0.9911 | 0.9900 | 0.9937 | 0.9934 | 0.9922 |
| BCE＋precise BN（對照） | v2cv4_pbn | 早停 epoch | 18 | 16 | 7 | 22 | 21 | — |
| BCE＋precise BN（對照） | v2cv4_pbn | 選點驗證損失（本組損失） | 0.0616 | 0.0751 | 0.0641 | 0.0710 | 0.0486 | — |
| BCE＋precise BN（對照） | v2cv4_pbn | 選點後抖動（本組損失） | 0.0054 | 0.0040 | 0.0061 | 0.0031 | 0.0029 | 0.0043 |
| α 加權 BCE＋precise BN | v2cv4_abce | 測試 AUC | 0.9928 | 0.9920 | 0.9908 | 0.9908 | 0.9936 | 0.9920 |
| α 加權 BCE＋precise BN | v2cv4_abce | 早停 epoch | 23 | 19 | 11 | 15 | 15 | — |
| α 加權 BCE＋precise BN | v2cv4_abce | 選點驗證損失（本組損失） | 0.0290 | 0.0351 | 0.0274 | 0.0351 | 0.0238 | — |
| α 加權 BCE＋precise BN | v2cv4_abce | 選點後抖動（本組損失） | 0.0028 | 0.0027 | 0.0047 | 0.0049 | 0.0019 | 0.0034 |
| focal γ2 α_neg0.25＋precise BN | v2cv4_focal | 測試 AUC | 0.9905 | 0.9895 | 0.9921 | 0.9922 | 0.9950 | 0.9919 |
| focal γ2 α_neg0.25＋precise BN | v2cv4_focal | 早停 epoch | 23 | 7 | 17 | 22 | 26 | — |
| focal γ2 α_neg0.25＋precise BN | v2cv4_focal | 選點驗證損失（本組損失） | 0.0081 | 0.0092 | 0.0062 | 0.0076 | 0.0065 | — |
| focal γ2 α_neg0.25＋precise BN | v2cv4_focal | 選點後抖動（本組損失） | 0.0002 | 0.0008 | 0.0007 | 0.0004 | 0.0004 | 0.0005 |

⚠ 驗證損失與抖動是各組自己的損失，abce／focal 刻度與 BCE 不同，只有前兩列（都是 BCE）可互比。

## 表 3 與對照（BCE＋precise BN）逐 fold 配對

| 方法 | AUC 高於對照 | 低於 | 相同（4 位小數） | 平均差 |
|---|---|---|---|---|
| BCE、無 precise BN | 2/5 | 3/5 | 0/5 | +0.0004 |
| α 加權 BCE＋precise BN | 3/5 | 1/5 | 1/5 | -0.0002 |
| focal γ2 α_neg0.25＋precise BN | 2/5 | 3/5 | 0/5 | -0.0003 |

## 表 4 誤併對齊（各組門檻調到誤併 = 對照在 0.9 的 174 對）後的漏併

| 方法 | 對齊門檻 | 誤併 | 漏併 | 門檻 0.9 誤併 | 門檻 0.9 漏併 |
|---|---|---|---|---|---|
| BCE、無 precise BN | 0.9340 | 174 / 4448 | 914 / 24626 | 203 | 711 |
| BCE＋precise BN（對照） | 0.8998 | 174 / 4448 | 834 / 24626 | 174 | 837 |
| α 加權 BCE＋precise BN | 0.7071 | 174 / 4448 | 1159 / 24626 | 103 | 2375 |
| focal γ2 α_neg0.25＋precise BN | 0.8077 | 174 / 4448 | 1154 / 24626 | 76 | 3364 |

## 佇列決策原文（logs_train_full/methods_queue.log）

```
# methods queue start 2026-11-18 03:57:47
=== ./train_cv4.py --mode full --tag smoke_cv4 --lr 3e-4 --sched plateau --epochs 3 --precise-bn --loss focal 04:13:18
[1] lr 3e-4: fold AUC 0.9911 0.9912 0.9916 0.9914 0.9924 平均 0.9915
[1] lr 1e-3: fold AUC 0.9935 0.9904 0.9927 0.9931 0.9931 平均 0.9926
[1] lr 1e-4: fold AUC 0.9923 0.9899 0.9881 0.9902 0.9907 平均 0.9902
[1] 選定 lr 1e-3（最高 1e-3；規則：與 3e-4 差 <0.0005 用 3e-4）
=== ./train_cv4.py --mode cv --tag v2cv4_pbn --lr 1e-3 --sched plateau --precise-bn 04:13:45
[2] 抖動 無/有 precise BN：0.0137/0.0054 0.0153/0.0040 0.0096/0.0061 0.0061/0.0031 0.0060/0.0029；變小 5/5
[2] 測試 AUC 無 0.9926 有 0.9922（差 -0.0004）→ 採用 precise BN：True
=== ./train_cv4.py --mode cv --tag v2cv4_abce --lr 1e-3 --sched plateau --loss abce --precise-bn 04:58:15
=== ./train_cv4.py --mode cv --tag v2cv4_focal --lr 1e-3 --sched plateau --loss focal --precise-bn 05:42:45
[3] v2cv4_pbn: fold AUC 0.9928 0.9911 0.9900 0.9937 0.9934 平均 0.9922
[3] v2cv4_abce: fold AUC 0.9928 0.9920 0.9908 0.9908 0.9936 平均 0.9920
[3] v2cv4_focal: fold AUC 0.9905 0.9895 0.9921 0.9922 0.9950 平均 0.9919
ALLDONE_METHODS
```
