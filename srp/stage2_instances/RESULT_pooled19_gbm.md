# 19 欄(11 單對 + 8 鄰域)的配對層級 AUC

產生腳本:`srp/stage2_instances/gbm_pair_score_pooled.py`  特徵來源:`pair_feats_pooled19.csv`(階段 1 `build_pair_features.py`)  日期:2026-10-10

⚠ **本檔只到配對層級。** AUC 高不代表端到端好 —— 合併有傳遞性,必須走階段 3(`merge_gbm_guard.py` 掃 θ ＋ `eval_surface.py`)在可比操作點比才算兌現。


## 四個變體的設定(模型/特徵/超參完全相同,只有權重不同)

`HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=4, random_state=0)`,loss=`log_loss`(預設),11 個特徵:`span_frac`,`nest_or`,`nest_dir`,`cont_med`,`covis`,`div_min`,`div_max`,`nvox_min`,`nvox_max`,`nvox_ratio`,`bnd_njump_deg`,`deg_min`,`deg_max`,`nb_span_max_min`,`nb_span_max_max`,`nb_div_min_min`,`nb_div_min_max`,`comp_n_grp`,`comp_n_vox`

| 變體 | `class_weight` | `sample_weight` | 一筆資料的權重 |
|---|---|---|---|
| V0 | `None` | 無 | 每一**對** = 1(現行做法,只是資料變多) |
| V1 | `'balanced'` | 無 | 正 N/(2·N_pos)、負 N/(2·N_neg) |
| V2 | `None` | `1/該場對數` | 每一**場**等權 |
| V3 | `'balanced'` | `1/該場對數` | 兩者相乘 |

## 母體(分母)

| 母體 | 場數 | 對數 | 正類 | 負類 | 負佔比 |
|---|---|---|---|---|---|
| 全體(三組混合) | 4669 | 29091 | 24643 | 4448 | 15.290% |
| stkb(堆疊) | 1560 | 12104 | 7908 | 4196 | 34.666% |
| occb(遮擋) | 1539 | 8299 | 8164 | 135 | 1.627% |
| nb(單純) | 1570 | 8688 | 8571 | 117 | 1.347% |
| stkb 的 1267 場子集(與現行模型同母體) | 1267 | 9933 | 6509 | 3424 | 34.471% |

## AUC(5-fold GroupKFold out-of-fold,按【場】切)

| 母體 | 場數 | 對數 | V0 | V1 | V2 | V3 | 最佳 |
|---|---|---|---|---|---|---|---|
| 全體(三組混合) | 4669 | 29091 | 0.9809 | **V0** |
| stkb(堆疊) | 1560 | 12104 | 0.9785 | **V0** |
| occb(遮擋) | 1539 | 8299 | 0.9397 | **V0** |
| nb(單純) | 1570 | 8688 | 0.9253 | **V0** |
| stkb 的 1267 場子集(與現行模型同母體) | 1267 | 9933 | 0.9799 | **V0** |

## 變體 vs V0 的差(cluster bootstrap 按【場】重抽 2000 次,種子 0)

> ⚠ 與 `auc_bootstrap_ci.py` 不同:那支按【對】重抽(其檔首標明「區間是下限」),本檔按【場】重抽 → 區間更寬更保守,**兩者數字不可互相比較**。

| 母體 | 比較 | AUC 差 | 95% 信賴區間 | 顯著? | 有效重抽次數 |
|---|---|---|---|---|---|

## 對照:現行模型(stkb 293 場訓練 → 1267 場 held-out)

> 基準一致性:只在 **stkb 的 1267 場子集** 上比。混合訓練的 stkb 母體是全 1560 場(293+1267),與現行模型的 1267 場不同,直接比會換掉分母。

| 比較 | 對數 | AUC | 差(混合 − 現行) | 95% 信賴區間 | 顯著? | 有效重抽次數 |
|---|---|---|---|---|---|---|
| 現行模型(單一模型,非 OOF) | 9933 | 0.9576 | — | — | — | — |
| 混合訓練 V0(OOF) | 9933 | 0.9799 | +0.0223 | [+0.0182, +0.0266] | **是**(不含 0) | 2000/2000 |

⚠ 兩者不是同一種估計:現行模型是**單一模型**對未見場的預測;混合訓練是 **5-fold OOF**。OOF 每個 fold 只用 4/5 的資料訓練,這一點對混合訓練不利,屬保守比較。

## 一致性斷言(本檔執行時全數通過,否則 raise)

| 斷言 | 內容 |
|---|---|
| 列數 / 場數 | 29091 對 / 4669 場 |
| 特徵欄 | 等於 11 個特徵;`group`/`scene`/`y`/`n_pairs_scene` **不得**進特徵矩陣 |
| fold | 每個 fold 的 train/test 場景交集 = 0 |
| OOF | 每一對恰好被預測 1 次,且無 NaN |
| 缺值 | `bnd_njump_deg` 缺 22596 對(77.674%),逐 fold 以**該 fold 訓練列**的中位數填補;其餘 10 個特徵若缺值即 raise |

## 排除項(明列)

| 項目 | 數值 |
|---|---|
| GEX(`skillet_lid`/`windex_bottle`/`colored_wood_blocks`/`dice`) | 上游 `diag_nest_signal.py` 已排除 `obj_of` 落在 GEX 的配對(見 `RESULT_pair_learnability_stageA.md` 的排除項)。另外三組場景裡 **GEX 物體數實測為 0**(`RESULT_surface.md` 的排除項,九個 root ＋ 三支參照值 CSV 皆有斷言) |
| 其他過濾 | **無**。四份 CSV 的每一對都進訓練與評估 |
| `bnd_njump_deg` 缺值 | 22596 對(77.674%)。**不剔除**,逐 fold 以該 fold 訓練列的中位數填補。缺值原因是既有設計:交界 < 5 voxel 或梯度退化(`diag_pair_learnability.scene_feats()`) |
| 沒有候選對的場 | occb 101 場、nb 126 場【合法地】沒有 3D 連通相鄰對(已逐場驗證 conn3d==0),因此不在母體內 —— 這不是過濾,是這些場沒有要判斷的對 |
