# srp/ 結果檔索引(共 386 份)

產生腳本:`srp/gen_result_index.py`(唯讀,不跑任何評估、不改既有檔)。

- **A 類 48 份**:人工撰寫的分析。`母體` 與 `一句話結論` 兩欄是**我逐份讀過後人工撰寫的概括,不是檔案原句**;有爭議以原檔為準。其餘欄位由腳本當場從檔案與 `git log` 抓。
- **B 類 338 份**:`RESULT_match_eval*`,機器自動產的逐 root 對應式評估。全部欄位由腳本從每份檔的「## 分組彙總」表的 `all` 列解析,**沒有人工撰寫的欄位**。

⚠ 各份的母體、hull root、資料集都不同,**跨份比較前必須逐項核對基準**。

---

## A 類 —— 人工撰寫的分析(48 份)

| 階段 | 檔案 | 行數 | 最後 commit | hash | 母體 | 一句話結論(人工撰寫) |
|---|---|---|---|---|---|---|
| 總覽 | `srp/RESULT_END2END.md` | 957 | 2026-10-12 | `99248ed` | 平衡資料集 4898 場 / 22576 GT 物體 | 拍攝 → 三維實例分割的步驟 0~8 全流程結果;所有數量/比例/誤差每次從來源重算,十個一致性檢查不過就 raise,並實際執行 test_carve.py。 |
| 總覽 | `srp/RESULT_table_notes.md` | 25 | 未commit | `—` | 表1 舊 367 場 / 表2 舊 364 場 | 兩張報告用總體表(混群程度、hull 準度)的分母 / 基準 / provenance / 排除項註記。 |
| Stage2 實例 | `srp/stage2_instances/ANALYSIS_cooc_ablation.md` | 53 | 2026-09-15 | `6c3e38d` | 1 場(stack4_scene0020,GT=4) | cooc 三參數(α 幾何權重 / eps 鄰域 / min 成核)27 組合消融:α≥0.6 或 eps≥0.20 時高處方塊被併回,只有 α≤0.4 且 eps=0.10 穩定分得出來。 |
| Stage2 實例 | `srp/stage2_instances/ANALYSIS_cooc_eps_permesh.md` | 25 | 2026-09-15 | `6c3e38d` | 60 場(stack3/4/5),α=0.25 min=20 | eps 0.10→0.20:過切從 1.95 降到 0.52 群/場,但漏檢從 0.50 升到 0.98 個/場;instance 語意相似度平均 0.936→0.965。取捨,無免費午餐。 |
| Stage2 實例 | `srp/stage2_instances/ANALYSIS_cooc_timing.md` | 22 | 2026-09-15 | `6c3e38d` | 舊資料集 367 場 | voxel_cooccur_split(eps=0.15 α=0.25 min=20)每場平均 1.47 s(0.41~6.27),全 367 場共 539 s。 |
| Stage2 實例 | `srp/stage2_instances/ANALYSIS_donut_vs_orig_purity.md` | 15 | 2026-09-15 | `6c3e38d` | 舊資料集 303 場 | ⚠ **grep 全 repo 找不到產生腳本、無法重建** → 依 provenance 規則不採用其數字(混群 27% vs 31%)。要混群程度請用 srp/RESULT_table_cluster_mixing.csv。 |
| Stage2 實例 | `srp/stage2_instances/ANALYSIS_semgroup_vs_voxelgroup.md` | 84 | 2026-09-15 | `6c3e38d` | 舊資料集 367 場 × 5 個 α | 扣掉夾爪/手臂群後物體語意群平均 11.4 個/場;voxel 群隨 α 1.0→0.0 從 4.0 增到 6.6,語意/voxel 比值 2.82×→1.73×。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_avgdis_scale.md` | 32 | 2026-10-08 | `7796d2a` | nb/occb/stkb 各前 50 場 / 各 150 GT 物體 | s_pred/s_gt 中位 0.978~1.005 → MapAnything 式 avg_dis 正規化在本資料近乎 no-op,做了反而會遮蓋「殼系統性膨脹」這個真實誤差。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_c1_pooled_merge.md` | 160 | 2026-10-10 | `e6a6278` | 4604 場 / 21095 GT 物體(沒分開率分母 = stkb 的 1995 on 對) | 混合訓練(三類 4669 場)vs 只用 stkb 293 場:可比操作點沒分開率低 3.0~3.4pt;occb/nb 找到率已飽和,過切/物體降 19.5~64.7%。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_diag_donut_oversplit.md` | 66 | 2026-10-04 | `da97e44` | 294 場 / 3528 視角 / 64448 kept 遮罩 | 67.00% 的 kept 遮罩是子遮罩、父遮罩被挖掉面積中位 74.7%;過切群的來源遮罩 89.8% 是子遮罩(1.47× 富集)。⚠ 這是關聯不是因果,要 A/B 才能確立。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_divB_span_thr_old303.md` | 121 | 2026-10-04 | `da97e44` | 舊資料集 303 場 / 1090 GT 物體 | SPAN_THR 0.60→0.99 在舊資料集同樣 **0 新增漏檢**(9 個 θ 全部),但舊資料集已飽和(θ=0.50 時找到率 99.8%)→ 看不出效益,維持 0.60。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_divB_span_thr_stkb1562.md` | 153 | 2026-10-04 | `da97e44` | stkb 全量 1562 場 / 7564 GT 物體 | SPAN_THR=0.99 在全量同樣 0 新增漏檢(三母體 19431 個 (場,θ) 組合、0 場變差);定案 SP=0.99 + θ=0.60 = 找到率 95.4% / 過切 0.122 / 沒分開 13.6%。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_divB_span_thr_sweep.md` | 276 | 2026-10-04 | `da97e44` | stkb 294 場 / 1481 GT 物體 / 567 on 對 | SPAN_THR 0.60→0.99 是**曲線整條左下移**(三條共用同一 θ=0 起點),不是操作點移動;SP0.99 θ0.60 對 SP0.60 θ0.40 三軸同時勝(+5.0pt / −34% / −13.0pt)。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_divB_theta_sweep_3views_v2.md` | 120 | 2026-10-04 | `da97e44` | stkb 294 場 × 三組視角(base / el30 / el20) | el30 vs el20 是唯一單變因比較,**互有勝負、差距小** → 「矮堆疊物分不開是因低仰角影像不足」不成立;NK 兩組勝 base 但有三個混淆變因,不可歸因仰角。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_donut_ab.md` | 81 | 2026-10-04 | `da97e44` | stkb 294 場 / 1481 GT 物體 / 567 on 對 | donut 關掉:過切/物體 0.901→0.153(降 83.1%)但找到率 98.2%→79.2%、沒分開率 4.6%→54.3% → **donut 是必要的**;瓶頸 100% 在 div 合併那一步。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_feat_ablation_neighbor.md` | 85 | 2026-10-10 | `38e87b8` | 26920 對 / 4376 場(正 23244 / 負 3676) | 11 特徵 OOF AUC 0.9752;加 8 個手工鄰域特徵 → 0.9827(+0.0075,bootstrap 區間不含 0);逐一移除顯著的只有 span_frac/covis/div_min/div_max/cont_med/nvox_max 六個。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_gbm_scenecv.md` | 66 | 2026-10-11 | `1cf2945` | 29091 對 / 4669 場 | GBM 11 欄、與 GNN 完全相同的 5-fold 切分:OOF AUC **0.973725**。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_gbm_scenecv19.md` | 74 | 2026-10-11 | `1cf2945` | 29091 對 / 4669 場 | GBM 19 欄(11 單對 + 8 鄰域)、與 GNN 完全相同的 5-fold 切分:OOF AUC **0.981598**。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_geom3d.md` | 206 | 2026-10-10 | `0cac007` | 4604 場 / 21095 GT 物體(沒分開率分母 = stkb 1995 on 對) | 逐物體三維 precision/recall/F@τ 與 RMSE:GBM 機率>0.70 的 F@5mm 0.6867 最高、真實→預測 RMSE 7.192mm 最低;不合併雖找到率 99.7% 但 RMSE 11.358mm、過切 1.021。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_hull_vote_reassign_eval.md` | 41 | 2026-09-16 | `4db241b` | 舊資料集 303 場(⚠ 作廢) | ⚠ **檔首自標作廢**(2026-09-16 使用者指正):用錯指標、各線用自己 hull 當宇宙跨胖瘦不可比。僅保留為錯誤示範,不可據此比較。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_leak_nosep_tables.md` | 92 | 2026-09-16 | `f839d3e` | 303 多物場 / stack 29 on 對 | 定案指標(per-object 洩漏% / 沒分開率 / 受污染 inst 純度)的 12 方法 2×2×3 完整格(胖瘦 hull × 中心/footprint 投票 × 三種 reassign);判準看 leak%,`separated` 不是判準。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_merge_ladder5.md` | 207 | 2026-10-11 | `1cf2945` | stkb held-out 1268 場(排除 common294) | 合併決策五法(不合併 / 手工門檻 / GBM 11 欄 / GBM 19 欄 / GNN voxel 點雲):可比操作點上 GNN 沒分開率比 GBM 低 2.3~4.9pt,且找到率同時較高。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_merge_ladder5_full.md` | 209 | 2026-10-11 | `9482a4b` | stkb 全量 1562 場 / 7564 GT 物體 / 2562 on 對 | 同五法但不排除 common294:排序不變、三條曲線各降約 0.2pt(過切 0.075 時 12.0% / 10.7% / 7.1%)。⚠ 方法 2 的門檻是看著那 294 場挑的 → **不是完全對等的比較**。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_merge_object_level.md` | 275 | 2026-09-15 | `6c3e38d` | 舊資料集 303 場 / 1052 GT 物體 / 29 on 對 | 合併方案兩軸評估:divB θ=0.6 的重建 found@0.7 = 0.900 與 span3d 打平,堆疊分離 0.62 是 span3d(0.24)的 2.6 倍 → 法向多樣性 div 把取捨前緣整條推外。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_methods_compare.md` | 112 | 2026-10-10 | `0cac007` | 4604 場 / 21095 GT 物體(沒分開率分母 = stkb 1995 on 對) | 三法全資料對照:① 不合併 99.7% / 過切 1.021 / 沒分開 3.4%;② 手工規則 98.7% / 0.131 / 13.8%;③ GBM 98.8% / 0.112 / 12.3%。GBM 在三軸都不輸手工規則。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_nb19.md` | 142 | 2026-10-10 | `a40e791` | 4604 場 / 21095 GT 物體(沒分開率分母 = stkb 1995 on 對) | 19 欄 vs 11 欄端到端:可比操作點沒分開率降 0.9~2.0pt、occb/nb 過切降 5~17%。另補上先前在 gbm_pair_score_pooled19.py 檔首宣告過但沒實作的 bootstrap 檢查。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_occb_gbm_vs_handrule.md` | 64 | 2026-10-07 | `e3356f0` | occb 1640 場 / 8299 候選邊(GEX 排除 0) | GBM **只在 stkb 293 場訓練** → occb 是跨場景類型測試;完整列出 GBM 各機率門檻與手工規則的對應式評估。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_pair_learnability_final.md` | 239 | 2026-10-07 | `226788f` | 測試集 1268 場 / 6083 GT 物體 / 1995 on 對 | 彙總 stageA+B 的完整報告:實用過切區間(0.05~0.11)GBM 沒分開率比手工規則少 9~29pt 且 mIoU 最高;「追求最低沒分開率」是退化目標(不合併就有 3.4%)。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_pair_learnability_stageA.md` | 186 | 2026-10-04 | `da97e44` | stkb 294 場的候選邊 | 「該不該合併」值不值得訓練模型:四個執行前訂好的判準全過(貝氏誤差下界 2.88% < 15%、GBM 提升 +0.068~0.075 ≥ 0.05);配對 AUC span_frac 0.9007 → 11 特徵 0.9740。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_pair_learnability_stageB.md` | 285 | 2026-10-04 | `da97e44` | stkb 294 場 / 1481 GT 物體 / 567 on 對 | 配對層級 AUC 確實兌現成端到端:GBM prob>0.70 無守衛 = 96.0% / 0.076 / 10.4%,壓過手調最佳 SP0.99 θ0.60,且旋鈕從 2 個變 1 個。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_pooled19_gbm.md` | 74 | 2026-10-10 | `a40e791` | 29091 對 / 4669 場(2026-10-10 版) | 19 欄(11 單對 + 8 鄰域)四個加權變體的**配對層級** AUC。⚠ 只到配對層級,端到端見 RESULT_nb19.md。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_pooled19_gbm_full.md` | 74 | 2026-10-11 | `1cf2945` | 29091 對 / 4669 場(2026-10-11 版) | 同上 19 欄四變體配對層級 AUC 的重跑版。⚠ 只到配對層級。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_pooled_gbm.md` | 92 | 2026-10-10 | `1a2716e` | 29091 對 / 4669 場(2026-10-10 版) | 混合訓練 11 欄四個加權變體(V0 無權重 / V1 balanced / V2 每場等權 / V3 相乘)的**配對層級** AUC。⚠ 只到配對層級,未兌現端到端。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_pooled_gbm_full.md` | 92 | 2026-10-11 | `1cf2945` | 29091 對 / 4669 場(2026-10-11 版) | 同上 11 欄四變體配對層級 AUC 的重跑版。⚠ 只到配對層級,未兌現端到端。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_sampling_convergence.md` | 77 | 2026-10-08 | `7796d2a` | nb/occb/stkb 各前 50 場 | GT mesh 採樣定案 50000 點:precision 隨點數**單調上升**是系統性偏差(25k→200k 共 0.0020,約為三方法差距 0.0137 的 15%),方向對所有方法一致 → 排序不受影響。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_surface.md` | 213 | 2026-10-10 | `0cac007` | 4604 場 / 21095 GT 物體 | 表面評估:幾何用 Tanks&Temples 雙向最近鄰(已核過官方原文)、實例用最近鄰標籤傳遞,全部表面 vs 可見表面兩版,並附參照值。⚠ 參照值是實測值不是上界,不可稱天花板。 |
| Stage2 實例 | `srp/stage2_instances/RESULT_three_groups_final.md` | 99 | 2026-10-07 | `e3356f0` | stkb 1268 場 / occb 1640 場 / nb 1696 場 | 三種場景類型的最終指標:GBM 分類器 vs 手工規則,逐組列出並附對層級(合併決策本身的難度)。 |
| Stage2 實例 | `srp/stage2_instances/experiments/donut_zbuffer_20260830/RESULT_FINAL_merge_decision.md` | 54 | 2026-09-15 | `6c3e38d` | 303 多物場 / 1285 對(相疊 on 僅 50 對) | ⚠ **主結論「連通相觸純幾何 65~72% 天花板」不可當免深度分離的天花板引用**:端到端 stkb 全量 1562 場 / 2562 on 對上,GNN 在過切/物體 0.075 時沒分開率 7.1%(= 92.9% 分開,見 RESULT_merge_ladder5_full.md)。⚠ 兩者母體不同(本檔 n=50 on 對 / 舊 303 場)、訊號範圍不同(本檔限純幾何)→ 被推翻的是「免深度到此為止」的外推,不是純幾何訊號本身的上限。仍有效:3D 連通閘門(現行管線的合併候選邊就是 conn3d)、母體按 GT 拆四類再量 AUC 的方法論、各訊號在其自身母體上的 AUC 數值。 |
| Stage2 實例 | `srp/stage2_instances/experiments/donut_zbuffer_20260830/RESULT_clean_measure.md` | 30 | 2026-09-15 | `6c3e38d` | 303 多物場 / 1285 相鄰群對(相疊 on 僅 50 對) | 把母體按 GT 拆四類後,「相疊 on vs 同物過切」的乾淨 AUC:平面階梯 median 0.780、z 重疊 0.771 —— **舊的 0.908/0.972 是混母體灌出來的,作廢**。 |
| Stage2 實例 | `srp/stage2_instances/experiments/donut_zbuffer_20260830/RESULT_veto_merge.md` | 25 | 2026-09-15 | `6c3e38d` | 303 多物場 | 負結果:veto 組合(空間不連通 / z 分離 / 深度牆)clean 86% < crossing 90%、split 13% > 5%,敗因是深度牆把箱面自遮擋的同物對擋住。 |
| Stage4 診斷 | `srp/stage4_probe/RESULT_arm_leak.md` | 67 | 2026-10-12 | `99248ed` | 12 場(nb3/occb3/stkb3 各 scene0001~0004)× 12 視角 = 144 視角 / 2208 kept 遮罩 | FK 手臂剪影漏掉的夾爪三層影響:① SAM 層 **24.41%** 的 kept 遮罩主要是漏掉的夾爪;② hull 層換修正剪影重雕只差 **−0.36%**(12 場有 8 場完全沒變);③ 實例層 88 個實例**沒有一個 >20%**。⚠ 可見夾爪偵測器是本檔自製的診斷工具,不是管線的一部分。 |
| Stage4 診斷 | `srp/stage4_probe/RESULT_bench_gnn_infer.md` | 49 | 未commit | `—` | 30 場 × 每場重複 3 次取中位,cuda | GNN **推論**耗時:模型載入 123 ms(一次性)、樣本建置 340 ms/場、前向 2.8 ms/場 → 瓶頸 99.2% 在樣本建置,不是網路。訓練 1705 s 另見 train_meta_lr3e4.json。 |
| Stage4 診斷 | `srp/stage4_probe/RESULT_bench_pipeline_nb3_scene0379.md` | 18 | 未commit | `—` | **1 場**(nb3_scene0379),不是抽樣中位 | 單場後處理各階段牆鐘時間(含直譯器啟動與模型載入):合計 49.00 s,其中 Stage2 語意分群 23.36 s 佔 47.7%。不含拍攝。 |
| Stage5 GNN | `srp/stage5_gnn/RESULT_diag_sweep_gnn2.md` | 51 | 2026-10-11 | `1cf2945` | 29091 對 / 4669 場;fold 0 訓練 3361 場 / 驗證 374 場,測試場完全未使用 | 12 組超參 × fold 0 × 100 epoch 篩選:**G3(lr 3e-4, batch 16)最低驗證 loss 0.0621 @ep30**,是唯一掉出 baseline 區間外的設定;LayerNorm(0.0911)與 dropout 0.1(0.0895)最差。 |
| Stage5 GNN | `srp/stage5_gnn/RESULT_g3_s1.md` | 23 | 2026-10-11 | `1cf2945` | 同 diag_sweep_gnn2 母體,fold 0,seed 1 | G3 設定的 seed 重複之一(確認 G3 的優勢不是單一 seed 的運氣)。 |
| Stage5 GNN | `srp/stage5_gnn/RESULT_g3_s2.md` | 23 | 2026-10-11 | `1cf2945` | 同 diag_sweep_gnn2 母體,fold 0,seed 2 | G3 設定的 seed 重複之二;三個 seed 與 baseline 兩 seed 的區間不重疊。 |
| Stage5 GNN | `srp/stage5_gnn/RESULT_seednoise_s0.md` | 23 | 2026-10-11 | `1cf2945` | 同 diag_sweep_gnn2 母體,fold 0,seed 0 | baseline 設定的 seed 雜訊量測之一(用來定「多大的差才算真的差」)。 |
| Stage5 GNN | `srp/stage5_gnn/RESULT_seednoise_s1.md` | 23 | 2026-10-11 | `1cf2945` | 同 diag_sweep_gnn2 母體,fold 0,seed 1 | baseline 設定的 seed 雜訊量測之二;兩 seed 給出 baseline 的驗證 loss 區間。 |

---

## B 類 —— 逐 root 對應式評估(338 份,機器自動產)

全部欄位解析自各檔「## 分組彙總」表的 `all` 列。共同基準(各檔檔首自述):hull=`srp_hull_mv2_v12_am1`、GT=`labels/<場>/actual`(modal)、12 視角 A-3、**不設 IoU 下限**、**排除 GEX**(skillet_lid / windex_bottle / colored_wood_blocks / dice)。
`沒分開率` 的分母是 GT 堆疊 `on` 對,**只有 stack/stkb 母體有**;`on對`=0 的列該欄為 `–`。

| root | 版本 | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | 過切群數 | 過切/物體 | inst數 | 代表群mIoU | on對 | 沒分開 | 沒分開率 | 最後 commit | 檔案 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `srp_hull_divB_t50_reNNcS_am1` | v1 | 303 | 1052 | 1049 | 3 | 99.7% | 184 | 0.175 | 4.54 | 0.774 | 29 | 3 | 10.3% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNcS_am1.md` |
| `srp_hull_divB_t50_reNNcS_am1fp` | v1 | 303 | 1052 | 1049 | 3 | 99.7% | 177 | 0.168 | 4.47 | 0.689 | 29 | 3 | 10.3% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNcS_am1fp.md` |
| `srp_hull_divB_t50_reNNcSd_am1` | v1 | 303 | 1052 | 1049 | 3 | 99.7% | 186 | 0.177 | 4.52 | 0.775 | 29 | 3 | 10.3% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNcSd_am1.md` |
| `srp_hull_divB_t50_reNNcSd_am1fp` | v1 | 303 | 1052 | 1048 | 4 | 99.6% | 183 | 0.174 | 4.49 | 0.687 | 29 | 4 | 13.8% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNcSd_am1fp.md` |
| `srp_hull_divB_t50_reNNcSe_am1` | v1 | 303 | 1052 | 1049 | 3 | 99.7% | 186 | 0.177 | 4.52 | 0.773 | 29 | 3 | 10.3% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNcSe_am1.md` |
| `srp_hull_divB_t50_reNNcSe_am1fp` | v1 | 303 | 1052 | 1048 | 4 | 99.6% | 183 | 0.174 | 4.49 | 0.687 | 29 | 4 | 13.8% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNcSe_am1fp.md` |
| `srp_hull_divB_t50_reNNfpS_am1` | v1 | 303 | 1052 | 1050 | 2 | 99.8% | 247 | 0.235 | 4.79 | 0.777 | 29 | 2 | 6.9% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNfpS_am1.md` |
| `srp_hull_divB_t50_reNNfpS_am1fp` | v1 | 303 | 1052 | 1046 | 6 | 99.4% | 267 | 0.254 | 4.79 | 0.674 | 29 | 5 | 17.2% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNfpS_am1fp.md` |
| `srp_hull_divB_t50_reNNfpSd_am1` | v1 | 303 | 1052 | 1050 | 2 | 99.8% | 251 | 0.239 | 4.80 | 0.779 | 29 | 2 | 6.9% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNfpSd_am1.md` |
| `srp_hull_divB_t50_reNNfpSd_am1fp` | v1 | 303 | 1052 | 1047 | 5 | 99.5% | 275 | 0.261 | 4.81 | 0.674 | 29 | 4 | 13.8% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNfpSd_am1fp.md` |
| `srp_hull_divB_t50_reNNfpSe_am1` | v1 | 303 | 1052 | 1050 | 2 | 99.8% | 251 | 0.239 | 4.80 | 0.778 | 29 | 2 | 6.9% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNfpSe_am1.md` |
| `srp_hull_divB_t50_reNNfpSe_am1fp` | v1 | 303 | 1052 | 1047 | 5 | 99.5% | 275 | 0.261 | 4.81 | 0.674 | 29 | 4 | 13.8% | 2026-09-25 | `srp/stage2_instances/RESULT_match_eval_srp_hull_divB_t50_reNNfpSe_am1fp.md` |
| `NK_el20_semcluster` | v2 | 294 | 1481 | 1458 | 23 | 98.4% | 1413 | 0.954 | 9.77 | 0.603 | 567 | 22 | 3.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_NK_el20_semcluster.md` |
| `NK_el30_semcluster` | v2 | 298 | 1503 | 1470 | 33 | 97.8% | 1472 | 0.979 | 9.87 | 0.607 | 572 | 32 | 5.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_NK_el30_semcluster.md` |
| `srp_hull_divB_t0_FULL60` | v2 | 1562 | 7564 | 7471 | 93 | 98.8% | 7564 | 1.000 | 9.63 | 0.636 | 2562 | 93 | 3.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_FULL60.md` |
| `srp_hull_divB_t0_FULL99` | v2 | 1562 | 7564 | 7471 | 93 | 98.8% | 7564 | 1.000 | 9.63 | 0.636 | 2562 | 93 | 3.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_FULL99.md` |
| `srp_hull_divB_t0_GBM30` | v2 | 294 | 1481 | 1455 | 26 | 98.2% | 1335 | 0.901 | 9.49 | 0.617 | 567 | 26 | 4.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_GBM30.md` |
| `srp_hull_divB_t0_GBM50` | v2 | 294 | 1481 | 1455 | 26 | 98.2% | 1335 | 0.901 | 9.49 | 0.617 | 567 | 26 | 4.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_GBM50.md` |
| `srp_hull_divB_t0_GBM70` | v2 | 294 | 1481 | 1455 | 26 | 98.2% | 1335 | 0.901 | 9.49 | 0.617 | 567 | 26 | 4.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_GBM70.md` |
| `srp_hull_divB_t0_GBM90` | v2 | 294 | 1481 | 1455 | 26 | 98.2% | 1335 | 0.901 | 9.49 | 0.617 | 567 | 26 | 4.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_GBM90.md` |
| `srp_hull_divB_t0_HOGBM30` | v2 | 1268 | 6083 | 6016 | 67 | 98.9% | 6229 | 1.024 | 9.66 | 0.640 | 1995 | 67 | 3.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_GBMtest30.md` |
| `srp_hull_divB_t0_HOGBM50` | v2 | 1268 | 6083 | 6016 | 67 | 98.9% | 6229 | 1.024 | 9.66 | 0.640 | 1995 | 67 | 3.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_GBMtest50.md` |
| `srp_hull_divB_t0_HOGBM70` | v2 | 1268 | 6083 | 6016 | 67 | 98.9% | 6229 | 1.024 | 9.66 | 0.640 | 1995 | 67 | 3.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_GBMtest70.md` |
| `srp_hull_divB_t0_HOGBM90` | v2 | 1268 | 6083 | 6016 | 67 | 98.9% | 6229 | 1.024 | 9.66 | 0.640 | 1995 | 67 | 3.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_GBMtest90.md` |
| `srp_hull_divB_t0_OLD60` | v2 | 303 | 1090 | 1090 | 0 | 100.0% | 1122 | 1.029 | 8.35 | 0.689 | 29 | 0 | 0.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_OLD60.md` |
| `srp_hull_divB_t0_OLD99` | v2 | 303 | 1090 | 1090 | 0 | 100.0% | 1122 | 1.029 | 8.35 | 0.689 | 29 | 0 | 0.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_OLD99.md` |
| `srp_hull_divB_t0_SP60` | v2 | 294 | 1481 | 1455 | 26 | 98.2% | 1335 | 0.901 | 9.49 | 0.617 | 567 | 26 | 4.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_SP60.md` |
| `srp_hull_divB_t0_SP90` | v2 | 294 | 1481 | 1455 | 26 | 98.2% | 1335 | 0.901 | 9.49 | 0.617 | 567 | 26 | 4.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_SP90.md` |
| `srp_hull_divB_t0_SP99` | v2 | 294 | 1481 | 1455 | 26 | 98.2% | 1335 | 0.901 | 9.49 | 0.617 | 567 | 26 | 4.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_SP99.md` |
| `srp_hull_divB_t0_nbGBM30` | v2 | 1696 | 7632 | 7631 | 1 | 100.0% | 7871 | 1.031 | 9.14 | 0.694 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_nbGBM30.md` |
| `srp_hull_divB_t0_nbGBM50` | v2 | 1696 | 7632 | 7631 | 1 | 100.0% | 7871 | 1.031 | 9.14 | 0.694 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_nbGBM50.md` |
| `srp_hull_divB_t0_nbGBM70` | v2 | 1696 | 7632 | 7631 | 1 | 100.0% | 7871 | 1.031 | 9.14 | 0.694 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_nbGBM70.md` |
| `srp_hull_divB_t0_nbGBM90` | v2 | 1696 | 7632 | 7631 | 1 | 100.0% | 7871 | 1.031 | 9.14 | 0.694 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_nbGBM90.md` |
| `srp_hull_divB_t0_nbSP60` | v2 | 1696 | 7632 | 7631 | 1 | 100.0% | 7871 | 1.031 | 9.14 | 0.694 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_nbSP60.md` |
| `srp_hull_divB_t0_nbSP99` | v2 | 1696 | 7632 | 7631 | 1 | 100.0% | 7871 | 1.031 | 9.14 | 0.694 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_nbSP99.md` |
| `srp_hull_divB_t0_occbGBM30` | v2 | 1640 | 7380 | 7380 | 0 | 100.0% | 7441 | 1.008 | 9.04 | 0.688 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_occbGBM30.md` |
| `srp_hull_divB_t0_occbGBM50` | v2 | 1640 | 7380 | 7380 | 0 | 100.0% | 7441 | 1.008 | 9.04 | 0.688 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_occbGBM50.md` |
| `srp_hull_divB_t0_occbGBM70` | v2 | 1640 | 7380 | 7380 | 0 | 100.0% | 7441 | 1.008 | 9.04 | 0.688 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_occbGBM70.md` |
| `srp_hull_divB_t0_occbGBM90` | v2 | 1640 | 7380 | 7380 | 0 | 100.0% | 7441 | 1.008 | 9.04 | 0.688 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_occbGBM90.md` |
| `srp_hull_divB_t0_occbSP60` | v2 | 1640 | 7380 | 7380 | 0 | 100.0% | 7440 | 1.008 | 9.04 | 0.688 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_occbSP60.md` |
| `srp_hull_divB_t0_occbSP99` | v2 | 1640 | 7380 | 7380 | 0 | 100.0% | 7440 | 1.008 | 9.04 | 0.688 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t0_occbSP99.md` |
| `srp_hull_divB_t101_FULL60` | v2 | 1562 | 7564 | 6063 | 1501 | 80.2% | 338 | 0.045 | 4.10 | 0.707 | 2562 | 1501 | 58.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_FULL60.md` |
| `srp_hull_divB_t101_FULL99` | v2 | 1562 | 7564 | 6916 | 648 | 91.4% | 616 | 0.081 | 4.82 | 0.725 | 2562 | 648 | 25.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_FULL99.md` |
| `srp_hull_divB_t101_GBM30` | v2 | 294 | 1481 | 1387 | 94 | 93.7% | 77 | 0.052 | 4.98 | 0.708 | 567 | 94 | 16.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GBM30.md` |
| `srp_hull_divB_t101_GBM50` | v2 | 294 | 1481 | 1403 | 78 | 94.7% | 89 | 0.060 | 5.07 | 0.706 | 567 | 78 | 13.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GBM50.md` |
| `srp_hull_divB_t101_GBM70` | v2 | 294 | 1481 | 1422 | 59 | 96.0% | 112 | 0.076 | 5.22 | 0.703 | 567 | 59 | 10.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GBM70.md` |
| `srp_hull_divB_t101_GBM90` | v2 | 294 | 1481 | 1436 | 45 | 97.0% | 210 | 0.142 | 5.60 | 0.693 | 567 | 45 | 7.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GBM90.md` |
| `srp_hull_divB_t101_GBMtest30` | v2 | 1268 | 6083 | 5714 | 369 | 93.9% | 401 | 0.066 | 4.82 | 0.747 | 1995 | 369 | 18.5% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GBMtest30.md` |
| `srp_hull_divB_t101_GBMtest50` | v2 | 1268 | 6083 | 5777 | 306 | 95.0% | 490 | 0.081 | 4.94 | 0.747 | 1995 | 306 | 15.3% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GBMtest50.md` |
| `srp_hull_divB_t101_GBMtest70` | v2 | 1268 | 6083 | 5838 | 245 | 96.0% | 636 | 0.105 | 5.11 | 0.744 | 1995 | 245 | 12.3% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GBMtest70.md` |
| `srp_hull_divB_t101_GBMtest90` | v2 | 1268 | 6083 | 5909 | 174 | 97.1% | 1150 | 0.189 | 5.57 | 0.730 | 1995 | 174 | 8.7% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GBMtest90.md` |
| `srp_hull_divB_t101_GNL350` | v2 | 1268 | 6083 | 5937 | 146 | 97.6% | 451 | 0.074 | 5.04 | 0.754 | 1995 | 146 | 7.3% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL350.md` |
| `srp_hull_divB_t101_GNL350X` | v2 | 294 | 1481 | 1439 | 42 | 97.2% | 90 | 0.061 | 5.20 | 0.711 | 567 | 42 | 7.4% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL350X.md` |
| `srp_hull_divB_t101_GNL360` | v2 | 1268 | 6083 | 5945 | 138 | 97.7% | 488 | 0.080 | 5.07 | 0.754 | 1995 | 138 | 6.9% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL360.md` |
| `srp_hull_divB_t101_GNL360X` | v2 | 294 | 1481 | 1442 | 39 | 97.4% | 97 | 0.065 | 5.23 | 0.711 | 567 | 39 | 6.9% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL360X.md` |
| `srp_hull_divB_t101_GNL370` | v2 | 1268 | 6083 | 5961 | 122 | 98.0% | 529 | 0.087 | 5.12 | 0.754 | 1995 | 122 | 6.1% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL370.md` |
| `srp_hull_divB_t101_GNL370X` | v2 | 294 | 1481 | 1443 | 38 | 97.4% | 107 | 0.072 | 5.27 | 0.710 | 567 | 38 | 6.7% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL370X.md` |
| `srp_hull_divB_t101_GNL380` | v2 | 1268 | 6083 | 5972 | 111 | 98.2% | 571 | 0.094 | 5.16 | 0.754 | 1995 | 111 | 5.6% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL380.md` |
| `srp_hull_divB_t101_GNL380X` | v2 | 294 | 1481 | 1444 | 37 | 97.5% | 118 | 0.080 | 5.31 | 0.710 | 567 | 37 | 6.5% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL380X.md` |
| `srp_hull_divB_t101_GNL390` | v2 | 1268 | 6083 | 5989 | 94 | 98.5% | 663 | 0.109 | 5.25 | 0.754 | 1995 | 94 | 4.7% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL390.md` |
| `srp_hull_divB_t101_GNL390X` | v2 | 294 | 1481 | 1446 | 35 | 97.6% | 135 | 0.091 | 5.38 | 0.709 | 567 | 35 | 6.2% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNL390X.md` |
| `srp_hull_divB_t101_GNNCON50` | v2 | 1268 | 6083 | 5895 | 188 | 96.9% | 452 | 0.074 | 5.01 | 0.753 | 1995 | 188 | 9.4% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCON50.md` |
| `srp_hull_divB_t101_GNNCON60` | v2 | 1268 | 6083 | 5903 | 180 | 97.0% | 467 | 0.077 | 5.02 | 0.753 | 1995 | 180 | 9.0% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCON60.md` |
| `srp_hull_divB_t101_GNNCON70` | v2 | 1268 | 6083 | 5918 | 165 | 97.3% | 491 | 0.081 | 5.05 | 0.753 | 1995 | 165 | 8.3% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCON70.md` |
| `srp_hull_divB_t101_GNNCON80` | v2 | 1268 | 6083 | 5925 | 158 | 97.4% | 520 | 0.085 | 5.08 | 0.752 | 1995 | 158 | 7.9% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCON80.md` |
| `srp_hull_divB_t101_GNNCON90` | v2 | 1268 | 6083 | 5948 | 135 | 97.8% | 584 | 0.096 | 5.15 | 0.753 | 1995 | 135 | 6.8% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCON90.md` |
| `srp_hull_divB_t101_GNNCOS50` | v2 | 1268 | 6083 | 5945 | 138 | 97.7% | 464 | 0.076 | 5.05 | 0.754 | 1995 | 138 | 6.9% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCOS50.md` |
| `srp_hull_divB_t101_GNNCOS60` | v2 | 1268 | 6083 | 5953 | 130 | 97.9% | 486 | 0.080 | 5.08 | 0.754 | 1995 | 130 | 6.5% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCOS60.md` |
| `srp_hull_divB_t101_GNNCOS70` | v2 | 1268 | 6083 | 5958 | 125 | 97.9% | 508 | 0.084 | 5.10 | 0.754 | 1995 | 125 | 6.3% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCOS70.md` |
| `srp_hull_divB_t101_GNNCOS80` | v2 | 1268 | 6083 | 5965 | 118 | 98.1% | 536 | 0.088 | 5.13 | 0.754 | 1995 | 118 | 5.9% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCOS80.md` |
| `srp_hull_divB_t101_GNNCOS90` | v2 | 1268 | 6083 | 5972 | 111 | 98.2% | 572 | 0.094 | 5.16 | 0.754 | 1995 | 111 | 5.6% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNCOS90.md` |
| `srp_hull_divB_t101_GNNPLA50` | v2 | 1268 | 6083 | 5917 | 166 | 97.3% | 444 | 0.073 | 5.02 | 0.754 | 1995 | 166 | 8.3% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNPLA50.md` |
| `srp_hull_divB_t101_GNNPLA60` | v2 | 1268 | 6083 | 5928 | 155 | 97.5% | 464 | 0.076 | 5.04 | 0.755 | 1995 | 155 | 7.8% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNPLA60.md` |
| `srp_hull_divB_t101_GNNPLA70` | v2 | 1268 | 6083 | 5937 | 146 | 97.6% | 483 | 0.079 | 5.06 | 0.755 | 1995 | 146 | 7.3% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNPLA70.md` |
| `srp_hull_divB_t101_GNNPLA80` | v2 | 1268 | 6083 | 5946 | 137 | 97.7% | 499 | 0.082 | 5.08 | 0.755 | 1995 | 137 | 6.9% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNPLA80.md` |
| `srp_hull_divB_t101_GNNPLA90` | v2 | 1268 | 6083 | 5960 | 123 | 98.0% | 532 | 0.087 | 5.12 | 0.754 | 1995 | 123 | 6.2% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_GNNPLA90.md` |
| `srp_hull_divB_t101_OLD60` | v2 | 303 | 1090 | 1069 | 21 | 98.1% | 86 | 0.079 | 4.23 | 0.810 | 29 | 19 | 65.5% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_OLD60.md` |
| `srp_hull_divB_t101_OLD99` | v2 | 303 | 1090 | 1076 | 14 | 98.7% | 129 | 0.118 | 4.48 | 0.807 | 29 | 13 | 44.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_OLD99.md` |
| `srp_hull_divB_t101_PL1950` | v2 | 1268 | 6083 | 5792 | 291 | 95.2% | 385 | 0.063 | 4.87 | 0.753 | 1995 | 291 | 14.6% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL1950.md` |
| `srp_hull_divB_t101_PL1960` | v2 | 1268 | 6083 | 5820 | 263 | 95.7% | 417 | 0.069 | 4.92 | 0.753 | 1995 | 263 | 13.2% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL1960.md` |
| `srp_hull_divB_t101_PL1970` | v2 | 1268 | 6083 | 5855 | 228 | 96.3% | 466 | 0.077 | 4.99 | 0.752 | 1995 | 228 | 11.4% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL1970.md` |
| `srp_hull_divB_t101_PL1980` | v2 | 1268 | 6083 | 5899 | 184 | 97.0% | 533 | 0.088 | 5.07 | 0.751 | 1995 | 184 | 9.2% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL1980.md` |
| `srp_hull_divB_t101_PL1990` | v2 | 1268 | 6083 | 5947 | 136 | 97.8% | 761 | 0.125 | 5.29 | 0.747 | 1995 | 136 | 6.8% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL1990.md` |
| `srp_hull_divB_t101_PL30` | v2 | 1268 | 6083 | 5669 | 414 | 93.2% | 328 | 0.054 | 4.73 | 0.750 | 1995 | 414 | 20.8% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL30.md` |
| `srp_hull_divB_t101_PL40` | v2 | 1268 | 6083 | 5718 | 365 | 94.0% | 367 | 0.060 | 4.80 | 0.751 | 1995 | 365 | 18.3% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL40.md` |
| `srp_hull_divB_t101_PL50` | v2 | 1268 | 6083 | 5762 | 321 | 94.7% | 394 | 0.065 | 4.85 | 0.752 | 1995 | 321 | 16.1% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL50.md` |
| `srp_hull_divB_t101_PL60` | v2 | 1268 | 6083 | 5790 | 293 | 95.2% | 413 | 0.068 | 4.89 | 0.751 | 1995 | 293 | 14.7% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL60.md` |
| `srp_hull_divB_t101_PL70` | v2 | 1268 | 6083 | 5820 | 263 | 95.7% | 457 | 0.075 | 4.95 | 0.751 | 1995 | 263 | 13.2% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL70.md` |
| `srp_hull_divB_t101_PL80` | v2 | 1268 | 6083 | 5855 | 228 | 96.3% | 528 | 0.087 | 5.03 | 0.750 | 1995 | 228 | 11.4% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL80.md` |
| `srp_hull_divB_t101_PL90` | v2 | 1268 | 6083 | 5913 | 170 | 97.2% | 678 | 0.111 | 5.20 | 0.747 | 1995 | 170 | 8.5% | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PL90.md` |
| `srp_hull_divB_t101_PLF50` | v2 | 1268 | 6083 | 5761 | 322 | 94.7% | 393 | 0.065 | 4.85 | 0.752 | 1995 | 322 | 16.1% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PLF50.md` |
| `srp_hull_divB_t101_PLF60` | v2 | 1268 | 6083 | 5792 | 291 | 95.2% | 412 | 0.068 | 4.89 | 0.752 | 1995 | 291 | 14.6% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PLF60.md` |
| `srp_hull_divB_t101_PLF70` | v2 | 1268 | 6083 | 5823 | 260 | 95.7% | 455 | 0.075 | 4.95 | 0.751 | 1995 | 260 | 13.0% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PLF70.md` |
| `srp_hull_divB_t101_PLF80` | v2 | 1268 | 6083 | 5855 | 228 | 96.3% | 527 | 0.087 | 5.03 | 0.750 | 1995 | 228 | 11.4% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PLF80.md` |
| `srp_hull_divB_t101_PLF90` | v2 | 1268 | 6083 | 5914 | 169 | 97.2% | 676 | 0.111 | 5.20 | 0.747 | 1995 | 169 | 8.5% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_PLF90.md` |
| `srp_hull_divB_t101_SC1150` | v2 | 1268 | 6083 | 5767 | 316 | 94.8% | 386 | 0.063 | 4.85 | 0.752 | 1995 | 316 | 15.8% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1150.md` |
| `srp_hull_divB_t101_SC1150X` | v2 | 294 | 1481 | 1384 | 97 | 93.5% | 69 | 0.047 | 4.94 | 0.711 | 567 | 97 | 17.1% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1150X.md` |
| `srp_hull_divB_t101_SC1160` | v2 | 1268 | 6083 | 5802 | 281 | 95.4% | 409 | 0.067 | 4.90 | 0.752 | 1995 | 281 | 14.1% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1160.md` |
| `srp_hull_divB_t101_SC1160X` | v2 | 294 | 1481 | 1394 | 87 | 94.1% | 78 | 0.053 | 5.01 | 0.710 | 567 | 87 | 15.3% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1160X.md` |
| `srp_hull_divB_t101_SC1170` | v2 | 1268 | 6083 | 5834 | 249 | 95.9% | 447 | 0.073 | 4.95 | 0.751 | 1995 | 249 | 12.5% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1170.md` |
| `srp_hull_divB_t101_SC1170X` | v2 | 294 | 1481 | 1402 | 79 | 94.7% | 81 | 0.055 | 5.04 | 0.710 | 567 | 79 | 13.9% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1170X.md` |
| `srp_hull_divB_t101_SC1180` | v2 | 1268 | 6083 | 5862 | 221 | 96.4% | 499 | 0.082 | 5.02 | 0.751 | 1995 | 221 | 11.1% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1180.md` |
| `srp_hull_divB_t101_SC1180X` | v2 | 294 | 1481 | 1406 | 75 | 94.9% | 94 | 0.063 | 5.10 | 0.709 | 567 | 75 | 13.2% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1180X.md` |
| `srp_hull_divB_t101_SC1190` | v2 | 1268 | 6083 | 5916 | 167 | 97.3% | 642 | 0.106 | 5.17 | 0.749 | 1995 | 167 | 8.4% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1190.md` |
| `srp_hull_divB_t101_SC1190X` | v2 | 294 | 1481 | 1417 | 64 | 95.7% | 121 | 0.082 | 5.23 | 0.708 | 567 | 64 | 11.3% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1190X.md` |
| `srp_hull_divB_t101_SC1950` | v2 | 1268 | 6083 | 5821 | 262 | 95.7% | 381 | 0.063 | 4.89 | 0.753 | 1995 | 262 | 13.1% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1950.md` |
| `srp_hull_divB_t101_SC1950X` | v2 | 294 | 1481 | 1393 | 88 | 94.1% | 71 | 0.048 | 4.98 | 0.712 | 567 | 88 | 15.5% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1950X.md` |
| `srp_hull_divB_t101_SC1960` | v2 | 1268 | 6083 | 5840 | 243 | 96.0% | 415 | 0.068 | 4.93 | 0.753 | 1995 | 243 | 12.2% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1960.md` |
| `srp_hull_divB_t101_SC1960X` | v2 | 294 | 1481 | 1402 | 79 | 94.7% | 78 | 0.053 | 5.03 | 0.711 | 567 | 79 | 13.9% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1960X.md` |
| `srp_hull_divB_t101_SC1970` | v2 | 1268 | 6083 | 5866 | 217 | 96.4% | 458 | 0.075 | 4.99 | 0.753 | 1995 | 217 | 10.9% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1970.md` |
| `srp_hull_divB_t101_SC1970X` | v2 | 294 | 1481 | 1411 | 70 | 95.3% | 86 | 0.058 | 5.09 | 0.711 | 567 | 70 | 12.3% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1970X.md` |
| `srp_hull_divB_t101_SC1980` | v2 | 1268 | 6083 | 5897 | 186 | 96.9% | 515 | 0.085 | 5.06 | 0.752 | 1995 | 186 | 9.3% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1980.md` |
| `srp_hull_divB_t101_SC1980X` | v2 | 294 | 1481 | 1418 | 63 | 95.7% | 100 | 0.068 | 5.16 | 0.710 | 567 | 63 | 11.1% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1980X.md` |
| `srp_hull_divB_t101_SC1990` | v2 | 1268 | 6083 | 5952 | 131 | 97.8% | 675 | 0.111 | 5.23 | 0.749 | 1995 | 131 | 6.6% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1990.md` |
| `srp_hull_divB_t101_SC1990X` | v2 | 294 | 1481 | 1427 | 54 | 96.4% | 130 | 0.088 | 5.30 | 0.708 | 567 | 54 | 9.5% | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SC1990X.md` |
| `srp_hull_divB_t101_SP60` | v2 | 294 | 1481 | 1124 | 357 | 75.9% | 58 | 0.039 | 4.02 | 0.697 | 567 | 357 | 63.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SP60.md` |
| `srp_hull_divB_t101_SP90` | v2 | 294 | 1481 | 1349 | 132 | 91.1% | 93 | 0.063 | 4.90 | 0.695 | 567 | 132 | 23.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SP90.md` |
| `srp_hull_divB_t101_SP99` | v2 | 294 | 1481 | 1372 | 109 | 92.6% | 101 | 0.068 | 5.01 | 0.694 | 567 | 109 | 19.2% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_SP99.md` |
| `srp_hull_divB_t101_nbGBM30` | v2 | 1696 | 7632 | 7629 | 3 | 100.0% | 519 | 0.068 | 4.80 | 0.825 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGBM30.md` |
| `srp_hull_divB_t101_nbGBM50` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 623 | 0.082 | 4.87 | 0.822 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGBM50.md` |
| `srp_hull_divB_t101_nbGBM70` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 818 | 0.107 | 4.98 | 0.817 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGBM70.md` |
| `srp_hull_divB_t101_nbGBM90` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 1481 | 0.194 | 5.37 | 0.800 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGBM90.md` |
| `srp_hull_divB_t101_nbGNL350` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 407 | 0.053 | 4.74 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNL350.md` |
| `srp_hull_divB_t101_nbGNL360` | v2 | 1696 | 7632 | 7629 | 3 | 100.0% | 420 | 0.055 | 4.75 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNL360.md` |
| `srp_hull_divB_t101_nbGNL370` | v2 | 1696 | 7632 | 7629 | 3 | 100.0% | 432 | 0.057 | 4.75 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNL370.md` |
| `srp_hull_divB_t101_nbGNL380` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 454 | 0.059 | 4.77 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNL380.md` |
| `srp_hull_divB_t101_nbGNL390` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 501 | 0.066 | 4.79 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNL390.md` |
| `srp_hull_divB_t101_nbGNNCON50` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 409 | 0.054 | 4.74 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCON50.md` |
| `srp_hull_divB_t101_nbGNNCON60` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 417 | 0.055 | 4.74 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCON60.md` |
| `srp_hull_divB_t101_nbGNNCON70` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 433 | 0.057 | 4.75 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCON70.md` |
| `srp_hull_divB_t101_nbGNNCON80` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 450 | 0.059 | 4.76 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCON80.md` |
| `srp_hull_divB_t101_nbGNNCON90` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 474 | 0.062 | 4.78 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCON90.md` |
| `srp_hull_divB_t101_nbGNNCOS50` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 408 | 0.053 | 4.74 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCOS50.md` |
| `srp_hull_divB_t101_nbGNNCOS60` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 413 | 0.054 | 4.74 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCOS60.md` |
| `srp_hull_divB_t101_nbGNNCOS70` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 419 | 0.055 | 4.74 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCOS70.md` |
| `srp_hull_divB_t101_nbGNNCOS80` | v2 | 1696 | 7632 | 7628 | 4 | 99.9% | 430 | 0.056 | 4.75 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCOS80.md` |
| `srp_hull_divB_t101_nbGNNCOS90` | v2 | 1696 | 7632 | 7629 | 3 | 100.0% | 457 | 0.060 | 4.77 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNCOS90.md` |
| `srp_hull_divB_t101_nbGNNPLA50` | v2 | 1696 | 7632 | 7629 | 3 | 100.0% | 406 | 0.053 | 4.74 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNPLA50.md` |
| `srp_hull_divB_t101_nbGNNPLA60` | v2 | 1696 | 7632 | 7629 | 3 | 100.0% | 415 | 0.054 | 4.74 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNPLA60.md` |
| `srp_hull_divB_t101_nbGNNPLA70` | v2 | 1696 | 7632 | 7629 | 3 | 100.0% | 420 | 0.055 | 4.75 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNPLA70.md` |
| `srp_hull_divB_t101_nbGNNPLA80` | v2 | 1696 | 7632 | 7629 | 3 | 100.0% | 435 | 0.057 | 4.75 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNPLA80.md` |
| `srp_hull_divB_t101_nbGNNPLA90` | v2 | 1696 | 7632 | 7629 | 3 | 100.0% | 454 | 0.059 | 4.77 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbGNNPLA90.md` |
| `srp_hull_divB_t101_nbPL1950` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 433 | 0.057 | 4.75 | 0.828 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL1950.md` |
| `srp_hull_divB_t101_nbPL1960` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 449 | 0.059 | 4.76 | 0.828 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL1960.md` |
| `srp_hull_divB_t101_nbPL1970` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 470 | 0.062 | 4.78 | 0.828 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL1970.md` |
| `srp_hull_divB_t101_nbPL1980` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 506 | 0.066 | 4.80 | 0.827 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL1980.md` |
| `srp_hull_divB_t101_nbPL1990` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 595 | 0.078 | 4.85 | 0.825 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL1990.md` |
| `srp_hull_divB_t101_nbPL30` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 418 | 0.055 | 4.75 | 0.828 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL30.md` |
| `srp_hull_divB_t101_nbPL40` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 440 | 0.058 | 4.76 | 0.828 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL40.md` |
| `srp_hull_divB_t101_nbPL50` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 455 | 0.060 | 4.77 | 0.828 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL50.md` |
| `srp_hull_divB_t101_nbPL60` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 473 | 0.062 | 4.78 | 0.828 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL60.md` |
| `srp_hull_divB_t101_nbPL70` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 503 | 0.066 | 4.80 | 0.827 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL70.md` |
| `srp_hull_divB_t101_nbPL80` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 553 | 0.072 | 4.82 | 0.826 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL80.md` |
| `srp_hull_divB_t101_nbPL90` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 686 | 0.090 | 4.90 | 0.823 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPL90.md` |
| `srp_hull_divB_t101_nbPLF50` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 452 | 0.059 | 4.77 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPLF50.md` |
| `srp_hull_divB_t101_nbPLF60` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 472 | 0.062 | 4.78 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPLF60.md` |
| `srp_hull_divB_t101_nbPLF70` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 498 | 0.065 | 4.79 | 0.827 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPLF70.md` |
| `srp_hull_divB_t101_nbPLF80` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 547 | 0.072 | 4.82 | 0.826 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPLF80.md` |
| `srp_hull_divB_t101_nbPLF90` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 679 | 0.089 | 4.90 | 0.824 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbPLF90.md` |
| `srp_hull_divB_t101_nbSC1150` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 449 | 0.059 | 4.76 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1150.md` |
| `srp_hull_divB_t101_nbSC1160` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 466 | 0.061 | 4.77 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1160.md` |
| `srp_hull_divB_t101_nbSC1170` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 492 | 0.064 | 4.79 | 0.827 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1170.md` |
| `srp_hull_divB_t101_nbSC1180` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 530 | 0.069 | 4.81 | 0.827 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1180.md` |
| `srp_hull_divB_t101_nbSC1190` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 638 | 0.084 | 4.88 | 0.825 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1190.md` |
| `srp_hull_divB_t101_nbSC1950` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 431 | 0.056 | 4.75 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1950.md` |
| `srp_hull_divB_t101_nbSC1960` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 440 | 0.058 | 4.76 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1960.md` |
| `srp_hull_divB_t101_nbSC1970` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 450 | 0.059 | 4.76 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1970.md` |
| `srp_hull_divB_t101_nbSC1980` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 481 | 0.063 | 4.78 | 0.828 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1980.md` |
| `srp_hull_divB_t101_nbSC1990` | v2 | 1696 | 7632 | 7630 | 2 | 100.0% | 542 | 0.071 | 4.82 | 0.827 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_nbSC1990.md` |
| `srp_hull_divB_t101_occbGBM30` | v2 | 1640 | 7380 | 7376 | 4 | 99.9% | 489 | 0.066 | 4.80 | 0.827 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGBM30.md` |
| `srp_hull_divB_t101_occbGBM50` | v2 | 1640 | 7380 | 7376 | 4 | 99.9% | 616 | 0.083 | 4.87 | 0.823 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGBM50.md` |
| `srp_hull_divB_t101_occbGBM70` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 901 | 0.122 | 5.05 | 0.813 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGBM70.md` |
| `srp_hull_divB_t101_occbGBM90` | v2 | 1640 | 7380 | 7378 | 2 | 100.0% | 1639 | 0.222 | 5.50 | 0.791 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGBM90.md` |
| `srp_hull_divB_t101_occbGNL350` | v2 | 1640 | 7380 | 7365 | 15 | 99.8% | 257 | 0.035 | 4.65 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNL350.md` |
| `srp_hull_divB_t101_occbGNL360` | v2 | 1640 | 7380 | 7366 | 14 | 99.8% | 266 | 0.036 | 4.65 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNL360.md` |
| `srp_hull_divB_t101_occbGNL370` | v2 | 1640 | 7380 | 7367 | 13 | 99.8% | 273 | 0.037 | 4.66 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNL370.md` |
| `srp_hull_divB_t101_occbGNL380` | v2 | 1640 | 7380 | 7368 | 12 | 99.8% | 291 | 0.039 | 4.67 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNL380.md` |
| `srp_hull_divB_t101_occbGNL390` | v2 | 1640 | 7380 | 7369 | 11 | 99.9% | 325 | 0.044 | 4.69 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNL390.md` |
| `srp_hull_divB_t101_occbGNNCON50` | v2 | 1640 | 7380 | 7359 | 21 | 99.7% | 258 | 0.035 | 4.64 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCON50.md` |
| `srp_hull_divB_t101_occbGNNCON60` | v2 | 1640 | 7380 | 7361 | 19 | 99.7% | 264 | 0.036 | 4.65 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCON60.md` |
| `srp_hull_divB_t101_occbGNNCON70` | v2 | 1640 | 7380 | 7362 | 18 | 99.8% | 270 | 0.037 | 4.65 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCON70.md` |
| `srp_hull_divB_t101_occbGNNCON80` | v2 | 1640 | 7380 | 7362 | 18 | 99.8% | 284 | 0.038 | 4.66 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCON80.md` |
| `srp_hull_divB_t101_occbGNNCON90` | v2 | 1640 | 7380 | 7364 | 16 | 99.8% | 308 | 0.042 | 4.68 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCON90.md` |
| `srp_hull_divB_t101_occbGNNCOS50` | v2 | 1640 | 7380 | 7367 | 13 | 99.8% | 271 | 0.037 | 4.66 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCOS50.md` |
| `srp_hull_divB_t101_occbGNNCOS60` | v2 | 1640 | 7380 | 7369 | 11 | 99.9% | 277 | 0.038 | 4.66 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCOS60.md` |
| `srp_hull_divB_t101_occbGNNCOS70` | v2 | 1640 | 7380 | 7369 | 11 | 99.9% | 287 | 0.039 | 4.67 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCOS70.md` |
| `srp_hull_divB_t101_occbGNNCOS80` | v2 | 1640 | 7380 | 7370 | 10 | 99.9% | 293 | 0.040 | 4.67 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCOS80.md` |
| `srp_hull_divB_t101_occbGNNCOS90` | v2 | 1640 | 7380 | 7371 | 9 | 99.9% | 312 | 0.042 | 4.68 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNCOS90.md` |
| `srp_hull_divB_t101_occbGNNPLA50` | v2 | 1640 | 7380 | 7368 | 12 | 99.8% | 267 | 0.036 | 4.66 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNPLA50.md` |
| `srp_hull_divB_t101_occbGNNPLA60` | v2 | 1640 | 7380 | 7368 | 12 | 99.8% | 269 | 0.036 | 4.66 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNPLA60.md` |
| `srp_hull_divB_t101_occbGNNPLA70` | v2 | 1640 | 7380 | 7368 | 12 | 99.8% | 272 | 0.037 | 4.66 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNPLA70.md` |
| `srp_hull_divB_t101_occbGNNPLA80` | v2 | 1640 | 7380 | 7368 | 12 | 99.8% | 281 | 0.038 | 4.66 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNPLA80.md` |
| `srp_hull_divB_t101_occbGNNPLA90` | v2 | 1640 | 7380 | 7370 | 10 | 99.9% | 300 | 0.041 | 4.68 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbGNNPLA90.md` |
| `srp_hull_divB_t101_occbPL1950` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 305 | 0.041 | 4.68 | 0.835 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL1950.md` |
| `srp_hull_divB_t101_occbPL1960` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 323 | 0.044 | 4.70 | 0.834 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL1960.md` |
| `srp_hull_divB_t101_occbPL1970` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 341 | 0.046 | 4.71 | 0.834 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL1970.md` |
| `srp_hull_divB_t101_occbPL1980` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 385 | 0.052 | 4.73 | 0.833 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL1980.md` |
| `srp_hull_divB_t101_occbPL1990` | v2 | 1640 | 7380 | 7379 | 1 | 100.0% | 481 | 0.065 | 4.79 | 0.830 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL1990.md` |
| `srp_hull_divB_t101_occbPL30` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 295 | 0.040 | 4.68 | 0.835 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL30.md` |
| `srp_hull_divB_t101_occbPL40` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 317 | 0.043 | 4.69 | 0.834 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL40.md` |
| `srp_hull_divB_t101_occbPL50` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 336 | 0.046 | 4.70 | 0.834 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL50.md` |
| `srp_hull_divB_t101_occbPL60` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 362 | 0.049 | 4.72 | 0.833 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL60.md` |
| `srp_hull_divB_t101_occbPL70` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 392 | 0.053 | 4.74 | 0.832 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL70.md` |
| `srp_hull_divB_t101_occbPL80` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 438 | 0.059 | 4.77 | 0.831 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL80.md` |
| `srp_hull_divB_t101_occbPL90` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 578 | 0.078 | 4.85 | 0.827 | 0 | 0 | – | 2026-10-10 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPL90.md` |
| `srp_hull_divB_t101_occbPLF50` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 337 | 0.046 | 4.70 | 0.834 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPLF50.md` |
| `srp_hull_divB_t101_occbPLF60` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 359 | 0.049 | 4.72 | 0.833 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPLF60.md` |
| `srp_hull_divB_t101_occbPLF70` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 394 | 0.053 | 4.74 | 0.832 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPLF70.md` |
| `srp_hull_divB_t101_occbPLF80` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 440 | 0.060 | 4.77 | 0.831 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPLF80.md` |
| `srp_hull_divB_t101_occbPLF90` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 570 | 0.077 | 4.85 | 0.827 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbPLF90.md` |
| `srp_hull_divB_t101_occbSC1150` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 324 | 0.044 | 4.70 | 0.834 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1150.md` |
| `srp_hull_divB_t101_occbSC1160` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 340 | 0.046 | 4.71 | 0.834 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1160.md` |
| `srp_hull_divB_t101_occbSC1170` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 370 | 0.050 | 4.72 | 0.833 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1170.md` |
| `srp_hull_divB_t101_occbSC1180` | v2 | 1640 | 7380 | 7378 | 2 | 100.0% | 411 | 0.056 | 4.75 | 0.832 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1180.md` |
| `srp_hull_divB_t101_occbSC1190` | v2 | 1640 | 7380 | 7378 | 2 | 100.0% | 526 | 0.071 | 4.82 | 0.829 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1190.md` |
| `srp_hull_divB_t101_occbSC1950` | v2 | 1640 | 7380 | 7376 | 4 | 99.9% | 293 | 0.040 | 4.68 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1950.md` |
| `srp_hull_divB_t101_occbSC1960` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 306 | 0.041 | 4.68 | 0.835 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1960.md` |
| `srp_hull_divB_t101_occbSC1970` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 321 | 0.043 | 4.69 | 0.834 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1970.md` |
| `srp_hull_divB_t101_occbSC1980` | v2 | 1640 | 7380 | 7377 | 3 | 100.0% | 353 | 0.048 | 4.71 | 0.834 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1980.md` |
| `srp_hull_divB_t101_occbSC1990` | v2 | 1640 | 7380 | 7378 | 2 | 100.0% | 431 | 0.058 | 4.76 | 0.832 | 0 | 0 | – | 2026-10-11 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t101_occbSC1990.md` |
| `srp_hull_divB_t20_FULL60` | v2 | 1562 | 7564 | 7412 | 152 | 98.0% | 3804 | 0.503 | 7.18 | 0.668 | 2562 | 152 | 5.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_FULL60.md` |
| `srp_hull_divB_t20_FULL99` | v2 | 1562 | 7564 | 7445 | 119 | 98.4% | 3861 | 0.510 | 7.24 | 0.666 | 2562 | 119 | 4.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_FULL99.md` |
| `srp_hull_divB_t20_GBM30` | v2 | 294 | 1481 | 1450 | 31 | 97.9% | 610 | 0.412 | 7.01 | 0.649 | 567 | 31 | 5.5% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_GBM30.md` |
| `srp_hull_divB_t20_GBM50` | v2 | 294 | 1481 | 1450 | 31 | 97.9% | 613 | 0.414 | 7.02 | 0.649 | 567 | 31 | 5.5% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_GBM50.md` |
| `srp_hull_divB_t20_GBM70` | v2 | 294 | 1481 | 1451 | 30 | 98.0% | 620 | 0.419 | 7.04 | 0.648 | 567 | 30 | 5.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_GBM70.md` |
| `srp_hull_divB_t20_GBM90` | v2 | 294 | 1481 | 1451 | 30 | 98.0% | 644 | 0.435 | 7.13 | 0.648 | 567 | 30 | 5.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_GBM90.md` |
| `srp_hull_divB_t20_OLD60` | v2 | 303 | 1090 | 1090 | 0 | 100.0% | 609 | 0.559 | 6.33 | 0.717 | 29 | 0 | 0.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_OLD60.md` |
| `srp_hull_divB_t20_OLD99` | v2 | 303 | 1090 | 1090 | 0 | 100.0% | 614 | 0.563 | 6.35 | 0.717 | 29 | 0 | 0.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_OLD99.md` |
| `srp_hull_divB_t20_SP60` | v2 | 294 | 1481 | 1431 | 50 | 96.6% | 609 | 0.411 | 6.94 | 0.652 | 567 | 50 | 8.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_SP60.md` |
| `srp_hull_divB_t20_SP90` | v2 | 294 | 1481 | 1451 | 30 | 98.0% | 618 | 0.417 | 7.04 | 0.648 | 567 | 30 | 5.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_SP90.md` |
| `srp_hull_divB_t20_SP99` | v2 | 294 | 1481 | 1451 | 30 | 98.0% | 620 | 0.419 | 7.04 | 0.647 | 567 | 30 | 5.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_SP99.md` |
| `srp_hull_divB_t20_SW_base` | v2 | 294 | 1481 | 1431 | 50 | 96.6% | 609 | 0.411 | 6.94 | 0.652 | 567 | 50 | 8.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_SW_base.md` |
| `srp_hull_divB_t20_SW_base_nodonut` | v2 | 294 | 1481 | 1152 | 329 | 77.8% | 168 | 0.113 | 4.49 | 0.658 | 567 | 329 | 58.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_SW_base_nodonut.md` |
| `srp_hull_divB_t20_SW_el20` | v2 | 294 | 1481 | 1453 | 28 | 98.1% | 791 | 0.534 | 7.63 | 0.634 | 567 | 27 | 4.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_SW_el20.md` |
| `srp_hull_divB_t20_SW_el30` | v2 | 294 | 1481 | 1444 | 37 | 97.5% | 732 | 0.494 | 7.40 | 0.640 | 567 | 36 | 6.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t20_SW_el30.md` |
| `srp_hull_divB_t30_FULL60` | v2 | 1562 | 7564 | 7339 | 225 | 97.0% | 2465 | 0.326 | 6.28 | 0.692 | 2562 | 225 | 8.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_FULL60.md` |
| `srp_hull_divB_t30_FULL99` | v2 | 1562 | 7564 | 7420 | 144 | 98.1% | 2593 | 0.343 | 6.41 | 0.688 | 2562 | 144 | 5.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_FULL99.md` |
| `srp_hull_divB_t30_GBM30` | v2 | 294 | 1481 | 1446 | 35 | 97.6% | 403 | 0.272 | 6.29 | 0.668 | 567 | 35 | 6.2% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_GBM30.md` |
| `srp_hull_divB_t30_GBM50` | v2 | 294 | 1481 | 1449 | 32 | 97.8% | 409 | 0.276 | 6.32 | 0.668 | 567 | 32 | 5.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_GBM50.md` |
| `srp_hull_divB_t30_GBM70` | v2 | 294 | 1481 | 1451 | 30 | 98.0% | 422 | 0.285 | 6.37 | 0.666 | 567 | 30 | 5.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_GBM70.md` |
| `srp_hull_divB_t30_GBM90` | v2 | 294 | 1481 | 1451 | 30 | 98.0% | 471 | 0.318 | 6.54 | 0.663 | 567 | 30 | 5.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_GBM90.md` |
| `srp_hull_divB_t30_OLD60` | v2 | 303 | 1090 | 1089 | 1 | 99.9% | 443 | 0.406 | 5.67 | 0.741 | 29 | 1 | 3.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_OLD60.md` |
| `srp_hull_divB_t30_OLD99` | v2 | 303 | 1090 | 1090 | 0 | 100.0% | 456 | 0.418 | 5.72 | 0.741 | 29 | 0 | 0.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_OLD99.md` |
| `srp_hull_divB_t30_SP60` | v2 | 294 | 1481 | 1397 | 84 | 94.3% | 398 | 0.269 | 6.11 | 0.675 | 567 | 84 | 14.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_SP60.md` |
| `srp_hull_divB_t30_SP90` | v2 | 294 | 1481 | 1447 | 34 | 97.7% | 417 | 0.282 | 6.34 | 0.666 | 567 | 34 | 6.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_SP90.md` |
| `srp_hull_divB_t30_SP99` | v2 | 294 | 1481 | 1449 | 32 | 97.8% | 419 | 0.283 | 6.35 | 0.665 | 567 | 32 | 5.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_SP99.md` |
| `srp_hull_divB_t30_SW_base` | v2 | 294 | 1481 | 1397 | 84 | 94.3% | 398 | 0.269 | 6.11 | 0.675 | 567 | 84 | 14.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_SW_base.md` |
| `srp_hull_divB_t30_SW_base_nodonut` | v2 | 294 | 1481 | 1137 | 344 | 76.8% | 137 | 0.093 | 4.33 | 0.665 | 567 | 344 | 60.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_SW_base_nodonut.md` |
| `srp_hull_divB_t30_SW_el20` | v2 | 294 | 1481 | 1440 | 41 | 97.2% | 500 | 0.338 | 6.60 | 0.651 | 567 | 40 | 7.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_SW_el20.md` |
| `srp_hull_divB_t30_SW_el30` | v2 | 294 | 1481 | 1430 | 51 | 96.6% | 449 | 0.303 | 6.39 | 0.663 | 567 | 50 | 8.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t30_SW_el30.md` |
| `srp_hull_divB_t40_FULL60` | v2 | 1562 | 7564 | 7190 | 374 | 95.1% | 1376 | 0.182 | 5.48 | 0.719 | 2562 | 374 | 14.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_FULL60.md` |
| `srp_hull_divB_t40_FULL99` | v2 | 1562 | 7564 | 7356 | 208 | 97.3% | 1557 | 0.206 | 5.71 | 0.712 | 2562 | 208 | 8.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_FULL99.md` |
| `srp_hull_divB_t40_GBM30` | v2 | 294 | 1481 | 1430 | 51 | 96.6% | 236 | 0.159 | 5.67 | 0.689 | 567 | 51 | 9.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_GBM30.md` |
| `srp_hull_divB_t40_GBM50` | v2 | 294 | 1481 | 1437 | 44 | 97.0% | 245 | 0.165 | 5.72 | 0.687 | 567 | 44 | 7.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_GBM50.md` |
| `srp_hull_divB_t40_GBM70` | v2 | 294 | 1481 | 1444 | 37 | 97.5% | 262 | 0.177 | 5.80 | 0.685 | 567 | 37 | 6.5% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_GBM70.md` |
| `srp_hull_divB_t40_GBM90` | v2 | 294 | 1481 | 1448 | 33 | 97.8% | 333 | 0.225 | 6.06 | 0.678 | 567 | 33 | 5.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_GBM90.md` |
| `srp_hull_divB_t40_OLD60` | v2 | 303 | 1090 | 1089 | 1 | 99.9% | 296 | 0.272 | 5.14 | 0.768 | 29 | 1 | 3.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_OLD60.md` |
| `srp_hull_divB_t40_OLD99` | v2 | 303 | 1090 | 1090 | 0 | 100.0% | 319 | 0.293 | 5.24 | 0.766 | 29 | 0 | 0.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_OLD99.md` |
| `srp_hull_divB_t40_SP60` | v2 | 294 | 1481 | 1335 | 146 | 90.1% | 222 | 0.150 | 5.30 | 0.700 | 567 | 146 | 25.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_SP60.md` |
| `srp_hull_divB_t40_SP90` | v2 | 294 | 1481 | 1429 | 52 | 96.5% | 254 | 0.172 | 5.72 | 0.684 | 567 | 52 | 9.2% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_SP90.md` |
| `srp_hull_divB_t40_SP99` | v2 | 294 | 1481 | 1435 | 46 | 96.9% | 257 | 0.174 | 5.76 | 0.683 | 567 | 46 | 8.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_SP99.md` |
| `srp_hull_divB_t40_SW_base` | v2 | 294 | 1481 | 1335 | 146 | 90.1% | 222 | 0.150 | 5.30 | 0.700 | 567 | 146 | 25.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_SW_base.md` |
| `srp_hull_divB_t40_SW_base_nodonut` | v2 | 294 | 1481 | 1122 | 359 | 75.8% | 114 | 0.077 | 4.20 | 0.672 | 567 | 359 | 63.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_SW_base_nodonut.md` |
| `srp_hull_divB_t40_SW_el20` | v2 | 294 | 1481 | 1386 | 95 | 93.6% | 278 | 0.188 | 5.66 | 0.668 | 567 | 94 | 16.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_SW_el20.md` |
| `srp_hull_divB_t40_SW_el30` | v2 | 294 | 1481 | 1361 | 120 | 91.9% | 253 | 0.171 | 5.49 | 0.679 | 567 | 119 | 21.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_SW_el30.md` |
| `srp_hull_divB_t40_nbSP60` | v2 | 1696 | 7632 | 7631 | 1 | 100.0% | 1873 | 0.245 | 5.60 | 0.785 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_nbSP60.md` |
| `srp_hull_divB_t40_occbSP60` | v2 | 1640 | 7380 | 7380 | 0 | 100.0% | 1637 | 0.222 | 5.50 | 0.790 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t40_occbSP60.md` |
| `srp_hull_divB_t50_FULL60` | v2 | 1562 | 7564 | 6996 | 568 | 92.5% | 893 | 0.118 | 5.05 | 0.730 | 2562 | 568 | 22.2% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_FULL60.md` |
| `srp_hull_divB_t50_FULL99` | v2 | 1562 | 7564 | 7286 | 278 | 96.3% | 1111 | 0.147 | 5.38 | 0.723 | 2562 | 278 | 10.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_FULL99.md` |
| `srp_hull_divB_t50_GBM30` | v2 | 294 | 1481 | 1413 | 68 | 95.4% | 154 | 0.104 | 5.33 | 0.700 | 567 | 68 | 12.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_GBM30.md` |
| `srp_hull_divB_t50_GBM50` | v2 | 294 | 1481 | 1421 | 60 | 95.9% | 165 | 0.111 | 5.39 | 0.699 | 567 | 60 | 10.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_GBM50.md` |
| `srp_hull_divB_t50_GBM70` | v2 | 294 | 1481 | 1435 | 46 | 96.9% | 185 | 0.125 | 5.51 | 0.695 | 567 | 46 | 8.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_GBM70.md` |
| `srp_hull_divB_t50_GBM90` | v2 | 294 | 1481 | 1443 | 38 | 97.4% | 273 | 0.184 | 5.84 | 0.686 | 567 | 38 | 6.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_GBM90.md` |
| `srp_hull_divB_t50_NK_el20` | v2 | 294 | 1481 | 1370 | 111 | 92.5% | 708 | 0.478 | 7.07 | 0.656 | 567 | 110 | 19.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_NK_el20.md` |
| `srp_hull_divB_t50_NK_el30` | v2 | 298 | 1503 | 1355 | 148 | 90.2% | 594 | 0.395 | 6.54 | 0.674 | 572 | 147 | 25.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_NK_el30.md` |
| `srp_hull_divB_t50_OLD60` | v2 | 303 | 1090 | 1088 | 2 | 99.8% | 214 | 0.196 | 4.80 | 0.788 | 29 | 2 | 6.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_OLD60.md` |
| `srp_hull_divB_t50_OLD99` | v2 | 303 | 1090 | 1089 | 1 | 99.9% | 246 | 0.226 | 4.95 | 0.784 | 29 | 1 | 3.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_OLD99.md` |
| `srp_hull_divB_t50_SP60` | v2 | 294 | 1481 | 1257 | 224 | 84.9% | 139 | 0.094 | 4.75 | 0.714 | 567 | 224 | 39.5% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_SP60.md` |
| `srp_hull_divB_t50_SP90` | v2 | 294 | 1481 | 1403 | 78 | 94.7% | 174 | 0.117 | 5.36 | 0.697 | 567 | 78 | 13.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_SP90.md` |
| `srp_hull_divB_t50_SP99` | v2 | 294 | 1481 | 1418 | 63 | 95.7% | 178 | 0.120 | 5.43 | 0.695 | 567 | 63 | 11.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_SP99.md` |
| `srp_hull_divB_t50_SW_base` | v2 | 294 | 1481 | 1257 | 224 | 84.9% | 139 | 0.094 | 4.75 | 0.714 | 567 | 224 | 39.5% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_SW_base.md` |
| `srp_hull_divB_t50_SW_base_nodonut` | v2 | 294 | 1481 | 1112 | 369 | 75.1% | 107 | 0.072 | 4.15 | 0.676 | 567 | 369 | 65.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_SW_base_nodonut.md` |
| `srp_hull_divB_t50_SW_el20` | v2 | 294 | 1481 | 1305 | 176 | 88.1% | 162 | 0.109 | 4.99 | 0.675 | 567 | 175 | 30.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_SW_el20.md` |
| `srp_hull_divB_t50_SW_el30` | v2 | 294 | 1481 | 1281 | 200 | 86.5% | 130 | 0.088 | 4.80 | 0.690 | 567 | 199 | 35.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_SW_el30.md` |
| `srp_hull_divB_t50_reNNcSd_am1_stkb` | v2 | 1562 | 7564 | 6922 | 642 | 91.5% | 676 | 0.089 | 4.86 | 0.719 | 2562 | 642 | 25.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_reNNcSd_am1_stkb.md` |
| `srp_hull_divB_t50_reNNfpSd_am1` | v2 | 303 | 1090 | 1088 | 2 | 99.8% | 214 | 0.196 | 4.80 | 0.788 | 29 | 2 | 6.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_reNNfpSd_am1.md` |
| `srp_hull_divB_t50_reNNfpSd_am1_stkb` | v2 | 1562 | 7564 | 6996 | 568 | 92.5% | 893 | 0.118 | 5.05 | 0.730 | 2562 | 568 | 22.2% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t50_reNNfpSd_am1_stkb.md` |
| `srp_hull_divB_t60_FULL60` | v2 | 1562 | 7564 | 6816 | 748 | 90.1% | 684 | 0.090 | 4.80 | 0.730 | 2562 | 748 | 29.2% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_FULL60.md` |
| `srp_hull_divB_t60_FULL99` | v2 | 1562 | 7564 | 7216 | 348 | 95.4% | 921 | 0.122 | 5.21 | 0.727 | 2562 | 348 | 13.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_FULL99.md` |
| `srp_hull_divB_t60_GBM30` | v2 | 294 | 1481 | 1402 | 79 | 94.7% | 123 | 0.083 | 5.19 | 0.704 | 567 | 79 | 13.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_GBM30.md` |
| `srp_hull_divB_t60_GBM50` | v2 | 294 | 1481 | 1413 | 68 | 95.4% | 136 | 0.092 | 5.27 | 0.701 | 567 | 68 | 12.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_GBM50.md` |
| `srp_hull_divB_t60_GBM70` | v2 | 294 | 1481 | 1430 | 51 | 96.6% | 157 | 0.106 | 5.40 | 0.698 | 567 | 51 | 9.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_GBM70.md` |
| `srp_hull_divB_t60_GBM90` | v2 | 294 | 1481 | 1439 | 42 | 97.2% | 247 | 0.167 | 5.73 | 0.689 | 567 | 42 | 7.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_GBM90.md` |
| `srp_hull_divB_t60_OLD60` | v2 | 303 | 1090 | 1086 | 4 | 99.6% | 170 | 0.156 | 4.60 | 0.795 | 29 | 3 | 10.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_OLD60.md` |
| `srp_hull_divB_t60_OLD99` | v2 | 303 | 1090 | 1088 | 2 | 99.8% | 204 | 0.187 | 4.78 | 0.792 | 29 | 1 | 3.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_OLD99.md` |
| `srp_hull_divB_t60_SP60` | v2 | 294 | 1481 | 1222 | 259 | 82.5% | 112 | 0.076 | 4.54 | 0.715 | 567 | 259 | 45.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_SP60.md` |
| `srp_hull_divB_t60_SP90` | v2 | 294 | 1481 | 1392 | 89 | 94.0% | 142 | 0.096 | 5.22 | 0.698 | 567 | 89 | 15.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_SP90.md` |
| `srp_hull_divB_t60_SP99` | v2 | 294 | 1481 | 1409 | 72 | 95.1% | 147 | 0.099 | 5.29 | 0.696 | 567 | 72 | 12.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_SP99.md` |
| `srp_hull_divB_t60_SW_base` | v2 | 294 | 1481 | 1222 | 259 | 82.5% | 112 | 0.076 | 4.54 | 0.715 | 567 | 259 | 45.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_SW_base.md` |
| `srp_hull_divB_t60_SW_base_nodonut` | v2 | 294 | 1481 | 1109 | 372 | 74.9% | 107 | 0.072 | 4.14 | 0.675 | 567 | 372 | 65.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_SW_base_nodonut.md` |
| `srp_hull_divB_t60_SW_el20` | v2 | 294 | 1481 | 1249 | 232 | 84.3% | 125 | 0.084 | 4.67 | 0.679 | 567 | 231 | 40.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_SW_el20.md` |
| `srp_hull_divB_t60_SW_el30` | v2 | 294 | 1481 | 1244 | 237 | 84.0% | 83 | 0.056 | 4.51 | 0.694 | 567 | 236 | 41.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_SW_el30.md` |
| `srp_hull_divB_t60_nbSP99` | v2 | 1696 | 7632 | 7631 | 1 | 100.0% | 1089 | 0.143 | 5.14 | 0.811 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_nbSP99.md` |
| `srp_hull_divB_t60_occbSP99` | v2 | 1640 | 7380 | 7379 | 1 | 100.0% | 899 | 0.122 | 5.05 | 0.817 | 0 | 0 | – | 2026-10-07 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t60_occbSP99.md` |
| `srp_hull_divB_t70_FULL60` | v2 | 1562 | 7564 | 6290 | 1274 | 83.2% | 478 | 0.063 | 4.33 | 0.713 | 2562 | 1274 | 49.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_FULL60.md` |
| `srp_hull_divB_t70_FULL99` | v2 | 1562 | 7564 | 7002 | 562 | 92.6% | 746 | 0.099 | 4.96 | 0.724 | 2562 | 562 | 21.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_FULL99.md` |
| `srp_hull_divB_t70_GBM30` | v2 | 294 | 1481 | 1392 | 89 | 94.0% | 100 | 0.068 | 5.07 | 0.706 | 567 | 89 | 15.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_GBM30.md` |
| `srp_hull_divB_t70_GBM50` | v2 | 294 | 1481 | 1407 | 74 | 95.0% | 112 | 0.076 | 5.17 | 0.704 | 567 | 74 | 13.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_GBM50.md` |
| `srp_hull_divB_t70_GBM70` | v2 | 294 | 1481 | 1424 | 57 | 96.2% | 136 | 0.092 | 5.31 | 0.700 | 567 | 57 | 10.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_GBM70.md` |
| `srp_hull_divB_t70_GBM90` | v2 | 294 | 1481 | 1436 | 45 | 97.0% | 229 | 0.155 | 5.66 | 0.691 | 567 | 45 | 7.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_GBM90.md` |
| `srp_hull_divB_t70_OLD60` | v2 | 303 | 1090 | 1071 | 19 | 98.3% | 117 | 0.107 | 4.34 | 0.805 | 29 | 17 | 58.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_OLD60.md` |
| `srp_hull_divB_t70_OLD99` | v2 | 303 | 1090 | 1078 | 12 | 98.9% | 155 | 0.142 | 4.57 | 0.803 | 29 | 11 | 37.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_OLD99.md` |
| `srp_hull_divB_t70_SP60` | v2 | 294 | 1481 | 1154 | 327 | 77.9% | 84 | 0.057 | 4.21 | 0.701 | 567 | 327 | 57.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_SP60.md` |
| `srp_hull_divB_t70_SP90` | v2 | 294 | 1481 | 1362 | 119 | 92.0% | 119 | 0.080 | 5.04 | 0.695 | 567 | 119 | 21.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_SP90.md` |
| `srp_hull_divB_t70_SP99` | v2 | 294 | 1481 | 1382 | 99 | 93.3% | 125 | 0.084 | 5.13 | 0.694 | 567 | 99 | 17.5% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_SP99.md` |
| `srp_hull_divB_t70_SW_base` | v2 | 294 | 1481 | 1154 | 327 | 77.9% | 84 | 0.057 | 4.21 | 0.701 | 567 | 327 | 57.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_SW_base.md` |
| `srp_hull_divB_t70_SW_base_nodonut` | v2 | 294 | 1481 | 1106 | 375 | 74.7% | 107 | 0.072 | 4.13 | 0.675 | 567 | 375 | 66.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_SW_base_nodonut.md` |
| `srp_hull_divB_t70_SW_el20` | v2 | 294 | 1481 | 1211 | 270 | 81.8% | 100 | 0.068 | 4.46 | 0.672 | 567 | 269 | 47.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_SW_el20.md` |
| `srp_hull_divB_t70_SW_el30` | v2 | 294 | 1481 | 1209 | 272 | 81.6% | 64 | 0.043 | 4.33 | 0.689 | 567 | 271 | 47.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t70_SW_el30.md` |
| `srp_hull_divB_t80_FULL60` | v2 | 1562 | 7564 | 6072 | 1492 | 80.3% | 383 | 0.051 | 4.13 | 0.705 | 2562 | 1492 | 58.2% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_FULL60.md` |
| `srp_hull_divB_t80_FULL99` | v2 | 1562 | 7564 | 6919 | 645 | 91.5% | 660 | 0.087 | 4.85 | 0.723 | 2562 | 645 | 25.2% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_FULL99.md` |
| `srp_hull_divB_t80_GBM30` | v2 | 294 | 1481 | 1387 | 94 | 93.7% | 86 | 0.058 | 5.01 | 0.707 | 567 | 94 | 16.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_GBM30.md` |
| `srp_hull_divB_t80_GBM50` | v2 | 294 | 1481 | 1403 | 78 | 94.7% | 98 | 0.066 | 5.11 | 0.705 | 567 | 78 | 13.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_GBM50.md` |
| `srp_hull_divB_t80_GBM70` | v2 | 294 | 1481 | 1422 | 59 | 96.0% | 121 | 0.082 | 5.25 | 0.701 | 567 | 59 | 10.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_GBM70.md` |
| `srp_hull_divB_t80_GBM90` | v2 | 294 | 1481 | 1436 | 45 | 97.0% | 218 | 0.147 | 5.63 | 0.692 | 567 | 45 | 7.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_GBM90.md` |
| `srp_hull_divB_t80_OLD60` | v2 | 303 | 1090 | 1069 | 21 | 98.1% | 98 | 0.090 | 4.27 | 0.807 | 29 | 19 | 65.5% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_OLD60.md` |
| `srp_hull_divB_t80_OLD99` | v2 | 303 | 1090 | 1076 | 14 | 98.7% | 141 | 0.129 | 4.51 | 0.804 | 29 | 13 | 44.8% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_OLD99.md` |
| `srp_hull_divB_t80_SP60` | v2 | 294 | 1481 | 1127 | 354 | 76.1% | 67 | 0.045 | 4.06 | 0.696 | 567 | 354 | 62.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_SP60.md` |
| `srp_hull_divB_t80_SP90` | v2 | 294 | 1481 | 1349 | 132 | 91.1% | 102 | 0.069 | 4.94 | 0.693 | 567 | 132 | 23.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_SP90.md` |
| `srp_hull_divB_t80_SP99` | v2 | 294 | 1481 | 1372 | 109 | 92.6% | 109 | 0.074 | 5.04 | 0.693 | 567 | 109 | 19.2% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_SP99.md` |
| `srp_hull_divB_t80_SW_base` | v2 | 294 | 1481 | 1127 | 354 | 76.1% | 67 | 0.045 | 4.06 | 0.696 | 567 | 354 | 62.4% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_SW_base.md` |
| `srp_hull_divB_t80_SW_base_nodonut` | v2 | 294 | 1481 | 1106 | 375 | 74.7% | 107 | 0.072 | 4.13 | 0.675 | 567 | 375 | 66.1% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_SW_base_nodonut.md` |
| `srp_hull_divB_t80_SW_el20` | v2 | 294 | 1481 | 1168 | 313 | 78.9% | 81 | 0.055 | 4.25 | 0.664 | 567 | 312 | 55.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_SW_el20.md` |
| `srp_hull_divB_t80_SW_el30` | v2 | 294 | 1481 | 1163 | 318 | 78.5% | 42 | 0.028 | 4.10 | 0.679 | 567 | 317 | 55.9% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_divB_t80_SW_el30.md` |
| `srp_hull_semcluster_reNNcSd_am1_stkb` | v2 | 1562 | 7564 | 7469 | 95 | 98.7% | 6329 | 0.837 | 8.83 | 0.623 | 2562 | 95 | 3.7% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_semcluster_reNNcSd_am1_stkb.md` |
| `srp_hull_semcluster_reNNfpSd_am1` | v2 | 303 | 1090 | 1090 | 0 | 100.0% | 1122 | 1.029 | 8.35 | 0.689 | 29 | 0 | 0.0% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_semcluster_reNNfpSd_am1.md` |
| `srp_hull_semcluster_reNNfpSd_am1_stkb` | v2 | 1562 | 7564 | 7471 | 93 | 98.8% | 7564 | 1.000 | 9.63 | 0.636 | 2562 | 93 | 3.6% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_semcluster_reNNfpSd_am1_stkb.md` |
| `srp_hull_semcluster_reNNfpSd_am1_stkb_nodonut` | v2 | 294 | 1481 | 1173 | 308 | 79.2% | 226 | 0.153 | 4.76 | 0.649 | 567 | 308 | 54.3% | 2026-10-04 | `srp/stage2_instances/RESULT_match_eval_v2_srp_hull_semcluster_reNNfpSd_am1_stkb_nodonut.md` |
