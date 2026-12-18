# 新管線(空場景去背 + 不重疊遮罩分割)× 重訓 GNN — 全量結果(2026-12-18)

## 管線與產物(每步 4350 場、0 錯誤)
| 步 | 腳本 | 輸出 root |
|---|---|---|
| 遮罩分割 + CLIP | srp/stage2_instances/partition_masks_bg_gpu.py | data/eval/mv2bg_partition |
| 分群建實例 | srp/stage2_instances/voxel_sem_cluster_partition.py | srp_hull_semclsPart_bgonly_am1_{nb,occb,stkb} |
| 純度欄位(評估用) | srp/stage4_probe/build_mesh_owner_bgonly.py | srp_hull_meshowner_bgonly_am1 |
| GT 長框(新 hull) | srp/stage4_probe/gt_bbox_grow_labels_bgonly.py | srp_hull_gtbboxgrow_bgonly_am1 |
| 建圖 | srp/stage5_gnn/build_graph_partition.py(OUT_DIR=gnn_graph_partition_gtb GT_ROOT=srp_hull_gtbboxgrow_bgonly_am1) | data/eval/gnn_graph_partition_gtb |
| 群物體編號(MALIS) | srp/stage5_gnn/build_node_obj_partition.py | data/eval/gnn_graph_partition_gtb_nodeobj |
| 訓練 | srp/stage5_gnn/train_v3_malis.py(正式設定 occmalisBCEmpdp005;tag partgtb_occmalisBCEmpdp005_pbn_lr1e4) | ckpt_partgtb_..._fold{0-4}_{es,best}.pt、ckpt_partgtb_..._full_{es,best}.pt |
| 合併(交叉驗證分數,P>0.9,θ=1.01) | srp/stage2_instances/merge_gbm_guard_partition.py | srp_hull_divB_t101_partgtbp9_{g} |
| 長框 / 清<50 / 重長框 | pred_bbox_grow_partition.py、drop_small_regrow.py | srp_hull_predbboxgrow_partgtbp9[_drop50]_{g} |
| 評估 | srp/stage5_gnn/eval_mk/stage_records_owner.py | data/eval/srp_stage_records_partition/{A_partition_full,B_merge_partgtb,C_bbox_partgtb,C2_bbox_drop50_partgtb} |

排程與日誌:data/eval/srp_formal_logs/{gtbboxgrow_bgonly,graph_partition_gtb,partgtb}/;data/eval/mv2bg_partition/_logs/full_20261218/。
真值補建原 4 支中 2 支被 OOM 砍(04:57、05:04),剩 1251 場改每 50 場重開補跑,0 錯誤。

## 訓練
- 圖:4350 場 / 邊 1,158,901(進損失 1,157,983)。
- 5-fold:fold0 es ep43 val 0.0800;fold1 ep41 0.0644;fold2 ep56 0.0655;fold3 ep34 0.0855;fold4 ep49 0.0710;共 129.9 分。
- 最終權重:訓練 3915、驗證 435,es ep35 val 0.0664,32.5 分。
- 邊層級 OOF AUC 0.9897 —— 只是邊分數,不代表實例分割,不可當依據。

## 洩漏(分母 = 19,862 物體;GLOBAL_EXCLUDE 物體 0 個;stkb 1330 場 = 已排除畫面外死區的 scenes_mk_4350)
洩漏 = 物體真實 voxel 落在主物體不是自己的實例的比例;5/20/50% 只是分布刻度。

| 段 | 組 | 場 | 物體 | 沒找到 | 洩漏>0 | >5% | >20% | >50% | 平均 | 中位 | 最大 | 只有1塊 | 實例數 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A 分群(GNN前) | nb | 1384 | 6127 | 0 | 1 | 1 | 1 | 1 | 0.01% | 0.00% | 85.9% | 547 | 93946 |
| A 分群(GNN前) | occb | 1636 | 7360 | 0 | 11 | 0 | 0 | 0 | 0.00% | 0.00% | 2.1% | 731 | 107142 |
| A 分群(GNN前) | stkb | 1330 | 6375 | 3 | 3251 | 679 | 138 | 81 | 2.75% | 0.08% | 100% | 325 | 129931 |
| A 分群(GNN前) | 全部 | 4350 | 19862 | 3 | 3263 | 680 | 139 | 82 | 0.89% | 0.00% | 100% | 1603 | 331019 |
| B 合併後 | nb | 1384 | 6127 | 4 | 5 | 5 | 4 | 4 | 0.07% | 0.00% | 100% | 5946 | 6340 |
| B 合併後 | occb | 1636 | 7360 | 30 | 34 | 30 | 30 | 30 | 0.41% | 0.00% | 100% | 7259 | 7433 |
| B 合併後 | stkb | 1330 | 6375 | 42 | 3373 | 701 | 177 | 125 | 3.40% | 0.14% | 100% | 5034 | 9798 |
| B 合併後 | 全部 | 4350 | 19862 | 76 | 3412 | 736 | 211 | 159 | 1.26% | 0.00% | 100% | 18239 | 23571 |
| C 長框後 | nb | 1384 | 6127 | 4 | 9 | 4 | 4 | 4 | 0.07% | 0.00% | 100% | 5946 | 6340 |
| C 長框後 | occb | 1636 | 7360 | 30 | 45 | 30 | 30 | 30 | 0.41% | 0.00% | 100% | 7259 | 7433 |
| C 長框後 | stkb | 1330 | 6375 | 45 | 3423 | 564 | 176 | 129 | 3.14% | 0.05% | 100% | 5023 | 9798 |
| C 長框後 | 全部 | 4350 | 19862 | 79 | 3477 | 598 | 210 | 163 | 1.18% | 0.00% | 100% | 18228 | 23571 |
| C2 最終 | nb | 1384 | 6127 | 4 | 9 | 4 | 4 | 4 | 0.07% | 0.00% | 100% | 6106 | 6140 |
| C2 最終 | occb | 1636 | 7360 | 30 | 44 | 30 | 30 | 30 | 0.41% | 0.00% | 100% | 7319 | 7344 |
| C2 最終 | stkb | 1330 | 6375 | 64 | 3402 | 564 | 176 | 130 | 3.15% | 0.04% | 100% | 6100 | 6535 |
| C2 最終 | 全部 | 4350 | 19862 | 98 | 3455 | 598 | 210 | 164 | 1.18% | 0.00% | 100% | 19525 | 20019 |

## 合併方法(讀程式確認)
P>0.9 的圖邊依機率高→低做 union-find,取連通塊 = single linkage。完整度守衛在 θ=1.01 下永不觸發(div 夾在 [0,1])。
2026-12-18 使用者:合併維持 single linkage(「先這樣」);average linkage 未評估。
「沒找到多半是一條錯的高分邊把整個物體併進鄰物」為待驗證假設,未逐案查。

## 完整流程
- 可重跑的一支腳本:srp/pipeline_partition_20261218/run_pipeline.sh(步驟 capture→hull→mvs→shell→part→group→owner→gt→graph→train→post→eval)。
- 當時實際執行的排程腳本原樣保存在 srp/pipeline_partition_20261218/as_run/。
- 空場景只拍一次、所有場景共用(empty_scene0001;partition_masks_bg.py 讀同一份),plan 副本 srp/pipeline_partition_20261218/empty_scene_plan.json。
- 權重 ckpt_partgtb_*.pt 依 .gitignore(srp/stage5_gnn/*.pt)不進 git,在本機 srp/stage5_gnn/。
