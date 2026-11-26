# 群純度(GT bbox 長框真值):語意分群(GNN 訓練資料)與 c4 合併後

- 產生:`srp/stage4_probe/gen_result_group_purity_gtbbox.py`,2026-11-25T04:21:45,repo HEAD `52da21d`(程式檔可能未 commit)。數字每次從來源重算。
- 逐群/逐物體來源:`group_purity_gtbbox.py`(指標 import `stack_leak_nosep.label_stats`,原檔未改)→ `group_purity_gtbbox_groups.csv`、`_objects.csv`。
- 真值:`data/eval/srp_hull_gtbboxgrow_am1`(`gt_bbox_grow_labels.py`;GT 網格 bbox 往外長,碰到別框整面停、完全離開自己 26 連通 hull 塊才停;框內鬼影算該物體,使用者定)。**只取表面 voxel**;重疊(N+1)/邊界(N+2)當 0。
- hull:`srp_hull_mv2_v12_am1`;合併前:`srp_hull_semcluster_reNNfpSd_am1_{stkb,occb,nb}`;合併後:`srp_hull_divB_t101_{c4pbnlr1e490,occbc4pbnlr1e490,nbc4pbnlr1e490}`(GNN c4,p=0.90)。
- 「表面」= hull 幾何表面(occupied 且 6 鄰居至少一空,`add_surface_mask.py`),**不是可見**;「可見」= `srp_voxel_clipidx_am1` 中 12 視角至少一次是最前。
- 訓練場 = `pair_feats_pooled.csv` 的場,扣 train_cv4 排除的 nb6_scene0111 / nb6_scene0056。

> ⚠ **排除項**:(1) 多數物體為 GEX(skillet_lid / windex_bottle / colored_wood_blocks / dice)的群不計純度與下限①;GEX 物體不計洩漏與下限②。(2) 群內完全沒有真值表面 voxel 的群(nogt)不計純度,另列數量。(3) nb6_scene0111 / nb6_scene0056 無 c4 輸出,只有合併前。

## 1. 群純度

| 組 | 階段 | 進訓練 | 場數 | 群數(全部) | nogt 群 | 多數為GEX群 | 計入群數 | 純度 min | p5 | p10 | p25 | 中位 | voxel加權平均 | 訓練標籤錯群數 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stkb | 合併前 | 是 | 1560 | 15029 | 0 | 0 | 15029 | 0.500 | 0.560 | 0.635 | 0.994 | 1.000 | 0.882 | 1427 |
| stkb | 合併前 | 否 | 2 | 6 | 0 | 0 | 6 | 0.563 | 0.581 | 0.599 | 0.727 | 1.000 | 0.820 | 1 |
| stkb | 合併前 | 全部 | 1562 | 15035 | 0 | 0 | 15035 | 0.500 | 0.560 | 0.635 | 0.994 | 1.000 | 0.882 | 1428 |
| stkb | 合併後 | 是 | 1560 | 8240 | 0 | 0 | 8240 | 0.500 | 0.530 | 0.565 | 0.777 | 1.000 | 0.867 | — |
| stkb | 合併後 | 否 | 2 | 6 | 0 | 0 | 6 | 0.563 | 0.581 | 0.599 | 0.727 | 1.000 | 0.820 | — |
| stkb | 合併後 | 全部 | 1562 | 8246 | 0 | 0 | 8246 | 0.500 | 0.530 | 0.565 | 0.777 | 1.000 | 0.867 | — |
| occb | 合併前 | 是 | 1539 | 14447 | 11 | 0 | 14436 | 0.537 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 75 |
| occb | 合併前 | 否 | 101 | 374 | 0 | 0 | 374 | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| occb | 合併前 | 全部 | 1640 | 14821 | 11 | 0 | 14810 | 0.537 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 75 |
| occb | 合併後 | 是 | 1539 | 7336 | 1 | 0 | 7335 | 0.516 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | — |
| occb | 合併後 | 否 | 101 | 374 | 0 | 0 | 374 | 0.994 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| occb | 合併後 | 全部 | 1640 | 7710 | 1 | 0 | 7709 | 0.516 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | — |
| nb | 合併前 | 是 | 1568 | 15001 | 4 | 0 | 14997 | 0.516 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 87 |
| nb | 合併前 | 否 | 128 | 501 | 0 | 0 | 501 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 0 |
| nb | 合併前 | 全部 | 1696 | 15502 | 4 | 0 | 15498 | 0.516 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 87 |
| nb | 合併後 | 是 | 1568 | 7658 | 2 | 0 | 7656 | 0.516 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| nb | 合併後 | 否 | 126 | 475 | 0 | 0 | 475 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| nb | 合併後 | 全部 | 1694 | 8133 | 2 | 0 | 8131 | 0.516 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | — |
| all | 合併前 | 是 | 4667 | 44477 | 15 | 0 | 44462 | 0.500 | 0.755 | 1.000 | 1.000 | 1.000 | 0.956 | 1589 |
| all | 合併前 | 否 | 231 | 881 | 0 | 0 | 881 | 0.563 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | 1 |
| all | 合併前 | 全部 | 4898 | 45358 | 15 | 0 | 45343 | 0.500 | 0.765 | 1.000 | 1.000 | 1.000 | 0.957 | 1590 |
| all | 合併後 | 是 | 4667 | 23234 | 3 | 0 | 23231 | 0.500 | 0.600 | 0.850 | 1.000 | 1.000 | 0.950 | — |
| all | 合併後 | 否 | 229 | 855 | 0 | 0 | 855 | 0.563 | 1.000 | 1.000 | 1.000 | 1.000 | 0.999 | — |
| all | 合併後 | 全部 | 4896 | 24089 | 3 | 0 | 24086 | 0.500 | 0.604 | 0.866 | 1.000 | 1.000 | 0.951 | — |

- 訓練標籤錯 = 訓練身分(`diag_nest_signal.obj_of_groups`,遮罩 12 視角 IoU 加總 argmax)≠ 真值多數物體。只有合併前有訓練身分。

## 2. 逐物體洩漏%(表面)

| 組 | 階段 | 進訓練 | 物體數(非GEX) | 洩漏 p50 | p75 | p90 | p95 | max | 平均 |
|---|---|---|---|---|---|---|---|---|---|
| stkb | 合併前 | 是 | 7556 | 0.000 | 0.182 | 0.403 | 0.484 | 1.000 | 0.111 |
| stkb | 合併前 | 否 | 8 | 0.000 | 0.117 | 0.528 | 0.597 | 0.665 | 0.142 |
| stkb | 合併前 | 全部 | 7564 | 0.000 | 0.182 | 0.403 | 0.484 | 1.000 | 0.111 |
| stkb | 合併後 | 是 | 7556 | 0.000 | 0.234 | 0.444 | 0.541 | 1.000 | 0.127 |
| stkb | 合併後 | 否 | 8 | 0.000 | 0.117 | 0.528 | 0.597 | 0.665 | 0.142 |
| stkb | 合併後 | 全部 | 7564 | 0.000 | 0.234 | 0.444 | 0.541 | 1.000 | 0.127 |
| occb | 合併前 | 是 | 7012 | 0.000 | 0.000 | 0.000 | 0.000 | 0.469 | 0.000 |
| occb | 合併前 | 否 | 368 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 | 0.000 |
| occb | 合併前 | 全部 | 7380 | 0.000 | 0.000 | 0.000 | 0.000 | 0.469 | 0.000 |
| occb | 合併後 | 是 | 7012 | 0.000 | 0.000 | 0.000 | 0.000 | 0.775 | 0.001 |
| occb | 合併後 | 否 | 368 | 0.000 | 0.000 | 0.000 | 0.000 | 0.002 | 0.000 |
| occb | 合併後 | 全部 | 7380 | 0.000 | 0.000 | 0.000 | 0.000 | 0.775 | 0.001 |
| nb | 合併前 | 是 | 7166 | 0.000 | 0.000 | 0.000 | 0.000 | 0.148 | 0.000 |
| nb | 合併前 | 否 | 465 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| nb | 合併前 | 全部 | 7631 | 0.000 | 0.000 | 0.000 | 0.000 | 0.148 | 0.000 |
| nb | 合併後 | 是 | 7166 | 0.000 | 0.000 | 0.000 | 0.000 | 0.822 | 0.000 |
| nb | 合併後 | 否 | 454 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| nb | 合併後 | 全部 | 7620 | 0.000 | 0.000 | 0.000 | 0.000 | 0.822 | 0.000 |
| all | 合併前 | 是 | 21734 | 0.000 | 0.000 | 0.131 | 0.341 | 1.000 | 0.039 |
| all | 合併前 | 否 | 841 | 0.000 | 0.000 | 0.000 | 0.000 | 0.665 | 0.001 |
| all | 合併前 | 全部 | 22575 | 0.000 | 0.000 | 0.115 | 0.331 | 1.000 | 0.037 |
| all | 合併後 | 是 | 21734 | 0.000 | 0.000 | 0.181 | 0.389 | 1.000 | 0.045 |
| all | 合併後 | 否 | 830 | 0.000 | 0.000 | 0.000 | 0.000 | 0.665 | 0.001 |
| all | 合併後 | 全部 | 22564 | 0.000 | 0.000 | 0.164 | 0.382 | 1.000 | 0.043 |

## 3. 合併改不了的錯誤下限(表面,依可見/不可見切)

| 組 | 階段 | 進訓練 | 場數 | 有真值表面voxel(非GEX) | 其中可見 | ②沒群號 | ②沒群號(可見) | ②沒群號(不可見) | ②比例 | 有群號且有真值 | ①群內少數 | ①(可見) | ①(不可見) | ①比例 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stkb | 合併前 | 是 | 1560 | 8886690 | 6778226 | 2591322 | 482858 | 2108464 | 0.2916 | 6295368 | 742493 | 742493 | 0 | 0.1179 |
| stkb | 合併前 | 否 | 2 | 4208 | 3357 | 1056 | 205 | 851 | 0.2510 | 3152 | 567 | 567 | 0 | 0.1799 |
| stkb | 合併前 | 全部 | 1562 | 8890898 | 6781583 | 2592378 | 483063 | 2109315 | 0.2916 | 6298520 | 743060 | 743060 | 0 | 0.1180 |
| stkb | 合併後 | 是 | 1560 | 8886690 | 6778226 | 2591322 | 482858 | 2108464 | 0.2916 | 6295368 | 834290 | 834290 | 0 | 0.1325 |
| stkb | 合併後 | 否 | 2 | 4208 | 3357 | 1056 | 205 | 851 | 0.2510 | 3152 | 567 | 567 | 0 | 0.1799 |
| stkb | 合併後 | 全部 | 1562 | 8890898 | 6781583 | 2592378 | 483063 | 2109315 | 0.2916 | 6298520 | 834857 | 834857 | 0 | 0.1325 |
| occb | 合併前 | 是 | 1539 | 6842509 | 5379181 | 1945346 | 482018 | 1463328 | 0.2843 | 4897163 | 3718 | 3718 | 0 | 0.0008 |
| occb | 合併前 | 否 | 101 | 230119 | 182052 | 67731 | 19664 | 48067 | 0.2943 | 162388 | 1 | 1 | 0 | 0.0000 |
| occb | 合併前 | 全部 | 1640 | 7072628 | 5561233 | 2013077 | 501682 | 1511395 | 0.2846 | 5059551 | 3719 | 3719 | 0 | 0.0007 |
| occb | 合併後 | 是 | 1539 | 6842509 | 5379181 | 1945346 | 482018 | 1463328 | 0.2843 | 4897163 | 6554 | 6554 | 0 | 0.0013 |
| occb | 合併後 | 否 | 101 | 230119 | 182052 | 67731 | 19664 | 48067 | 0.2943 | 162388 | 1 | 1 | 0 | 0.0000 |
| occb | 合併後 | 全部 | 1640 | 7072628 | 5561233 | 2013077 | 501682 | 1511395 | 0.2846 | 5059551 | 6555 | 6555 | 0 | 0.0013 |
| nb | 合併前 | 是 | 1568 | 8088396 | 6325312 | 2345733 | 582649 | 1763084 | 0.2900 | 5742663 | 1858 | 1858 | 0 | 0.0003 |
| nb | 合併前 | 否 | 128 | 344549 | 274594 | 98746 | 28791 | 69955 | 0.2866 | 245803 | 0 | 0 | 0 | 0.0000 |
| nb | 合併前 | 全部 | 1696 | 8432945 | 6599906 | 2444479 | 611440 | 1833039 | 0.2899 | 5988466 | 1858 | 1858 | 0 | 0.0003 |
| nb | 合併後 | 是 | 1568 | 8088396 | 6325312 | 2345733 | 582649 | 1763084 | 0.2900 | 5742663 | 2136 | 2136 | 0 | 0.0004 |
| nb | 合併後 | 否 | 126 | 328850 | 262458 | 93925 | 27533 | 66392 | 0.2856 | 234925 | 0 | 0 | 0 | 0.0000 |
| nb | 合併後 | 全部 | 1694 | 8417246 | 6587770 | 2439658 | 610182 | 1829476 | 0.2898 | 5977588 | 2136 | 2136 | 0 | 0.0004 |
| all | 合併前 | 是 | 4667 | 23817595 | 18482719 | 6882401 | 1547525 | 5334876 | 0.2890 | 16935194 | 748069 | 748069 | 0 | 0.0442 |
| all | 合併前 | 否 | 231 | 578876 | 460003 | 167533 | 48660 | 118873 | 0.2894 | 411343 | 568 | 568 | 0 | 0.0014 |
| all | 合併前 | 全部 | 4898 | 24396471 | 18942722 | 7049934 | 1596185 | 5453749 | 0.2890 | 17346537 | 748637 | 748637 | 0 | 0.0432 |
| all | 合併後 | 是 | 4667 | 23817595 | 18482719 | 6882401 | 1547525 | 5334876 | 0.2890 | 16935194 | 842980 | 842980 | 0 | 0.0498 |
| all | 合併後 | 否 | 229 | 563177 | 447867 | 162712 | 47402 | 115310 | 0.2889 | 400465 | 568 | 568 | 0 | 0.0014 |
| all | 合併後 | 全部 | 4896 | 24380772 | 18930586 | 7045113 | 1594927 | 5450186 | 0.2890 | 17335659 | 843548 | 843548 | 0 | 0.0487 |

- ① 分母 = 有群號且有真值的表面 voxel(多數為 GEX 的群除外);② 分母 = 有真值的非 GEX 表面 voxel。
- 合併後的①可能比合併前大(GNN 併錯會讓少數變多);②合併前後相同(合併只改群號,已在 group_purity_gtbbox.py 逐 voxel 斷言)。
- 表中「①(不可見)」全為 0,且「有群號且有真值」= 「其中可見」−「②沒群號(可見)」逐列成立 → **語意分群的群號只落在可見表面 voxel 上**;不可見表面 voxel 全部沒群號。

## 4. 合併前純度最低 30 群

| 場景 | 群號 | 有真值voxel | 純度 | 真值多數物體 | 訓練身分 | 組成 | Webots(語意分群) |
|---|---|---|---|---|---|---|---|
| stkb6_scene0488 | 7 | 1282 | 0.500 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 641, "040_large_marker": 641} | `SRP_VIZ_ARGS="stkb6_scene0488 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0420 | 7 | 712 | 0.500 | 008_pudding_box | 008_pudding_box | {"008_pudding_box": 356, "065-b_cups": 356} | `SRP_VIZ_ARGS="stkb6_scene0420 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb5_scene0194 | 7 | 406 | 0.500 | 026_sponge | 026_sponge | {"026_sponge": 203, "065-a_cups": 203} | `SRP_VIZ_ARGS="stkb5_scene0194 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb3_scene0111 | 3 | 404 | 0.500 | 009_gelatin_box | 009_gelatin_box | {"009_gelatin_box": 202, "065-a_cups": 202} | `SRP_VIZ_ARGS="stkb3_scene0111 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0380 | 5 | 400 | 0.500 | 009_gelatin_box | 009_gelatin_box | {"009_gelatin_box": 200, "038_padlock": 200} | `SRP_VIZ_ARGS="stkb6_scene0380 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb3_scene0185 | 6 | 152 | 0.500 | 008_pudding_box | 008_pudding_box | {"008_pudding_box": 76, "009_gelatin_box": 76} | `SRP_VIZ_ARGS="stkb3_scene0185 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb4_scene0220 | 2 | 1235 | 0.500 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 618, "065-h_cups": 617} | `SRP_VIZ_ARGS="stkb4_scene0220 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0396 | 3 | 1097 | 0.500 | 065-h_cups | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 548, "065-h_cups": 549} | `SRP_VIZ_ARGS="stkb6_scene0396 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0307 | 7 | 775 | 0.501 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 388, "036_wood_block": 387} | `SRP_VIZ_ARGS="stkb6_scene0307 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0518 | 5 | 713 | 0.501 | 006_mustard_bottle | 008_pudding_box | {"008_pudding_box": 356, "006_mustard_bottle": 357} | `SRP_VIZ_ARGS="stkb6_scene0518 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb4_scene0311 | 6 | 1174 | 0.501 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 588, "065-g_cups": 586} | `SRP_VIZ_ARGS="stkb4_scene0311 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb4_scene0343 | 5 | 585 | 0.501 | 065-a_cups | 008_pudding_box | {"008_pudding_box": 292, "065-a_cups": 293} | `SRP_VIZ_ARGS="stkb4_scene0343 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0432 | 11 | 878 | 0.501 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 440, "065-c_cups": 438} | `SRP_VIZ_ARGS="stkb6_scene0432 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb5_scene0095 | 3 | 1307 | 0.501 | 040_large_marker | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 652, "040_large_marker": 655} | `SRP_VIZ_ARGS="stkb5_scene0095 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0049 | 7 | 1117 | 0.501 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 560, "021_bleach_cleanser": 557} | `SRP_VIZ_ARGS="stkb6_scene0049 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb4_scene0231 | 7 | 744 | 0.501 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 373, "065-i_cups": 371} | `SRP_VIZ_ARGS="stkb4_scene0231 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0015 | 6 | 357 | 0.501 | 026_sponge | 026_sponge | {"026_sponge": 179, "061_foam_brick": 178} | `SRP_VIZ_ARGS="stkb6_scene0015 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb5_scene0369 | 7 | 1194 | 0.502 | 065-g_cups | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 595, "065-g_cups": 599} | `SRP_VIZ_ARGS="stkb5_scene0369 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0495 | 8 | 1094 | 0.502 | 007_tuna_fish_can | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 545, "007_tuna_fish_can": 549} | `SRP_VIZ_ARGS="stkb6_scene0495 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb5_scene0042 | 5 | 1297 | 0.502 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 651, "077_rubiks_cube": 646} | `SRP_VIZ_ARGS="stkb5_scene0042 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0502 | 4 | 1253 | 0.502 | 065-i_cups | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 624, "065-i_cups": 629} | `SRP_VIZ_ARGS="stkb6_scene0502 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0551 | 10 | 1251 | 0.502 | 010_potted_meat_can | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 623, "010_potted_meat_can": 628} | `SRP_VIZ_ARGS="stkb6_scene0551 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0179 | 7 | 500 | 0.502 | 026_sponge | 026_sponge | {"026_sponge": 251, "061_foam_brick": 249} | `SRP_VIZ_ARGS="stkb6_scene0179 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0048 | 9 | 1241 | 0.502 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 623, "077_rubiks_cube": 618} | `SRP_VIZ_ARGS="stkb6_scene0048 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb5_scene0348 | 2 | 1231 | 0.502 | 077_rubiks_cube | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 613, "077_rubiks_cube": 618} | `SRP_VIZ_ARGS="stkb5_scene0348 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0110 | 12 | 1217 | 0.502 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 611, "065-j_cups": 606} | `SRP_VIZ_ARGS="stkb6_scene0110 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb5_scene0246 | 5 | 1207 | 0.502 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 606, "065-i_cups": 601} | `SRP_VIZ_ARGS="stkb5_scene0246 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0408 | 6 | 1446 | 0.502 | 065-b_cups | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 720, "065-b_cups": 726} | `SRP_VIZ_ARGS="stkb6_scene0408 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb6_scene0419 | 2 | 1185 | 0.502 | 061_foam_brick | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 590, "061_foam_brick": 595} | `SRP_VIZ_ARGS="stkb6_scene0419 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |
| stkb4_scene0035 | 8 | 657 | 0.502 | 071_nine_hole_peg_test | 071_nine_hole_peg_test | {"071_nine_hole_peg_test": 330, "065-d_cups": 327} | `SRP_VIZ_ARGS="stkb4_scene0035 1 srp_hull_semcluster_reNNfpSd_am1_stkb surface grayfill"` |

真值對照:把 root 換成 `srp_hull_gtbboxgrow_am1` 並加 `bbox`。Webots 要先完全關閉,從主 repo 完整路徑開 `webots /home/cho/webots_program/worlds/hull_viz.wbt`。
