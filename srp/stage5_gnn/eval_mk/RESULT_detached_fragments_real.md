# 與主體 hull 不相連的獨立小塊碎片:真實還是鬼影

- 產生:`srp/stage5_gnn/eval_mk/diag_detached_fragments_real.py`,2026-11-27T17:22:15;occb、nb(stkb 另計)。
- 真實 = 在 GT 網格實體內;鬼影 = 不在任何實體內。

| 組 | 小塊數 | 碎片 voxel | 其中真實 | 真實比例 | 全為真實的小塊 | 全為鬼影的小塊 | 真實鬼影混合 | 整塊 hull voxel(含內部) | 其中真實 | 真實比例 |
|---|---|---|---|---|---|---|---|---|---|---|
| occb | 37 | 149 | 135 | 0.906 | 27 | 4 | 6 | 233 | 165 | 0.708 |
| nb | 69 | 968 | 870 | 0.899 | 56 | 5 | 8 | 2176 | 1627 | 0.748 |

| 組 | 場景 | 物體 | 碎片 voxel | 真實 | 整塊 hull voxel | 真實 |
|---|---|---|---|---|---|---|
| nb | nb3_scene0015 | 043_phillips_screwdriver | 19 | 19 | 22 | 22 |
| nb | nb3_scene0041 | 043_phillips_screwdriver | 10 | 10 | 24 | 24 |
| nb | nb3_scene0043 | 038_padlock | 6 | 6 | 6 | 6 |
| nb | nb3_scene0063 | 038_padlock | 1 | 1 | 7 | 6 |
| nb | nb3_scene0074 | 038_padlock | 5 | 4 | 6 | 5 |
| nb | nb3_scene0076 | 043_phillips_screwdriver | 18 | 18 | 23 | 23 |
| nb | nb3_scene0121 | 043_phillips_screwdriver | 7 | 7 | 26 | 26 |
| nb | nb3_scene0134 | 043_phillips_screwdriver | 19 | 19 | 25 | 25 |
| nb | nb3_scene0149 | 038_padlock | 1 | 1 | 1 | 1 |
| nb | nb3_scene0157 | 043_phillips_screwdriver | 8 | 8 | 17 | 17 |
| nb | nb3_scene0176 | 043_phillips_screwdriver | 21 | 21 | 24 | 24 |
| nb | nb3_scene0182 | 043_phillips_screwdriver | 14 | 14 | 18 | 18 |
| nb | nb3_scene0269 | 043_phillips_screwdriver | 26 | 26 | 28 | 28 |
| nb | nb3_scene0312 | 038_padlock | 4 | 3 | 4 | 3 |
| nb | nb3_scene0354 | 038_padlock | 1 | 1 | 2 | 2 |
| nb | nb3_scene0366 | 038_padlock | 2 | 2 | 3 | 3 |
| nb | nb3_scene0398 | 043_phillips_screwdriver | 3 | 3 | 23 | 23 |
| nb | nb3_scene0417 | 043_phillips_screwdriver | 12 | 12 | 20 | 20 |
| nb | nb4_scene0039 | 038_padlock | 1 | 1 | 1 | 1 |
| nb | nb4_scene0208 | 038_padlock | 5 | 5 | 7 | 6 |
| nb | nb4_scene0213 | 043_phillips_screwdriver | 19 | 19 | 23 | 23 |
| nb | nb4_scene0224 | 038_padlock | 1 | 1 | 1 | 1 |
| nb | nb4_scene0231 | 024_bowl | 1 | 0 | 2 | 0 |
| nb | nb4_scene0252 | 038_padlock | 1 | 1 | 2 | 1 |
| nb | nb4_scene0283 | 043_phillips_screwdriver | 25 | 25 | 26 | 26 |
| nb | nb4_scene0315 | 031_spoon | 79 | 59 | 311 | 169 |
| nb | nb4_scene0385 | 031_spoon | 84 | 60 | 294 | 168 |
| nb | nb5_scene0053 | 043_phillips_screwdriver | 12 | 12 | 20 | 20 |
| nb | nb5_scene0058 | 038_padlock | 2 | 2 | 6 | 4 |
| nb | nb5_scene0093 | 043_phillips_screwdriver | 19 | 19 | 32 | 29 |
| nb | nb5_scene0099 | 038_padlock | 2 | 2 | 6 | 5 |
| nb | nb5_scene0111 | 043_phillips_screwdriver | 19 | 19 | 19 | 19 |
| nb | nb5_scene0126 | 031_spoon | 91 | 85 | 179 | 166 |
| nb | nb5_scene0142 | 038_padlock | 6 | 5 | 6 | 5 |
| nb | nb5_scene0149 | 043_phillips_screwdriver | 17 | 17 | 18 | 18 |
| nb | nb5_scene0149 | 043_phillips_screwdriver | 1 | 1 | 2 | 2 |
| nb | nb5_scene0168 | 038_padlock | 3 | 3 | 4 | 3 |
| nb | nb5_scene0225 | 021_bleach_cleanser | 1 | 0 | 14 | 0 |
| nb | nb5_scene0235 | 043_phillips_screwdriver | 19 | 19 | 19 | 19 |
| nb | nb5_scene0258 | 038_padlock | 4 | 4 | 4 | 4 |
| nb | nb5_scene0292 | 038_padlock | 1 | 1 | 1 | 1 |
| nb | nb5_scene0301 | 043_phillips_screwdriver | 14 | 14 | 24 | 24 |
| nb | nb5_scene0303 | 038_padlock | 2 | 2 | 2 | 2 |
| nb | nb5_scene0320 | 043_phillips_screwdriver | 19 | 19 | 22 | 22 |
| nb | nb6_scene0032 | 038_padlock | 5 | 5 | 6 | 6 |
| nb | nb6_scene0035 | 019_pitcher_base | 7 | 0 | 14 | 0 |
| nb | nb6_scene0035 | 043_phillips_screwdriver | 6 | 6 | 47 | 39 |
| nb | nb6_scene0059 | 043_phillips_screwdriver | 7 | 7 | 19 | 19 |
| nb | nb6_scene0077 | 043_phillips_screwdriver | 21 | 21 | 25 | 25 |
| nb | nb6_scene0079 | 003_cracker_box | 6 | 0 | 57 | 0 |
| nb | nb6_scene0138 | 065-f_cups | 4 | 0 | 16 | 0 |
| nb | nb6_scene0144 | 038_padlock | 3 | 3 | 6 | 5 |
| nb | nb6_scene0157 | 043_phillips_screwdriver | 9 | 9 | 20 | 20 |
| nb | nb6_scene0157 | 038_padlock | 2 | 2 | 2 | 2 |
| nb | nb6_scene0165 | 038_padlock | 5 | 5 | 5 | 5 |
| nb | nb6_scene0166 | 043_phillips_screwdriver | 14 | 14 | 18 | 18 |
| nb | nb6_scene0210 | 043_phillips_screwdriver | 23 | 23 | 23 | 23 |
| nb | nb6_scene0210 | 043_phillips_screwdriver | 1 | 1 | 1 | 1 |
| nb | nb6_scene0224 | 043_phillips_screwdriver | 9 | 9 | 21 | 21 |
| nb | nb6_scene0267 | 031_spoon | 78 | 75 | 161 | 153 |
| nb | nb6_scene0267 | 031_spoon | 2 | 2 | 2 | 2 |
| nb | nb6_scene0297 | 043_phillips_screwdriver | 13 | 13 | 17 | 17 |
| nb | nb6_scene0316 | 031_spoon | 82 | 59 | 300 | 166 |
| nb | nb6_scene0317 | 038_padlock | 6 | 6 | 6 | 6 |
| nb | nb6_scene0326 | 043_phillips_screwdriver | 12 | 12 | 24 | 24 |
| nb | nb6_scene0353 | 043_phillips_screwdriver | 12 | 12 | 23 | 23 |
| nb | nb6_scene0364 | 043_phillips_screwdriver | 5 | 5 | 23 | 23 |
| nb | nb6_scene0368 | 038_padlock | 8 | 8 | 8 | 8 |
| nb | nb6_scene0415 | 038_padlock | 3 | 3 | 8 | 7 |
| occb | occb3_scene0011 | 038_padlock | 6 | 6 | 9 | 7 |
| occb | occb3_scene0116 | 021_bleach_cleanser | 1 | 0 | 1 | 0 |
| occb | occb3_scene0323 | 038_padlock | 4 | 4 | 5 | 4 |
| occb | occb3_scene0354 | 038_padlock | 3 | 3 | 6 | 5 |
| occb | occb3_scene0369 | 038_padlock | 4 | 4 | 4 | 4 |
| occb | occb4_scene0116 | 038_padlock | 6 | 6 | 6 | 6 |
| occb | occb4_scene0133 | 038_padlock | 3 | 2 | 8 | 2 |
| occb | occb4_scene0152 | 038_padlock | 3 | 3 | 7 | 5 |
| occb | occb4_scene0174 | 038_padlock | 6 | 6 | 6 | 6 |
| occb | occb4_scene0264 | 038_padlock | 2 | 2 | 2 | 2 |
| occb | occb4_scene0398 | 038_padlock | 4 | 4 | 5 | 4 |
| occb | occb5_scene0073 | 058_golf_ball | 1 | 0 | 1 | 0 |
| occb | occb5_scene0140 | 038_padlock | 3 | 3 | 7 | 7 |
| occb | occb5_scene0159 | 038_padlock | 2 | 2 | 4 | 4 |
| occb | occb5_scene0186 | 038_padlock | 6 | 6 | 7 | 6 |
| occb | occb5_scene0199 | 038_padlock | 4 | 4 | 6 | 6 |
| occb | occb5_scene0217 | 038_padlock | 6 | 6 | 7 | 6 |
| occb | occb5_scene0288 | 038_padlock | 6 | 6 | 8 | 7 |
| occb | occb5_scene0353 | 038_padlock | 7 | 6 | 7 | 6 |
| occb | occb5_scene0391 | 036_wood_block | 3 | 0 | 22 | 0 |
| occb | occb5_scene0406 | 038_padlock | 1 | 1 | 7 | 7 |
| occb | occb6_scene0017 | 038_padlock | 6 | 6 | 11 | 8 |
| occb | occb6_scene0050 | 036_wood_block | 1 | 0 | 9 | 0 |
| occb | occb6_scene0094 | 038_padlock | 4 | 4 | 5 | 4 |
| occb | occb6_scene0098 | 038_padlock | 5 | 3 | 6 | 3 |
| occb | occb6_scene0131 | 038_padlock | 3 | 3 | 3 | 3 |
| occb | occb6_scene0149 | 038_padlock | 5 | 5 | 6 | 6 |
| occb | occb6_scene0153 | 038_padlock | 7 | 6 | 9 | 6 |
| occb | occb6_scene0172 | 038_padlock | 1 | 1 | 1 | 1 |
| occb | occb6_scene0193 | 038_padlock | 6 | 6 | 7 | 6 |
| occb | occb6_scene0204 | 038_padlock | 3 | 3 | 4 | 3 |
| occb | occb6_scene0207 | 038_padlock | 5 | 4 | 7 | 6 |
| occb | occb6_scene0222 | 038_padlock | 5 | 5 | 7 | 6 |
| occb | occb6_scene0269 | 038_padlock | 4 | 4 | 8 | 7 |
| occb | occb6_scene0290 | 038_padlock | 6 | 4 | 6 | 4 |
| occb | occb6_scene0347 | 038_padlock | 4 | 4 | 6 | 5 |
| occb | occb6_scene0349 | 038_padlock | 3 | 3 | 3 | 3 |
