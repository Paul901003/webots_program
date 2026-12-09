# RESULT：P-P 正式數字（夾取寬度上限 12.85 cm）與失敗三類歸因（2026-12-08）

程式：summarize_pp_final_maxw1285.py（2026-12-08T22:56:07）。分母 244 題；物理各 1 輪。
- 238 題沿用 range0p2；6 題換成 maxw1285 重跑結果（RESULT_maxw1285_pp_range0p2.md）。
- 三類規則見程式 docstring。上游判定＝diag_exec_fail_p1.upstream。「執行失敗」含路徑找不到（geo／geo_place），其中有的源自預測形狀（例：wood_block 偏寬，已因上限改 12.85 解掉 3 題）；本表不另拆形狀。
- ⚠ 與對話中先前口頭給的 55／9／34（以 range0p2 146 題計）規則不同、未存檔，不可直接相比。

## 總表

| 項目 | 題數 |
|---|---|
| 成功 | 149 |
| 場景圖錯 | 61 |
| LLM 規劃錯 | 7 |
| 執行失敗 | 27 |
| 合計 | 244 |

## 三類 × 結果

| 三類 | 結果 | 題數 |
|---|---|---|
| LLM 規劃錯 | 規劃失敗：symbolic | 7 |
| 執行失敗 | 物理：做完但 A 不在 B 上 | 5 |
| 執行失敗 | 物理：沒做完（lift_fail） | 14 |
| 執行失敗 | 規劃失敗：geo | 2 |
| 執行失敗 | 規劃失敗：geo_place | 6 |
| 場景圖錯 | 物理：做完但 A 不在 B 上 | 24 |
| 場景圖錯 | 物理：沒做完（lift_fail） | 10 |
| 場景圖錯 | 規劃失敗：format | 1 |
| 場景圖錯 | 規劃失敗：geo | 15 |
| 場景圖錯 | 規劃失敗：geo_place | 5 |
| 場景圖錯 | 規劃失敗：symbolic | 6 |

## 場景圖錯的細項（可複選，依組合計）

| 錯在哪 | 題數 |
|---|---|
| 名詞錯、目標判定錯 | 34 |
| 名詞錯、計畫用到非 rep 節點、目標判定錯 | 16 |
| 計畫用到非 rep 節點 | 6 |
| 計畫用到非 rep 節點、目標判定錯 | 2 |
| 目標判定錯 | 2 |
| 名詞錯 | 1 |

## 失敗逐題

| 場 | key | 題型 | 結果 | 三類 | 場景圖錯在哪 | 名詞錯 | 計畫中不合法的名字 | maxw1285 換過 |
|---|---|---|---|---|---|---|---|---|
| nb3_scene0239 | 17a89a7865 | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | tuna fish can→010_potted_meat_can(rep)；potted meat can→007_tuna_fish_can(rep) | — | — |
| nb6_scene0071 | 00ce5291e7 | name | 規劃失敗：geo_place | 場景圖錯 | 名詞錯、目標判定錯 | master chef can→012_strawberry(rep) | — | — |
| nb6_scene0146 | 000168a58c | name | 規劃失敗：geo_place | 執行失敗 | — | — | — | — |
| nb6_scene0146 | 0655566259 | direction | 規劃失敗：geo_place | 執行失敗 | — | — | — | — |
| nb6_scene0187 | 05c196f7c7 | direction | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | racquetball→013_apple(rep) | — | — |
| nb6_scene0423 | 076de161ed | neg | 規劃失敗：geo_place | 執行失敗 | — | — | — | — |
| occb3_scene0125 | 0672f48f16 | neg | 規劃失敗：geo_place | 執行失敗 | — | — | — | — |
| occb3_scene0209 | 060a086b81 | name | 規劃失敗：geo_place | 執行失敗 | — | — | — | — |
| occb4_scene0254 | 0023c58ab2 | name | 規劃失敗：geo | 場景圖錯 | 名詞錯、目標判定錯 | cups→025_mug(rep) | — | — |
| occb4_scene0338 | 00559b9c19 | direction | 物理：做完但 A 不在 B 上 | 執行失敗 | — | — | — | — |
| occb4_scene0349 | 04e0f303d7 | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | pudding box→061_foam_brick(rep) | — | — |
| occb4_scene0385 | 052103f4aa | name | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| occb5_scene0265 | 05cc8ea5b7 | conj | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | master chef can→018_plum(rep)；cups→002_master_chef_can(rep) | — | — |
| occb5_scene0408 | 03d387ac8c | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | pudding box→061_foam_brick(rep) | — | — |
| occb6_scene0291 | 024afd454f | direction | 規劃失敗：geo | 執行失敗 | — | — | — | — |
| occb6_scene0362 | 00683c68cd | name | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb3_scene0009 | 5b5926f1fd | direction | 物理：沒做完（lift_fail） | 場景圖錯 | 計畫用到非 rep 節點、目標判定錯 | — | — | — |
| stkb3_scene0015 | 0dc52a7ef8 | name | 規劃失敗：geo | 場景圖錯 | 名詞錯、目標判定錯 | pudding box→003_cracker_box(rep) | — | — |
| stkb3_scene0030 | 095feacf7f | name | 物理：做完但 A 不在 B 上 | 執行失敗 | — | — | — | — |
| stkb3_scene0043 | 8504d33ea1 | direction | 規劃失敗：geo | 場景圖錯 | 名詞錯、目標判定錯 | sugar box→008_pudding_box(rep) | — | 是 |
| stkb3_scene0114 | 13e61d24c4 | name | 規劃失敗：geo | 場景圖錯 | 計畫用到非 rep 節點 | — | — | — |
| stkb3_scene0159 | 3262ea05ac | direction | 規劃失敗：symbolic | LLM 規劃錯 | — | — | — | — |
| stkb3_scene0161 | c7e0608afc | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | gelatin box→061_foam_brick(rep) | — | — |
| stkb3_scene0175 | 4e55141e9c | support | 物理：沒做完（lift_fail） | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | potted meat can→002_master_chef_can(rep)；master chef can→010_potted_meat_can(rep) | — | — |
| stkb3_scene0175 | 672a1afc60 | direction | 物理：沒做完（lift_fail） | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | potted meat can→002_master_chef_can(rep)；master chef can→010_potted_meat_can(rep) | — | — |
| stkb3_scene0198 | 02d18d9188 | name | 規劃失敗：geo_place | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | pudding box→008_pudding_box(frag) | — | — |
| stkb3_scene0198 | 5f50d31ab8 | direction | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | potted meat can→007_tuna_fish_can(rep)；tuna fish can→010_potted_meat_can(rep) | — | — |
| stkb3_scene0198 | 84348c50f1 | support | 規劃失敗：geo_place | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | pudding box→008_pudding_box(frag) | — | — |
| stkb3_scene0198 | 8bf0b0526c | name | 物理：沒做完（lift_fail） | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | pudding box→008_pudding_box(frag) | — | — |
| stkb3_scene0204 | 23c743857c | name | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb4_scene0025 | 02d293c755 | direction | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb4_scene0060 | 1d6712c356 | support | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb4_scene0101 | 029d3e7cbc | support | 規劃失敗：geo | 執行失敗 | — | — | — | — |
| stkb4_scene0165 | 002cb61558 | support | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb4_scene0169 | 0ce2f0cf64 | direction | 規劃失敗：geo | 場景圖錯 | 名詞錯、目標判定錯 | tuna fish can→002_master_chef_can(rep) | — | 是 |
| stkb4_scene0174 | 03cc7c51fb | direction | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | sponge→061_foam_brick(rep) | — | — |
| stkb4_scene0189 | 15523c80e1 | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | wood block→077_rubiks_cube(rep) | — | — |
| stkb4_scene0198 | 1415b2da01 | name | 物理：做完但 A 不在 B 上 | 執行失敗 | — | — | — | — |
| stkb4_scene0205 | 07e8e91d51 | name | 物理：做完但 A 不在 B 上 | 執行失敗 | — | — | — | — |
| stkb4_scene0216 | 11e8934f5e | support | 規劃失敗：symbolic | 場景圖錯 | 名詞錯、目標判定錯 | tuna fish can→002_master_chef_can(rep) | — | — |
| stkb4_scene0227 | 007e518941 | support | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | tuna fish can→002_master_chef_can(rep) | — | — |
| stkb4_scene0227 | 1f41122a33 | direction | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | master chef can→008_pudding_box(rep)；tuna fish can→002_master_chef_can(rep) | — | — |
| stkb4_scene0236 | 05edc1bf3b | direction | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb4_scene0244 | 018464532c | name | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb4_scene0246 | 05c57d0fa9 | name | 規劃失敗：geo_place | 執行失敗 | — | — | — | — |
| stkb4_scene0258 | 14388d0f52 | name | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb4_scene0273 | 0d96254e0b | name | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb4_scene0294 | 197b1eebde | support | 規劃失敗：geo_place | 場景圖錯 | 目標判定錯 | — | — | — |
| stkb4_scene0297 | 0d3ff8fa98 | name | 規劃失敗：geo | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | tuna fish can→007_tuna_fish_can(frag)；nine hole peg test→071_nine_hole_peg_test(frag) | — | — |
| stkb4_scene0299 | 0d337fadee | support | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | tuna fish can→002_master_chef_can(rep) | — | — |
| stkb4_scene0300 | 0ae78ce955 | name | 規劃失敗：symbolic | 場景圖錯 | 名詞錯、目標判定錯 | tuna fish can→005_tomato_soup_can(rep) | — | — |
| stkb4_scene0333 | 0757a1fce9 | support | 規劃失敗：geo | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | nine hole peg test→077_rubiks_cube(rep) | — | — |
| stkb4_scene0354 | 06daf8087e | name | 規劃失敗：symbolic | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | master chef can→002_master_chef_can(frag) | — | — |
| stkb4_scene0355 | 076f8cfc23 | support | 物理：沒做完（lift_fail） | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | cups→002_master_chef_can(rep) | — | — |
| stkb4_scene0389 | 023537a286 | support | 規劃失敗：symbolic | 場景圖錯 | 目標判定錯 | — | — | — |
| stkb5_scene0045 | 07dd34d65d | name | 規劃失敗：geo | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | master chef can→005_tomato_soup_can(frag) | — | — |
| stkb5_scene0102 | 030bcec83a | name | 規劃失敗：geo | 場景圖錯 | 計畫用到非 rep 節點 | — | — | — |
| stkb5_scene0195 | 08a3708b77 | support | 規劃失敗：symbolic | LLM 規劃錯 | — | — | — | — |
| stkb5_scene0198 | 25ab9d9b56 | support | 物理：沒做完（lift_fail） | 場景圖錯 | 計畫用到非 rep 節點 | — | — | — |
| stkb5_scene0245 | 18ef7c166f | name | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | 是 |
| stkb5_scene0269 | 1397355633 | direction | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | foam brick→077_rubiks_cube(rep) | — | — |
| stkb5_scene0273 | 23b779ee67 | name | 規劃失敗：symbolic | LLM 規劃錯 | — | — | — | — |
| stkb5_scene0275 | 023e351482 | name | 規劃失敗：symbolic | LLM 規劃錯 | — | — | — | — |
| stkb5_scene0276 | 20787f331e | direction | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | sugar box→026_sponge(rep) | — | — |
| stkb5_scene0282 | 1ff87f1e2e | name | 規劃失敗：symbolic | 場景圖錯 | 名詞錯、目標判定錯 | tuna fish can→005_tomato_soup_can(rep) | — | — |
| stkb5_scene0282 | 52427ef01d | direction | 規劃失敗：geo | 場景圖錯 | 計畫用到非 rep 節點、目標判定錯 | — | — | — |
| stkb5_scene0290 | 15b72dceee | direction | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | sponge→077_rubiks_cube(rep) | — | — |
| stkb5_scene0301 | 02270b775b | support | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | gelatin box→061_foam_brick(rep) | — | — |
| stkb5_scene0311 | 5302778b83 | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | tuna fish can→002_master_chef_can(rep) | — | — |
| stkb5_scene0316 | 373b555ab0 | name | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb5_scene0327 | 0fd0efff39 | support | 規劃失敗：symbolic | 場景圖錯 | 名詞錯、目標判定錯 | tuna fish can→002_master_chef_can(rep) | — | — |
| stkb5_scene0336 | 33ee9c7b50 | support | 規劃失敗：format | 場景圖錯 | 計畫用到非 rep 節點 | — | under(cups) | — |
| stkb5_scene0360 | 42d2e2ffc7 | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | tuna fish can→007_tuna_fish_can(frag) | — | — |
| stkb5_scene0370 | 25fff418ce | support | 規劃失敗：geo | 場景圖錯 | 名詞錯、目標判定錯 | nine hole peg test→026_sponge(rep) | — | — |
| stkb5_scene0375 | 2b46222a1d | direction | 規劃失敗：symbolic | LLM 規劃錯 | — | — | — | — |
| stkb5_scene0378 | 077570851e | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | sugar box→008_pudding_box(rep)；pudding box→004_sugar_box(rep) | — | — |
| stkb5_scene0382 | 4479390612 | name | 規劃失敗：geo | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | pudding box→061_foam_brick(rep) | — | — |
| stkb5_scene0383 | 02bba59828 | support | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb6_scene0012 | 032aa79dcc | direction | 規劃失敗：geo_place | 場景圖錯 | 名詞錯、目標判定錯 | pudding box→065-b_cups(rep) | — | — |
| stkb6_scene0131 | 15feac9a67 | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | pudding box→003_cracker_box(rep) | — | — |
| stkb6_scene0176 | 00d88e584f | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | cups→025_mug(rep)；gelatin box→061_foam_brick(rep) | — | — |
| stkb6_scene0207 | 0072ec2598 | support | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | sponge→077_rubiks_cube(rep) | — | — |
| stkb6_scene0366 | 0648d15d14 | direction | 規劃失敗：geo | 場景圖錯 | 名詞錯 | master chef can→002_master_chef_can(frag) | — | — |
| stkb6_scene0407 | 0355c3c8ba | name | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、目標判定錯 | potted meat can→005_tomato_soup_can(rep) | — | — |
| stkb6_scene0410 | 0d6eb1fc52 | direction | 規劃失敗：symbolic | LLM 規劃錯 | — | — | — | — |
| stkb6_scene0423 | 0b38fc8dd0 | name | 規劃失敗：geo | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | master chef can→002_master_chef_can(frag)；pudding box→071_nine_hole_peg_test(rep) | — | — |
| stkb6_scene0444 | 00817de5b9 | name | 物理：沒做完（lift_fail） | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | pudding box→061_foam_brick(rep) | — | — |
| stkb6_scene0444 | 02dec7d305 | name | 物理：沒做完（lift_fail） | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | pudding box→061_foam_brick(rep) | — | — |
| stkb6_scene0445 | 0349419bda | support | 物理：沒做完（lift_fail） | 執行失敗 | — | — | — | — |
| stkb6_scene0462 | 049da1dab4 | name | 物理：沒做完（lift_fail） | 場景圖錯 | 計畫用到非 rep 節點 | — | — | — |
| stkb6_scene0462 | 15a448d3d7 | direction | 物理：沒做完（lift_fail） | 場景圖錯 | 計畫用到非 rep 節點 | — | — | — |
| stkb6_scene0486 | 0b6847afeb | name | 規劃失敗：geo | 場景圖錯 | 名詞錯、目標判定錯 | pudding box→061_foam_brick(rep) | — | — |
| stkb6_scene0509 | 0174d8e4f8 | support | 規劃失敗：symbolic | LLM 規劃錯 | — | — | — | — |
| stkb6_scene0510 | 098b1f2df6 | support | 物理：做完但 A 不在 B 上 | 場景圖錯 | 名詞錯、計畫用到非 rep 節點、目標判定錯 | sugar box→061_foam_brick(rep)；master chef can→002_master_chef_can(frag) | — | — |
| stkb6_scene0565 | 1723859dd9 | name | 物理：做完但 A 不在 B 上 | 執行失敗 | — | — | — | — |
