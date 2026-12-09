# P-P 場景圖錯 61 題：碎片節點參與多少（2026-12-09）

- 產生：summarize_sg_error_fragment.py（2026-12-09T21:09:43）；定義見程式 docstring。分母：244 題（三類取自 RESULT_pp_final_maxw1285.md）。
- ⚠ 碎片相關＝上限：碎片出現在名詞／目標／計畫，不等於它是唯一失敗原因。

| 類別 | 題數 | 佔場景圖錯 61 | 佔 244 |
|---|---|---|---|
| 名詞對到別的物體（無碎片） | 34 | 55.7% | 13.9% |
| 碎片相關 | 25 | 41.0% | 10.2% |
| 名詞對但描述找不到唯一節點（無碎片） | 2 | 3.3% | 0.8% |

244 題涵蓋 209 場；每場碎片節點數：0 個 177 場、1 個 26 場、2 個 6 場；節點角色 {'rep': 932, 'frag': 38}。

## 逐題

| 場 | key | 類別 | 名詞落在碎片 | 目標含碎片 | 計畫用碎片 | 名詞對到別的物體 | 目標判定 |
|---|---|---|---|---|---|---|---|
| occb4_scene0254 | 0023c58ab2 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb6_scene0207 | 0072ec2598 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | support：預測場景圖解析 |
| stkb4_scene0227 | 007e518941 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | support：預測場景圖解析 |
| stkb6_scene0444 | 00817de5b9 | 碎片相關 | 否 | 否 | 是 | 是 | name：CLIP |
| nb6_scene0071 | 00ce5291e7 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb6_scene0176 | 00d88e584f | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb5_scene0301 | 02270b775b | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | support：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb4_scene0389 | 023537a286 | 名詞對但描述找不到唯一節點（無碎片） | 否 | 否 | 否 | 否 | support：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb3_scene0198 | 02d18d9188 | 碎片相關 | 是 | 是 | 是 | 否 | name：CLIP |
| stkb6_scene0444 | 02dec7d305 | 碎片相關 | 否 | 否 | 是 | 是 | name：CLIP |
| stkb5_scene0102 | 030bcec83a | 碎片相關 | 否 | 否 | 是 | 否 | name：CLIP |
| stkb6_scene0012 | 032aa79dcc | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖解析 |
| stkb6_scene0407 | 0355c3c8ba | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb4_scene0174 | 03cc7c51fb | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖上符合描述的節點 []（需恰 1 個） |
| occb5_scene0408 | 03d387ac8c | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb6_scene0462 | 049da1dab4 | 碎片相關 | 否 | 否 | 是 | 否 | name：CLIP |
| occb4_scene0349 | 04e0f303d7 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| nb6_scene0187 | 05c196f7c7 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖上符合描述的節點 []（需恰 1 個） |
| occb5_scene0265 | 05cc8ea5b7 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | conj：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb6_scene0366 | 0648d15d14 | 碎片相關 | 是 | 否 | 否 | 否 | direction：預測場景圖解析 |
| stkb4_scene0354 | 06daf8087e | 碎片相關 | 是 | 是 | 是 | 否 | name：CLIP |
| stkb4_scene0333 | 0757a1fce9 | 碎片相關 | 否 | 否 | 是 | 是 | support：預測場景圖上符合描述的節點 [0, 1, 2]（需恰 1 個） |
| stkb4_scene0355 | 076f8cfc23 | 碎片相關 | 否 | 是 | 是 | 是 | support：預測場景圖解析 |
| stkb5_scene0378 | 077570851e | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb5_scene0045 | 07dd34d65d | 碎片相關 | 是 | 是 | 是 | 否 | name：CLIP |
| stkb6_scene0510 | 098b1f2df6 | 碎片相關 | 是 | 是 | 是 | 是 | support：預測場景圖解析 |
| stkb4_scene0300 | 0ae78ce955 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb6_scene0423 | 0b38fc8dd0 | 碎片相關 | 是 | 是 | 是 | 是 | name：CLIP |
| stkb6_scene0486 | 0b6847afeb | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb4_scene0169 | 0ce2f0cf64 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖解析 |
| stkb4_scene0299 | 0d337fadee | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | support：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb4_scene0297 | 0d3ff8fa98 | 碎片相關 | 是 | 是 | 是 | 否 | name：CLIP |
| stkb3_scene0015 | 0dc52a7ef8 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb5_scene0327 | 0fd0efff39 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | support：預測場景圖解析 |
| stkb4_scene0216 | 11e8934f5e | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | support：預測場景圖解析 |
| stkb5_scene0269 | 1397355633 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖解析 |
| stkb3_scene0114 | 13e61d24c4 | 碎片相關 | 否 | 否 | 是 | 否 | name：CLIP |
| stkb4_scene0189 | 15523c80e1 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb6_scene0462 | 15a448d3d7 | 碎片相關 | 否 | 否 | 是 | 否 | direction：預測場景圖解析 |
| stkb5_scene0290 | 15b72dceee | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb6_scene0131 | 15feac9a67 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| nb3_scene0239 | 17a89a7865 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb4_scene0294 | 197b1eebde | 名詞對但描述找不到唯一節點（無碎片） | 否 | 否 | 否 | 否 | support：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb4_scene0227 | 1f41122a33 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb5_scene0282 | 1ff87f1e2e | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb5_scene0276 | 20787f331e | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb5_scene0198 | 25ab9d9b56 | 碎片相關 | 否 | 否 | 是 | 否 | support：預測場景圖解析 |
| stkb5_scene0370 | 25fff418ce | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | support：預測場景圖解析 |
| stkb5_scene0336 | 33ee9c7b50 | 碎片相關 | 否 | 否 | 是 | 否 | support：預測場景圖解析 |
| stkb5_scene0360 | 42d2e2ffc7 | 碎片相關 | 是 | 是 | 是 | 否 | name：CLIP |
| stkb5_scene0382 | 4479390612 | 碎片相關 | 否 | 否 | 是 | 是 | name：CLIP |
| stkb3_scene0175 | 4e55141e9c | 碎片相關 | 否 | 否 | 是 | 是 | support：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb5_scene0282 | 52427ef01d | 碎片相關 | 否 | 是 | 是 | 否 | direction：預測場景圖解析 |
| stkb5_scene0311 | 5302778b83 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
| stkb3_scene0009 | 5b5926f1fd | 碎片相關 | 否 | 是 | 是 | 否 | direction：預測場景圖解析 |
| stkb3_scene0198 | 5f50d31ab8 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb3_scene0175 | 672a1afc60 | 碎片相關 | 否 | 否 | 是 | 是 | direction：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb3_scene0198 | 84348c50f1 | 碎片相關 | 是 | 否 | 是 | 否 | support：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb3_scene0043 | 8504d33ea1 | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | direction：預測場景圖上符合描述的節點 []（需恰 1 個） |
| stkb3_scene0198 | 8bf0b0526c | 碎片相關 | 是 | 是 | 是 | 否 | name：CLIP |
| stkb3_scene0161 | c7e0608afc | 名詞對到別的物體（無碎片） | 否 | 否 | 否 | 是 | name：CLIP |
