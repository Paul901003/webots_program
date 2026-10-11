# 指令目標名詞 ↔ GT 場景圖節點 CLIP 語意特徵比對（前 5 張）— 2026-10-11

## 實驗設置
- 節點特徵：`node_clip_feats.py`。每節點前 5 張 GT 遮罩裁切（來自 `llm_label_gtsg_llava_next8b_top5`，遮罩外灰 128、336×336、無全景）
  → open_clip ViT-B-32 openai 影像特徵，各自 L2 正規化 → 平均再正規化（512 維）。
- 指令：每節點一句 `Pick up the {GT 名詞}.`（本實驗自訂模板）；GT 名詞 = objects_full 去掉第一個 `_` 前部分、`_`→空格。
- 抽名詞：`extract_target_noun.py`，LLaVA-NeXT 8B（4-bit，greedy）**純文字不給圖**，輸出 {"target"}。
- 比對：`ground_target.py`，名詞套 `a photo of a {noun}` → CLIP 文字特徵 → 與同場景全部節點 cosine，取最高。
  兩條件：llava（LLaVA 抽出的名詞）、gt（GT 名詞直給，對照組）。
- 場景 nb3/occb3/stkb3_scene0001，每場 3 節點 = 3 候選。排除：無（ur5e 不是節點；9 節點皆非 GEX）。
- 腳本副本在本目錄；log：`run.log`。輸出 `data/eval/llm_label_gtsg_clipb32_top5/<scene>/{node_feats.npz,targets.json,grounding.json}`。

## 數據
欄位：場景；目標節點=指令對應的 GT 節點（objects_full 索引與完整名）；LLaVA 抽出=LLaVA 回的 target；
cos 節點0/1/2=名詞文字特徵與各節點特徵的 cosine；預測=cos 最高的節點；正確=預測==目標節點。
兩條件的名詞 9/9 完全相同，故分數與預測相同，只列一次。

| 場景 | 目標節點 | LLaVA 抽出 | GT 名詞 | cos 節點0 | cos 節點1 | cos 節點2 | 預測 | 正確 |
|---|---|---|---|---|---|---|---|---|
| nb3_scene0001 | 0 009_gelatin_box | gelatin box | gelatin box | 0.3054 | 0.2540 | 0.2544 | 0 009_gelatin_box | ✓ |
| nb3_scene0001 | 1 025_mug | mug | mug | 0.2438 | 0.2889 | 0.2775 | 1 025_mug | ✓ |
| nb3_scene0001 | 2 065-h_cups | cups | cups | 0.2473 | 0.2785 | 0.2808 | 2 065-h_cups | ✓ |
| occb3_scene0001 | 0 004_sugar_box | sugar box | sugar box | 0.2565 | 0.2022 | 0.2738 | 2 036_wood_block | ✗ |
| occb3_scene0001 | 1 016_pear | pear | pear | 0.1772 | 0.2849 | 0.2335 | 1 016_pear | ✓ |
| occb3_scene0001 | 2 036_wood_block | wood block | wood block | 0.2297 | 0.2226 | 0.3192 | 2 036_wood_block | ✓ |
| stkb3_scene0001 | 0 008_pudding_box | pudding box | pudding box | 0.2803 | 0.2536 | 0.2506 | 0 008_pudding_box | ✓ |
| stkb3_scene0001 | 1 004_sugar_box | sugar box | sugar box | 0.2772 | 0.2600 | 0.2467 | 0 008_pudding_box | ✗ |
| stkb3_scene0001 | 2 065-a_cups | cups | cups | 0.2454 | 0.2371 | 0.2871 | 2 065-a_cups | ✓ |

節點對照：nb3 = 0 009_gelatin_box / 1 025_mug / 2 065-h_cups；occb3 = 0 004_sugar_box / 1 016_pear / 2 036_wood_block；
stkb3 = 0 008_pudding_box / 1 004_sugar_box / 2 065-a_cups。

## 結果
- 名詞抽取：LLaVA 純文字 9/9 解析成功，且 9/9 與 GT 名詞字串相同。
- top-1 正確率：llava 條件 7/9，gt 條件 7/9（分母 = 9 句指令，每句 3 候選）。
- 錯的 2 句都是 sugar box：occb3 被比到 036_wood_block（0.2738 vs 正解 0.2565）；stkb3 被比到 008_pudding_box（0.2772 vs 正解 0.2600）。
- 對的句子中，nb3 cups 的最高分與次高分差 0.0023（0.2808 vs 0.2785）。

## 結論
- 本數據只支持：在 3 場 9 節點、單一句型、3 候選下，錯誤全來自 CLIP 比對端（抽名詞端 9/9 正確）。
- sugar box 為何比錯未驗證（待驗證假設，未做實驗）；樣本 9 句不可外推。

