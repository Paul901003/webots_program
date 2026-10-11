# GT 場景圖節點語意辨識（LLaVA-NeXT 8B，前 5 張 GT 遮罩裁切）— 2026-10-11

## 實驗設置
- 節點：GT 場景圖 `data/labels/<類>/3/<scene>/scene_graph_gt/gt.json` 的 `objects_full`，節點 ID = 索引。
  （不用 `objects`/`centroids`：簡稱當 key，stkb3_scene0001 兩個 *_box 質心互蓋，3 物只存 2 個質心。）
- 影像：`actual/annotations.json` GT modal RLE 遮罩 + `actual/images/`（與 captures_fast 是不同拍攝；使用者定案用這組）。
- 每節點：12 個 A-3 視角依遮罩面積降冪取前 5 → bbox 外擴 10%、遮罩外灰 128、補正方形、336×336。
- 模型：`llava-hf/llama3-llava-next-8b-hf`，bnb 4-bit nf4，greedy，max_new_tokens=120；每節點一次推論 5 張圖，
  prompt 手寫 `View k: <image>` 交錯，不給候選名詞，要求 JSON {name, attributes}。全文見 node_labels.json build_meta。
- 場景：nb3_scene0001、occb3_scene0001、stkb3_scene0001。排除：annotations 的 `ur5e` 類別（不是場景圖節點）。
- 腳本：`prep_gt_node_views.py`、`identify_nodes.py`（副本在本目錄）；log：`identify.log`（log 每行的 `inst` 是執行當時 print 標籤未改，實為 node；之後只改了這個 print 字串）。

## 數據
輸出：`data/eval/llm_label_gtsg_llava_next8b_top5/<scene>/{crops/, node_views.json, node_labels.json}`。
每節點 prompt 5981 tokens（上限 8192）；GPU 峰值 7.28 GiB；每節點約 2.0–2.4 秒；JSON 解析失敗 0/9。

| 場景 | 節點 | GT 完整名 | 有遮罩視角數 | 送入張數 | LLaVA name | LLaVA attributes |
|---|---|---|---|---|---|---|
| nb3_scene0001 | 0 | 009_gelatin_box | 12 | 5 | Box of O-Ter | Red, Rectangular, Plastic |
| nb3_scene0001 | 1 | 025_mug | 12 | 5 | Cup | Red, cylindrical, ceramic |
| nb3_scene0001 | 2 | 065-h_cups | 12 | 5 | Cup | Blue, Round, Plastic |
| occb3_scene0001 | 0 | 004_sugar_box | 12 | 5 | Domino Sugar | White, Yellow, Boxed |
| occb3_scene0001 | 1 | 016_pear | 11 | 5 | Fruit | Green, Round, Smooth |
| occb3_scene0001 | 2 | 036_wood_block | 12 | 5 | Wooden Block | Brown, Cubic, Wooden |
| stkb3_scene0001 | 0 | 008_pudding_box | 12 | 5 | Cigarette Pack | Red and white, rectangular, cardboard |
| stkb3_scene0001 | 1 | 004_sugar_box | 12 | 5 | Domino Sugar | White, Yellow, Boxed |
| stkb3_scene0001 | 2 | 065-a_cups | 12 | 5 | Cup | Orange, Round, Ceramic |

GEX（skillet_lid/windex_bottle/colored_wood_blocks/dice）：9 個節點皆非 GEX。

## 結果
- 9/9 輸出合法 JSON。name 與 GT 的對應未判定：開放詞彙 → YCB 類名的對應規則尚未定義（不自創），本表僅並列。
- 同場景內 name 重複：nb3_scene0001 節點 1、2 皆為 "Cup"，僅 attributes 顏色（Red / Blue）不同。

## 結論
- 本數據只支持：在這 3 場 9 節點、GT 遮罩 + actual/images 的條件下，管線可跑通，每節點約 2 秒、峰值 7.28 GiB。
- 辨識正確與否尚未量化（缺對應規則）；樣本 9 個，不可外推。
