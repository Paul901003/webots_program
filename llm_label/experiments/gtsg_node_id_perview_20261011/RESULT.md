# GT 場景圖節點語意辨識 — 全部有遮罩視角、逐張推論（LLaVA-NeXT 8B）— 2026-10-11

## 實驗設置
- 與 `../gtsg_node_id_top5_20261011` 相同的節點（gt.json objects_full 索引）、GT 遮罩（actual/annotations.json RLE）、
  影像（actual/images）與裁切（bbox 外擴 10%、遮罩外灰 128、補正方形、336×336；無全景）。
- 差別：取面積 > 0 的**全部**視角；模型載入一次，**每張裁切各推論一次（1 圖/次）**；prompt 措辭改單張（全文見 node_labels.json build_meta）。
- 模型 llava-hf/llama3-llava-next-8b-hf，bnb 4-bit nf4，greedy，max_new_tokens=120。不給候選名詞；**不做彙總**（規則未定）。
- 場景 nb3/occb3/stkb3_scene0001；排除 annotations 的 `ur5e`（非場景圖節點）。9 節點皆非 GEX。
- 腳本：`prep_gt_node_views_all.py`、`identify_nodes_per_view.py`（副本在本目錄）；log：`identify.log`。

## 數據
輸出 `data/eval/llm_label_gtsg_llava_next8b_perview/<scene>/{crops/,node_views.json,node_labels.json}`。
推論 107 次（8 節點×12 + pear 11），JSON 解析失敗 0；每次 prompt 1238 tokens；GPU 峰值 6.2 GiB。

欄位：場景；節點=gt.json objects_full 索引；GT=完整名（只對照）；rank=該節點各視角依 GT 遮罩面積降冪的名次；
視角；面積=GT modal 遮罩像素數（1280×720 影像）；name、attributes=LLaVA 原樣輸出。

| 場景 | 節點 | GT | rank | 視角 | 面積 | name | attributes |
|---|---|---|---|---|---|---|---|
| nb3_scene0001 | 0 | 009_gelatin_box | 1 | view_el45_az225 | 12410 | Box | Red, Rectangular, Plastic |
| nb3_scene0001 | 0 | 009_gelatin_box | 2 | view_el30_az240 | 12068 | Box | Red, Rectangular, Plastic |
| nb3_scene0001 | 0 | 009_gelatin_box | 3 | view_el30_az210 | 11405 | Box | Red, Rectangular, Plastic |
| nb3_scene0001 | 0 | 009_gelatin_box | 4 | view_el60_az195 | 10579 | Box of O-Ter | red, rectangular, cardboard |
| nb3_scene0001 | 0 | 009_gelatin_box | 5 | view_el30_az195 | 10510 | Box | Red, Rectangular, Plastic |
| nb3_scene0001 | 0 | 009_gelatin_box | 6 | view_el60_az255 | 10487 | Jelly | red, rectangular, glossy |
| nb3_scene0001 | 0 | 009_gelatin_box | 7 | view_el60_az180 | 9975 | Box of Tea | Red, Rectangular, Paper |
| nb3_scene0001 | 0 | 009_gelatin_box | 8 | view_el75_az225 | 9391 | Candy Bar | Red, Rectangular, Wrapped |
| nb3_scene0001 | 0 | 009_gelatin_box | 9 | view_el90 | 8378 | Box of Tea | Red, Rectangular, Paper |
| nb3_scene0001 | 0 | 009_gelatin_box | 10 | view_el75_az105 | 7585 | Jello Box | red, rectangular, plastic |
| nb3_scene0001 | 0 | 009_gelatin_box | 11 | view_el45_az135 | 6738 | Box | Red, Rectangular, Paper |
| nb3_scene0001 | 0 | 009_gelatin_box | 12 | view_el30_az135 | 5654 | Box | Red, Rectangular, Paper |
| nb3_scene0001 | 1 | 025_mug | 1 | view_el30_az135 | 20459 | Cup | Red, Striped, Plastic |
| nb3_scene0001 | 1 | 025_mug | 2 | view_el45_az135 | 19299 | Cup | Red, cylindrical, ceramic |
| nb3_scene0001 | 1 | 025_mug | 3 | view_el90 | 12978 | Cup | Red, Round, Ceramic |
| nb3_scene0001 | 1 | 025_mug | 4 | view_el75_az105 | 12446 | Cup | Red, Round, Ceramic |
| nb3_scene0001 | 1 | 025_mug | 5 | view_el60_az180 | 12116 | Cup | Red, Round, Ceramic |
| nb3_scene0001 | 1 | 025_mug | 6 | view_el75_az225 | 11097 | Cup | {"color": "Red", "shape": "Round", "material": "Porcelain"} |
| nb3_scene0001 | 1 | 025_mug | 7 | view_el60_az195 | 10952 | Cup | Red, Round, Ceramic |
| nb3_scene0001 | 1 | 025_mug | 8 | view_el60_az255 | 8611 | Cup | {"color": "Red", "shape": "Round", "material": "Plastic"} |
| nb3_scene0001 | 1 | 025_mug | 9 | view_el30_az195 | 8555 | Cup | Red, Striped, Ceramic |
| nb3_scene0001 | 1 | 025_mug | 10 | view_el45_az225 | 7825 | Cup | {"color": "Red", "shape": "Round", "material": "Plastic"} |
| nb3_scene0001 | 1 | 025_mug | 11 | view_el30_az210 | 7450 | Cup | Red, Striped, Ceramic |
| nb3_scene0001 | 1 | 025_mug | 12 | view_el30_az240 | 6006 | Cup | {"color": "Red", "shape": "Round", "material": "Porcelain"} |
| nb3_scene0001 | 2 | 065-h_cups | 1 | view_el60_az255 | 11475 | Cup | {"color": "Blue", "shape": "Round", "material": "Plastic"} |
| nb3_scene0001 | 2 | 065-h_cups | 2 | view_el75_az225 | 10099 | Cup | Blue, Round, Ceramic |
| nb3_scene0001 | 2 | 065-h_cups | 3 | view_el90 | 10001 | Bowl | {"color": "Blue", "shape": "Round", "material": "Plastic"} |
| nb3_scene0001 | 2 | 065-h_cups | 4 | view_el30_az240 | 9998 | Cup | {"color": "Blue", "shape": "Round", "material": "Plastic"} |
| nb3_scene0001 | 2 | 065-h_cups | 5 | view_el45_az225 | 9629 | Cup | Blue, Round, Plastic |
| nb3_scene0001 | 2 | 065-h_cups | 6 | view_el75_az105 | 9442 | Cup | Blue, Round, Ceramic |
| nb3_scene0001 | 2 | 065-h_cups | 7 | view_el60_az195 | 8912 | Cup | Blue, Round, Plastic |
| nb3_scene0001 | 2 | 065-h_cups | 8 | view_el60_az180 | 8522 | Cup | {"color": "Blue", "shape": "Round", "material": "Plastic"} |
| nb3_scene0001 | 2 | 065-h_cups | 9 | view_el30_az210 | 7767 | Bucket | {"color": "Blue", "shape": "Round", "material": "Plastic"} |
| nb3_scene0001 | 2 | 065-h_cups | 10 | view_el45_az135 | 7081 | Cup | {"color": "Blue", "shape": "Round", "material": "Plastic"} |
| nb3_scene0001 | 2 | 065-h_cups | 11 | view_el30_az195 | 7003 | Bucket | {"color": "Blue", "shape": "Round", "material": "Plastic"} |
| nb3_scene0001 | 2 | 065-h_cups | 12 | view_el30_az135 | 6035 | Bucket | {"color": "Blue", "shape": "Round", "material": "Plastic"} |
| occb3_scene0001 | 0 | 004_sugar_box | 1 | view_el30_az135 | 21329 | Sugar Pack | White, Yellow, Plastic |
| occb3_scene0001 | 0 | 004_sugar_box | 2 | view_el45_az135 | 20636 | Domino Sugar Box | White, Yellow, Plastic |
| occb3_scene0001 | 0 | 004_sugar_box | 3 | view_el30_az195 | 19683 | Domino Sugar | white, rectangular, cardboard |
| occb3_scene0001 | 0 | 004_sugar_box | 4 | view_el30_az210 | 19135 | Domino Sugar Box | White, Yellow, Blue, Rectangular, Cardboard |
| occb3_scene0001 | 0 | 004_sugar_box | 5 | view_el45_az225 | 17924 | Box | White, Rectangular, Cardboard |
| occb3_scene0001 | 0 | 004_sugar_box | 6 | view_el60_az195 | 17836 | Domino Sugar Box | White, rectangular, cardboard |
| occb3_scene0001 | 0 | 004_sugar_box | 7 | view_el60_az180 | 17585 | Domino Sugar Box | White, Rectangular, Cardboard |
| occb3_scene0001 | 0 | 004_sugar_box | 8 | view_el30_az240 | 15736 | Sugar Pack | White, Yellow, Blue, Rectangular, Boxed |
| occb3_scene0001 | 0 | 004_sugar_box | 9 | view_el75_az225 | 12934 | Box | white, rectangular, cardboard |
| occb3_scene0001 | 0 | 004_sugar_box | 10 | view_el60_az255 | 12719 | Pizza Box | White, Rectangular, Cardboard |
| occb3_scene0001 | 0 | 004_sugar_box | 11 | view_el75_az105 | 10802 | Pizza Box | White, Rectangular, Cardboard |
| occb3_scene0001 | 0 | 004_sugar_box | 12 | view_el90 | 7630 | Box | White, Rectangular, Cardboard |
| occb3_scene0001 | 1 | 016_pear | 1 | view_el75_az105 | 6748 | Fruit | green, round, smooth |
| occb3_scene0001 | 1 | 016_pear | 2 | view_el45_az135 | 6714 | Fruit | Green, Round, Smooth |
| occb3_scene0001 | 1 | 016_pear | 3 | view_el30_az135 | 6599 | Fruit | Green, Round, Smooth |
| occb3_scene0001 | 1 | 016_pear | 4 | view_el90 | 5749 | Fruit | green, round, smooth |
| occb3_scene0001 | 1 | 016_pear | 5 | view_el60_az180 | 5019 | Fruit | green, round, smooth |
| occb3_scene0001 | 1 | 016_pear | 6 | view_el60_az195 | 3681 | Triangular prism | green, three-dimensional, smooth |
| occb3_scene0001 | 1 | 016_pear | 7 | view_el30_az195 | 3569 | Foliage | Green, Leafy, Plant-like |
| occb3_scene0001 | 1 | 016_pear | 8 | view_el75_az225 | 3067 | Heart-shaped object | {"color": "Green", "shape": "Heart-shaped", "material": "Plastic"} |
| occb3_scene0001 | 1 | 016_pear | 9 | view_el30_az210 | 2036 | Leaf | green, triangular, textured |
| occb3_scene0001 | 1 | 016_pear | 10 | view_el60_az255 | 1670 | Leaf | {"color": "Green", "shape": "Oval", "material": "Plastic"} |
| occb3_scene0001 | 1 | 016_pear | 11 | view_el45_az225 | 566 | Leaf | {"color": "Green", "shape": "Triangular", "material": "Plastic"} |
| occb3_scene0001 | 2 | 036_wood_block | 1 | view_el60_az255 | 34446 | Wooden Block | {"color": "Brown", "shape": "Rectangular", "material": "Wood"} |
| occb3_scene0001 | 2 | 036_wood_block | 2 | view_el30_az240 | 32955 | Wooden Block | Brown, Rectangular, Wooden |
| occb3_scene0001 | 2 | 036_wood_block | 3 | view_el45_az225 | 32747 | Wooden Block | {"color": "Brown", "shape": "Rectangular", "material": "Wood"} |
| occb3_scene0001 | 2 | 036_wood_block | 4 | view_el75_az105 | 29750 | Wooden Cube | {"color": "Brown", "shape": "Cube", "material": "Wood"} |
| occb3_scene0001 | 2 | 036_wood_block | 5 | view_el75_az225 | 29137 | Wooden Block | {"color": "Brown", "shape": "Rectangular", "material": "Wood"} |
| occb3_scene0001 | 2 | 036_wood_block | 6 | view_el60_az195 | 27630 | Wooden Block | {"color": "Brown", "shape": "Rectangular", "material": "Wood"} |
| occb3_scene0001 | 2 | 036_wood_block | 7 | view_el30_az210 | 27521 | Wooden Block | Brown, Rectangular, Wooden |
| occb3_scene0001 | 2 | 036_wood_block | 8 | view_el90 | 24210 | Wooden Block | {"color": "Brown", "shape": "Rectangular", "material": "Wood"} |
| occb3_scene0001 | 2 | 036_wood_block | 9 | view_el60_az180 | 23665 | Wooden Block | {"color": "Brown", "shape": "Rectangular", "material": "Wood"} |
| occb3_scene0001 | 2 | 036_wood_block | 10 | view_el30_az195 | 23527 | Wooden Box | Brown, Rectangular, Wooden |
| occb3_scene0001 | 2 | 036_wood_block | 11 | view_el45_az135 | 15092 | Wooden Cube | {"color": "Brown", "shape": "Cube", "material": "Wood"} |
| occb3_scene0001 | 2 | 036_wood_block | 12 | view_el30_az135 | 8827 | Flag | Brown, Square, Fabric |
| stkb3_scene0001 | 0 | 008_pudding_box | 1 | view_el60_az255 | 6325 | Cigarette Pack | Red, White, Black, Rectangular, Paper |
| stkb3_scene0001 | 0 | 008_pudding_box | 2 | view_el45_az135 | 6189 | Cigarette Pack | Red and white, rectangular, cardboard |
| stkb3_scene0001 | 0 | 008_pudding_box | 3 | view_el75_az105 | 6055 | Cigarette Pack | Red and white, triangular, paper |
| stkb3_scene0001 | 0 | 008_pudding_box | 4 | view_el30_az240 | 5807 | Box | Red, Rectangular, Cardboard |
| stkb3_scene0001 | 0 | 008_pudding_box | 5 | view_el30_az135 | 5804 | Cigarette Pack | Red and white, rectangular, cardboard |
| stkb3_scene0001 | 0 | 008_pudding_box | 6 | view_el60_az180 | 5756 | Cigarette Pack | Red and white, rectangular, cardboard |
| stkb3_scene0001 | 0 | 008_pudding_box | 7 | view_el60_az195 | 5432 | Cigarette Pack | Red and white, rectangular, paper |
| stkb3_scene0001 | 0 | 008_pudding_box | 8 | view_el45_az225 | 5134 | Jello Box | Red, Rectangular, Plastic |
| stkb3_scene0001 | 0 | 008_pudding_box | 9 | view_el75_az225 | 5057 | Box | Red, White, Black, Triangular |
| stkb3_scene0001 | 0 | 008_pudding_box | 10 | view_el30_az195 | 4792 | Box | Red and black, Rectangular, Cardboard |
| stkb3_scene0001 | 0 | 008_pudding_box | 11 | view_el90 | 4672 | Chocolate Bar | Red, White, and Brown, Rectangular, Wrapped |
| stkb3_scene0001 | 0 | 008_pudding_box | 12 | view_el30_az210 | 4446 | Box of Jelly | red, rectangular, cardboard |
| stkb3_scene0001 | 1 | 004_sugar_box | 1 | view_el45_az225 | 20465 | Sugar Pack | White, Yellow, Blue, Rectangular, Boxed |
| stkb3_scene0001 | 1 | 004_sugar_box | 2 | view_el45_az135 | 19977 | Sugar Pack | White, Yellow, Blue, Rectangular, Boxed |
| stkb3_scene0001 | 1 | 004_sugar_box | 3 | view_el60_az195 | 19872 | Domino Sugar Box | White, Rectangular, Plastic |
| stkb3_scene0001 | 1 | 004_sugar_box | 4 | view_el60_az180 | 19434 | Domino Sugar | white, rectangular, cardboard |
| stkb3_scene0001 | 1 | 004_sugar_box | 5 | view_el60_az255 | 19008 | Pizza Box | White, Rectangular, Cardboard |
| stkb3_scene0001 | 1 | 004_sugar_box | 6 | view_el30_az240 | 18721 | Box of Domino Sugars | Yellow and white, rectangular, cardboard |
| stkb3_scene0001 | 1 | 004_sugar_box | 7 | view_el30_az210 | 18423 | Domino Sugar | white, rectangular, cardboard |
| stkb3_scene0001 | 1 | 004_sugar_box | 8 | view_el30_az135 | 18353 | Domino Sugar Box | White, Yellow, Plastic |
| stkb3_scene0001 | 1 | 004_sugar_box | 9 | view_el75_az225 | 18309 | Box | white, rectangular, cardboard |
| stkb3_scene0001 | 1 | 004_sugar_box | 10 | view_el30_az195 | 17586 | Domino Sugar | white, rectangular, cardboard |
| stkb3_scene0001 | 1 | 004_sugar_box | 11 | view_el75_az105 | 17056 | Pizza Box | White, Rectangular, Cardboard |
| stkb3_scene0001 | 1 | 004_sugar_box | 12 | view_el90 | 13805 | Box | White, Rectangular, Cardboard |
| stkb3_scene0001 | 2 | 065-a_cups | 1 | view_el30_az240 | 6868 | Cup | Orange, Round, Ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 2 | view_el45_az225 | 5769 | Vase | Orange, Round, Ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 3 | view_el60_az255 | 5386 | Vase | Brown, Round, Ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 4 | view_el30_az210 | 5220 | Vase | Orange, cylindrical, ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 5 | view_el60_az195 | 4481 | Cup | Brown, Round, Ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 6 | view_el30_az195 | 4458 | Vase | Orange, cylindrical, ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 7 | view_el75_az225 | 4378 | Pipe | Brown, Circular, Metal |
| stkb3_scene0001 | 2 | 065-a_cups | 8 | view_el60_az180 | 4164 | Cup | Brown, Round, Ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 9 | view_el90 | 4039 | Vase | Brown, Round, Ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 10 | view_el75_az105 | 3707 | Vase | Brown, Round, Ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 11 | view_el45_az135 | 3096 | Vase | Orange, cylindrical, ceramic |
| stkb3_scene0001 | 2 | 065-a_cups | 12 | view_el30_az135 | 2722 | Vase | {"color": "Brown", "shape": "Round", "material": "Ceramic"} |

## 結果
- 107/107 合法 JSON。對錯未判定（開放詞彙→YCB 對應規則未定，不自創）。
- 同一節點不同視角的 name 不一致：見上表（例 016_pear rank1–5 為 Fruit，rank6–11 為 Triangular prism / Foliage / Heart-shaped object / Leaf）。

## 結論
- 本數據只支持：在 3 場 9 節點、GT 遮罩、單張裁切的條件下，同一物體跨視角的 LLaVA 名稱會變動；
  變動與面積的關係僅為觀察，未做統計檢定，樣本 9 節點不可外推。

