# 目標比對錯誤分析：每類正確率、混淆對、錯誤分數差 — 2026-10-11

## 實驗設置
- 資料：`data/eval/llm_label_gtsg_clipb32_top5/{nb,occb,stkb}*/{grounding.json,targets.json}`（nb 1695、occb 1640、stkb 1562 場；
  方法見 ../gtsg_clip_grounding_{nb,occb_stkb}_20261011）。條件 gt（三組 llava 預測與 gt 每句相同）。
- 腳本 `analyze_grounding_errors.py`（副本在本目錄），只讀不寫 data。
- 排除：同名名詞節點（同場景另有節點 GT 名詞相同，三組全為 cups）2780 句（nb 753、occb 1094、stkb 933），另列；
  分析分母 19790 句（nb 6873、occb 6286、stkb 6631）。GEX 節點 0。

## 數據
- `per_class.csv`：59 類 × 各組 n_target / n_correct / acc。
- `confusion_pairs.csv`：(目標類 → 預測類) 錯誤數、同場出現數（以 t 為目標且同場有 p 的句數）、比例。
- `margin.csv`：錯誤句 cos(預測) − cos(目標)。`summary.txt`：分位數。
- 交叉核對：各組錯誤句數 712 / 762 / 1133 = 扣同名總數 − 正確數（與 summarize_grounding 結果一致）。
- 錯誤 margin（2607 句）：p10 0.0019、p25 0.0049、p50 0.0106、p75 0.0186、p90 0.0266、max 0.0544；
  各組 margin < 0.01 的比例 nb 0.482 / occb 0.486 / stkb 0.472。
- `confused_classes_crops.png`：002_master_chef_can（nb3_scene0015）、005_tomato_soup_can（nb3_scene0016）、
  057_racquetball（nb3_scene0012）、056_tennis_ball（nb3_scene0014）的前 5 張裁切。

## 結果
- 正確率最低：002_master_chef_can 8.3%（57/690）、057_racquetball 44.3%、004_sugar_box 56.1%、050_medium_clamp 65.0%；
  23 類為 100%。
- 混淆對前幾名多為 002_master_chef_can 被比到別類（rubiks_cube、tomato_soup_can、tuna_fish_can…），
  且 cups 各色（065-a/b/c/d/e/f）被比成 002_master_chef_can 的比例 78–97%。
- 目視：nb3_scene0015 的 master_chef_can 裁切為無標籤貼圖的白灰色罐子（只看了這一場）。

## 結論
- 本數據只支持描述：錯誤集中在少數類別，master_chef_can 同時是最差的目標與最常見的錯誤預測。
- 「master_chef_can 模擬中缺貼圖導致 CLIP 對不上」為**待驗證假設**（只目視 1 場，未檢查模型資產）。
- 錯誤 margin 中位數約 0.01，約半數錯誤差距 < 0.01；不推論成因。
