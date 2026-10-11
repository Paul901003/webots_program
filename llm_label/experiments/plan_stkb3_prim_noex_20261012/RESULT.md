# 動作集 {pick, place}：輸出格式不示範順序（stkb3_scene0001 一場）— 2026-10-12

## 設定
與 `experiments/plan_stkb3_prim_20261012` 完全相同，唯一變因：SYSTEM 的輸出格式段由「pick → place 兩步範例」改為
```
{"plan": [<step>, <step>, ...]}
where each <step> is exactly one of:
  pick step:  {"action": "pick", "target": "O<id>", "view": "<view name>"}
  place step: {"action": "place", "target": "O<id>", "destination": "table"}
Use as many steps as the task needs, in execution order.
```
指令：`llm_label/plan_llava_prim.py --fmt-noexample --out-root llm_label_plan_stkb3_prim_noex stkb3_scene0001`
輸出：`data/eval/llm_label_plan_stkb3_prim_noex/stkb3_scene0001/plans.json`（build_meta.fmt_noexample=true）

## 結果（分母 3 題，排除項：無）
| 目標 | GT 名 | 最短（高階/基本動作） | 一次可行 | 6 次內可行 | 生成次數 | 各輪輸出 token 數（重新 tokenize） |
|---|---|---|---|---|---|---|
| O0 | 008_pudding_box（被 O1 壓） | 3 / 14 | 否 | 否 | 6 | 151, 197, 172, 147, 122, 197 |
| O1 | 004_sugar_box | 1 / 5 | 否 | 否 | 6 | 151, 126, 101, 76, 151, 126 |
| O2 | 065-a_cups | 1 / 5 | 否 | 否 | 6 | 399, 399, 400, 400, 400, 400 |

各題輸出（log 原文摘要）：
- O0：r1 = 對 O0 連續 5 個 pick（換 5 個視角）+ place(O0)，違反 clear；r2 起改為先 pick/place(O1)（clear 已解），
  接著仍對 O0 連續多個 pick（換視角）+ place(O0)，第 2 個 pick(O0) 違反 open（拿著 O0 在預備點開夾爪）。
  每輪回饋後只刪掉回饋點名的那個視角，結構不變。
- O1：r1 = 對 O1 連續 5 個 pick（換視角）+ place(O1)；之後每輪刪/換視角，仍為多個 pick + place(O1)，第 2 步違反 open。
- O2：6 輪輸出皆達 max_new_tokens=400 被截斷（未以 `}` 結尾），內容為 pick(O2/O1/O0) 與 place(O2) 重複循環 → JSON 解析失敗。

## 解讀
- 事實：移除兩步範例後，O0、O1 不再照抄「pick → place」兩步結構，但 12/12 可解析輸出仍以 place(目標) 結尾，
  且新出現「同一目標以多個視角連續 pick」的樣式；O2 輸出重複循環至截斷。3/3 不可行。
- 範例結構有影響（樣式改變），但「結尾放下目標」不隨範例消失。成因未驗證【待驗證假設：逐視角列舉的場景文字誘導「每個視角都 pick 一次」】。
