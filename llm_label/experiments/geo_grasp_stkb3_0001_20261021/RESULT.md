# 幾何夾取候選（不依視角）第一輪：stkb3_scene0001 — 2026-10-21

指令：`llm_label/exec/grasp_gen.py stkb3_scene0001`（planning bridge 已啟動）→ `data/eval/llm_label_geo_stkb3/stkb3_scene0001/grasp_cands.json`
規格見腳本 docstring（使用者 2026-10-21 確認）。MoveIt /check_state_validity 檢查 28 次。

| 物體 | 水平 OBB (m) | 結果 | 原因 |
|---|---|---|---|
| O0 008_pudding_box（被 O1 壓） | 0.113 × 0.090 | 14 個候選全不可行 | 全部 table_clearance_unreachable：物體高約 0.039 m，指墊碰撞體沿手指長 0.07 m、以 TCP 為中心 → 指墊下緣在 TCP 下 0.035 m；規格要求 TCP ≤ 物體頂面 − 0.01 m，又要求指墊最低點 ≥ 0.005 m，兩者不能同時成立 |
| O1 004_sugar_box | 0.093 × 0.048 | 14 個候選全不可行 | 11 個無 IK 解；3 個（長邊、θ=75/60/45、h=+1，從手臂側接近）有 IK 但 MoveIt 拒絕：forearm/wrist_1 ↔ 指墊/手指、camera_link ↔ wrist_1 |
| O2 065-a_cups | 0.057 × 0.057 | 選中：短邊、θ=90（正上方）| 夾取點 z = 0.042（杯子開口朝上，沿接近方向的射線先打到杯內底 → δ 上抬 0.060 m） |

- 幾何 blockers：三個物體皆為空（拒絕原因都是手臂自身/相機/可達，不是被其他物體擋）。
- O1 的 MoveIt「手臂↔手指」接觸，與先前 FCL 直接量測的不一致尚未查明（見 exec_stage1d RESULT 更正節）；camera_link↔wrist_1 在先前 FCL 量測中亦存在。

---

## v2：矮物體夾取高度規則修正（`--tag v2` → grasp_cands_v2.json）
使用者修正：上限由「TCP ≤ 物體頂面 − 0.01 m」改為「開爪指墊最低點 ≤ 物體頂面 − 0.01 m（指墊與物體 z 重疊 ≥ 1 cm）」。
- O0：14 候選中 7 個有 IK 解（δ = 0.025 m），16 個被拒姿態全部在預備點被 MoveIt 拒絕；其中 4 個接觸含 O1（疊在上面），
  **16 個都含手臂/相機/桌面接觸**（沒有任何一個只因 O1 被拒）→ 幾何 blockers = [O1]，但移開 O1 後依 MoveIt 仍無候選可行。
- O1、O2：同 v1（O1 無可行；O2 正上方短邊可行）。
