# SPEC R6：實機照片接感知管線（草稿，待使用者確認；2026-12-14）

使用者 12-14：R5-5(iii) 跨視角重投影 5.28 px（SPEC_R5 §11b）先不追，「先往 R6」。
SPEC_stage5_real_robot.md §4 的 R6＝「單一物體夾放整條」。本規格建議拆成兩段：**R6a 只做感知（拍照→場景圖），R6b 再做夾放**。理由：感知要先改輸入格式（下列 §1），夾放還要新寫 e2e_session_real（stage5 §2，尚未寫）；先確認感知結果可用，夾放失敗才分得出是哪段錯（研究目的＝失敗可歸因）。

## 0. 已知事實（附出處）
| 項目 | 內容 | 出處 |
|---|---|---|
| 管線相機模型 | 純針孔、無畸變，fx＝W/(2 tan(HFOV/2))、主點置中；HFOV 1.4746 → fx 704.7 | /home/cho/webots_program/srp/io/camera.py:43 |
| 管線位姿輸入 | view_XX_pose.json：position_m＋rotation_rpy_rad（Webots body 慣例） | camera.py load_pose |
| 實機內參 | fx 897.69、fy 901.33、cx 645.78、cy 355.37、k1 0.1152、k2 −0.2527 → HFOV 71.0°（模擬 84.5°） | runs/calib/intr_f1210h_f1214b.json |
| 管線步驟 | 1 MobileSAMv2 → 2 手臂剪影（FK，模擬相機 mount）→ 3a hull（12 視角、am1）→ 3b surface → 4 MVS → 5 MVS 表面 → 6 語意分群 → 7 建圖 → 8 GNN 打分 → 9 合併 bbox → 10 場景圖 | e2e_perception.py:69-80 |
| 實機剪影 | 夾爪固定遮罩（SAM）∪ 手臂 FK，去畸變幾何 | runs/r5/r5g_arm_final（SPEC_R5 §11b） |
| 實機 world | 規劃時定義：Twb＝Rz(−ψ)、平移 (0.35−d, 0, −TABLE_Z)，板子中心落在 TARGET (0.35,0,0)、z 0＝桌面 | real_r5_radius_search_f1214b.py:77、real_plan_viewpoints_r5.py:40 |

## 1. 輸入轉換（新檔 real_r6_to_pipeline.py；管線程式一行不改，同使用者選的 (a)）
| 項 | 做法 |
|---|---|
| 影像 | 原圖一次重取樣到「模擬內參」：cv2.initUndistortRectifyMap(K實機, dist, None, K模擬 fx 704.7／主點 (640,360), 1280×720)。等同去畸變＋換成模擬針孔；管線的 intrinsics() 不用改 |
| 代價（照實說） | 實機視角較窄：重取樣後只有中間 1005×563 px（畫面 61.4%）有影像，外圈是黑邊。hull 對黑邊的處理＝不是前景＝雕掉，與模擬「畫面外」相同（memory：模擬已有畫面外死區）。R5-1 量過實機工作空間球覆蓋平均 69.8%、最低 63.7% |
| 黑邊被 SAM 切成遮罩？ | masks.py 排除「碰邊界且 > 20% 畫面」的大塊 → 黑邊預期被排除；**R6a-0 實測確認**，沒被排除就停下回報 |
| 剪影 | r5g_arm_final 的做法（夾爪固定遮罩 ∪ 手臂 FK）在同一張重取樣圖上做（遮罩用同一張 map 重取樣，手臂 FK 直接用模擬 K 渲染）；取代管線步驟 2 |
| 位姿 | T_world_cam＝Twb·fk(q)·X（OpenCV 軸）→ 轉 body 慣例 rpy＋位置寫 view_XX_pose.json。**一致性檢查**：Twb 的 world 與管線 world（Webots，底座在 (−0.4,0,0)）是否同一個原點，寫程式前先讀 code 對齊，對不上就停下回報 |
| 視角名稱 | 沿用 r5 拍照 json 的 FK 名稱（已 12/12＝A-3 名稱） |

## 2. 步驟
| 步 | 做什麼 | 動手臂？ |
|---|---|---|
| R6a-0 | **先用現有 r5g（桌上只有一塊棋盤板）離線跑**：轉換 → 管線 1–10（新檔 e2e_perception_real.py＝e2e_perception 換掉步驟 2、改讀轉換後輸入）。看：黑邊遮罩有沒有被排除、hull 是否在板子位置出現一塊薄板、手臂/夾爪有沒有進 hull | 否 |
| R6a-1 | 使用者在板子位置擺 1–3 個 YCB 物體（從正式物體池選，memory task-object-selection-printable）→ capture v8 拍 12 視角 → 拉回 → 跑 R6a-0 同一套 → 給你看 hull、實例、場景圖 | 是（同 r5 路徑） |
| R6b | 夾放（stage5 §2 的 e2e_session_real 等）：R6a 結果可用後另寫規格 | 是 |

## 3. 不做／未決
- R5-5(iii) 的 5 px 不追（使用者決定）；R6a 若 hull 明顯破碎，回頭查時這是第一個嫌疑（待驗證）。
- 評估：實機沒有 GT；R6a 只做目視（hull/實例/場景圖對不對你擺的物體），不自訂指標。

## 4. R6a-0 執行紀錄（2026-12-14，使用者「好」）
- 座標系核對（讀 code）：模擬 pose.json world 的 TARGET＝(0.35,0,0)（例 runs/perc_c1b_manifest_sensorpos nb3_scene0094 el90 相機 (0.35,0,0.65)）；Twb＝world←DH base（real_r5_radius_search_f1214b.py:78 Tf＝Twb⁻¹·T_world_cam·X⁻¹）→ 同一 world。
- 場景名 nb1_scene9001（wrap 依組名 nb/occb/stkb 分支；nb＝一般組；9001 避開正式編號；E2E_RUN 獨立目錄 runs/r6a0_r5g）。
- real_r6_to_pipeline.py：12/12 名稱重算相符；每張有影像 62.5%；夾爪遮罩重取樣後 7,894 px；手臂 FK 0 px；el90 相機 world (0.3496, 0.0003, 0.5566)（r＝0.556 ✓）。
  位姿往返（camera.load_pose→pose_to_w2c vs Twb·fk·X）12 張最大差 4.3e-7。目視（el90、el30_az210）：影像正確、黑邊桶形、夾爪遮罩貼合。
- e2e_perception_real.py：＝e2e_perception 去步驟 2，加「剪影 12 張」檢查；diff 已核。以 --strace 跑（斷言不讀舊 data/eval、captures、labels）。
- R6a-0 結果（e2e_perception_real，10 步全 rc 0、禁讀 0、119 s）：**hull 不可用**。
  hull（srp_hull_mv2_v12_am1，box x 0–0.7、y ±0.35、z 0–0.35，5 mm）：佔用 227,288 voxel，最大連通塊 226,389，範圍 x 0.118–0.657、y ±0.33、z 0.003–0.228 → 幾乎整個可見工作空間都留下（預期只有板子薄板，約數千 voxel）。
  原因（已驗證）：每張保留的 SAM 前景 68–90% 畫面；el90 目視整片桌面＋右側黑邊條都被當前景。masks.py 的地板規則是「碰影像邊界且 > 20%」；重取樣後桌面被黑邊包住、**碰不到影像邊界** → 規則失效（模擬裡桌面直接碰畫面邊）。各張黑邊內前景 80,932–258,535 px（黑邊本身也有部分被保留）。
  另一問題：view_*_valid.png 放在拍照目錄，被 mobilesamv2 當成影像處理（多出 12 個 *_valid 目錄；hull 依 pose 檔只用 12 個正確視角，不受影響）→ 轉換程式要把 valid 移出拍照目錄。
- (A) 背景過濾（使用者「是」）：real_r6_sam_bgfilter.py＋real_r6_to_pipeline_v2.py（valid 移到 data/eval/real_valid）＋e2e_perception_real_v2.py（SAM→mobilesamv2_raw→1b 過濾→mobilesamv2_fast；--until）。run：runs/r6a0b_r5g。
  規則：masks.py 同門檻（0.5、0.2、BORDER 2），「影像邊界」→有影像區邊界、「畫面」→有影像區面積；全在黑邊丟；**另保留原規則（整張影像）任一判背景就丟**——
  第一次只用新規則時 el45_az135 mask_001（黑邊 109,349＋桌面斑點 103,339 px＝有影像區 17.9%）新規則不丟、原規則丟，觸發我設的 assert → 改成兩規則聯集（判背景較嚴，不會留下原管線會丟的遮罩）。失敗的 run 目錄（我剛建）刪掉重跑。
  結果：每張丟 2–5 塊（全在黑邊 0–3、背景 1–3）；有影像區內前景 30.2–50.8%（過濾前 68–90% 畫面）。目視 el30_az210／el45_az135／el90：桌面已排除；板子、夾爪（之後由剪影扣）、el30/45 遠處實驗室雜物（牆、設備，多個小遮罩）仍是前景；el90 右側黑邊有一塊遮罩跨進黑邊仍保留（只算黑邊外比例時不影響判定）。

## 5. 改走 (B)：管線讀實機內參、影像無黑邊（使用者 12-14「好」；規格草稿，待確認）
使用者：「可以切出沒有黑邊的影像就好嗎？去掉一部分角落影像沒關係」→ 管線 fx 由影像寬度＋固定 HFOV 推（camera.py:43），裁切後內參會錯 → 需讓管線讀實機 K。
### 5.1 用到內參的地方（R6a-0 strace 實際載入的檔＋讀 code）
| 步驟 | 檔案:行 | 怎麼用 |
|---|---|---|
| 3a hull | srp/stage1_hull/run_scene.py:94 | Ks.append(cam.intrinsics(W, H))（W,H＝遮罩原尺寸）→ carve.py:98 取 fx,fy,cx,cy 投影 |
| 4 MVS | srp/stage4_probe/run_mvsanywhere.py:76、110 | K0＝cam.intrinsics(W0,H0)；輸出解析度 K＝cam.intrinsics(W0,H0) 再按 w/W0、h/H0 縮放 |
| 5 MVS 表面 | srp/stage4_probe/mvs_surface_hull.py:40 | cam.intrinsics(W0,H0) 再縮放 |
| 6 語意分群 | srp/stage2_instances/voxel_sem_cluster_mvssurf.py:112、157 | cam.intrinsics(遮罩寬,高)；深度圖用縮放版 |
| 7 建圖 | srp/stage2_instances/voxel_sem_cluster_donut.py:105；srp/stage5_gnn/build_graph_mvssurf_occ.py:121 | 同上 |
- 共同點：**全部只透過 `camera.intrinsics(W0,H0)`（原影像尺寸）取 K**，其餘（縮放、fx/fy/cx/cy 分開用）在呼叫端，已支援 fx≠fy、主點不置中。步驟 1、8–10 不用內參。
### 5.2 做法（不複製 6 個檔）
- 新檔 srp 外的 `llm_label/real_robot/camera_realk.py`：內容＝camera.py，只改 `intrinsics(W,H)`：讀環境變數 REAL_K_JSON 的 K；(W,H) 必須＝該 K 的影像尺寸（1280×720），否則 raise（不默默縮放）。
- 新包裝 `wrap/w_realk.py <目標程式> <參數…>`：先 `sys.modules["camera"]＝camera_realk` 再 runpy 執行目標 → 目標程式裡 `import camera as cam` 拿到實機版；目標程式一行不改。
  e2e_perception_real_v3.py：步驟 3a–7 的指令前面加 w_realk.py（wrap 檔本身也是 runpy 型，同樣適用）；啟動前檢查：每步 log 印出實際用的 K（camera_realk 載入時印），對不上 raise。
- 影像：cv2.getOptimalNewCameraMatrix(K, dist, 1280×720, alpha=0) → K_new fx 890.65、fy 912.82、cx 646.90、cy 355.39（HFOV 71.4°）；remap 後黑像素 0（實測 r5g el90）。裁掉的是四角畸變最大的部分。
- 遮罩：夾爪固定遮罩（目前在「去畸變、原 K」幾何）用單應 K_new·K⁻¹ 轉到新幾何；手臂 FK 直接用 K_new 渲染。背景過濾 1b 拿掉（沒有黑邊，原規則即可）。
- 驗證：(1) 模擬路徑不受影響：camera_realk 只在 w_realk 包裝下載入，e2e_perception／v2 不變；(2) 用 R6a-0 同一組 r5g 重跑，看桌面是否被原規則排除、hull 是否只剩板子。
### 5.3 實作（使用者「好」）
- real_r6_to_pipeline_v3.py（K_new＝alpha 0、斷言無黑邊、寫 <run>/real_K.json）、real_robot/camera_realk.py（原 camera.py 全載入，只覆寫 intrinsics；尺寸不符 raise；計呼叫次數）、
  wrap/w_realk.py（sys.modules["camera"] 換成 camera_realk → runpy 目標；結束印呼叫次數）、e2e_perception_real_v3.py（步驟 3a 起用目標 shebang 直譯器經 w_realk；3a/4/5/6/7 呼叫次數須 > 0）。
- run：runs/r6a0c_r5g（nb1_scene9001）。轉換：12 張有影像 100%、夾爪遮罩 12,919 px、手臂 FK 0 px、K_new fx 890.65 fy 912.82 cx 646.90 cy 355.39。
### 5.4 R6a-0c 結果（runs/r6a0c_r5g，e2e_perception_real_v3 --strace；10 步全 rc 0、禁讀 0、102.6 s）
- 實機 K 確實被用到（w_realk 呼叫次數）：3a 12、4 1、5 12、6 24、7 12。
- 背景（原 masks.py 規則，無新規則）：每張 SAM 72–125 塊、丟 1–2 塊；前景 27.1–40.3% 畫面。目視 el30_az210／el45_az135／el90：桌面排除；板子＋膠帶、夾爪（由剪影扣）、遠處牆／設備為前景。
- hull（srp_hull_mv2_v12_am1）：38,393 voxel、最大連通塊 38,222（其餘 18 塊共 171 voxel，z 0.13–0.20 m 小浮塊）；主塊 x 0.198–0.517、y −0.157–0.158、z 0.003–0.103；俯視 949 cm²（板＋膠帶約 30×30 cm）。
  高度由下往上遞減（各 5 mm 層 3,631→27），每柱最高點中位 4.5 cm、90% 8.5 cm。
  計算對照：最低仰角 30°、板半寬約 15 cm → 視覺外殼在板中央最多可高 15·tan30°≈8.7 cm（≈ 90% 分位 8.5 cm）→ 屬平板在 ≥30° 仰角下的 visual hull 本身限制（模擬同視角亦同），非對位錯誤。
- MVS 表面（srp_hull_mvssurf_r640f16_am1 labels）：6,647 voxel 全在 z 5–20 mm 層（1,278／3,610／1,759）→ 與標定量到的板面高 1.18 cm 相符。
- 實例／場景圖：1 個節點（n_vox 38,221，質心 (0.334, −0.000, 0.032)），無關係 → 板子＝1 個物體，正確。

## 6. R6a-1 結果（2026-12-14；使用者擺：白色方塊、綠色方塊、黑色瓶子）
- 拍攝 r6a1（capture v8）：12/12、名稱不符 0、188.6 s；gripper_open.json：OBJ 3、POS 3（指令 0；Robotiq 全開回報 3，同 stage5 §0 範例「開 POS 3」）。
- 轉換＋感知（runs/r6a1，nb3_scene9002，v3 流程）：10 步 rc 0、禁讀 0、70.7 s；實機 K 呼叫 3a 12／4 1／5 12／6 24／7 12。hull 27,257 voxel。
- 場景圖 7 個節點（實例投回 el90／el45_az225／el30_az135 目視對應，scratch r53/r6a1_inst.png）：
| 節點 | voxel | 質心 (m) | 範圍 x／y／z (m) | 對應 |
|---|---|---|---|---|
| 0 | 3,475 | (0.276, −0.081, 0.074) | 0.247–0.307／−0.112–−0.047／0.003–0.168 | 黑色瓶子 |
| 1 | 9,713 | (0.295, 0.070, 0.067) | 0.233–0.362／0.008–0.138／0.013–0.138 | 白色方塊 |
| 2 | 11,689 | (0.438, −0.033, 0.069) | 0.372–0.497／−0.092–0.028／0.003–0.198 | 綠色方塊 |
| 3 | 78 | (0.219, −0.134, 0.011) | 0.198–0.278／−0.157–−0.082／0.007–0.018 | 桌上白色膠帶 L 角 |
| 4 | 83 | (0.226, 0.147, 0.012) | 0.198–0.268／0.083–0.158／0.007–0.018 | 膠帶 L 角 |
| 5 | 152 | (0.482, 0.137, 0.013) | 0.422–0.517／0.083–0.162／0.003–0.022 | 膠帶 L 角 |
| 6 | 135 | (0.496, −0.140, 0.011) | 0.453–0.517／−0.157–−0.082／0.003–0.022 | 膠帶 L 角 |
- 三個物體各成一個實例、沒有合併或過切；投影回三個視角都貼合物體。on 全 0（沒有堆疊，正確）。4 個膠帶角也被當成物體（實體存在、SAM 切得到；高度 ≤ 2.2 cm）。
- 實例 z 上緣（0.138–0.198 m）高於方塊實高（未量）→ 屬 visual hull 上方殘留（同 §5.4 平板分析的限制，待驗證是否同因）。
- 使用者（12-14）：膠帶先留著，看後續（R6b）會怎樣再決定。
- 下一步 R6b 夾放：另寫規格（e2e_session_real、夾取點→實機座標、每段送出前人工確認），待寫。

## 7. R6b 規格草稿：r6a1 場景的夾放規劃 → 先在 Webots 演示（待使用者確認；2026-12-14）
使用者 12-14：「好 然後做成 webots 給我看」。本段只到「Webots 演示」；上實機（R6c）另寫。全部新檔，既有 wrap／oracle／規劃程式不改。

### 7.1 已讀程式碼得到的事實
| 項目 | 內容 | 出處 |
|---|---|---|
| 規劃的輸入 | 題目檔（instruction、a、b、type、key）＋題目用的「世界場景圖」只取節點名稱轉 CLIP 名詞＋預測場景圖（pp_sg）＋CLIP 對齊（clipnames） | wrap/w_plan_pp.py、plan_formal_pp_bbox.py:48,207-238、clipnames_c4.py:51,136 |
| 名詞 | gt_noun(名稱)＝去掉第一個「_」前綴、底線換空白（例 x_green_cube → green cube）；模板 "a photo of a {noun}" | clipnames_c4.py:51-53,9 |
| oracle 用的幾何 | 只讀 pp_shapes 的 node{i}.ply 網格＋pp_sg（無 voxel 網格） | exec/grasp_oracle_pp_bbox.py:27-38 |
| 規劃程式的題目斷言 | 題目必須在正式題目檔、場景在 scenes_mk_4350（實機場景不在） | plan_formal_pp_bbox.py:177-180 |
| 步驟 11–13（匯出遮罩、pp_shapes、CLIP 名稱）| r6a1 還沒跑（v3 感知只到 10） | e2e_perception_real_v3.py |
| Webots 執行 | e2e_execute.run：手臂段、夾爪、抬起檢查（supervisor 真值）；世界 llm_label_e2e_ros2.wbt，地板 blank_floor | e2e_execute.py、e2e_webots_launch.py |

### 7.2 必須處理的差異：實機底座位置 ≠ 模擬底座位置
- MoveIt／oracle／Webots 的手臂底座在模擬世界 A＝平移 (−0.4001, 0, 0.0005)·Rz(180°)；實機管線世界的底座在 Twb（ψ 135.43°、d 0.6985）。直接拿實機世界座標去規劃，算出的關節角在實機上會到錯的位置。
- 做法：剛體轉換 M＝A·Twb⁻¹（實測：繞 z −44.57°、平移 (−0.1518, −0.2446, 0.0033) m），把 pp_shapes 網格與場景圖質心轉到模擬世界。M 保持「物體相對底座」不變 → 模擬規劃出的關節角＝實機該用的關節角（A·fk(q)＝M·Twb·fk(q)）。
- 轉換後位置（質心）：瓶 (−0.012, −0.496, 0.077)、白方塊 (0.108, −0.401, 0.070)、綠方塊 (0.137, −0.576, 0.072)。
- on／前後／左右關係：沿用管線世界算出的（不重算）；M 是剛體，on 不變；前後左右仍以管線世界 +x（遠離手臂）為「前」。
- 桌面：實機桌面在模擬世界 z＝+3.3 mm（Webots 地板 z 0）→ 物體擺放時貼地（z 減 3.3 mm），差值記錄。

### 7.3 步驟
| 步 | 做什麼 | 新檔 |
|---|---|---|
| b1 | r6a1 跑步驟 11–13（經 w_realk；名詞＝使用者給的三個名稱 white cube／green cube／black bottle，做成只有名稱的「題目場景圖」） | e2e_perception_real_v4.py（＝v3＋11–13）、real/real_task_inputs.py |
| b2 | 寫實機題目檔：1 題 name 型，指令由使用者定（建議 "Put the green cube on the white cube."） | real/real_task.json |
| b3 | pp_shapes 網格、pp_sg 質心套 M → 模擬世界版（另存新 root，原檔不動）；斷言 M 後網格體積不變 | real/real_to_simworld.py |
| b4 | 規劃：同 w_plan_pp（Qwen、6 輪、oracle、MoveIt range 0.2），只把題目檔、場景集合斷言換成 b2 那一題 | wrap/w_plan_pp_real.py |
| b5 | Webots 演示：開 e2e 世界（有畫面）、在轉換後的位置擺三個物體 → 執行 b4 的軌跡 | real/webots_demo_real.py |

### 7.4 Webots 裡的物體＝管線重建的形狀（使用者 12-14：「不會有尺寸 實際就是這樣」）
- 不量尺寸、不用近似方塊／圓柱；Webots 物體直接用 pp_shapes 的 node{i}.ply（＝oracle 規劃時看到的同一份形狀），經 M 轉到模擬世界，當 Solid 的外形與碰撞形狀。
- 所以 Webots 演示呈現的是「系統以為的場景」：方塊上方 hull 殘留也會一起在（§6：上緣 14–20 cm）。膠帶角 4 個節點也照擺（同場景圖）。
- 質量／摩擦用 Webots 預設（記錄數值）。⚠ 演示的物理結果（夾不夾得住）不代表實機；用途是看手臂路徑、夾取位置、放置位置合不合理。
- 指令：採 "Put the green cube on the white cube."（理由：兩個方塊都在桌面、上方淨空、方塊頂面可放；使用者未另指定）。
### 7.5 檢查（每步失敗即停）
- b1：12 張遮罩匯出、CLIP 三個名詞各對到不同節點，並列出對到哪個節點（你對照 §6 表格）。
- b3：轉換後質心＝M·原質心（< 1e-6 m）；網格體積不變。
- b4：Qwen 通道要開（127.0.0.1:8765）；記錄每輪計畫與檢查結果。
- b5：執行前手臂在 HOME；畫面上看夾取與放置。

### 7.6 R6b 進度（2026-12-14）
- 名詞：照正式流程，CLIP 只對「題目帶名稱的節點」（name 型＝A、B → green cube、white cube），不是三個都對（clipnames_c4.named_nodes）。
- b1（runs/r6a1，logs_r6b/）：real_r6b_task_inputs.py 寫題目（key ecb0ba5ef1d63842，"Put the green cube on the white cube."）；
  步驟 11 w_export_inst_masks（原 wrap）、12 w_pp_bbox_build_real、13 w_clipnames_bbox_real 全 rc 0（11–13 不用相機內參，不經 w_realk）。
  CLIP：white cube → 節點 1（分數 0.3196，次高 0.2963）、green cube → 節點 2（0.3714，次高 0.2941）＝ §6 表的白方塊、綠方塊 ✔。
  （log 的「名詞對 0/2」是因為沒有 GT 對照，correct 恆 False，非錯誤。）
- b3：real_r6b_to_simworld.py → runs/r6b_r6a1_sim（M 繞 z −44.57°、平移 (−0.1518, −0.2446, 0.0033)）；7 個網格體積不變；質心見 M.json／scene_graph.json（centroid_m_pipeline 保留原值）。
  Twb 在 r6_input_meta 只存到小數 6 位 → M 的 det 誤差約 1e-7，容許值設 1e-5。
- b4：wrap/w_plan_pp_real.py 已寫（語法檢查過）；待開 Qwen 通道後執行。
- b4 第一次（runs/r6b_r6a1_sim/logs/14_plan*）：Qwen 通道開、move_group 新開；範例檢查通過、Qwen 出計畫後，oracle 檢查 grasp 時 FileNotFoundError own.npz → 停（rc 1；move_group 已關、通道已關）。
  ⚠ 更正 §7.1／b3：「oracle 只讀 ply」是錯的——我只讀了 grasp_oracle_pp_bbox.py 一層；下一層 …_seq_down_exact_bbox.py:31-45 的 HU.shapes 讀 own.npz（軸對齊 voxel 網格，HS.Shape），
  並斷言 voxel 數、外框＝shapes.json。旋轉 −44.57° 後無法用原網格表示 → b3 做法要改（待使用者選）。
