# SPEC R6b：e2e_session_real（照 e2e_session_v2 流程，用已拍好的實機照片）→ 規劃 → Webots 演示（草稿，待使用者確認；2026-12-14）

使用者 12-14：「好」（照 v2 流程寫 e2e_session_real）；「模擬也改成實際角度」「複製原本的改成實際的手臂位置座標就好」。
緣由：R6a／R6b 先前用 e2e_perception 批次腳本（每步新程序、每次重載模型，MVS 12.39 s 中載入 6.27 s、推論 4.05 s，runs/r6a1/perception_logs/4_mvs.log），
沒照 12-09 定案的 e2e_session_v2（模型常駐）。r6a1、r6b_r6a1_sim 留作紀錄，不再沿用。全部新檔，v2 與其 worker／wrap 不改。

## 1. 底座位置：只改位置、不改朝向（程式只吃平移）
- 已查（實際載入 P-P oracle 整條鏈 84 個專案模組後掃描常數，腳本 scratch r53/audit_base3.py）：底座只以「平移」出現，沒有旋轉：
| 位置 | 內容 | 用途 |
|---|---|---|
| stage1c_moveit.BASE（＝oracle 的 C.BASE，同一物件） | [−0.4, 0, 0] | 物體送 MoveIt 時頂點減 BASE；放置位姿加 BASE；official Z_TOP＝BASE[2] |
| grasp_lazy_approach.TABLE_C／TABLE_BOX | BASE＋(0,0,−0.05) 在 import 時算好 | lazyapproach 的桌面碰撞 |
| generate_candidate_viewpoints.ROBOT_BASE_M、WBT_MOUNTS["robot_base_m"]、candidate_viewpoint_config.ROBOT_BASE_M | [−0.4, 0, 0] | ik_ur5e_webots／ik_ur5e_official 的 Base(ROBOT_BASE_M) |
| official Z_TOP | float(C.BASE[2])，import 時算好 | 桌面頂高度 |
| MoveIt（URDF） | world→base_link 為 0；桌面 table_link 固定在底座 | MoveIt 全在底座座標，不用改 |
| Webots 世界 llm_label_e2e_ros2.wbt | UR5e translation −0.4 0 0 | 演示用 |
- 所以：**感知的世界座標軸改成和模擬底座同方向**（Twb2＝平移(t2)·Rz(180°)，同模擬 A 的朝向），板子中心仍在 (0.35, 0, 0)、桌面 z 0：
  t2＝(0.35 − 0.4976, 0 + 0.4902, −0.00277)＝**(−0.1476, 0.4902, −0.0028)**（board_center_f1214b.json 的 center_base_m (−0.4976, 0.4902) 轉 180°；TABLE_Z 0.00277）。
  → 實機底座在新世界只差位置：BASE＝(−0.1476, 0.4902, −0.0028)，ROBOT_BASE_M 同。
- 物體不用轉、不用重新取樣：hull 直接在新世界雕（格子對齊新軸）。
- 代價（具體）：
  1. 場景圖「前後／左右」以新世界 +x 為「前」；手臂在 (−0.15, 0.49)，所以「前」不再是「離手臂往外」，而是斜 45°。本題指令只用 on，不受影響；之後 direction 型題目要另議。
  2. MoveIt 桌面（URDF 固定在底座 z 0）比實機桌面低 2.8 mm（實機桌面在底座上方 2.77 mm）→ 規劃的桌面碰撞少 2.8 mm 保守；夾取安全距離 3 cm 不變。模擬也有 0.5 mm（A 的 z 0.0005）。

## 2. 流程（照 e2e_session_v2 的 c1 模式時間軸）
| 段 | v2 c1 | e2e_session_real | 新檔／改法 |
|---|---|---|---|
| 0 輸入 | 資料集照片 | 實機 session（r6a1）→ 轉換：去畸變裁邊（K_new）、位姿用 Twb2、夾爪遮罩、real_K.json | real_robot/real_r6_to_pipeline_v4.py（＝v3，只差 Twb→Twb2；斷言 t2 與上式一致） |
| t0 同時啟動 | SAM／MVS／主計算 3 常駐＋move_group（等旗標） | 同 | — |
| 照片送 SAM | 逐張送 | 同（12 張） | — |
| 主計算 init | 複製共用手臂剪影 | 改複製實機夾爪遮罩（轉換輸出） | workers/main_worker_real.py |
| 3a–10 | runpy 原程式／wrap | 同，但每步清模組後把 sys.modules["camera"]＝camera_realk；記每步 intrinsics 呼叫次數（3a、5、6、7 須 > 0） | 同上 |
| 4 MVS | mvs_worker | 同，init 前放 camera_realk（呼叫次數須 > 0） | workers/mvs_worker_real.py |
| 11 | w_export_inst_masks | 同 | — |
| 12、13 | w_pp_bbox_build、w_clipnames_bbox | w_pp_bbox_build_real、w_clipnames_bbox_real（已寫；題目輸入＝real_r6b_task_inputs.py 在 t0 前寫好） | — |
| 14 規劃 | w_plan_pp（等旗標） | w_plan_pp_real（已寫：題目檔 1 題、題目場景圖只有名稱）＋ oracle 換 w_oracle_pp_real | wrap/w_oracle_pp_real.py |
| 15 執行 | Webots（無畫面） | Webots **有畫面**演示 | real_robot/webots_demo_real.py |
| 結束 | 全部關閉 | 同（move_group、worker、Webots、通道各自依 PID 關） | — |
主控：e2e_session_real.py；啟動：run_session_real.sh。--strace 同 v2（舊 data 只准白名單＋實機輸入）。

## 3. w_oracle_pp_real：底座換成實機位置
- ＝w_oracle_pp.py，另在 sys.meta_path 掛 grasp_oracle_g17c 載入後把其 main 包一層：main 開始前（整條鏈已 import 完、尚未處理任何請求）
  就地改 stage1c_moveit.BASE[:]、grasp_lazy_approach.TABLE_C／TABLE_BOX、official.Z_TOP、三處 ROBOT_BASE_M → 實機值；
  再掃一次全部專案模組：不得再有 [−0.4, 0, 0]、含 −0.4 的小陣列、−0.4 浮點（用 §1 同一掃描），有就 raise。
- 載入順序不變（只在 main 前改值，不提前 import；12-08 曾因順序改變出錯）。
- 規劃程序（llava 環境）也掃一次（它只做符號檢查，預期沒有底座常數；有就 raise）。

## 4. Webots 演示
- 世界：複製 llm_label_e2e_ros2.wbt → llm_label_e2e_ros2_real.wbt，只改 UR5e translation＝(−0.1476, 0.4902, −0.0028)；launch 複製一份指向它。
- 物體：pp_shapes 的 node*.ply（＝oracle 規劃看到的同一份形狀，含 hull 上方殘留、4 個膠帶角），世界座標原樣擺；質量／摩擦 Webots 預設（記錄數值）。
- 執行：e2e_execute.run 同一套動作；e2e_execute 的評估層（GT annotations、phys_report）實機沒有 → 只記執行紀錄（每段 error、夾爪、抬起檢查讀到的物體高度），不判成敗。
- ⚠ 演示的物理不代表實機（形狀是 hull、質量摩擦是預設）；用途是看手臂路徑、夾取與放置位置合不合理。

## 5. 驗證（每項失敗即停）
1. 轉換 v4：12 張 FK 名稱＝A-3 名稱；el90 相機在新世界的位置＝r6a1 的 el90 繞板子中心轉 44.57°（誤差 < 1e-6 m）。
2. 感知：各步 rc 0；intrinsics 呼叫次數 3a／4／5／6／7 > 0；場景圖節點數、voxel 數與 r6a1 比（只換座標軸，預期接近但格子不同，不會逐位元相同；列出差異）。
3. CLIP：white cube、green cube 對到的節點投回照片是白／綠方塊。
4. oracle 底座替換後掃描乾淨；home_check 通過。
5. 規劃：記每輪計畫、檢查結果、秒數；Qwen 通道由我開（受限金鑰 llava_tunnel），跑完關。
6. 計時：每段載入與計算分開列（同 v2）。

## 6. 已驗證（原列待驗證，寫規格當下讀碼確認）
- ik_ur5e_official.py:45,72-73、ik_ur5e_webots.py:49-50：底座只用 G.ROBOT_BASE_M 平移（呼叫時才讀屬性，就地改值會生效），無別處寫死 −0.4。
- moveit_faithful_server_v4_box_down.py：無 BASE、無 0.4；它只收底座座標下的物體（客戶端已減 C.BASE）。

## 7. 結果（2026-12-14，使用者「是」後執行）
### 7.1 轉換 v4（runs/r6b_in_r6a1）
- Twb2：底座在新世界 (−0.1476, 0.4902, −0.0028)，與 v3 世界差 −44.57°；12 張名稱檢查通過；el90 相機新位置＝舊位置經 Twb2·Twb⁻¹（差 8e-17 m）。
### 7.2 e2e_session_real（runs/r6b_real_s2；s1 因 w_plan_pp_real 殘留的 M.json 檢查失敗，已改為檢查 real_K.json＋REAL_BASE_WORLD）
- 時間軸（相對 t0，秒）：三個常駐就緒 7.15（SAM 5.51、MVS／主計算 7.15）→ 12 張遮罩完成 13.46 → 感知完 46.79 放旗標 → 規劃完 64.16 → 全部關閉 65.69；move_group 無殘留。
- 各步計算秒數（常駐、不含載入）／實機 K 呼叫次數：
| 步 | 秒 | K 呼叫 |
|---|---|---|
| 3a_hull | 1.449 | 12 |
| 3b_surface | 0.013 | 0 |
| 4_mvs | 4.270 | 1 |
| 5_mvs_surface | 1.391 | 12 |
| 6_sem_cluster | 11.071 | 24 |
| 7_graph | 6.506 | 12 |
| 8_score | 0.444 | 0 |
| 9_merge_bbox | 6.797 | 0 |
| 10_scene_graph | 0.151 | 0 |
| 11_export_inst_masks | 0.027 | 0 |
| 12_pp_bbox_build | 0.163 | 0 |
| 13_clipnames | 1.023 | 0 |
- 場景圖 7 節點（新世界）：0 黑瓶 3,448、1 白方塊 9,712、2 綠方塊 10,798、3–6 膠帶角 71／115／195／153 voxel。白方塊質心 (0.360, 0.089) ＝ r6a1 的 (0.2948, 0.0703) 繞板子中心轉 −44.57°（手算 (0.360, 0.0888)）。綠方塊 voxel 比 r6a1 少 7.6%（格子方向不同，重雕）。
- CLIP：white cube → 1（0.3196）、green cube → 2（0.3714）✔。
- 底座替換：oracle 改了 stage1c_moveit.BASE、generate_candidate_viewpoints.ROBOT_BASE_M、candidate_viewpoint_config.ROBOT_BASE_M、official.Z_TOP、grasp_lazy_approach.TABLE_C/TABLE_BOX，殘留 0；規劃程序掃描 0。
- 規劃：第 1 輪即可行且目標正確：pick(green_cube) → place(green_cube, white_cube) → done；生成 5.84 s＋檢查 2.81 s。
### 7.3 Webots 演示（runs/r6b_real_s2/demo/demo.json，有畫面、即時模式）
- 物體：pp_shapes 網格（7 個都非 watertight）當外形與碰撞體，質量各 0.1 kg。擺放落定 1.5 s 後：方塊、瓶位置正常；4 個膠帶角落在 z −0.008～+0.005（陷入地面）。
- 執行第 1 步 pick(O2)：手臂段誤差 0；夾爪閉到 0.7（全閉）、grip＝timeout；抬起量 0.5 mm → lift_fail 停。
  該步結束時綠方塊（node02）在 (−1.60, 1.06, −71.4)＝穿過地面掉落；最後黑瓶由 (0.241, −0.005, 0.080) 到 (0.148, 0.006, 0.034)（倒下）。
- 待驗證假設：非 watertight 的 voxel 網格當 Webots trimesh 碰撞體不穩定（物體穿地、被推飛）。未驗證前不歸因；手臂路徑本身段誤差 0。
### 7.4 只播路徑（使用者 12-14：「直接生成路徑跑路徑就好嘛？不用真的夾東西 夾東西是實體的事情」）
- webots_path_real.py（物體 static 純顯示、逐段播放最後一輪軌跡、夾爪轉到規劃的 finger_to、不偵測夾持／不抬起檢查）；supervisor 加 "static" 選項。輸出 runs/r6b_real_s2/path_demo/demo.json。
- 結果：pick(O2) 4 段、place(O2, O1) 4 段全部播完；Webots 已關、無殘留。§7.3 的物理演示不再使用（夾取物理留給實機）。
