# SPEC_R8 — 實機：選任務類型 → 輸入目標 → 一路跑完 → 顯示分割／三維實例／規劃（規格，待使用者確認；2026-12-15）

## 0. 使用者要求（12-15）
- 桌面擺法事先不知道（實驗就是不知道會有什麼）。
- 先選擇任務，再輸入任務目標，接著整個直接跑完。
- 顯示：影像分割結果、三維實例、任務規劃；三維實例用 RViz（使用者選）。
- 使用者選定：任務類型＝正式題目全部 5 類；停頓＝開始前 1 次＋執行前 1 次；3D＝RViz。

## 1. 操作時間軸（使用者看到的）
| # | 動作 | 等使用者？ |
|---|---|---|
| 1 | 終端選單選類型 1–5，依類型輸入名稱／關係（§2），印出組好的英文指令 | 輸入 |
| 2 | **Enter #1**：確認指令正確、桌面周圍淨空、手放急停 | ✔ |
| 3 | 拍照 13 段（新 capture v9＝v8 拿掉開頭 Enter）→ 轉換 → 開 Qwen 通道 → 感知＋建圖＋規劃（容器）→ 關通道 | 否 |
| 4 | 同時開兩個顯示（不擋流程）：分割圖視窗（§4.1）、RViz（§4.2）；終端印規劃（§4.3） | 否 |
| 5 | **Enter #2**：看完分割／3D／規劃，按 Enter 執行（Ctrl-C＝不執行，手臂不動）。規劃不可執行就不問、直接結束 | ✔ |
| 6 | 實機執行（--auto，段間不停）；RViz 留著 | 否 |
| 7 | 最後問「是否完成任務」y／n／描述（記錄用，手臂已停） | 輸入 |
| 8 | 關顯示、寫 report.json | 否 |

## 2. 任務類型與輸入（句型逐字同正式題目 describe_v2.py:55–85；B＝放到哪個物體上，各類都要）
| 類型 | 要輸入 | 組成的指令 | 規劃端「要搬的物體」怎麼定 |
|---|---|---|---|
| name | A、B | Put the A on the B. | CLIP 對名稱 A |
| support | 關係（on top of／under）、錨點 X、B | Put the object {on top of／under} the X on the B. | 預測場景圖上 describe_v2.resolve（錨點＝CLIP 對 X） |
| direction | 關係（to the left of／to the right of／in front of／behind）、X、B | Put the object {關係} the X on the B. | 同上 |
| conj | 關係1、X1、關係2、X2（皆 4 個方向擇一，X1≠X2）、B | Put the object that is {r1} the X1 and {r2} the X2 on the B. | 同上 |
| neg | 關係（4 個方向）、X、B | Put the only object other than the X that is not {r} the X on the B. | 同上 |
- 名稱：小寫英文名詞（可多字）；同一題內名稱不可重複（A≠B、X≠B 等，違反就重問）。
- 這就是正式題目的 goal_rule（plan_formal_pp_bbox.py:271「描述型 A＝describe_v2.resolve 公式套預測場景圖；不成立 → 第一個可執行計畫即停」），不改。
  → 描述型若預測場景圖解不出唯一物體：照原規則，第一個可執行計畫就停、「正確」無法判定（只有實機結果你判）。

## 3. 程式（全部新檔，舊檔不動）
1. `real_robot/real_r8_task_inputs.py`：由 §2 的輸入產生題目檔＋題目場景圖。節點＝[B, 錨點…, A]；描述型的 A 用占位名 `r_target_object`（CLIP 不對它：named_nodes 只含 B＋錨點）。a、b、desc.anchor 為這些節點索引；key 公式同 r7。
   讀碼依據：gt_map 對所有名稱都有鍵（pp_bbox_build.py:87，實機值為 None）、SN.ids 只檢查 a／b 的 id、ids_pp 只用 named_nodes。
2. `experiments/e2e_single_session_20261209/wrap/w_plan_pp_r8.py`：＝w_plan_pp_r7，來源斷言改 real_r8_task_inputs。
3. `e2e_session_r8.py`／`run_session_r8.sh`：＝e2e_session_r7_v4（move_group＝bracket_v2 斷言版），題目輸入改呼叫 r8（參數為 §2 的 JSON），規劃改 w_plan_pp_r8。
4. `real_robot/real_r5_capture_v9.py`：＝v8，只把開頭 input() 拿掉（由 Enter #1 取代）。
5. `real_robot/r8/run_r8.sh`：§1 時間軸主程式（選單、前檢、各段、兩個 Enter、顯示開關、report.json）。選單用 bash `select`／read。
6. 顯示（§4）：`real_robot/r8/viz_seg_grid.py`、`real_robot/r8/rviz_instances_pub.py`＋`r8/r8_instances.rviz`。
7. 執行：沿用 real_r7_exec.py（--auto）；最後提問用指令文字（不再假設 A 是名稱）→ 新 `real_r8_exec.py`＝r7_exec 只改最後提問句與輸出目錄。

## 4. 顯示
### 4.1 影像分割（3090 主機，opencv 視窗或存 PNG 後 eog 開，不擋流程）
- 一張圖 12 格（每視角一格），每格兩層：(a) MobileSAM 遮罩上色疊原圖、(b) 最終實例（11_export_inst_masks 輸出）上色＋實例編號與 CLIP 名稱（有名稱者）。
- 同時存 `<run>/viz/seg_grid.png`。
### 4.2 三維實例（RViz，容器內）
- MarkerArray：每個實例的 pp_shapes 網格（node*.ply）不同顏色；文字標 id（與 LLM 看到的 id 相同，例如 green_cube／obj3）；被選為「要搬」與「放到」的兩個實例加粗外框。
- 同場景：機器人模型（bracket_v2 URDF＋目前關節）、規劃軌跡（DisplayTrajectory 重播）。座標＝實機底座 world（REAL_BASE_WORLD）。
- 容器要能開視窗：新 `r7/p2/real_r7_p2_docker_v3.sh`＝docker_v2 加 `-e DISPLAY -v /tmp/.X11-unix:/tmp/.X11-unix`；主機需先 `xhost +local:`（使用者執行，結束後 `xhost -local:`）。
### 4.3 任務規劃（終端＋report）
- 指令、類型、每輪計畫（JSON）、可執行／正確、goal_pred 對到哪兩個實例 id、LLM 看到的場景圖文字。

## 5. 驗證順序（先小後大）
1. 本機：5 類各 1 題 × r6a1 照片（--from-session，不動手臂）跑 session＋顯示，確認每類都能產題、規劃能跑、顯示正確（本機需開 Qwen 通道，3090 不開）。題目用 r6a1 場景裡實際有的物體與關係（我先看分割／場景圖選，再給你確認）。
2. 3090 乾跑（--no-exec）1 類。
3. 3090 實機：你擺、你選任務。
## 6. 代價／風險
- 描述型（support／direction／conj／neg）的 A 由預測場景圖決定；場景圖錯，就會搬錯物體（這正是研究要歸因的失敗）。實機無 GT，只有你在最後判定。
- --auto 執行段間不停；Enter #2 前請看 RViz 的軌跡。
- RViz 在容器內需 X 權限（xhost +local: 讓本機任何程序可連 X，結束要收回）。
- 拿掉拍照開頭的 Enter：Enter #1 就是唯一的拍照前確認。

## 7. 實作與本機驗證結果（2026-12-15～16）
### 7.1 檔案（全新檔；sha256 前 16 碼）
| 檔案 | sha | 說明 |
|---|---|---|
| llm_label/real_robot/real_r8_task_inputs.py | a4174ce45429bd23 | 選單／規格→題目檔＋題目場景圖（§3.1） |
| llm_label/real_robot/real_r5_capture_v9.py | 327f816f89a23879 | ＝v8；在 V6 命名空間放 input（只印不等），v6 不改（v6 全檔只有 1 個 input，:217） |
| llm_label/real_robot/real_r8_exec.py | 9824adbc81faaa48 | ＝r7_exec；提問用指令原文、輸出 runs/r8exec/；**閘門見 7.3** |
| llm_label/real_robot/r8/viz_seg_grid.py | 71724e32e08d6863 | §4.1；上 12 格 SAM 遮罩、下 12 格實例投回（PICK／PLACE 白框）；--out、--show |
| llm_label/real_robot/r8/rviz_instances_pub.py | 608e42a78f248fbd | §4.2；MarkerArray＋/joint_states 循環重播最後一輪軌跡 |
| llm_label/real_robot/r8/r8_instances.rviz | 38d0219d1272f8dd | 視角中心 world (0.5,−0.5,0.08)＝r6a1 實例平均 |
| llm_label/real_robot/r8/rviz_show_inner.sh | 7090e115263ac66f | robot_state_publisher（bracket xacro）＋pub＋rviz2，ROS_DOMAIN_ID=62 |
| llm_label/real_robot/r8/run_r8.sh | c87cc49a961c9c68 | §1 主程式；--spec 可跳過選單 |
| llm_label/real_robot/r7/p2/real_r7_p2_docker_v3.sh | cd273f6517afbed7 | ＝v2＋DISPLAY、/tmp/.X11-unix、DOCKER_NAME |
| e2e_session_r8.py | 415b0895b7b54649 | §3.3 |
| run_session_r8.sh | 9d90f0cdbddbf5e2 | §3.3 |
| wrap/w_plan_pp_r8.py | d11ec25246042457 | §3.2 |

### 7.2 本機 5 類 × r6a1 照片（runs/r6b_in_r6a1 → runs/r8_local_<類>；本機開 Qwen 通道、跑完已關；手臂未動）
| 類型 | 指令 | 目標判定（goal_status） | 最終計畫 | 輪數 | 可執行 | 正確 | t_total s |
|---|---|---|---|---|---|---|---|
| name | Put the green cube on the white cube. | name：CLIP | pick(green_cube) -> place(green_cube,white_cube) | 1 | True | True | 9.79 |
| support | Put the object on top of the white cube on the black bottle. | 符合描述的節點 []（需恰 1 個） | pick(obj1) -> place(obj1,white_cube) | 1 | True | 無法判定 | 8.32 |
| direction | Put the object to the right of the white cube on the black bottle. | 符合描述的節點 [2, 5] | pick(obj1) -> place(obj1,black_bottle) | 1 | True | 無法判定 | 11.49 |
| conj | Put the object that is to the right of the white cube and in front of the green cube on the black bottle. | 符合描述的節點 [] | pick(obj2) -> place(obj2,black_bottle) | 2 | True | 無法判定 | 13.20 |
| neg | Put the only object other than the white cube that is not to the left of the white cube on the black bottle. | 符合描述的節點 [0, 2, 3, 5, 6] | pick(obj2) -> place(obj2,black_bottle) | 1 | True | 無法判定 | 11.00 |
- 5 類都能產題、建圖、規劃到結束（rc=0）。只有 name 類解出唯一目標；4 個描述型都「解不出唯一物體」，照正式規則第一個可執行計畫即停。
- 觀察（只陳述紀錄，不推論成因）：support 的計畫把 obj1 放到 white_cube，但指令的 B 是 black bottle；conj／neg 要搬的 obj2 在分割圖上是桌面膠帶標記（seg_grid 下半 obj2 框住的是膠帶 L 形）。
- r6a1 場景：綠方塊、白方塊、黑瓶 3 物，無堆疊；預測實例 7 個（另 4 個在分割圖上是膠帶標記）。
- 顯示：seg_grid.png 5 張皆產出；RViz 本機截圖確認手臂模型、7 實例網格、PICK:／PLACE: 標籤與白框、軌跡重播。
  - 實測修正：RViz TEXT_VIEW_FACING 含空白的文字被拆散顯示（「obj2 PICK」→ 分在兩處；改成 PICK:obj2 後正常）→ 標籤不含空白、規劃長文字不放 RViz（在終端與分割圖標題）。cv2 putText 不能畫中文 → 分割圖文字全英文。
  - 與 §4.2 不同：軌跡用 /joint_states 重播（robot_state_publisher）而不是 DisplayTrajectory（不需另開 move_group）。

### 7.3 執行閘門（與 §1 第 5 步的細化）
- goal 有解（goal_pred 非 None，例如 name 類）→ 要「可執行且正確」（同 r7）。
- goal 無解（描述型解不出唯一物體）→ 只要求「可執行」，對錯由使用者最後判定。原 real_r7_exec 要求 correct，描述型無解時一律 False → 會永遠不能執行，故 r8_exec 與 run_r8 同一規則。
- 代價（例子）：上表 support 題若在實機跑，Enter #2 會出現，執行會把 obj1 放到白方塊（不是指令的黑瓶）；要不要按 Enter 由使用者看分割圖／RViz 決定。

### 7.4 未驗證（3090 上才知道）
- run_r8.sh 整體（hostname 限 neaf-3090，本機無法跑）；3090 的 webots_visual_hull cv2 是否有 GUI（本機 4.12.0 QT5 有）；容器內 rviz2 經 X11 顯示。

### 7.5 3090 乾跑 r8_20261216_000906（run_r8.sh --from-session r6a1 --no-exec，direction：right of white cube → black bottle）
- 管線跑完（170 s）：模型檢查 3／13／0 次通過；計畫 pick(obj1) -> place(obj1,black_bottle)，1 輪，本輪可執行 True；目標判定 [1, 5]（解不出唯一）。
- 錯 1（我的閘門寫錯）：狀態寫成 planned(not-executable)。讀碼：goal 無解時規劃程式填佔位目標 (B,B)（plan_formal_pp_bbox.py:231），check_o.feasible 恆 False（fail_kind=goal_not_reached，本機 4 個描述型皆是）；
  規劃程式自己的規則是「本輪 executable 且保留軌跡」（:257、:260）。修：goal 無解 → 看本輪 executable＋有軌跡；goal 有解 → 仍要 correct＋feasible。本機 5 題重判：5 題皆可執行。
  → real_r8_exec.py 就地修（從未執行過）；run_r8.sh 已在 3090 用過 → 新檔 run_r8_v2.sh。
- 錯 2：分割圖 cv2 視窗在 3090 報 `NULL guiReceiver (please create a window)`（本機同指令視窗正常；3090 原因未查，待驗證假設：Qt 後端在該環境建不出視窗）。PNG 有沒有存成待確認。
  → run_r8_v2 改為只存 PNG（不 --show），再用 eog 開；前檢要求有 eog。
- RViz：發布端正常（實例 7、軌跡影格 93、pick=1 place=0），視窗是否出現待使用者確認。

### 7.6 3090 乾跑 v2（run_r8_v2.sh，同題）
- 閘門修正生效：停在「（--no-exec）看完顯示按 Enter 關閉」（＝判為可執行）；計畫同 7.5。分割圖（eog）與 RViz 兩視窗皆出現（使用者確認）。
- 開顯示後終端輸出變階梯狀（換行不回行首）。成因未查（待驗證：背景 sudo docker／eog 改了 tty）。→ run_r8_v3.sh：存 stty -g，開顯示 5 s 後與結束時還原。

### 7.7 3090 實機 r8_20261216_002114（run_r8_v3，name：Put the adhesive tape on the white cube.）
- 拍照 164 s、轉換 7、通道 19、session 143（感知 58、規劃 82＝前置約 10＋6 輪各約 10，r2 24）；6 輪全部 pick(adhesive_tape) Failed → planned 不可執行，手臂未執行。
- 成因：使用者判定「同顏色的東西堆在一起分不出來」，不再檢查（使用者 12-16 指示）。
- 時間軸問題（操作與顯示時間被計入、各段依序）→ SPEC_R8b_overlap_timeline.md。
