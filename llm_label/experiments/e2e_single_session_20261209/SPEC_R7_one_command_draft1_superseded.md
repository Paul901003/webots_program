# SPEC R7：一句指令 → 拍照 → 建圖 → 規劃 → 實機執行（草稿，待確認；2026-12-15）

使用者 12-15：「我希望的是我給指令 然後開始拍照建圖接到任務執行完整的」。全部新檔；R5/R6 既有檔不動，只 import。⚠ 含實驗室 IP：只在本機 commit，不 push。

## 0. 已查事實
| 項目 | 事實 | 出處 |
|---|---|---|
| 本機能否直連手臂 | 不能（ping $UR_IP 失敗） | 12-15 實測 |
| 手臂、相機 | 只接在 3090 | memory 3090-nic-binding、R5 |
| 感知＋規劃 | 只在本機跑過（模型常駐 session、move_group、Qwen 通道） | SPEC_R6b §7 |
| 3090 上有沒有感知／規劃環境 | **未知** | — |
| 題目輸入 | 現在寫死 3 個名稱＋指令（real_r6b_task_inputs.py:20,31） | 讀碼 |
| 名稱怎麼用 | CLIP 只對題目的 A、B 兩個名稱做對應；其他節點名稱不參與 | SPEC_R6b、plan_formal_pp_bbox.py:217（待再讀碼確認 n_obj 與第三個名稱無下游用途） |

## 1. 你怎麼用（目標）
```
（本機）./run_r7.sh "Put the green cube on the white cube."
```
之後自動：拍 12 張 → 傳回 → 感知建圖 → 規劃 → （Webots 播路徑，可關）→ 傳到 3090 → **停一次給你看規劃、按 Enter** → 實機夾放 → 問你成功與否 → 寫報告。

## 2. 指令怎麼變成題目
- 只支援 P-P 句型：`Put the <A> on the <B>.`（regex，大小寫不拘、the 可省）；對不上就 raise，不猜。
- 題目場景圖節點＝[B, A]（只放指令裡的兩個名稱）；a、b、name_a/name_b、key 照 real_r6b_task_inputs.py 的格式產生。
- 新檔 real_robot/real_r7_task_from_instruction.py（替代寫死版）。

## 3. 兩台機器怎麼串（★ 需要你決定，見最後問題）
| 方案 | 做法 | 代價 |
|---|---|---|
| A（建議） | 本機一支總腳本；拍照與執行用 `ssh -p 605 cho@$HOST_3090 …` 叫 3090 跑 real_r5_capture_v8.py／real_r7_exec.py，scp 傳照片與規劃 | 腳本會用本機 ~/.ssh/id_ed25519 連 3090（由你執行腳本，不是我連）；實機段的 Enter 要透過 `ssh -t` 在本機終端機按 |
| B | 全部搬到 3090 跑 | 3090 要有 webots_visual_hull 環境、MobileSAM／MVS／GNN 權重、ROS2 MoveIt、GPU 記憶體；目前未知，要先盤點 |

## 4. 流程（方案 A）
| # | 步驟 | 機器 | 用的檔 | 失敗就 |
|---|---|---|---|---|
| 1 | 解析指令、建 run 目錄 `runs/r7/<時間>/` | 本機 | 新 real_r7_task_from_instruction.py | raise |
| 2 | 確認手臂在拍照 HOME、夾爪張開、拍 12 視角 | 3090 | real_r5_capture_v8.py（既有；session＝時間戳） | 停 |
| 3 | scp 照片回本機 | 本機 | — | 停 |
| 4 | 照片→管線輸入（真實內參、Twb2） | 本機 | real_r6_to_pipeline_v4.py | 停 |
| 5 | 開 Qwen 通道（llava_tunnel，等 READY）→ session（感知＋建圖＋規劃）→ 關通道 | 本機 | 新 run_session_r7.sh（＝run_session_real.sh，task 輸入換步驟 1 的檔） | 規劃不可行／不正確 → 停，不動手臂 |
| 6 | （可關 `--no-webots`）Webots 播路徑 | 本機 | run_path_real.sh | 只報告 |
| 7 | 印規劃（動作序列、每段終點指尖高度）→ **等你 Enter** | 本機 | — | Ctrl-C 取消 |
| 8 | scp 規劃＋meta 到 3090 → 實機夾放（段與段之間自動，不再每段 Enter）| 3090 | 新 real_r7_exec.py（＝real_r6c_exec.py 加 `--auto`；監控不變：偏離 >3° stopj、沒動 5 s stopj、合爪須 OBJ 2、抬起後與下降前 OBJ 2） | stopj＋原 r6c 的失敗回復（問開爪、問倒退） |
| 9 | 問成功與否 → scp run.json 回本機 → 寫 `runs/r7/<時間>/report.json`（每步秒數、規劃、實機逐段） | 本機 | — | — |
- 結束停在原地；回 HOME 照舊用 real_safe_home_v4.py（不自動回：回程路徑沒有碰撞檢查）。
- 場景組名固定 nb3、場景號自動遞增 9003…（沿用 r6b 的 nb3_scene9002 慣例；待讀碼確認組名中的數字不影響下游）。

## 5. 代價／風險（具體）
- 第 8 步改成段間自動：例如規劃路徑掃到實驗室設備，你得自己按急停或 Ctrl-C；r6c 是每段 Enter。若要保留每段 Enter，加 `--step` 即可。
- 每次物體重擺都要從第 1 步重跑（規劃依賴當次照片）。
- 句型只有 `Put A on B`；其他句型目前 raise。

## 6. 驗收
- 先用 r6c 同一場景＋同一指令跑一次（應得同樣 pick(綠)→place(綠,白)），再換一組物體或指令跑一次。
