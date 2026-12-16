# SPEC R7：3090 上一句指令 → 拍照 → 建圖 → 規劃 → 實機執行（草稿 v2，待確認；2026-12-15）

使用者 12-15：「我希望的是我給指令 然後開始拍照建圖接到任務執行完整的」「實機除了QWEN在5090跑以外其他都在3090跑」「之前不是就叫你移植整個流程到3090」。
（draft1 設計成本機算、scp 來回，違反 11-25「遠端直接跑所有東西」與 SPEC_stage5 §2「run_session_real.sh 在 3090 容器內」，作廢：SPEC_R7_one_command_draft1_superseded.md）

## 0. 3090 現況（依紀錄）
| 部分 | 狀態 | 出處 |
|---|---|---|
| 拍照、夾爪、實機執行 | 已在 3090 跑過（r6a1、r6c_1） | SPEC_R6 §6、SPEC_R6c §8 |
| 規劃檢查器（MoveIt＋oracle＋plan 主程式） | 已移植到容器 llm-arm-jazzy-py310c，12 題逐輪與本機一致 | SPEC_real_robot_consistency.md §5 第 3 步 |
| Qwen 通道 3090→5090 | 已建（llava_tunnel key） | 11-25 |
| **感知（SAM／hull／MVS／GNN／場景圖／CLIP）** | **沒有移植紀錄、沒驗過**；R6b 是我誤在本機（cho, RTX 4070 Ti）跑的 | 本 session |
| 3090 repo 版本 | real-robot 分支 cf839c9＋之後 scp 的檔；與本機 43f8833 差多少未知 | SPEC_real_robot_consistency §0 |

## 1. 步驟（每步你在 3090 執行、貼輸出、我核對後才下一步）
| 步 | 做什麼 | 通過條件 |
|---|---|---|
| P0 盤點（唯讀） | 3090：repo commit、pyenv／容器 Python 環境與套件版本、GPU 型號與記憶體、模型權重檔是否存在（我先從本機 session 實際 import／開檔的紀錄列出完整清單） | 清單逐項有／無 |
| P1 補齊 | 缺的套件與權重：本機打包（附 sha256）→ 你 scp → 3090 核對 sha256；程式用 git bundle 或 scp（含 IP 的檔不 push） | sha256 全一致 |
| P2 一致性 | 3090 用 r6a1 同 12 張照片跑 e2e_session_real（只到規劃，不動手臂），與本機 r6b_real_s2 逐步比：節點數、各節點 voxel 數、CLIP 對應、規劃動作序列 | 規劃相同；數值差異先列出不判（GPU 不同可能有浮點差，列出再說） |
| P3 一鍵腳本 | 新 run_r7.sh（3090）：解析指令 → real_r5_capture_v8 拍照 → real_r6_to_pipeline_v4 → 開 Qwen 通道 → session 感知＋規劃 → 關通道 → 印規劃、**等一次 Enter** → real_r7_exec.py（r6c 加 --auto，段間自動；監控與失敗回復不變；--step 恢復每段 Enter）→ 問成敗 → report.json | 程式離線乾跑全通過 |
| P4 驗收 | 同 r6c 場景＋指令跑一次；再換物體或指令跑一次 | 你判定成功 |

## 2. 指令 → 題目（同 draft1）
- 句型 `Put the <A> on the <B>.`，對不上 raise；題目場景圖節點＝[B, A]；新檔 real_r7_task_from_instruction.py。
- 待讀碼確認：n_obj、第三個名稱、組名 nb3 的數字在下游無用途。

## 3. 代價／風險
- （已刪：GPU 記憶體不是風險——3090 24 GB ＞ 本機 4070 Ti 12 GB，本機已能全部常駐。）
- 段間自動：路徑若掃到模型外的設備要靠你急停／Ctrl-C；要每段確認用 --step。
- 結束停在原地，回 HOME 用 real_safe_home_v4（回程無碰撞檢查）。

## 4. P0 進度（2026-12-15）
- 清單來源：本機重跑 run_session_real.sh nb3_scene9002 runs/r6b_in_r6a1 runs/r6b_real_s3_strace --strace（同 r6a1 照片；規劃結果與 s2 相同：pick(green_cube)→place(green_cube, white_cube)，第 1 輪可行且正確；通道用完已關）。
- real_robot/r7/r7_p0_manifest.json（sha bfc64c7f…；12-15 更正：原誤寫 b01c77ee）：三個感知 worker 實際開過的 262 個檔（含 sha256）＋三個環境 pip freeze。
  依根目錄：~/.cache（CLIP ViT-B/32、DINOv2、resnet18）998.6 MB、~/mvsanywhere（含 mvsanywhere_hero.ckpt 2.36 GB）2420.8 MB、~/webots_program（MobileSAMv2 權重、srp 程式、GNN ckpt、視角檔）426.0 MB、~/webots_program_arm 0.2 MB。
  環境：grounded_sam（Python 3.8.10，SAM worker）、mvsa（3.10.10，MVS worker，另用到 webots_visual_hull 的套件）、webots_visual_hull（3.10.10，主 worker）。
- real_robot/r7/real_r7_p0_check.py（sha b01c77ee…；12-15 更正：原誤寫 bfc64c7f）：只讀比對；本機自測 262/262 一致、三環境 0 差異（6.4 s）。
- 下一步：3090 執行，看缺什麼。

## 5. P0 結果（2026-12-15，3090 neaf-3090，使用者貼的輸出；sha 兩檔與本機一致）
- GPU RTX 3090 24576 MiB、driver 560.35.05。檔案 262：一致 12、缺 250、不同 0。三個環境（grounded_sam、webots_visual_hull、mvsa）都不存在。
- git：webots_program_arm＝cf839c9（11-25 real-robot 最小檔案集）；/home/cho/webots_program 不存在。
- 結論：感知從未移植到 3090（11-25 只移植了規劃檢查器）。

## 6. P1 設計（草稿，待確認）
本機事實：Ubuntu 24.04.4、glibc 2.39；torchhull 0.3.0 是 charonload 首次 import 時 JIT 編譯（要 nvcc＋cmake＋g++，CLAUDE.md：CUDACXX=/usr/local/cuda-12.6/bin/nvcc）；
grounded_sam 有 editable 套件（MobileSAM、GroundingDINO 指向 /home/cho/webots_program/…；pip 記錄的 /home/cho/thesis/… 路徑本機已不存在）。
| 方案 | 做法 | 代價 |
|---|---|---|
| A（建議）原樣複製 | 同路徑打包：pyenv 3.8.10 本體 186 MB＋envs/grounded_sam 6.1 GB、3.10.10 本體 641 MB＋envs/webots_visual_hull 6.7 GB、~/.venvs/mvsa 224 MB、~/mvsanywhere、~/.cache 三組權重、~/webots_program 程式子集（MobileSAM、Grounded-Segment-Anything/GroundingDINO、mobilesamv2、srp、data/viewpoints 視角檔）、webots_program_arm 自 cf839c9 後變動的檔；約 17 GB，scp | 套件版本逐位元相同；前提：3090 主機 OS 也是 Ubuntu 24.04（系統函式庫相容）、有 nvcc／cmake／g++ 給 torchhull 編譯（3090 是 sm_86，本機 sm_89，JIT 會照 3090 重編） |
| B 重裝 | 3090 上裝 pyenv、依 pip freeze 重裝 | 慢；git+ssh 私人 GitHub 套件要在 3090 設 GitHub 認證；版本可能漂移 |
P1-0（只讀）先查 3090：OS 版本、glibc、nvcc／cmake／g++、/home 剩餘空間、~/.pyenv 是否存在（避免覆蓋）。
P1-1 打包附 sha256 → 使用者 scp → 3090 解到同路徑（目標已存在就停）→ 再跑 real_r7_p0_check.py，必須 262/262 一致、三環境 0 差異。

## 7. P1 修正（2026-12-15，使用者問「dinov2跟resnet要幹嘛？為什麼python要用傳的？」）
- DINOv2 ViT-B/14、resnet18：MVSAnywhere 模型的兩個編碼器（configs/models/mvsanywhere_model.yaml:9 image_encoder_name: dinov2_vitb14、:17 matching_encoder_type: resnet；vit_modules.py:103 torch.hub.load），建模型時載入，屬 MVS 的一部分；首次使用會自動下載，不必傳。
- Python 不必傳：§6 方案 A 作廢。改為 3090 上裝 Python 3.8.10／3.10.10，依本機 pip freeze 釘版本重裝（torch 用 cu121／cu124 官方 wheel；排除 webots_ws 的 editable 雜項）。
  只需要傳「裝不到的」：我們的程式（srp、mobilesamv2、webots_program_arm 新檔）、editable 原始碼（MobileSAM、GroundingDINO、mvsanywhere）、自訓權重（GNN ckpt、clip_fbg_vitb32.npy）、視角檔；
  公開權重（CLIP ViT-B/32、DINOv2、resnet18、MobileSAMv2、mvsanywhere_hero.ckpt）在 3090 從官方來源下載並核對 sha256＝本機清單。

## 8. P1 材料（2026-12-15）
- 使用者指正：3090 是 Ubuntu 22.04（SPEC_real_robot_port.md §0 早已記錄：22.04.5、CUDA 12.6、pyenv 3.10.11／3.8.12）；§6 的「同 OS 才能整包複製」前提本來就不成立，§6 作廢。
  R7 依 SPEC_real_robot_port.md §2（感知：原生 pyenv＋CUDA 12.6、torchhull 用 nvcc 12.6）與 §4 第 4 步（3090 重建環境、用同一場資料跑、結果須與本機一致）執行——該第 4 步 11-25 後從未做。
- strace 實測：GroundingDINO、mobile_sam 套件、openai CLIP、webots_ws ROS 套件只開了 .pth 啟動鉤子／egg-info，沒有被 import → 不裝。
- real_robot/r7/build_p1_bundle.py → r7/p1/：req_grounded_sam.txt 358 行、req_webots_visual_hull.txt 327 行、req_mvsa_extra.txt 12 行；code.tar 2.87 GB／2344 檔（sha 2d661116…）＋code_sha256.txt。
- r7/p1/real_r7_p1_install.sh：前檢（主機、pyenv-virtualenv、nvcc 12.6、目標環境不存在、列出會蓋掉的 webots_program_arm 舊檔並等 Enter）→ pyenv install 3.8.10／3.10.10 → 兩個 virtualenv pip --no-deps 釘版本 → mvsa venv＋zz_webots_visual_hull.pth → 解 code.tar、sha256 全核 → 試 import（torch.cuda、torchhull JIT）。
- 之後：real_r7_p0_check.py 再跑（預期：~/.cache 的 CLIP／DINOv2／resnet18 首次執行前會缺；pip／setuptools 與被排除的 editable 會列差異）→ P2。

## 9. 改走 GitHub（2026-12-15，使用者「正常不是GitHub clone在3090把需要的套件載完就能跑了嗎」「ip就設置成一個變數 寫成指令填入」）
§8 的 2.9 GB tar 作廢（檔案留著不刪）。
### 9.1 IP 改變數（已做，就地改 12 檔；行為不變，只是 IP 由指令給）
- .py：`UR_IP = os.environ.get("UR_IP") or sys.exit("請先設定環境變數 UR_IP…")`（real_jog_urscript/_v2、real_gripper_open、real_calib_shot/_v2/_v3）；
  argparse `--ip` 預設改讀 UR_IP、沒設就必填（real/gripper_r2、r2b、obj2、probe_net_gripper）；說明文字的 IP 改 `$UR_IP`（gripper_socket2 等）。
- real_r3b_run.sh：`ROBOT_IP=${UR_IP:?}`、`REVERSE_IP=${REVERSE_IP:?}`。
- 驗證：grep 192.168.1.x／140.114.x 在 real_robot、e2e…/real 的 .py/.sh 0 筆；全部 py_compile 通過；UR_IP 未設→印訊息結束；UR_IP=10.0.0.1→U.UR_IP、G.UR_IP、real_r6c_exec 的 U.UR_IP 都是 10.0.0.1。
- 用法：`export UR_IP=<手臂IP>` 後照舊執行（run_r7.sh 會有 `--ur-ip`）。
### 9.2 GitHub 現況（本 session 實際開過的程式檔 vs origin 各分支，git hash-object 比對）
| 來源 | 需要 | GitHub 同內容 | 路徑在內容不同 | 不在 |
|---|---|---|---|---|
| 主 repo | 84 | 50 | 1（srp/stage5_gnn/train_v3_malis.py，在未 push 的 2d4eef8） | 33（GNN ckpt、視角檔、規劃讀的 data/eval 舊結果、my_ur_kinematics 子目錄、ros2_ws/install） |
| arm worktree | 155 | 112 | 3 | 40（e2e session／worker／wrap、最新規劃與 oracle；**都不含 IP**） |
### 9.3 要做（待確認）
1. 主 repo srp-merge-classifier：push 本機領先的 14 個 commit（48 檔；已 grep 無 IP／token）。3090：`git clone -b srp-merge-classifier` 到 /home/cho/webots_program＋MobileSAM fork（f706ad9）到 /home/cho/webots_program/MobileSAM。
2. real-robot 分支：加入／更新 arm 這 43 個檔＋real_robot 實機鏈（已去 IP）＋r7 檔＋三份 requirements，commit、push。3090：先把 scp 來的未追蹤舊檔移到備份目錄（runs/ 資料不動），再 `git pull`。
3. 不進 git 的：GNN ckpt（21 MB）、視角檔、規劃讀的 data/eval 檔、MobileSAMv2 權重 3 個（~390 MB）、mvsanywhere_hero.ckpt 由 3090 從官方網址下載（README:62）；其餘小檔 scp 一包。
4. 3090 裝套件（§8 install 腳本改成不解 tar，只建環境）→ real_r7_p0_check 全一致 → P2。
### 9.4 已做（2026-12-15）
- 主 repo：`git push origin srp-merge-classifier` 9a2b160..22ce875（14 commit，最大檔 28.6 MB，無 IP／token）。
- real-robot：worktree（scratch）加 70 個新檔（另 111 個與分支內容相同）→ commit 436479d → push cf839c9..436479d。
  排除 3 檔（plan_llava_g17s_noenv_retry.py、plan_llava_sp_v3_lm.py、remote/llava_client.py）：與分支版本只差 5090 IP 已遮成 <5090_IP>，沿用分支版。staged diff 再掃 IP／token 0 筆。
- 不進 git（scp）：r7/p1v2/data.tar 421 MB（29 檔：GNN ckpt、視角檔、MobileSAMv2 權重 2 個、規劃讀的 data/eval 25 檔；12-15 更正：原誤寫 26），sha 18efe1be…；data_sha256.txt。
- MobileSAM fork 本機有 21 檔小修改（py3.8 相容 `from __future__ import annotations` 等，SAM worker 會用到 ops.py）→ r7/p1v2/mobilesam_py38.patch（sha 111ebb33…），3090 clone 後 git apply，不 push 到 fork。
- my_ur_kinematics：獨立 repo Paul901003/my_ur_kinematics 1337688、用到的檔無本機修改 → 3090 直接 clone。
- mvsanywhere_hero.ckpt 本機 sha 00878bab…（3090 官方下載後比對）。
- 12-15 使用者：v1 包（~/r7_p1/code.tar 2.9 GB）已傳到 3090 → 不再傳 data.tar：權重（GNN、MobileSAMv2 ×2、mvsanywhere_hero）與視角檔從 code.tar 取出（tar -k 不覆蓋），
  只另傳 data_small.tar（規劃讀的 data/eval 25 檔，12.8 MB）＋mobilesam_py38.patch。安裝改用 real_r7_p1_install_v3.sh（real-robot a64fc4d：ckpt 取自 code.tar、sha256 須＝00878bab…）。v1 install 不使用。

## 10. 3090 沒有 CUDA toolkit；實機流程不需要（2026-12-15）
### 10.1 事實（3090 使用者貼的輸出）
- install v3 停在前檢：`沒有 /usr/local/cuda-12.6/bin/nvcc`（第 19 行，安裝第 24 行起未執行，什麼都沒裝）。
- 3090：無 nvcc、無 /usr/local/cuda*；cuda-toolkit-12-6 未裝（apt 可裝 12.6.3-1，來源為 NVIDIA ubuntu2004 repo）；cmake 3.22.1、g++ 11.4.0；驅動 560.35.05；Ubuntu 22.04.5。
- **更正**：SPEC_real_robot_port.md:7 的「CUDA 12.6」＝驅動支援版本（nvidia-smi），不是已裝 toolkit；原檔不改，在此更正。P1-0（查 nvcc／cmake／g++）當時沒做。
- 磁碟：`/` 47G 剩 2.6G；`/home` 386G 剩 17G。完整 cuda-toolkit-12-6 本機實測 4.7 GB（dpkg Installed-Size 合計）＞`/` 剩餘。
- 清理（使用者在 3090 執行，先只讀確認無引用：擁有者 cho、cho 群組只有 cho、無程序／crontab／systemd／Docker 掛載、.bashrc/.profile 只有 pyenv init）：
  刪 ~/.cache/pip（6.9 GB）→ /home 24G；`pyenv uninstall` SAM_251020、3.8.12（5.9 GB）→ /home **30G**。保留 3.10.11（pyenv global＋~/python/wei_master/.python-version 指定）。
### 10.2 實機流程不 import torchhull（證據）
- runs/r6b_real_s3_strace/logs 四個 strace（-f、trace open/openat；14_plan 73 pid、w_main 7、w_mvs 8、w_sam 5）：
  torchhull 只出現 `torchhull-0.3.0.dist-info`（importlib.metadata 掃描）；`torchhull/__init__.py`、`charonload/`、`nvcc`、`/usr/local/cuda` 皆 0 次。
- → 不需在 3090 裝 CUDA toolkit。torchhull 套件仍照 req 安裝（版本與本機一致），但不 import。
### 10.3 備用：若之後要用 torchhull（本機驗證，scratchpad，未動 /usr/local/cuda-12.6）
- 只用 8 個套件的檔案（dpkg -L 抽出）組 CUDA 根目錄可 JIT 編過 torchhull 0.3.0（42 s）：cuda-nvcc-12-6 12.6.85、cuda-nvvm-12-6 12.6.85、cuda-crt-12-6 12.6.85、
  cuda-cudart-dev-12-6 12.6.77、cuda-cudart-12-6 12.6.77、cuda-cccl-12-6 12.6.77、cuda-driver-dev-12-6 12.6.77、cuda-nvtx-12-6 12.6.77（Installed-Size 合計約 230 MB）。
  只有前 7 個時 cmake 失敗：torch cuda.cmake:186 `CUDA::nvToolsExt` target not found（缺 nvtx3）。編好的 .so 連 libcudart 來自精簡根目錄，log 無 /usr/local/cuda。
  另需 env 內 pip 的 cmake 4.3.1／ninja 1.13.0 在 PATH（3090 系統沒有 ninja）。輸出值未與完整 toolkit 版比對（未做）。
- 過程中我一次誤跑在預設 TMPDIR 建了 /tmp/charonload-of-cho（configure 失敗、無 .so，19:58 新建、之前不存在），已刪除。
### 10.4 install v4（r7/p1v2/real_r7_p1_install_v4.sh，sha256 5a0aebd8a412d245…；v3 不動）
＝v3，改：拿掉 nvcc 前檢與 torchhull 試 import（改 import torch,open_clip,trimesh）；pip 全加 --no-cache-dir；前檢 /home 可用 ≥18 GB。
不進 git：使用者 scp 到 3090 的 ~/webots_program_arm/llm_label/real_robot/r7/p1v2/（同目錄才讀得到 req 檔）。

## 11. req 混入 ROS 套件 → p1v3／install v5（2026-12-15）
- 3090 跑 install v4：步驟 1 裝好 pyenv 3.8.10、3.10.10；步驟 2 `pyenv virtualenv 3.8.10 grounded_sam` 已建，pip 在解析階段停：`No matching distribution found for ackermann-msgs==2.0.2`（尚未安裝任何套件）。
- 原因（本機驗證）：r7_p0_manifest 的 pip freeze 在 PYTHONPATH 含 ROS Jazzy／webots_ws 路徑時執行。本機 `pip freeze` 行數：
  grounded_sam 帶 PYTHONPATH 371／不帶 173；webots_visual_hull 339／141；mvsa 351／153。
- workers strace（w_main／w_mvs／w_sam）成功開啟的 .py 中，來自 /opt/ros、webots_ws、ros2_ws 的 0 個 → ROS 套件不用裝進這兩個 env。
- r7/p1v3/req_*.txt：舊 req（p1v2）只留「名稱出現在不帶 PYTHONPATH freeze」的行：grounded_sam 358→170、webots_visual_hull 327→139、mvsa_extra 12→12；
  留下的版本與不帶 PYTHONPATH freeze 逐行相同（0 差）；不帶 PYTHONPATH freeze 有、舊 req 沒有的 0 行。去掉的 177 個（ROS／webots_ros2、wheel）＋11 行註解列在 req_*.txt.dropped。
  sha256 前 16：req_grounded_sam 26310c0d04247797、req_webots_visual_hull 6d222f8701ea263a、req_mvsa_extra 9a6eeed1f44fbcff。
- 293 個不重複「名稱==版本」逐一查 PyPI JSON／download.pytorch.org 索引：293 找得到、0 找不到（只查版本存在，未查是否有對應 Python 版的 wheel）。
- install v5（r7/p1v3/real_r7_p1_install_v5.sh，sha256 98c5bd9cf00ce77d…）＝v4 只換 req 來源（同目錄）。不進 git，scp 到 3090 同路徑。
- 3090 須先刪 v4 留下的空 env `grounded_sam`（v5 前檢遇到已存在會停）；pyenv 3.8.10／3.10.10 保留（-s 跳過）。

## 12. chumpy 建不起來 → p1v4／install v6（2026-12-15）
- 3090 v5：grounded_sam pip 停在 `chumpy-0.70.tar.gz` Getting requirements to build wheel：`ModuleNotFoundError: No module named 'pip'`（setup.py import pip）。
- p1v3 的 req 中沒有 wheel 只有 sdist 的（PyPI JSON 逐一查，對 cp38／cp310 manylinux 或 py3-none）：chumpy==0.70、fairscale==0.4.4（cp38）、PyOpenGL==3.1.0、moviepy==1.0.3（cp310）共 4 個。
- 本機用 pyenv 3.8.10／3.10.10 乾淨 venv（scratchpad）`pip wheel --no-deps` 試建：fairscale、PyOpenGL、moviepy 成功；chumpy 失敗，加 --no-build-isolation 仍失敗。
- 本機 grounded_sam 的 chumpy（chumpy-0.70-py3.8.egg，easy-install.pth）`import chumpy` 本身失敗：`cannot import name 'bool' from 'numpy'`。
- 實機 strace：chumpy 只開過 egg 目錄（sys.path 掃描），未開其 .py；fairscale 只開 dist-info；moviepy 在 w_mvs 有載入（可建）。
- → p1v4/req_grounded_sam.txt＝p1v3 去掉 chumpy==0.70（170→169 行，sha256 66095db16352780e…）；另兩檔同 p1v3。
- install v6（p1v4/real_r7_p1_install_v6.sh，sha256 64b943f642637f1c…）＝v5 只換 req 來源。不進 git，scp。3090 先刪 v5 留下的 grounded_sam env。

## 13. v6 已完成、grounded_sam 被我的指令刪掉 → gs_v7（2026-12-15）
- 3090 log：r7_p1_install_v6_20261215_202452.log（20:24–21:12）跑完全部步驟（grounded_sam、webots_visual_hull、mvsa 各有 Successfully installed；mvsanywhere；試 import；「== 完成」）。
- 21:45 我給的指令先 `pyenv uninstall -f grounded_sam`（以為 v6 還沒跑）→ 刪掉已裝好的 grounded_sam；v6 重跑停在「已存在 webots_visual_hull」。這是我的錯：給指令前沒先看 ~/r7_p1_install_v*.log。
- 現況（只讀檢查）：webots_visual_hull 6.7G、pip list 143 行、torch 2.6.0+cu124、numpy 2.2.6、open_clip_torch 3.3.0；~/.venvs/mvsa、~/mvsanywhere 在；/home 可用 20G。
- p1v4/real_r7_p1_install_gs_v7.sh（只重建 grounded_sam＋其 import 測試；其餘只檢查存在）。之後給指令前先看 log。

## 14. P1 結果（2026-12-15 21:57，3090 跑 real_r7_p0_check.py → r7/r7_p0_result_3090_v2.json，使用者 scp 回本機）
- git：webots_program_arm a64fc4d、webots_program 22ce875；GPU RTX 3090 24576 MiB、驅動 560.35.05。
- 檔案 262：一致 231、缺 31、不同 **0**。
  | 類 | 一致 | 缺 |
  |---|---|---|
  | 主 repo（含 MobileSAMv2 程式與權重、GNN ckpt、視角檔） | 168 | 1：MobileSAM/mobile_sam.egg-info/PKG-INFO（本機 editable 安裝的中繼資料；strace 未載入 mobile_sam 套件 .py） |
  | arm repo | 42 | 0 |
  | mvsanywhere（含 mvsanywhere_hero.ckpt） | 20 | 0 |
  | ~/.cache（CLIP timm ViT-B/32、DINOv2 ViT-B/14＋hub 程式、resnet18_lpf4、trusted_list） | 1（version.txt） | 30：首次執行自動下載 |
- 環境（python 版本三個都一致：3.8.10／3.10.10／3.10.10；3090 多出 0）：
  | env | 缺 | 其中 ROS（§11 去掉清單） | 其餘缺 | 版本不同 |
  |---|---|---|---|---|
  | grounded_sam | 204 | 177 | 11 行註解＋11 個 webots_ros2 editable＋groundingdino editable、mobile_sam editable、chumpy（§12）、openai clip | setuptools 75.3.4↔56.0.0 |
  | webots_visual_hull | 201 | 177 | 11 行註解＋11 個 webots_ros2 editable＋groundingdino editable、mobile_sam editable | pip 26.0.1↔26.3.1、setuptools 82.0.1↔65.5.0 |
  | mvsa | 201 | 177 | 同 webots_visual_hull | 0 |
- 其餘缺者的 strace 證據（四個 strace 成功開啟的 .py）：site-packages/clip/ 0、mobile_sam/ 0、groundingdino 只有 `__editable___groundingdino_0_1_0_finder.py`（.pth 啟動掛鉤，14_plan 程序），未載入套件本體。
- 判定：P1 通過（程式、權重、套件版本與本機一致；差異只有上列已知項）。webots_visual_hull／mvsa 的試 import 輸出（v6 log 1080–1106 行）使用者尚未貼，P2 會實跑驗證。

## 15. P2 設計（草稿，待確認；2026-12-15）
目標：3090 用 r6a1 同 12 張照片跑 e2e_session_real.py（只到規劃、不動手臂），與本機 r6b_real_s2 比（§1 P2 通過條件）。
### 15.1 讀碼得到的限制
- e2e_session_real.py：/usr/bin/python3＋`source /opt/ros/jazzy/setup.bash`＋`/home/cho/webots_program/ros2_ws/install/setup.bash`；啟動 move_group（run_with_move_group_range.sh）、
  規劃 w_plan_pp_real.py（shebang /home/cho/.pyenv/versions/llava/bin/python3）、三個 worker（shebang：grounded_sam、webots_visual_hull、~/.venvs/mvsa）；檢查 127.0.0.1:8765 Qwen 通道。
- 3090 是 22.04：Jazzy 只在容器 llm-arm-jazzy-py310c（Dockerfile.py310b/c）。映像內已有 /home/cho/.pyenv/versions/{3.10.10, webots_visual_hull（只有 trimesh/fcl 等，無 torch）, llava（torch 2.6.0+cpu）}。
- 3090 的 ros2_ws/install 是在容器裡、把 ~/webots_program_arm 掛成 /home/cho/webots_program 時 colcon build 的（SPEC_real_robot_consistency:4、52），實體在 ~/webots_program_arm/ros2_ws。
- 主機新裝的 webots_visual_hull 含映像版那些套件且版本相同（numpy 2.2.6、scipy 1.15.3、trimesh 4.12.2、python-fcl 0.7.0.11、networkx 3.4.2、embreex 4.4.0…）。
### 15.2 做法（session 整個在容器內跑，worker 用主機環境＋GPU）
`docker run --rm --gpus all --network host`，掛載（容器內同路徑）：
| 主機 | 容器 | 理由 |
|---|---|---|
| ~/webots_program_arm | 同 | 程式、runs |
| ~/webots_program | 同 | srp、MobileSAM、GNN、視角檔、data/eval |
| ~/webots_program_arm/ros2_ws | /home/cho/webots_program/ros2_ws | 已編好的 install（含 ur_description 3.5.0） |
| ~/.pyenv/versions/3.8.10、3.8.10/envs/grounded_sam | 同、/home/cho/.pyenv/versions/grounded_sam | SAM worker |
| ~/.pyenv/versions/3.10.10/envs/webots_visual_hull | /home/cho/.pyenv/versions/webots_visual_hull | 主 worker（GPU torch）；蓋過映像內無 torch 版 |
| ~/.venvs、~/mvsanywhere、~/.cache | 同 | MVS worker、權重（首次下載 CLIP/DINOv2/resnet18 寫入主機 ~/.cache） |
- 不掛主機 3.10.10 本體：主機 webots_visual_hull 會用映像內的 3.10.10（同為 python.org 3.10.10 原始碼編譯）；映像的 llava 不動。→ **待驗證假設**：主機環境的 C 擴充在映像的 3.10.10 上可正常 import（15.3 第 2 步驗）。
- r6b_in_r6a1（12 MB、50 檔，本機 real_r6_to_pipeline_v4 產生）scp 到 3090 同路徑。
### 15.3 步驟
1. 只讀檢查：nvidia-container-toolkit／docker `--gpus` 可用、映像存在、~/webots_program_arm/ros2_ws/install 存在、~/runs 下無同名輸出。
2. 容器內試 import（不跑 session）：三個 worker 直譯器各 import torch（cuda=True）＋關鍵套件；llava python import torch、transformers。
3. 開 Qwen 通道（3090 → 5090，§tunnel；我不能開，由你開）→ 容器內 run_session_real.sh nb3_scene9002 runs/r6b_in_r6a1 runs/r7_p2_1 → 關通道。
4. 本機比對 r7_p2_1 vs r6b_real_s2：規劃動作序列（須相同）；節點數、各節點 voxel 數、CLIP 名稱對應（差異列出不判）。
### 15.4 P2 第 1 步結果與 GPU（2026-12-15，3090）
- 只讀：Docker 29.10.1（runtime 只有 runc、無 daemon.json、無 /etc/cdi）、執行中容器 0 個；映像 llm-arm-jazzy-py310c 53e1d3542681；~/webots_program_arm/ros2_ws/install（含 ur5e_2f140_planning、ur_description）在；
  主機 env pyvenv.cfg：webots_visual_hull home=3.10.10/bin、grounded_sam home=3.8.10/bin、mvsa home=webots_visual_hull/bin；runs/r6b_in_r6a1、r7_p2_1 不存在。
- `--gpus all` 原本報「no known GPU vendor found」→ 使用者 sudo 裝 nvidia-container-toolkit 1.19.0-1（NVIDIA CUDA apt 來源）＋`nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`，未改 Docker 設定、未重啟 Docker。
  之後：`--gpus all` 報「AMD CDI spec not found」；`--device nvidia.com/gpu=all` 印出 `NVIDIA GeForce RTX 3090, 24576 MiB` → 一律用後者。
- 第 2 步檔案（不進 git，scp）：r7/p2/real_r7_p2_docker.sh（sha256 a1235e62624cd409…，掛載照 15.2、另加 --shm-size=8g）、r7/p2/r7_p2_import_test.sh（303a0324821f21f6…，四個直譯器 import＋ROS 套件位置）。
### 15.5 第 2 步第一次結果 → docker_v2（2026-12-15）
- 容器 Ubuntu 24.04.4、看得到 RTX 3090。grounded_sam：3.8.10、torch 2.4.1+cu121 cuda True、torchvision 0.19.1+cu121、cv2 4.13.0、numpy 1.24.4。llava（映像）：3.10.10、torch 2.6.0+cpu、transformers 5.17.0。
  ROS：ur_description、ur5e_2f140_planning 都指向 /home/cho/webots_program/ros2_ws/install。
- webots_visual_hull、mvsa：`bin/python3: No such file or directory`。本機：webots_visual_hull/bin/python → /home/cho/.pyenv/versions/3.10.10/bin/python；mvsa/bin/python3 → webots_visual_hull/bin/python3。
  映像 3.10.10 為 make install（待驗證：無 bin/python）→ 15.2「不掛主機 3.10.10」作廢。
- real_r7_p2_docker_v2.sh（sha256 見下）＝v1＋掛主機 3.10.10；映像 llava 因此改用主機 3.10.10 本體（同版本），重跑 import 測試驗證。
- runs/r6b_in_r6a1 在 3090 不存在（scp 未完成，原因未查）→ 重傳。
- docker_v2 sha256 前 16：26c838a6f8a4d7bc
### 15.6 第 3 步 r7_p2_1／r7_p2_2（2026-12-15，3090 容器）
- r7_p2_1：`./run_with_move_group_range.sh` 不存在 → P0 清單只收感知 worker 的 strace，漏了規劃側。比對 14_plan.strace＋未被追蹤的啟動鏈：
  arm 缺 3（wait_go.sh、run_with_move_group_range.sh、moveit/planning_camfix_nodup_validate_lvsf_totg_range_launch.py，皆無 IP）→ scp；其餘 arm 99 個與 real-robot 相同；xacro 相同。
- 3090 的 ~/webots_program_arm/data 是 11-26 留下的實體目錄（本機是連到 webots_program/data 的 symlink）；規劃從 webots_program_arm/data/eval 讀 6 個目錄（data_small 的 25 檔）
  → 3090 再解一份到 arm 路徑（tar -k --transform），25 檔 sha256 一致。解檔時間：r7_p2_2 執行中、go.flag（22:20:56）之前。
- r7_p2_2（22:16:00 起）：使用者關掉終端機但容器續跑。感知全部完成（3a_hull 1.9 s、4_mvs 5.1 s、6_sem_cluster 11.5 s…；MVS 首次載入 252.8 s＝首次下載權重）；
  規劃 rc=1：transformers `OSError: couldn't connect to huggingface.co … couldn't find them in the cached files`。
  本機 14_plan.strace：規劃開 Qwen2.5-14B-Instruct 的 refs/main、config.json、tokenizer_config.json、tokenizer.json（只用 tokenizer，local_files_only）；P0 清單同樣漏了。
  → r7/p2/hf_qwen_tok.tar（4 檔、6.8 MB，sha256 5618541b3ec01480…；各檔 sha 在 hf_qwen_tok_sha256.txt），解到 3090 主機 ~/.cache（容器掛載同一目錄）。
- 之後 session 改背景執行（nohup，輸出寫 ~/r7_p2_N_console.log），關終端機不影響。
- r7_p2_3（3090 容器，前景＋tee ~/r7_p2_3_console.log；使用者貼的最後輸出）：規劃 rc=0、1 輪、可執行=True、正確=True、tok=1165 out=121、t_total 10.19 s；
  final_plan＝pick(green_cube) → place(green_cube, white_cube) → done，**與本機 r6b_real_s2、s3_strace 相同**。
  差異：ids 順序 3090 ['obj1','green_cube','white_cube','obj2'…'obj5']、goal_pred [1,2]；本機 ['obj1','white_cube','green_cube',…]、[2,1]（節點數同為 7，green／white 編號對調）。
  → 待比：各節點 voxel 數、CLIP 名稱對應（需 r7_p2_3 拉回本機）。
### 15.7 P2 第 4 步：r7_p2_3（3090）vs r6b_real_s2（本機）逐步比對（2026-12-15，本機）
- 輸出檔：兩邊各 668 檔，共同 660、只在一邊各 8（都是 CLIP crops/node01、node02_*.png：節點 1、2 編號對調所致）。sha256 相同：captures_fast 24/24、srp_arm_masks 12/12；其餘有差。
- SAM（mobilesamv2_fast，12 視角）：每視角遮罩數兩邊全同（14～83 個）；本機每個遮罩在 3090 找最佳 IoU：中位 0.9992～0.9998，566 個中 IoU≥0.99 共 560、<0.9 共 1（el45_az225 最小 0.8949）。
- 前景 hull（srp_hull_mv2_v12_am1）：本機 27260、3090 27258 voxel，XOR 14；grid 相同。
- MVS 表面（srp_hull_mvssurf_r640f16_am1）：1 群，5448 vs 5444 voxel，IoU 0.9971。
- 語意分群（srp_hull_semclusterMVSSe2_r640f16_am1_nb）：124 vs 134 群；大群多數 IoU≥0.97，但本機群 2（117）＋群 9（534）在 3090 合成群 4（645）（IoU 0.18／0.63），另有少數 1～42 voxel 碎片歸屬不同。
- GNN 合併後最終實例（srp_hull_divB_t101_occmalisBCEmpdp005p9_nb 與 _drop50_nb 相同）：7 vs 7，一對一 IoU：0.9978、0.9979、0.9982、1、1、0.9846、1；
  voxel 922/920、1875/1873、2162/2160、55/55、84/84、64/65、77/77。本機實例 2、3 ＝ 3090 實例 3、2（編號對調）。
- CLIP 名稱（clipnames names.json）：white cube 本機→node 1、3090→node 2（即同一物體）；分數 0.3196 vs 0.3197。
- 規劃：同 15.6（pick green_cube → place on white_cube，1 輪，可執行、正確）。
- 判定：P2 通過（§1 條件：規劃相同；數值差異如上列出）。差異源頭為 SAM 遮罩的小幅浮點差（GPU 4070 Ti sm_89 vs 3090 sm_86；待驗證假設，未做同 GPU 重跑對照），中間語意分群差異在 GNN 合併後消失。

## 16. P3 設計：一句指令 → 拍照 → 感知＋規劃 → 一次確認 → 實機執行（草稿，待確認；2026-12-15）
### 16.1 已知事實（本 session 讀碼／實測）
- 三支實機程式及其 import 閉包在 real-robot 分支且與本機相同：real_r5_capture_v8（→v6、real_gripper_open、real_jog_urscript_v2、ur_ik_analytic）、
  real_r6_to_pipeline_v4（→real_r5_arm_silhouette、real_r5_arm_final、real_plan_viewpoints_r5）、real_r6c_exec（→v6、gripper_socket2）。IP 走環境變數 UR_IP。
- pipeline_v4 預設讀 runs/r5/board_center_f1214b.json、runs/calib/current_3090_f1214b.json；需 --gripper-mask runs/r5/gripper_mask_open.png；拍照用 runs/r5/planned_paths_real_f1214b.json。這 4 檔在 3090 是否存在：待查（16.4 第 0 步）。
- r6c_exec：--plan＝規劃紀錄 json（含軌跡，MoveIt 算的，不需 Webots）、--meta＝r6_input_meta.json；每段前 Enter；開始時要在拍照 HOME 2° 內。
- 題目輸入 real_r6b_task_inputs.py 寫死三個名稱與指令；session 主程式 e2e_session_real.py 寫死呼叫它。session 須在容器（15.2／docker_v2、CDI GPU），其餘在 3090 主機。
### 16.2 時間軸（全部在 3090；只有 Qwen 在 5090）
| 段 | 做什麼 | 在哪、用什麼 | 預計時間 |
|---|---|---|---|
| 0 前檢 | 解析指令 `Put the <A> on the <B>.`（對不上就停）；UR_IP 已設；沒有其他容器；4 個 runs 檔在；`sudo -v` | 主機 bash | 秒 |
| 1 拍照 | real_r5_capture_v8 --session r7_<時間> --plan runs/r5/planned_paths_real_f1214b.json（12 視角，結束回拍照 HOME） | 主機 python3 | ~190 s（r6a1 188.6 s） |
| 2 轉換 | real_r6_to_pipeline_v4 → runs/r7_<時間>_in | 主機 webots_visual_hull | 秒 |
| 3 通道 | 背景開 llava_tunnel（3090→5090），等 8765 LISTEN；結束時（含失敗）一定關 | 主機 ssh | 秒 |
| 4 感知＋規劃 | e2e_session_r7.py（＝e2e_session_real，只換題目輸入成 real_r7_task_inputs.py，指令由參數帶入）在容器內 | docker_v2 | ~80 s（r7_p2_3：權重已下載） |
| 5 確認 | 印規劃（動作序列、輪數、可執行／正確）→ **等一次 Enter**（Ctrl-C 不動手臂） | 主機 | — |
| 6 執行 | real_r7_exec.py（＝r6c，加 --auto：段間不等 Enter；監控、失敗回復不變；--step＝恢復每段 Enter；最後問「A 是否在 B 上」） | 主機 python3 | ~1–2 min |
| 7 紀錄 | runs/r7_<時間>/report.json：指令、各段時間與 rc、規劃、執行結果、使用者判定 | 主機 | — |
### 16.3 新檔（全部新開，既有檔不改）
- real_robot/r7/run_r7.sh：串 0–7；參數 `"<指令>"`、`--step`、`--from-session <既有拍照 session>`（跳過拍照，給乾跑／重跑用）、`--no-exec`（到第 5 段為止）。
- real_robot/real_r7_task_inputs.py：＝real_r6b_task_inputs，名稱與指令改由參數；題目場景圖節點＝[B, A]（`r_` 前綴同 r6b）。n_obj、場景名數字（nb3）在下游的用途：實作時讀碼確認，有影響再回報。
- experiments/e2e_single_session_20261209/e2e_session_r7.py：＝e2e_session_real.py，只換題目輸入那一行（多一個指令參數）。
- real_robot/real_r7_exec.py：＝real_r6c_exec，加 --auto／--step 與 A、B 名稱參數。
- 這些檔不含 IP（UR_IP 環境變數）→ 可 push real-robot（push 前問你）。
### 16.4 驗證順序
0. 3090 只讀：4 個 runs 檔、主機 python3 可 import 拍照／執行所需套件。
1. 本機讀碼＋單元乾跑：指令解析（合法／不合法句）、real_r7_task_inputs 對 r6b 指令產出與 r6b 版逐欄相同、real_r7_exec 用 r6c 的假物件乾跑（--auto 不等 Enter）。
2. 3090 乾跑（手臂不動）：`run_r7.sh "Put the green cube on the white cube." --from-session r6a1 --no-exec` → 規劃須與 r7_p2_3 相同。
3. P4 實機：同 r6c 場景＋同指令；再換一組 A／B 指令。每次結果你判定。
### 16.5 代價／風險
- --auto：段間不停，若路徑掃到模型外的東西要靠你按急停或 Ctrl-C（監控只看關節偏離與停滯）。要每段確認用 --step。
- 通道：run_r7.sh 自己開關；本機同時開會衝突 → 前檢 8765 已被占用就停。
- 物體擺放變了就必須重拍（--from-session 只給乾跑用）。
### 16.6 P3 第 1 步結果（3090 只讀）與實作（2026-12-15）
- 3090：planned_paths_real_f1214b.json 在、sha d9ff882ddfd13a51＝本機；**缺** gripper_mask_open.png（本機 5b9df1c4…）、board_center_f1214b.json（3d8c8f90…）、runs/calib/current_3090_f1214b.json（4dc4d4be…）→ scp（皆無 IP）。
  runs/r5/r6a1 在（26 檔）；主機 python3 3.10.12、numpy 2.2.6、cv2 5.1.0；**/dev/video4 不存在**（相機未接或編號變了，待查；乾跑不需）；~/.ssh/llava_tunnel 在。
- 讀碼：拍照 v6 開始前會等一次 Enter（安全確認，第 217 行；不改）→ 實拍時使用者共按：拍照開始 1 次、規劃確認 1 次、最後判定 1 次。
  名稱數（n_obj、第三個名稱）：plan_formal_pp_bbox 只用 a、b（ids_pp／named_nodes）；w_clipnames_bbox_real 的 gn 只進 objmap_stub 的 miss 清單；cell 只用於篩選與列印 → 不影響規劃（3090 乾跑再以結果確認）。
- 新檔（sha256 前 16）：
  03b690911664eb17  real_robot/r7/run_r7.sh
  48c8c9aa391c89d4  real_robot/real_r7_task_inputs.py
  6e1cadfba3346df1  real_robot/real_r7_exec.py
  082c99cde7991485  experiments/e2e_single_session_20261209/e2e_session_r7.py
  85633c1e4b263a06  experiments/e2e_single_session_20261209/run_session_r7.sh
  run_r7.sh 另需 LLM_HOST（5090 帳號@主機）環境變數：通道主機不寫進檔案。
- 本機驗證：
  - real_r7_task_inputs：合法句解析對；「A＝B」「小寫開頭無句點」raise。對 r6b 同一指令與 real_r6b_task_inputs 逐欄比：key、a、b、id_a、id_b、name_a、name_b、desc、instruction、views 相同；cell N3→N2、n_obj 3→2、節點少 r_black_bottle。
  - real_r7_exec 乾跑（假手臂／夾爪；scratchpad dry_r7exec.py）：r6b_real_s2 的規劃 --auto 10 段、input 僅最後判定 1 次；--step input 11 次（＝r6c）；r7_p2_3（3090）規劃 --auto 10 段。
    乾跑紀錄留在 real_robot/runs/r7exec/dry_*（非實機）。
  - run_r7.sh：bash -n 通過；第 5 段規劃檢查片段對 r7_p2_3 印出規劃並找到規劃紀錄 json。
### 16.7 3090 乾跑第 1 次失敗（2026-12-15）與修正
- 現象：2_convert 時 real_r6_to_pipeline_v4.py → real_r5_arm_silhouette.py `import generate_labels` ModuleNotFoundError；接著 run_r7.sh 的 report 解析報 ValueError。
- 原因（已驗證）：
  1. 轉換 v4 過去只在本機跑過（r6b_in_r6a1 是本機產物），P0 manifest 只涵蓋感知 worker 與規劃端，沒涵蓋轉換。本機 strace 轉換 v4（對 r6a1，輸出與 r6b_in_r6a1 除 meta 的 argv/built/real_K_json 路徑外逐檔相同）：
     開到的 repo 檔中 real-robot 分支沒有的＝tools/generate_labels.py（在 main 分支 srp-merge-classifier，sha cf65e750…）、urdfs/webots_proto_meshes/UR5e/meshes 33 個 obj（兩分支都沒有；本機 urdfs 是指向 webots_program/urdfs 的 symlink）、runs/calib／board_center 兩檔（已 scp）。
     執行段（real_r7_exec 乾跑）與拍照 v8 import 的 strace：除本次新檔外都與 real-robot 分支相同。
  2. 段名「1_capture_skipped(from=r6a1)」含「=」，report 用 split("=") 拆成 3 段。
- 修正（新檔，不改舊檔）：
  - r7/run_r7_v2.sh（sha a6ab70a80bb049e1）：段名改 1_capture_skipped_from_<名>、解析改 rsplit("=",1)；其餘與 run_r7.sh 相同。
  - r7/p3/pv4_deps.tar（sha 0cafe2b9948e328d，34 檔：generate_labels.py＋33 mesh）＋pv4_deps_sha256.txt＋pv4_deps.txt；3090 以 tar -k（已存在不覆蓋、內容不同就報錯）解到 ~/webots_program_arm，再 sha256sum -c。
- 待驗證：3090 主機 webots_visual_hull 的 pyrender EGL 離屏繪製（轉換 v4 第一次在 3090 跑）。
### 16.8 3090 乾跑第 2 次（r7_20261215_223936）失敗與修正
- 進度：0 前檢、2 轉換（3090 主機 pyrender EGL 可用）、3 通道、4 session 感知都過；規劃 rc=1，console 有 `channel 2: open failed: connect failed: Connection refused`（5090 端 127.0.0.1:8765 沒人聽）。
- 原因（讀碼確認）：5090 的 Qwen 服務是 llava_tunnel 金鑰連入時由 authorized_keys 的 command=~/llava_srv/serve.sh（＝remote/serve_lm_v2.sh）啟動、斷線即關。
  run_r7.sh／v2 的通道用了 `-N`（不開 session）→ serve.sh 不會執行 → 服務沒起來。既有通道指令是 `-T`；舊草稿 SPEC_R7_one_command_draft1 也寫了「等 READY」，正式版 §16 漏掉。
  （3090 本機 ss 看到 8765 在聽只代表本地轉發開了，不代表遠端服務在。）
- 修正：r7/run_r7_v3.sh（sha b8e4f2ecff7624e0）＝v2，通道改 `-T … < /dev/null > runs/r7/<名>/tunnel.log`，等 tunnel.log 出現 lm_server 的 `READY` 行（上限 600 s；ssh 先結束就印 log 停）。其餘同 v2。
### 16.9 3090 乾跑第 3 次（r7_20261215_224312）失敗與修正
- 進度：Qwen READY（tunnel.log：Qwen2.5-14B-Instruct bnb 4bit、RTX 5090）；感知全過；規劃到「範例檢查通過」後 RuntimeError「nb3_scene9002: 實機題目場景圖來源不符」。
- 原因（讀碼）：wrap/w_plan_pp_real.py:31 斷言題目場景圖 build_meta.script＝real_r6b_task_inputs.py；R7 的場景圖由 real_r7_task_inputs.py 寫。我寫 e2e_session_r7 時沒追下游對 script 名稱的斷言。
  全鏈 grep build_meta script 斷言：只有這一處受影響（另 plan_formal_pp_bbox:63 PP_SRC、clipnames_bbox:40 export_inst_masks 與題目輸入無關；e2e_session 檢查 real_r6_to_pipeline_v4 不變）。
  另讀碼確認節點數 2（少 r_black_bottle）不影響：plan_formal_pp_bbox 只用 gsg 的 a、b（SN.ids 檢查 id_a/id_b、ids_pp 的 named_nodes、gt_map 取 gname[a]、gname[b]）。
- 修正（新檔）：
  c88ffb8829845e0d  real_robot/r7/run_r7_v4.sh
  a59891776c9ab114  experiments/e2e_single_session_20261209/e2e_session_r7_v2.py
  53931c08e2436d38  experiments/e2e_single_session_20261209/run_session_r7_v2.sh
  925329eaa8328fab  experiments/e2e_single_session_20261209/wrap/w_plan_pp_r7.py
  w_plan_pp_r7＝w_plan_pp_real 只改斷言字串（只接受 r7）；e2e_session_r7_v2／run_session_r7_v2／run_r7_v4 只換呼叫對象。
### 16.10 P3 第 3 步：3090 乾跑通過（r7_20261215_224748，run_r7_v4.sh --from-session r6a1 --no-exec）
- 段時間：session 結束、5_plan_review 於 101 s（含 Qwen 載入；感知到 13_clipnames 54.25 s）。
- 規劃：pick green_cube → place green_cube on white_cube → done；1 輪；可執行 True、正確 True；goal_pred [1,2]；ids ['obj1','green_cube','white_cube','obj2','obj3','obj4','obj5']；t_total 9.59 s（t_gen 5.63、t_check 3.95）。
  與 r7_p2_3（e2e_session_real＋w_plan_pp_real）相比：final_plan、輪數、可執行、正確、ids 相同（t_total 10.19→9.59）。軌跡逐點比對待拉回後做。
- 未做：手臂未動（--no-exec）。實拍前待解：3090 上 /dev/video4 不存在。
### 16.11 插相機前回 HOME：路線自碰撞檢查（2026-12-15）
- 3090 讀到目前姿勢 [78.09,−108.24,112.24,−92.9,−91.43,176.25]（22:55）；real_safe_home_v4 --dry → 路線 D（直立換構型）：→[78.09,−90,0,−90,0,176.25]→[−44.57,−90,0,−90,0,0]→HOME[−44.57,−98,90,−82,−90,0]；v4 自己的 FK 桌面檢查：最低指尖 0.187 m、最大伸出 0.61 m。v4 不查自碰撞。
- 新檔：real_robot/real_home_selfcheck.py（關節直線每 0.5° 一姿勢，/check_state_validity；模型 planning_realcam_f1214b_nodup：手臂＋2F-140＋D435 保守方塊＋桌面 box，**相機支架未建模**）、r7/home_selfcheck_inner.sh、r7/home_selfcheck_3090_v3.sh（容器內跑 inner）。
  3090 前兩次失敗：v1 缺 moveit launch／xacro 檔（已 scp）且等待迴圈沒偵測 launch 結束；v2 bash -c 引號錯誤。
- 本機測試（同 sha 的 launch／xacro、同路點）runs/home_check/localtest_v4D_20261215.json：段 1/2/3 共 226/354/181 姿勢，碰撞 0/0/0。
- 陽性對照：localtest_posctrl（摺肘自碰撞）段 1 碰撞 22、段 2 180 → 檢查抓得到碰撞。
- **2 cm padding 無效（已驗證）**：padding 確實寫入 planning scene（get_planning_scene 讀回 forearm 0.02），但自碰撞段（22 vs 22、首碰 0.94 vs 0.94）與撞桌段（localtest_padtable：56 vs 56、首碰 0.596 vs 0.596）碰撞數與首碰位置完全相同 → 此設定下 padding 不影響判定（桌面是 URDF 內 table_link，屬 robot 本身；機制待讀 MoveIt 原始碼確認）。故只能說「0 間距不碰」，**餘裕未知**。

## 17. 實機碰撞模型補支架＋夾放規劃改用實機相機（規格，待使用者確認；2026-12-15）
### 17.1 起因（已查證）
- 實機夾放規劃（R6c 已執行、R7）經 run_with_move_group_range.sh → planning_camfix_nodup_validate_lvsf_totg_range_launch.py → **ur5e_2f140_camfix_nodup.urdf.xacro＝模擬 D455 位置與 mesh**，不是實機相機（實機在法蘭前約 6 cm、模擬在法蘭後約 2.4 cm，SPEC_R5 §4）。
- 實機模型 realcam_f1214b（拍照路徑用）：相機位置＝手眼標定 X，機身保守方塊 130×35×35 mm；**支架未建模**。
- 共用 SRDF（ros2_ws ur5e_2f140.srdf，51 條 disable）有 camera_link↔wrist_2_link 不檢查（另有 ↔wrist_3_link、↔robotiq_140_base_link）。相機固定在 wrist_3 上，相對 wrist_2 會隨腕3 角轉動，原則上會碰。
- 使用者 12-15 確認：支架沒有伸出法蘭與相機之間的範圍。
### 17.2 支架包絡（不用量）
- tool0 座標中：相機方塊（含標定 X 旋轉）min (−0.0981,−0.0775,0.0386)、max (0.0322,−0.0422,0.0746)；法蘭盤取半徑 0.0315 m（UR5e 法蘭 Ø63 mm，**規格值，待核**）、z＝0。
- 支架方塊＝兩者的軸對齊外框：size (0.1304, 0.109, 0.0746) m、中心 (−0.0329, −0.023, 0.0373)，固定在 tool0。代價：比實物大 → 安全姿勢可能被判碰撞、規劃可能找不到路（數量見 17.4 重檢）。
### 17.3 新檔（舊檔不動）
1. moveit/ur5e_2f140_realcam_f1214b_bracket.urdf.xacro＝realcam_f1214b_nodup＋camera_bracket_link（上述方塊，fixed 於 tool0）。
2. moveit/ur5e_2f140_realcam_bracket.srdf＝ros2_ws SRDF 複本，改：
   - 加 bracket↔{wrist_3_link、robotiq_140_base_link、camera_link}（相對固定、必定重疊；先在一個姿勢驗證確實重疊才加）。
   - **刪 camera_link↔wrist_2_link**；bracket↔wrist_2_link 也不加 → 都要檢查。若在 HOME 或 12 拍照終點就判碰撞，先報告、不自行加回。
3. moveit/planning_realcam_bracket_launch.py（回 HOME／拍照路徑用）、moveit/planning_realcam_bracket_validate_lvsf_totg_range_launch.py（＝規劃用 launch，只換 xacro＋SRDF）。
### 17.4 驗證與重檢（本機先跑，結束依 PID 關 move_group）
- 陽性對照：(a) 法蘭朝下壓近桌面：相機／支架↔table 要被抓到；(b) 腕3 轉到相機朝前臂：camera/bracket↔wrist_2 或 forearm 要被抓到；(c) 舊模型 realcam_f1214b 同姿勢對照，確認差別來自新加的形狀。
- 重檢既有實機軌跡（只檢查、不重規劃）：
  - 拍照 planned_paths_real_f1214b.json 13 段 348 waypoint（＋段間關節直線每 0.5° 內插）。
  - R6c 已執行的夾放軌跡、R7 乾跑規劃（r7_20261215_224748）的夾放軌跡（含夾著方塊的段：方塊不在 URDF，這版只檢手臂／夾爪／相機／支架）。
  - 回 HOME 路線（v4 D）。
  - 報各段碰撞數與連桿對。有碰撞的：拍照路徑要重規劃；夾放要換規劃 launch 後重跑 R7 乾跑。
### 17.5 之後
- R7 夾放規劃改用新 launch：新 run_with_move_group_range 版本（只換 launch 路徑）→ 新 e2e_session_r7_v3／run_r7_v5（只換呼叫對象）→ 3090 乾跑。
- 回 HOME：MoveIt（新模型）規劃目前→HOME＋逐點複核 → 3090 主機用 servo 執行（等 Enter）。
### 17.6 結果（2026-12-15，本機，結束都依 PID 關 move_group；輸出 real_robot/runs/collcheck_r7_17/）
- 新檔（sha256 前 16）：moveit/ur5e_2f140_realcam_f1214b_bracket.urdf.xacro 8c9bdcbe32c63ed7、ur5e_2f140_realcam_bracket.srdf（v1，未採用）、**ur5e_2f140_realcam_bracket_v2.srdf 67a0f7f43b25d5d5**、planning_realcam_bracket_v2_launch.py 5557cc3a35e84327、planning_realcam_bracket_v2_validate_lvsf_totg_range_launch.py d3b651b360d4917d（v1 兩個 launch 指向 v1 SRDF，未採用）；real_robot/real_traj_collcheck.py e96664fb1e53f85d、r7/collcheck_inner.sh 5ae6a80c56a6e543。
- 偏離規格（已實測、理由）：v1 SRDF 在 HOME 就判碰撞，連桿對＝bracket↔夾爪指節／手指（包絡方塊與 2F-140 指節空間重疊）；實物支架與夾爪是同一組裝 → v2 SRDF 再加 bracket↔夾爪 10 個活動連桿免碰撞（只影響這兩者之間；手指／支架對手臂、桌面照常檢查）。
- 陽性對照（ctrl_*.json、ctrl2_*.json，舊＝realcam_f1214b_nodup、新＝bracket_v2）：
  - HOME：舊 0、新 0。ctrl_a 壓向桌面：舊 56、新 56，新多 table↔camera_bracket_link。
  - ctrl_e 腕1 摺向前臂：腕3＝90 舊 107／新 107（新多 forearm↔bracket）；腕3＝180 舊 116 首碰 146／新 145 首碰 140；腕3＝270 舊 56／新 56（無相機對）。
  - ctrl_f 肘 160 腕2 −90→0：腕3＝0 舊 78／新 89（新多 upper_arm↔bracket）；90 舊 132／新 135；180 舊 119／新 151；270 舊 116／新 116。
  - camera↔wrist_2（v2 已改為檢查）：所有對照都沒出現。
- 既有軌跡重檢（bracket_v2；all_planning_realcam_bracket_v2.json；關節直線每 0.5°）：
  - 拍照 13 段：11 段 0；**4→7 碰撞 13（首碰 i=68，[−150.48,−126.91,143.61,−63.18,−43.7,−142.38]）、7→6 碰撞 10（i=0＝視角 7 本身）**，皆 upper_arm_link↔camera_bracket_link。這兩段在實機 r6a1 等拍照實際走過、未撞（包絡比實物大）→ 實物間距未知，待驗證。
  - R6c 夾放（r6b_real_s2 規劃＝r6c 實際執行者，n_wp／時間／終點相符）7 段、R7 乾跑規劃（r7_p2_3）7 段：全 0。
  - 回 HOME v4 路線 D 759 姿勢：0。
- 限制：0 間距判定（padding 無效，§16.11）；夾爪指節在預設開度；夾著的方塊不在模型。
- 回 HOME 實機（12-15 23:21）：real_safe_home_v4 路線 D，起點 [78.09,−108.24,112.24,−92.9,−91.44,176.25]（與檢查時差 0.01°），段 1/2/3 到位 15.44／21.06／13.34 s、終點差 0.0022／0.0022／0.0013° → 已到 HOME。
### 17.7 夾放規劃改用新模型（2026-12-15）
- 讀碼確認（安全由 move_group 決定）：夾取每段可執行軌跡都經 move_group——rrt＝/plan_kinematic_path（launch 有 ValidateSolution）、下探與抬起＝/compute_cartesian_path avoid_collisions=True（moveit_faithful_server_v4_box_down.py:276–278）；夾起時 attach 的 touch_links＝夾爪連桿（不含相機、支架）；ACM 額外只放 目標↔桌面／支撐物。
  exec/grasp_g17f.py 另自載 camfix_nodup xacro（模擬相機）算候選深度 s_max（HAND 含 camera_link）→ 只影響挑哪些候選；用舊相機算出的候選若讓實機相機／支架碰物體，move_group 會退回（候選變少），不會漏檢。grasp_gen.moveit_info 只記 provenance 字串。
- 新檔：
  8c9bdcbe32c63ed7  moveit/ur5e_2f140_realcam_f1214b_bracket.urdf.xacro
  67a0f7f43b25d5d5  moveit/ur5e_2f140_realcam_bracket_v2.srdf
  5557cc3a35e84327  moveit/planning_realcam_bracket_v2_launch.py
  d3b651b360d4917d  moveit/planning_realcam_bracket_v2_validate_lvsf_totg_range_launch.py
  ae812ed7d1bb7204  experiments/task_design_20261115/run_with_move_group_range_bracket.sh
  eacd3c000bef7492  experiments/e2e_single_session_20261209/e2e_session_r7_v3.py
  d65e5e8f48c13e36  experiments/e2e_single_session_20261209/run_session_r7_v3.sh
  b6d4fd792d6834eb  real_robot/r7/run_r7_v5.sh
  run_with_move_group_range_bracket.sh＝原檔只換 launch；e2e_session_r7_v3／run_session_r7_v3／run_r7_v5 只換呼叫對象。
- 本機 smoke test：run_with_move_group_range_bracket.sh 起 move_group、range 0.2、LVSF／TOTG 斷言通過；robot_description 與 SRDF 都含 camera_bracket_link；結束 move_group 已關。
- 相機：回 HOME 後插回，3090 /dev/video0–5 皆為 RealSense（23:23）。
- 3090 乾跑（新模型）r7_20261215_232617（run_r7_v5 --from-session r6a1 --no-exec）：規劃 pick green_cube → place on white_cube → done；1 輪；可執行 True、正確 True；ids 同前；t_total 8.56 s（t_gen 4.59、t_check 3.95）；102 s 到 5_plan_review。move_group 實際載入 bracket_v2 launch 待讀 14_plan_move_group.log 確認。
### 17.8 規劃 move_group 模型改成「就緒即斷言」（2026-12-15）
- 3090 乾跑 r7_20261215_232617 的 14_plan_move_group.log 搜不到 launch 名與 camera_bracket_link（0 次）；本機 log 同樣 0 次 → move_group log 本來就不記模型內容，0 次不是反證，也無法事後查證（容器 --rm，~/.ros 不保留）。間接證據只有 sha 已核的呼叫鏈（e2e_session_r7_v3→run_with_move_group_range_bracket.sh→launch→xacro／SRDF）。
- 新檔：run_with_move_group_range_bracket_v2.sh（就緒後 ros2 param get robot_description／SRDF：camera_bracket_link URDF ≥2、SRDF＝13、camera↔wrist_2 免碰撞＝0，不符停）；e2e_session_r7_v4／run_session_r7_v4／run_r7_v6 只換呼叫對象（session 另把「模型檢查：」行記進 timeline）。
  80016e0652f844d8  experiments/task_design_20261115/run_with_move_group_range_bracket_v2.sh
  df19034f96d50e3f  experiments/e2e_single_session_20261209/e2e_session_r7_v4.py
  32eb446ecc7c96e1  experiments/e2e_single_session_20261209/run_session_r7_v4.sh
  d5bc7a1f368e7a39  real_robot/r7/run_r7_v6.sh
- 本機：bracket_v2 → 「URDF 3 次、SRDF 13、camera↔wrist_2 0」通過；反向（同 wrapper 改指 camfix launch，scratchpad）→ 0／0／1 → [FAIL] 停、未執行指令。
- 3090 乾跑 r7_20261215_233117（run_r7_v6 --from-session r6a1 --no-exec）：14_plan.log「模型檢查：robot_description 含 camera_bracket_link 3 次、SRDF 13 次、SRDF camera↔wrist_2 免碰撞 0 條」（+9.32 s）；規劃同前（1 輪、可執行、正確，t_total 9.91 s）。/dev/video4 有 YUYV 1280x720 30 fps。→ P3 完成，可進 P4。
