# 交接:手臂運動學 / Webots / ROS2 / 視角拍攝 ——（給「遮罩+影像 → LLM 物體語意標籤」新題目用）

**產生**:2026-10-11,由既有程式碼與 `PIPELINE.md` 整理。
**來源**:下列每一節都標了實際檔案路徑;標【讀碼確認】= 我直接讀該檔驗證過;
標【PIPELINE.md】= 轉引專案既有文件,**未重新驗證**。
**用途**:新題目 =「依節點(3D 實例)的遮罩與影像,讓 LLM 給物體影像語意標籤,
再從使用者指令對應到要操作的物體」。**與關係預測無關**,下游接 ROS2+Webots 做 IK 與可達驗證。

---

## ★ 平行工作規則(本 worktree 專用,2026-10-11 建立)

本題目在獨立 worktree 進行,與 srp 合併分類器主線(另一個對話)同時開發:

| 項目 | 值 |
|---|---|
| 本 worktree | `/home/cho/webots_program_arm`,分支 `arm-ros2-capture`(自 `d309d42` 分出) |
| 主線 worktree | `/home/cho/webots_program`,分支 `srp-merge-classifier`(**不要在那邊改檔/commit**) |
| `data/` | symlink → `/home/cho/webots_program/data`(**兩邊共用同一份實體資料**) |

1. **既有 `data/` 一律唯讀**:`captures*`、`labels/`、既有 `data/eval/*` root 只讀不寫;**禁止對既有 root 下 `FORCE=1`**。
2. **新輸出一律寫新 root**,前綴 `llm_label_`(例 `data/eval/llm_label_<方法>/`);寫之前先確認該 root 不存在。
3. **GPU / Webots 一次一邊**:開 Webots 或跑重 GPU 前先確認主線沒在用(`ps` + `nvidia-smi`;不可用 `pgrep -f`)。
4. commit 只 `git add` 自己的檔,不用 `-A` / `commit -a`。

---

## 0. 三個 Python 直譯器(最常踩的坑)

| 用途 | 直譯器 | 為什麼 |
|---|---|---|
| Webots controller | `/usr/bin/python3`(3.8.10) | Webots 綁定只在這個版本可用 |
| ROS2 Jazzy 節點 / bridge 子行程 | `/usr/bin/python3.12` | 【讀碼確認】`ros2_bridge_utils.py:14` `BRIDGE_PYTHON = "/usr/bin/python3.12"` |
| 後處理 / 模型(CLIP、torchhull、trimesh) | `/home/cho/.pyenv/versions/webots_visual_hull/bin/python3`(3.10) | shebang 已寫死 |

**Webots 的 3.8 載不了 ROS2 Jazzy** → 所以手臂規劃一律走「Webots controller(3.8)
→ subprocess(3.12)→ ROS2 topic → MoveIt」三層,不是直接 import rclpy。

---

## 1. 座標與幾何常數

| 項目 | 值 | 出處 |
|---|---|---|
| 機器人底座(world frame) | `[-0.4, 0.0, 0.0]` m | `candidate_viewpoint_config.py:12` `ROBOT_BASE_M`【讀碼確認】 |
| 物體中心(world frame) | `[x_offset, 0.0, 0.0]`,**x_offset = 0.35 m** | 【PIPELINE.md】 |
| 桌面 z | `0.0` m(`TABLE_Z_M`) | `candidate_viewpoint_config.py:21`【讀碼確認】 |
| 拍攝半徑 | `0.65` m(`HEMISPHERE_RADII_M = [0.65]`) | `:60`【讀碼確認】 |
| 仰角 | `[20, 30, 45, 60, 75, 90]`° | `:61` `ELEVATION_ANGLES_DEG`【讀碼確認】 |
| 方位角步數 | 24(每 15°)+ `EXTRA_VIEWPOINTS_DEG` 低仰角加密 | `:62,63`【讀碼確認】 |
| 選取視角數 | 12(`NUM_OUTPUT_POSES`) | `:84`【讀碼確認】 |
| 相機水平 FOV | `HFOV_RAD = 1.4746` | `srp/io/camera.py:17`【讀碼確認】 |
| 工作空間偏移 | `ws_offset = 0.30` m;`sphere_r = cam_r − ws_offset = 0.35` m | 【PIPELINE.md】 |

---

## 2. 手臂運動學:兩套,用途不同

### 2-1 `controllers/ur5e_controller/my_ur_kinematics/`(純運動學函式庫)

| 檔 | 內容 |
|---|---|
| `ur_config.py` | UR5e 的 DH 參數。**⚠ 單位是 mm**:`a = [0, -425, -392.25, 0, 0, 0]`、`d = [89.459, 0, 0, 109.15, 94.65, 82.3]`、`alpha = [pi/2, 0, 0, pi/2, -pi/2, 0]`【讀碼確認】 |
| `Foward_Kinematics.py` | `FK(theta)` → 4×4 齊次矩陣 |
| `Inverse_Kinematics.py` | `IK(T)` → **解析解,8 組**(`generate_candidate_viewpoints.py:41` 的註解寫 "analytical closed-form, 8 solutions")【讀碼確認】 |
| `select_ik_solution.py` | 從 8 組挑一組 |
| `Commonly_uesd_function.py`、`control_abs_angles_in_pi.py`、`test_kinematics.py` | 輔助與測試 |

### 2-2 `controllers/ycb_supervisor_capture/generate_candidate_viewpoints.py`(視角生成用的完整 FK 鏈)

A-1 真正在用的那一套。**它不只是手臂 FK,還把 Webots 的 tool slot 與相機 mount 串進去。**
關鍵函式(全部【讀碼確認】,行號為該檔):

| 函式 | 行 | 做什麼 |
|---|---|---|
| `load_wbt_mounts()` | 124 | **從 `.wbt` 檔文字解析** `DEF UR5E_CAMERA` 的 `translation`/`rotation` —— 相機 mount 的**真正來源** |
| `_dh_matrix(a, alpha, d, theta)` | 215 | 單一 DH 變換 |
| `fk_joint_frames(joints_rad)` | 227 | 各關節 frame |
| `fk_camera_transform_world(joints_rad)` | 240 | 相機在 world 的 4×4 |
| `fk_camera_world(joints_rad)` | 245 | 相機光心世界座標 |
| `webots_tool_slot_transform_world(joints_rad)` | 250 | Webots tool slot(`WEBOTS_TOOL_SLOT_TRANSLATION_M = [0, 0.1, 0]`)的世界變換 |
| `webots_camera_transform_world(joints_rad)` | 279 | 走 Webots 鏈的相機世界變換 |
| `is_collision_free(joints_rad)` | 324 | **capsule 自碰撞 + 桌面淨空**(`LINK_RADII_MM`、`LINK_CLEARANCE_M = 0.06`)。⚠ **看不到夾爪與相機** |
| `look_at_rotation(eye, target)` | 370 | 朝向矩陣 |
| `camera_target_angle_deg` / `camera_ray_miss_distance_m` / `camera_roll_error_deg` / `camera_axis_errors_deg` | 384 / 395 / 419 / 438 | 瞄準誤差指標 |
| `find_best_ik(T_mm)` | 479 | 解析 IK + 關節極限過濾(**輸入是 mm**) |
| `find_best_webots_ik(...)` | — | 數值 IK(`scipy.optimize.least_squares`,多種子) |

**⚠ 相機 mount 散在 5 個地方,改一個不夠**(【PIPELINE.md】,A-1 那節有紅字):
1. A-1 來源 world(`config.WORLD_FILE` = `worlds/ycb_supervisor_four_view_capture_multi.wbt`)
2. A-2 驗證 world `worlds/ycb_viewpoint_validator_multi.wbt`
3. 拍攝 world(armmove / multicam,multicam 是另一個 frame,要換算)
4. MoveIt `ros2_ws/src/ur5e_2f140_planning/urdf/ur5e_2f140.urdf.xacro` 的 `camera_mount`(tool0 frame)
5. `candidate_viewpoint_config.py` 的 `T_FLANGE_TO_D455_M`(**只是 fallback**)

---

## 3. ROS2 + MoveIt:三層結構與介面

```
Webots controller (python3.8)
   └─ ros2_bridge_utils.py            ← 啟動/餵食/收結果,不依賴 Webots 模組
        └─ subprocess: /usr/bin/python3.12 ros2_bridge_subprocess.py
             ├─ publish  std_msgs/String → /ur5e/plan_request
             └─ subscribe std_msgs/String ← /ur5e/plan_result
                  └─ ROS2 節點 planning_bridge.py(ur5e_2f140_planning 套件)
                       ├─ moveit_msgs/srv/ApplyPlanningScene   (放碰撞物)
                       └─ moveit_msgs/srv/GetMotionPlan        (規劃)
```

### 3-1 Webots 端 API — `controllers/ycb_supervisor_ros2_test/ros2_bridge_utils.py`【讀碼確認】

| 函式 | 行 | 說明 |
|---|---|---|
| `launch_ros2_bridge()` | 20 | 啟動子行程,回 `(proc, line_queue)`;背景執行緒讀 stdout 避免阻塞。找不到 python3.12 回 `(None, None)` |
| `wait_for_bridge_ready(supervisor, timestep, proc, line_queue, timeout_sec)` | 50 | 等 move_group 上線;**等待期間持續 `supervisor.step()`**,否則 sim 時間凍結 |
| `request_plan(proc, line_queue, current_joints, target_joints, collision_objects, timeout=60.0, supervisor=None, timestep=0)` | 81 | 送一次規劃請求,回 dict 或 `None` |
| `stop_ros2_bridge(proc)` | 124 | 關 stdin → `wait(3s)` → 不成就 `terminate()` |

### 3-2 子行程 JSON 協定 — `ros2_bridge_subprocess.py` 檔首【讀碼確認】

```
stdin :{"current_joints": [6 floats], "target_joints": [6 floats], "collision_objects": [...]}
stdout:{"success": bool, "error": str, "waypoints": [[6 floats], ...]}
```

- 關節順序固定:`shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3`
- `PLAN_TIMEOUT_SEC = 50.0`,比 `planning_bridge` 的 `allowed_planning_time`(45s)長,避免 client 先砍
- 失敗碼 **99999 = MoveIt FAILURE = 目標自撞**(【PIPELINE.md】A-1 那節)

### 3-3 ROS2 套件 — `ros2_ws/src/ur5e_2f140_planning/`【讀碼確認(檔案清單)】

| 路徑 | 內容 |
|---|---|
| `ur5e_2f140_planning/planning_bridge.py` | 唯一節點。`class PlanningBridge(Node)`:`/ur5e/plan_request` 訂閱 → `_apply_scene()` → `_plan()` → 發 `/ur5e/plan_result` |
| `launch/planning_bridge_launch.py` | 啟動入口(A-0 / A-4 要手動開;A-2 的 controller 會自己開) |
| `launch/view_robot.launch.py` | 只看模型 |
| `urdf/ur5e_2f140.urdf.xacro` | 手臂 + 夾爪 + **camera_link**(D455 簡化 mesh,fixed 接 `tool0`)+ **table_link**(box) |
| `config/ur5e_2f140.srdf` | 免碰撞對:`base↔table`、`camera↔{wrist_3, wrist_2, robotiq_140_base}` |
| `config/{joint_limits,kinematics,moveit_controllers,ompl_planning}.yaml` | MoveIt 設定 |
| `meshes/IntelRealsenseD455_collision.stl` | D455 凸包精簡(1258 面,**公尺**) |

**改 URDF/SRDF 後必須**:`colcon build --packages-select ur5e_2f140_planning` + **重啟 bridge**,否則不生效。

### 3-4 兩套碰撞模型(【PIPELINE.md】A-2)

| | MoveIt(規劃) | Webots(實際,最終裁判) |
|---|---|---|
| 內容 | 手臂 + 夾爪 + 相機 + 桌面 | 手臂 + 相機 + 夾爪 + 地板 |
| 幾何 | 全 mesh(相機=凸包;桌面/指墊=box) | primitive(圓柱/膠囊/box) |

**路徑可行 = MoveIt 判;實際碰撞 = Webots `getContactPoints` 判。**

⚠ 兩個踩過的坑(【PIPELINE.md】):URDF 的 `rpy` 是 fixed-axis(`sxyz`)不是 intrinsic;
D455 原 STL 單位是 **mm**(要 scale 或存成 m)。

---

## 4. 視角拍攝流程(A-0 ~ A-6)

所有指令與輸入輸出路徑見 **`PIPELINE.md`**(646 行,是這塊的權威文件)。這裡只給索引:

| 步驟 | 腳本 / world | 需 Webots | 需 Planning Bridge | 產出 |
|---|---|:--:|:--:|---|
| A-0 | `controllers/ycb_viewpoint_validator/scan_x_offset.py` | — | ✓ | `data/viewpoints/x_offset_scan_*.json` |
| A-1 | `controllers/ycb_supervisor_capture/generate_candidate_viewpoints_multi.py` | — | 僅 `--moveit-ik` 時 | `candidate_viewpoints_multi_x+035.json` |
| A-2 | `worlds/ycb_viewpoint_validator_multi.wbt` | ✓ | controller 自己開 | `validated_viewpoints_multi_*.json` |
| A-3 | `select_validated_viewpoints.py` / `select_counts.py` | — | — | `selected_viewpoints_multi_n{N}_x+035.json` |
| A-4 | `plan_viewpoint_paths.py` | — | ✓ | `planned_paths_multi_*.json` |
| A-5 | `worlds/ycb_path_executor_multi.wbt` | ✓ | — | `data/captures/a5_multi/<時間戳>/` |
| A-6 | `worlds/ycb_movingcam_capture.wbt` | ✓ | — | `data/captures_multicam/...`(★ 建資料集走這條) |

**建資料集的路線是 A-1 → A-2 → A-3 → A-6**(A-4/A-5 只在真的要手臂移動拍攝時用)。
【PIPELINE.md】記錄 A-6 與手臂版的等價驗證:朝向差 0.11°、影像 MAD ≈ 3。

### 4-1 視角命名與拍攝輸出格式【讀碼確認(讀實際檔案)】

檔名 `view_el{仰角}_az{方位角}`,天頂為 `view_el90`。一個場景目錄長這樣:

```
data/captures_fast/multi_<組>/<場景>/
  view_el30_az135.png            RGB
  view_el30_az135_depth.npy      深度(raw)        ← ⚠ srp 主線禁用深度
  view_el30_az135_depth.png      深度(視覺化)
  view_el30_az135_pose.json      位姿
  scene_manifest.json            場景物體清單
```

`*_pose.json` 的 schema(實際讀出來的):

```json
{ "capture_name": "view_el90",
  "camera": { "position_m": {"x":…, "y":…, "z":…},
              "rotation_rpy_rad": {"roll":…, "pitch":…, "yaw":…},
              "rotation_rpy_deg": {…} },
  "joint_deg": [6 個關節角],
  "files": { "rgb": "view_el90.png", "depth_visualization": …, "depth_raw_npy": … } }
```

→ **`joint_deg` 直接就是手臂關節角**,所以任何一張影像都能回推當時的手臂姿態,
也能直接餵 `request_plan` 當 `target_joints`。

### 4-2 相機內外參 — `srp/io/camera.py`【讀碼確認】

| 函式 | 行 | 說明 |
|---|---|---|
| `rpy_to_R(roll, pitch, yaw)` | 21 | RPY → 旋轉矩陣 |
| `load_pose(pose_path)` | 32 | 讀上面那個 json → `(C, R_body)` |
| `intrinsics(W, H, hfov_rad=HFOV_RAD)` | 43 | → K |
| `pose_to_w2c(C, R_body)` | 49 | → `(R_w2c, t)` |
| `BODY_TO_OPENCV` | 18 | `[[0,-1,0],[0,0,-1],[1,0,0]]`,Webots body frame → OpenCV 相機 frame |

---

## 5. ★ 新題目要的接口:3D 節點 → 遮罩 → 影像 → LLM

### 5-1 「節點」在哪、它的遮罩在哪

一個場景的實例結果:`data/eval/<instances_root>/<場景>/instances.json` + `instances.npz`。
以 `srp_hull_semcluster_reNNfpSd_am1_stkb/stkb3_scene0001` 為例【讀碼確認(實際載入)】:

`instances.json`
```json
{ "scene": "stkb3_scene0001", "voxel": 0.005, "n_instances": 9,
  "meta": { …build provenance:hull_root / sam_root / captures_root / n_views / nest_thr … },
  "mask_clusters": { "view_el30_az135": {"mask_004.png": 4, "mask_005.png": 4, …}, … },
  "instances": [ { "instance": 1, "n_vox": 552,
                   "masks": { "view_el30_az135": ["mask_008.png"],
                              "view_el45_az135": ["mask_005.png"], … } }, … ] }
```

**`instances[i]["masks"]` 就是你要的東西**:第 i 個 3D 節點,在 12 個視角各對應哪幾個 SAM 遮罩檔。
`mask_clusters` 是反向表(遮罩 → 語意群編號)。

`instances.npz`:`labels`(140×140×70 int32,體素的實例編號)、`grid_min`、`voxel_size`、`build_meta`。

### 5-2 遮罩與影像的實體檔

```
data/eval/mobilesamv2_fast/<場景>/<view_el..._az...>/
  masks/mask_000.png …          二值遮罩(>127 為前景),數量依場景(範例 13 張)
  meta.txt                      每張遮罩的 area 與 bbox,例:mask_001  area=26637  bbox=(1181,291,99,404)
  overlay.png                   疊圖
  clip_mean_feats.npy           N×512,與 sorted(masks/*.png) **全部遮罩**對齊(無效=nan)
  clip_donut_feats.npy          甜甜圈裁切版
  siglip_b16_feats.npy / siglip_b32_feats.npy
```
原圖在 `data/captures_fast/multi_<組>/<場景>/<view>.png`。
另一套遮罩根目錄:`data/eval/sam_only_fast/`(原版 SAM)。

**`meta.txt` 的 bbox 可以直接拿來裁切餵 VLM** —— 不必自己重算。

### 5-3 背景與手臂的排除規則(直接影響你要標的候選)

`srp/io/masks.py`【讀碼確認】:

| 函式 | 行 | 規則 |
|---|---|---|
| `kept_object_masks(view_dir, max_frac=0.5, border_frac=0.2)` | 23 | 面積 > 50% 畫面 = 地板,排除;碰邊界(`BORDER=2` px)且 > 20% 畫面 = 背景洩漏,排除 |
| `mask_feats(view_dir, feat_file="clip_mean_feats.npy")` | 46 | 回 `{遮罩檔名: 特徵}`,**用檔名查**,與過濾解耦;數量不符直接 raise |

⚠ **`kept_object_masks` 只排地板與背景,不排手臂和夾爪** —— 手臂/夾爪的遮罩會留在候選裡。
現行管線是到投票階段才用 `data/eval/srp_arm_masks/`(FK 算的手臂剪影,**含夾爪**)擋掉。
手臂剪影產生器:`srp/stage1_hull/arm_silhouette.py`。你的 LLM 標籤流程**必須自己處理這件事**,
否則會得到「機械手臂」「夾爪」這種標籤。

### 5-4 可以直接照抄的裁切 → 特徵流程

`srp/stage2_instances/precompute_clip_mean.py`【讀碼確認】的形狀:

```python
mpaths = sorted((vd / "masks").glob("mask_*.png"))        # 全部遮罩,不先濾
ms   = [(cv2.imread(str(p), 0) > 127) for p in mpaths]
rgb  = cv2.cvtColor(cv2.imread(str(img)), cv2.COLOR_BGR2RGB)
feats = MC.clip_feats(rgb, ms, "mean")                    # mask_clip_cluster.clip_feats
np.save(vd / "clip_mean_feats.npy", np.stack(...))
```

把 `clip_feats` 換成「裁 bbox → 丟 VLM → 收文字標籤」就是你要的流程,
其他(視角清單、遮罩對齊、存檔命名)都可以沿用。
視角清單一律用 `srp/io/viewpoints.py` 的 `selected_view_names(N)`(A-3 的挑選結果,**不要自寫 FPS**)。

### 5-5 3D → 2D 投影(若要從體素反投影而不是用遮罩對應表)

`srp/stage2_instances/eval_reproj2d.py`【讀碼確認】:
`reproject(centers, K, R_w2c, t, H, W, dilate=2)`(第 73 行)—— 體素中心 → 像素。
搭配 `cam.pose_to_w2c(C, R_body)`(第 121 行的用法)。

---

## 6. ⚠ 與新題目直接相關的前車之鑑

| 事項 | 狀態 | 對新題目的意義 |
|---|---|---|
| **VLM 抽關係** | **已結案不可用**:LLaVA 做 `on` 關係最佳 F1 **40.4%**,InstructBLIP **33.1%**,全變因換過 | 那是「從影像抽關係」。你要做的是「給遮罩區域一個物體標籤」,**是不同的任務**,不受此結論擋 —— 但新對話一開始就要把這條界線講明,否則很容易繞回去 |
| **細長物 CLIP 過切** | scissors / spoon / 螺絲起子在 CLIP 語意分群會被切成約 2 塊 | 同一個物體可能對應**多個**遮罩群 → LLM 會對同一物體拿到兩個區域 |
| **GLOBAL_EXCLUDE(GEX)** | `match_eval_v2.py:66` `GEX = {"skillet_lid", "windex_bottle", "colored_wood_blocks", "dice"}`【讀碼確認】 | 這四類是現行方法不處理的;若新流程要涵蓋它們,等於擴大範圍,評估分母要重新定義 |
| **手臂/夾爪遮罩** | 見 5-3 | 必須排除,否則會被標成物體 |
| **深度** | srp 主線**禁用**(只能用遮罩 + 位姿) | ⚠ 這是 srp 的規矩。你的新題目若要用 `*_depth.npy` 做 IK/抓取,**是另一個題目的另一套規矩**,不要混談 |

---

## 7. 啟動指令速查

```bash
# ROS2 Planning Bridge(A-0 / A-4 需要;A-2 的 controller 會自己開)
source /opt/ros/jazzy/setup.bash
source ~/webots_program/ros2_ws/install/setup.bash
ros2 launch ur5e_2f140_planning planning_bridge_launch.py

# 改了 URDF / SRDF 之後
cd ~/webots_program/ros2_ws
colcon build --packages-select ur5e_2f140_planning
# → 重啟 bridge

# A-2 驗證(env 優先於 .wbt 的 controllerArgs)
VALIDATOR_ARGS="--multi --x-offset 0.35" webots worlds/ycb_viewpoint_validator_multi.wbt

# A-6 拍攝(建資料集)
MULTICAM_SCENE=n3_scene0001 webots --batch --minimize worlds/ycb_movingcam_capture.wbt
MULTICAM_GROUP=n3           webots --batch --minimize worlds/ycb_movingcam_capture.wbt
```

---

## 8. 這份文件**沒有**涵蓋的

- 抓取姿態生成(grasp pose)—— 專案目前**沒有**這塊,`ros2_robotiq_gripper` 只有夾爪驅動。
- 從「LLM 給的物體標籤」到「手臂目標位姿」的轉換 —— 也沒有現成的。
  現有的只有「相機視角 → joint_deg」(A-1/A-2 那條),**不是**「物體 → 抓取點」。
- 任何 LLM / VLM 的推論程式 —— `srp/stage4_probe/` 裡的 VLM 實驗是關係預測那條,已結案。
