# MaskClustering 程式碼逐步走讀，以及對照本專案資料（2026-11-25）

- **程式碼**：`/tmp/rs_code/PKU-EPIC_MaskClustering`，commit `eb2d41c`（GitHub: PKU-EPIC/MaskClustering）。由本 session 逐支閱讀，下面引用的行號都是該 commit 的行號。
- **讀過的檔案**：`main.py`、`utils/config.py`、`configs/scannet.json`、`configs/demo.json`、`utils/mask_backprojection.py`、`utils/geometry.py`、`graph/construction.py`、`graph/node.py`、`graph/iterative_clustering.py`、`utils/post_process.py`，以及 `dataset/scannet.py` 的介面（只 grep 函式與回傳）。
- **沒讀的檔案**：`mask_predict.py`（CropFormer 推論）、`semantics/*`（CLIP，實例決定後才用）、`evaluation/*`。
- **論文對照**：見 `RESEARCH_clip_feature_3d_grouping_20261125.md` 第 7 節，那是研究助理整理的。
- **標記方式**：本檔的「對照本專案」欄，區分三種來源——〔程式碼事實〕、〔本專案資料事實（實測）〕、〔待驗證假設〕。

## 0. 整體流程（`main.py` L9–21）

```
scene_points = dataset.get_scene_points()          # 場景重建網格的頂點
frame_list   = dataset.get_frame_list(step=10)      # 每 10 幀取 1 幀
nodes, observer_num_thresholds, mask_point_clouds, point_frame_matrix = mask_graph_construction(...)
object_list  = iterative_clustering(nodes, observer_num_thresholds, 0.9)
post_process(...)                                   # DBSCAN 拆開、過濾點、合併重疊
```

- 整個流程是 `torch.no_grad()`，**沒有任何訓練**。
- 參數來自 `configs/scannet.json`：`mask_visible_threshold 0.3`、`undersegment_filter_threshold 0.3`、`view_consensus_threshold 0.9`、`contained_threshold 0.8`、`point_filter_threshold 0.5`、`step 10`。
- 寫死在程式碼裡的常數：`mask_backprojection.py` L8–12 的 `COVERAGE_THRESHOLD 0.3`、`DISTANCE_THRESHOLD 0.03`、`FEW_POINTS_THRESHOLD 25`、`DEPTH_TRUNC 20`。
- 論文寫 τ_filter = 0.2，但這裡的設定檔是 0.3。

## 1. 每一幀：遮罩 → 場景點（`utils/mask_backprojection.py` L47–126）

| 步驟 | 程式碼做什麼 | 輸入 | 對照本專案 |
|---|---|---|---|
| 1a | `get_segmentation(frame_id)`：**每個像素只有一個遮罩 id** 的標籤圖（CropFormer，不重疊），0 = 沒有遮罩 | 2D 分割 | 〔本專案資料事實〕SAM 遮罩會重疊；做完甜甜圈後，被遮罩覆蓋的像素中仍有 0.36%–1.08% 被 2 張以上覆蓋（全量 4898 場）。可以用「第一張遮罩」轉成不重疊的標籤圖，`srp_voxel_clipidx_am1` 的 `e_first` 就是這個 |
| 1b | `backproject(depth)`：**用深度圖**把每個像素反投影成 3D 點（L15–22, L60） | **深度** | 〔程式碼事實〕這一步一定要深度。〔本專案〕沒有深度，替代做法是 z-buffer：每個像素取 hull 上最前面的表面 voxel，`clipidx` 已經存好。差別：反投影的點落在真的表面上；z-buffer 取到的可能是擋在前面的鬼影 |
| 1c | 遮罩內少於 25 點就跳過（L77）；用 3 cm 做 voxel 降取樣（L81）；`denoise`：DBSCAN eps 0.04，丟掉小於 20% 的群，再做統計離群值去除（`geometry.py` L9–24） | 點 | 〔本專案資料事實〕stkb3_scene0001 有 113 個（視角, 遮罩），每張遮罩對到的表面 voxel 數 min 9 / 中位 124 / max 436，少於 25 的有 4 張。我們的 voxel 本身就是 5 mm 格子，3 cm 降取樣的意義不同；25 點門檻是依它的 3 cm 點密度定的 |
| 1d | 用遮罩點的 bbox 裁切場景點（L36–44），再做 **ball query：半徑 3 cm、K = 20**，把遮罩點對應到場景點（L25–27, L104）。coverage = 至少找到一個鄰點的遮罩點比例，**小於 0.3 就丟掉這張遮罩**（L118–121） | 場景點、遮罩點 | 〔本專案〕z-buffer 直接得到 voxel id，不需要 ball query；coverage 也一定是 1，所以這條過濾在我們的資料上沒有作用 |
| 1e | `mask_info[mask] = 這張遮罩對到的場景點 id 集合`；`frame_point_ids` = 這一幀所有遮罩點的聯集（L123–124） | — | 〔本專案〕對應 `clipidx` 中同一（視角, 遮罩）的所有 `e_p` |

## 2. 點 × 幀 矩陣與 boundary point（`graph/construction.py` L22–61）

- `point_in_mask_matrix[點, 幀] = 遮罩 id`；`point_frame_matrix[點, 幀] = True` 表示該幀裡這個點**被某張遮罩覆蓋**（L49, L55）。注意：這裡的「可見」是「有遮罩覆蓋」，不是深度上可見。
- **boundary point**：同一幀裡被 **2 張以上遮罩**對到的點（L53），在該幀設為 0（L58），**並且加入全域集合 `boundary_points`**（L59）。之後每張遮罩算一致率時，都會先扣掉全域的 boundary points（L102）。
  - 〔程式碼事實〕只要在任何一幀當過 boundary point，就在**所有幀**都被排除。
  - 〔本專案資料事實（實測）〕stkb3_scene0001 共 3392 個表面 voxel，其中 **1132 個（33%）** 在某個視角被 2 張以上遮罩對到；這裡是用全部遮罩算的，不只第一張。照 L59 的規則，這些 voxel 會全部排除在一致率計算之外。
  - 〔待驗證假設〕我們比例這麼高，原因可能有兩個：一個 voxel 的 footprint 會蓋住好幾個像素，遮罩邊緣的像素可能分屬不同遮罩；SAM 遮罩本身也會重疊。它的點和像素接近一對一，所以這種情況少很多。只用「第一張遮罩」能降低多少，還沒量。

## 3. 每張遮罩：在哪些幀可見、被誰包住、是否 under-segment（`construction.py` L95–163）

對遮罩 m（點集已扣掉 boundary points），對每一幀 f 做以下判斷（L110–125）：
1. 統計 m 的點在幀 f 落在哪些遮罩 id；`invisible_ratio` = 落在 0（沒有遮罩）的比例。
2. 若可見比例 < `mask_visible_threshold` 0.3，**而且**可見點數 < 500，就把這一幀當作「m 在這幀看不到」，跳過（L114）。
3. 否則 `visible_num += 1`。取點數最多的那張遮罩 M_f，`contained_ratio = M_f 的點數 / 可見點數`（L117–119；分母不含 0）。
4. `contained_ratio > 0.8`：記 `visible_frame[f] = 1`、`contained_mask[(f, M_f)] = 1`（L120–123）。
5. 否則記為 `split_num += 1`，表示 m 在這幀被切成兩張以上的遮罩（L125）。
6. **under-segment**：`split_num / visible_num > 0.3` 的遮罩判定為「一張遮罩蓋到不只一個物體」，不當節點（L127–128）。它在其他遮罩上留下的「包住」紀錄，以及對應的可見幀，也會一併撤銷（L155–161）。

〔本專案〕
- 「幀」對應我們的 12 個視角，它則是每 10 幀取 1 幀（`step 10`），一個場景大約有數百幀。
- 500 點門檻是絕對點數，依它的點密度定的。
- 〔待驗證假設〕鬼影的影響：鬼影 voxel 在 am1 hull 裡，至少落在 11 個視角的前景內，所以在其他視角可能落在別的物體的遮罩裡。如果遮罩 A 的點集裡鬼影比例高，A 在某視角就可能被物體 B 的遮罩「包住」（≥ 0.8），進而被併到 B。這一點只有實際算過才知道。

## 4. 迭代分群（`graph/iterative_clustering.py` L24–55；`construction.py` L77–93）

- 節點 = 沒被判為 under-segment 的遮罩（`init_nodes`，L63–75）。
- `observer_nums = visible_frames · visible_framesᵀ`：兩個節點都「可見而且被包住」的幀數。`supporter_nums = contained_masks · contained_masksᵀ`：兩者被**同一張遮罩**包住的幀數（L31–32）。
- `rate = supporter / observer`；`rate ≥ 0.9` 而且 `observer ≥ 本輪門檻` 就連邊（L34–41），連通元件合成新節點；新節點的可見幀和被包住紀錄取各成員的 OR（`node.py` L24–37）。
- 本輪門檻：所有節點對 observer 數的百分位數，從 95 每次降 5 到 0。若算出的門檻 ≤ 1：百分位 < 50 時停止，否則設為 1（`construction.py` L77–93）。
- 〔本專案〕我們只有 12 個視角，一對遮罩的 observer 數最多是 12，百分位數門檻會很快降到 1。observer 少的時候，「0.9 的一致率」可能只建立在 1 到 2 幀上（〔待驗證假設〕統計上不穩）。

## 5. 後處理（`utils/post_process.py` L173–196）

1. 由少於 2 張遮罩組成的節點丟掉（L182）。
2. DBSCAN eps 0.1 m，把不連通的點群拆成不同物體（L104–123，註明是照 OVIR-3D 做的）。
3. 點過濾：`detection_ratio` = 這個點出現在本節點遮罩裡的幀數 ÷ 這個點在本節點可見幀中被任何遮罩覆蓋的幀數；≤ `point_filter_threshold` 0.5 的點丟掉（L40–101）。遮罩少於 2 張的物體也丟掉（L96）。
4. 兩個物體點集重疊超過 0.8，就丟掉被包住的那個（L7–37）。
5. 輸出：每個物體的點 id 與遮罩清單，以及 coverage 最高的 5 張遮罩（`find_represent_mask` L126–128）；CLIP 只在這之後用來命名。

〔本專案〕
- 輸出的物體只包含「曾被某張遮罩對到的點」，對應到我們就是**可見表面 voxel**。不可見的表面和內部 voxel，這個流程完全不會碰到。
- 〔程式碼事實〕所以下游的「問題 2：內部沒有標籤」，套用 MaskClustering 也不會解決。
- eps 0.1 m 的 DBSCAN 是依它的點密度和場景尺度定的；我們的物體在桌面上互相接觸，這個參數的意義不同。

## 6. 總結：哪些能照搬、哪些一定要改（只列事實與待驗證點）

| 環節 | 能否照搬 | 依據 |
|---|---|---|
| 遮罩 → 3D 點 | **不能照搬**：它要深度（`backproject`）。只能換成 z-buffer 最前面的 voxel，代價是點集中會混進鬼影 | §1b |
| 不重疊的遮罩標籤圖 | 要改：SAM 遮罩會重疊，需要先轉成一像素一遮罩（例如取第一張） | §1a |
| boundary point 排除 | 照搬的話，stkb3_scene0001 有 33% 的表面 voxel 會全部被排除 | §2，實測 |
| 一致率、包住、under-segment 的規則 | 規則本身不需要深度，可以照搬；但 0.3、0.8、0.9、500、25 這些門檻，是依它的點密度和數百幀定的 | §3、§4 |
| 視角數 | 我們 12 個，它數百個；observer 數最多 12 | §4 |
| 後處理 DBSCAN 0.1 m、點過濾 | 參數依場景尺度定，要重新評估 | §5 |
| 內部、不可見表面 | **不處理**，輸出只有遮罩對到的點 | §5 |
| CLIP | 分群不用；分好後才拿來命名 | §5 |
| 訓練 | 沒有 | §0 |
