# 拍照 → 分出 instance:現行主線完整流程

- 建檔 2026-09-29。**每一步的參數都是從產物的 `build_meta` 讀出來的,不是從記憶或文件抄的。**
- 追溯方式:從最終 root `srp_hull_divB_t50_reNNfpSd_am1` 的 `instances.npz['build_meta']` 往回追 `src` 欄,
  一路追到 `srp_hull_mv2_v12_am1/hull.npz['build_meta']`。
- 適用母體:**303 場多物體場景**(n3/n4/n5 各 61 + occ3/4/5 各 20 + stack3/4/5 各 20)。
  ⚠ 不含 n1(單物體)與 b 組(nb/occb/stkb 平衡資料集)。

---

## 全流程一覽

```
captures_fast ──┬─→ mobilesamv2_seg.py ──→ mobilesamv2_fast(class-agnostic 遮罩)─┐
   (步驟1)      │        (步驟2)                                                   │
                └─→ arm_silhouette.py ──→ srp_arm_masks(FK 手臂剪影)──────────────┤
                         (步驟3)                                                   ▼
                                    run_scene.py ──→ srp_hull_mv2_v12_am1/hull.npz
                                      (步驟4)                                      │
                    voxel_sem_cluster_reassign_soliddrop.py ─────────────────────-─┤
                                      (步驟5)                                      ▼
                              srp_hull_semcluster_reNNfpSd_am1/instances.npz
                                                                                   │
                                    merge_div_guard.py ────────────────────────────┤
                                      (步驟6)                                      ▼
                        ★ srp_hull_divB_t50_reNNfpSd_am1/instances.npz(最終產物)
                                                                                   │
                         build_vis_index.py + match_eval.py ──────────────────────┤
                                      (步驟7)                                      ▼
                                          RESULT_match_eval_<root>.md
```

---

## 步驟 1 — 拍攝

| 項目 | 內容 |
|---|---|
| 腳本 | `run_capture_dataset.sh`(A-0 ~ A-5 詳細流程見 `PIPELINE.md`) |
| 環境 | Webots 內建 `/usr/bin/python3` |
| 輸出 | `data/captures_fast/multi_<組>/<scene>/` |
| 內容 | `view_XX.png`(RGB 1280×720)、`view_XX_pose.json`、`scene_manifest.json`(joint_deg + camera) |
| 視角 | 手臂 12 視角 + 相機瞬移 39 視角,共 34 個有效視角;**noise=0** |

---

## 步驟 2 — class-agnostic 遮罩

| 項目 | 內容 |
|---|---|
| 腳本 | `mobilesamv2/mobilesamv2_seg.py`;批次 `mobilesamv2/run_mobilesamv2_all.sh` |
| 環境 | `grounded_sam` |
| 方法 | MobileSAMv2 = ObjectAwareModel(YOLO 出物件框)→ efficientvit_l2 編碼 → PromptGuidedDecoder(框→遮罩) |
| 輸出 | `data/eval/mobilesamv2_fast/<scene>/<view>/` |
| 內容 | `masks/mask_000.png`…(依面積大→小)、`overlay.png`(也是 skip-done marker)、`meta.txt` |
| 特性 | 不分類、不用文字提示 |

---

## 步驟 3 — FK 手臂剪影

| 項目 | 內容 |
|---|---|
| 腳本 | `srp/stage1_hull/arm_silhouette.py` |
| 環境 | `3.10.10` |
| 方法 | 讀 `scene_manifest.json` 的關節角做 FK,重用 `tools/generate_labels.py` 的相機 + SEG render,只渲手臂/夾爪 |
| 輸出 | `data/eval/srp_arm_masks/<scene>/<view>_arm.png`(白=手臂) |
| 驗證 | docstring 記載 vs GT `ur5e` IoU = 1.0 |

---

## 步驟 4 — 雕 visual hull(class-agnostic 全前景)

| 項目 | 內容 |
|---|---|
| 腳本 | `srp/stage1_hull/run_scene.py`(核心 `srp/stage1_hull/carve.py`) |
| 環境 | `webots_visual_hull` |
| 輸入 | `mobilesamv2_fast` 遮罩 + `captures_fast` 位姿 + `srp_arm_masks` 手臂剪影 |
| 輸出 | `data/eval/srp_hull_mv2_v12_am1/<scene>/hull.npz` |
| 內容 | `occupancy`(實心)、`surface`(表面)、`observed`、`grid_min`、`voxel_size`、`build_meta` |

**參數(出處:`hull.npz['build_meta']`)**

| 參數 | 值 |
|---|---|
| `n_views` / `num_views_arg` | 12 / 12(A-3 挑選,見 `srp/io/viewpoints.py`) |
| `voxel_size` | 0.005 m |
| `allow_miss` | **1**(12 視角容忍 1 個漏檢,≥11 落前景才保留) |
| `miss_frac` | None |
| `box_min` / `box_max` | `[0.0, -0.35, 0.0]` / `[0.7, 0.35, 0.35]` |
| `use_table` / `table_z` | True / 0.0 |
| `outside_is_background` | True |
| `built` | 2026-08-11T21:43:27 |

表面遮罩 `surface` 由 `srp/stage2_instances/add_surface_mask.py` 補上(6 鄰居)。

★ **必加 `--num-views 12`**:`run_scene.py` 的 `--num-views` 預設 `None` = 吃全部 34 視角。
   曾因漏加導致 hull 用 34 視角、下游用 12,基準不一致(2026-08 修正)。

---

## 步驟 5 — 語意分群 + 投票,分出 instance

| 項目 | 內容 |
|---|---|
| 腳本 | `srp/stage2_instances/voxel_sem_cluster_reassign_soliddrop.py` |
| 環境 | `webots_visual_hull` |
| 輸出 | `data/eval/srp_hull_semcluster_reNNfpSd_am1/<scene>/instances.npz` |
| 內容 | `labels`(每 voxel 的群 id)、`grid_min`、`voxel_size`、`build_meta` |

**流程**

1. 讀 SAM 遮罩,`srp/io/masks.py` 的 `kept_object_masks` 排掉面積 >50% 畫面、或碰邊界且 >20% 的
   (那些是桌面/背景)。⚠ **手臂夾爪的遮罩不會被排掉,全程參與分群**。
2. **donut**(`nest_thr=0.8`):若某遮罩 ≥80% 面積落在另一更大遮罩內,大遮罩挖掉它(甜甜圈),
   並**重算 CLIP 特徵**(不可沿用預存特徵,否則挖洞等於沒做)。
3. **去偏 + 凝聚分群**:CLIP 特徵去背景偏(`debias=True`),cosine 距離 + average linkage,
   `sem_thr=0.4` 切群。
4. **投票**:表面 voxel 投影到 12 視角;`vote=footprint`(每個被該 voxel 認領的 zbuffer 像素都投票,
   不是只用中心 1 像素);`occluder=solid`(遮擋用完整 occupancy,不是薄殼);
   手臂剪影擋掉(`drop_arm=True`,`arm_drop_thr=0.5`)。
5. **3D 連通**(26 鄰居)切開空間上不相連的群。
6. **reassign = `connected_or_drop`**:小於 `min_vox=50` 的碎塊,3D 相連就併、不相連就丟。

**參數(出處:`instances.npz['build_meta']`)**

| 參數 | 值 |
|---|---|
| `vote` | footprint |
| `occluder` | solid |
| `reassign` | connected_or_drop |
| `surface` / `zbuffer` | True / True |
| `donut` / `nest_thr` | True / 0.8 |
| `feat` | recomputed_clip_donut |
| `debias` | True |
| `sem_thr` | 0.4 |
| `n_views` | 12 |
| `min_vox` | 50 |
| `drop_arm` / `arm_drop_thr` | True / 0.5 |
| `hull_root` / `sam_root` / `captures_root` / `arm_root` | srp_hull_mv2_v12_am1 / mobilesamv2_fast / captures_fast / srp_arm_masks |
| `built` | 2026-09-13T23:20:21 |

---

## 步驟 6 — div 合併(修過切)

| 項目 | 內容 |
|---|---|
| 腳本 | `srp/stage2_instances/merge_div_guard.py` |
| 輸出 | `data/eval/srp_hull_divB_t50_reNNfpSd_am1/<scene>/instances.npz` ← **最終產物** |

**方法**:每群算「法向多樣性」`div = 1 − ‖mean(unit normal)‖`,法向取自 `np.gradient(occupancy)`,
在 `labels==k` 上算。高 div = 完整物體(別併),低 div = 過切碎片(該併)。

`method = B_span_guard`:先取 span3d 邊(`span_frac > span_thr=0.6` 且 3D 連通),
再否決「兩群都完整(div ≥ θ=0.5)」的邊。

**參數(出處:`instances.npz['build_meta']`)**

| 參數 | 值 |
|---|---|
| `method` | B_span_guard |
| `theta` | 0.5 |
| `span_thr` | 0.6 |
| `src` | srp_hull_semcluster_reNNfpSd_am1 |

---

## 步驟 7 — 評估

### ★★ v1 有撞名 bug,一律改用 v2(2026-09-29 / 09-30 修正)

**v1 的兩個撞名 bug**(同一個病因:把 YCB 前綴切掉,而杯子是 `065-a` ~ `065-j` 一整組,去前綴後全叫 `cups`)

| # | 位置 | 做了什麼 | 後果 |
|---|---|---|---|
| 1 | `build_vis_index.py:66,74` | `c["name"].split("_",1)[-1]` 當 GT 物體鍵,`per[view][nm]=m` **dict 直接覆蓋** | 同場兩個杯子的 GT 遮罩**無聲少一個**。舊 303 場:33 場撞名、**38 個 GT 物體被吃掉**;stkb:**436/1562 場(27.9%)**撞名 |
| 2 | `stack_leak_nosep.py:56-57` | `on_pairs()` 對關係的 x/y 做 `split("_",1)[-1]`,把 `065-a_cups` 砍成 `cups` | 撞名場無法判斷 GT 說的是哪個杯子。stkb **2562 對 GT on 丟掉 654 對(25.5%)**,276 場被誤記成「0 個 on 對」 |

⚠ `relations.json` **本身存的是完整名稱**(`"x": "065-a_cups"`),GT 沒問題,是讀取端砍掉的。

**v2 的修法**

| 檔案 | 改了什麼 |
|---|---|
| `build_vis_index_v2.py` | `objs` 存 **`category_id`**(GT 自帶的實例索引),另存 `obj_names` 平行陣列供顯示;同一 (視角, category_id) 出現兩次 → **raise**(fail-loud,不再靜默覆蓋)。輸出 `vis_index_12v_v2.npz` |
| `match_eval_v2.py` | 自帶 `on_pairs_full()` 直接讀 `relations.json` 的**完整名**,再用完整名查 `category_id`(場內一對一,303 場與 stkb 皆驗證無完全同名)。**不改** `stack_leak_nosep.py`(它被 6 支腳本共用)。新增逐場景欄位 `n_pair_gt` 供核對,應等於 `n_pair` |

**v1 → v2 的數字變化**(`srp_hull_divB_t50_reNNfpSd_am1`,303 場)

| 指標 | v1 | v2 |
|---|---|---|
| GT 物體數 | 1052 | **1090**(+38,全是 cups) |
| 找到率 | 99.8% | 99.8%(不變) |
| 過切群數 | 251 | **214**(−37) |
| 代表群 mIoU | 0.779 | **0.788** |
| 代表群 IoU 最小值 | 0.000 | **0.080** |
| 代表群 IoU `<0.05` 比例 | 0.95% | **0%** |
| on 對 / 沒分開 | 29 / 2 | 29 / 2(不變) |

已逐項驗證:多出的 38 個**全是 cups**(33 場);過切減少的 37 群**全落在撞名場**,非撞名場減少量 **0**。

⚠ **下方「12 種組合的比較結果」是 v1 數字**,只有 `reNNfpSd_am1` 跑過 v2,其餘 11 條尚未重跑。

---

| 項目 | 內容 |
|---|---|
| 腳本(**現行**) | `srp/stage2_instances/build_vis_index_v2.py` → `srp/stage2_instances/match_eval_v2.py` |
| 腳本(v1,**有撞名 bug,勿用**) | `build_vis_index.py` → `match_eval.py` |
| 環境 | `webots_visual_hull` |
| 中間產物 | `data/eval/<hull_root>/<scene>/vis_index_12v_v2.npz`(hull 層級,**與分群方法無關**,所有方法共用) |
| 輸出 | `srp/stage2_instances/RESULT_match_eval_v2_<root>.md` + `match_eval_v2_<root>_perscene.csv` |

**指標**(2D 重投影遮罩 vs GT modal 遮罩)

1. 每群 voxel 投影回 12 視角,取 z-buffer 最前表面 → 該群的可見重投影遮罩 `pm[k,v]`
2. 與各 GT modal 遮罩算 2D IoU;`obj(k) = argmax_o Σ_v IoU(pm[k,v], gt[o,v])`(**各視角 IoU 加總**)
3. 依 obj 分組 `S(o)`:
   - `|S(o)| == 0` → 物體 **沒找到**
   - `|S(o)| ≥ 1` → **找到**;代表群 = voxel 最多者;其餘 `|S(o)|−1` 群 = **過切**
4. 堆疊 on 對(兩者皆非 GEX):任一方沒找到 → 該對 **沒分開**

⚠ **不設 IoU 下限**(使用者指示);**非一對一配對**(多群可對應同一 GT,這正是偵測過切的機制,不可改 Hungarian)。
⚠ **排除 GEX** = `skillet_lid` / `windex_bottle` / `colored_wood_blocks` / `dice`:GT 端排除,
   且對應到 GEX 的 instance 整個不計。

**執行**
```bash
srp/stage2_instances/build_vis_index_v2.py                   # 先建索引(空參數=舊 303 場)
srp/stage2_instances/build_vis_index_v2.py stkb3 stkb4 stkb5 stkb6   # 新資料集要顯式給組名
srp/stage2_instances/match_eval_v2.py --inst-root srp_hull_divB_t50_reNNfpSd_am1 \
                                      --hull-root srp_hull_mv2_v12_am1
```
**一致性檢查**:逐場景 CSV 的 `n_pair` 應完全等於 `n_pair_gt`(GT 原始 on 對數)。
實測舊 303 場 29=29、stkb 2562=2562,0 場不一致。

---

## 12 種組合的比較結果

命名:`re` = reassign;`c`/`fp` = 中心 / footprint 投票;`S` = 實心遮擋;`d`/`e` = drop / 侵蝕;
`am1` / `am1fp` = 瘦 hull / 胖 hull。全部前綴 `srp_hull_divB_t50_`。

分母:找到率 / 1052 個 GT 物體(已排 GEX);沒分開率 / 29 個 on 對(僅 stack 組有)。

| # | root | 場數 | GT物體 | 找到 | 沒找到 | 找到率 | 過切群數 | 過切/物體 | inst數 | 代表群mIoU | on對 | 沒分開 | 沒分開率 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | **reNNfpSd_am1** | 303 | 1052 | 1050 | 2 | **99.8%** | 251 | 0.239 | 4.80 | **0.779** | 29 | 2 | **6.9%** |
| 2 | reNNfpSe_am1 | 303 | 1052 | 1050 | 2 | 99.8% | 251 | 0.239 | 4.80 | 0.778 | 29 | 2 | 6.9% |
| 3 | reNNfpS_am1 | 303 | 1052 | 1050 | 2 | 99.8% | 247 | 0.235 | 4.79 | 0.777 | 29 | 2 | 6.9% |
| 4 | reNNcSd_am1 | 303 | 1052 | 1049 | 3 | 99.7% | 186 | 0.177 | 4.52 | 0.775 | 29 | 3 | 10.3% |
| 5 | reNNcS_am1 | 303 | 1052 | 1049 | 3 | 99.7% | 184 | 0.175 | 4.54 | 0.774 | 29 | 3 | 10.3% |
| 6 | reNNcSe_am1 | 303 | 1052 | 1049 | 3 | 99.7% | 186 | 0.177 | 4.52 | 0.773 | 29 | 3 | 10.3% |
| 7 | reNNcS_am1fp | 303 | 1052 | 1049 | 3 | 99.7% | 177 | 0.168 | 4.47 | 0.689 | 29 | 3 | 10.3% |
| 8 | reNNcSd_am1fp | 303 | 1052 | 1048 | 4 | 99.6% | 183 | 0.174 | 4.49 | 0.687 | 29 | 4 | 13.8% |
| 9 | reNNcSe_am1fp | 303 | 1052 | 1048 | 4 | 99.6% | 183 | 0.174 | 4.49 | 0.687 | 29 | 4 | 13.8% |
| 10 | reNNfpSd_am1fp | 303 | 1052 | 1047 | 5 | 99.5% | 275 | 0.261 | 4.81 | 0.674 | 29 | 4 | 13.8% |
| 11 | reNNfpSe_am1fp | 303 | 1052 | 1047 | 5 | 99.5% | 275 | 0.261 | 4.81 | 0.674 | 29 | 4 | 13.8% |
| 12 | reNNfpS_am1fp | 303 | 1052 | 1046 | 6 | 99.4% | 267 | 0.254 | 4.79 | 0.674 | 29 | 5 | 17.2% |

**最佳 = #1 `srp_hull_divB_t50_reNNfpSd_am1`**(瘦 hull + footprint 投票 + drop)。

---

## 已知的未解項目(誠實列出)

1. **代表群 IoU 分佈有低值**:v1 min = 0.000、`<0.1` 佔 1.05%;**v2 修掉撞名後降到 min 0.080、`<0.1` 佔 0.09%**
   (唯一一個是 `stack5_scene0019` 的 `sugar_box` 0.0797,那是真實的盒疊盒分離失敗,不是 bug)。
   v1 那 11 個低 IoU 案例查明是「代表群挑錯」:物體被切成 2 群,一群是真身(IoU 0.8+)、
   另一群是撞名被吃掉 GT 的另一個杯子(IoU 0),而規則取 voxel 最多者當代表 → 挑到後者。
2. **「索引加總 == 直接算像素」的數值檢查只在 1 場上做過**(`stack3_scene0019`,48 組 IoU,
   最大誤差 0.000e+00,見 `match_eval.py` docstring)。代數上是恆等式,但**驗證腳本沒留下,無法重跑**。
3. **「沒分開」只抓「某一方完全沒有自己的群」**。污染但仍分開的情況不計
   (見記憶 `stacked-merge-eval-perobj-leak`:污染 ≠ 沒分開)。

---

## 視覺化

```bash
# 先完全關閉 Webots,再下(已開著再下會顯示預設場景)
SRP_VIZ_ARGS="<scene> 1 srp_hull_divB_t50_reNNfpSd_am1 cubes" webots worlds/hull_viz.wbt
```
