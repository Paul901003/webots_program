# 規格:預測實例照 GT-bbox 長框規則框出整個物體(2026-11-27;使用者:「gt怎麼框就怎麼框」)

> 目的:預測實例(v3 p0.9)只含「有群號的表面 voxel」,沒有內部、沒群號表面與框內鬼影 → 夾取時不知道哪些 voxel 要一起帶走。
> 做法:沿用使用者設計的 GT-bbox 長框規則(`srp/stage4_probe/gt_bbox_grow_labels.py`,記憶 gt-bbox-grow-voxel-labels),
> **唯一差別是初始框的來源**:GT 版用 CAD 網格在物體座標系的 min/max;預測版沒有 GT,改用預測實例的 voxel。
> 全部新檔;不改 gt_bbox_grow_labels.py。

## 1. 拿什麼

- hull:`data/eval/srp_hull_mv2_v12_am1/<場>/hull.npz`(occupancy、surface)
- 預測實例:`data/eval/srp_hull_divB_t101_v3p9_<g>/<場>/instances.npz`(labels,只在表面)
- 評估真值(只評估用,不進框):`data/eval/srp_hull_gtbboxgrow_am1/<場>/instances.npz`
- 場景:`srp/stage5_gnn/scenes_mk_4350.txt`

## 2. 做什麼

1. **初始框**(每個預測實例一個)
   - 方向:**決定 (b)**(GT 版方向來自 GT 位姿,推論時沒有;使用者要求其餘全照 GT,唯一不可照搬的是旋轉,取最接近的重力對齊作法)。
     - (a) 世界座標軸對齊;
     - (b) **只轉水平角(z 保持垂直)**:實例 voxel 的 x、y 做主成分分析取水平主軸;依據 plan §Stage 3「重力對齊座標系」、物體都靜置桌面(建議);
     - (c) 完整 3D 主成分(三軸都由點決定)。
   - 範圍:實例 voxel 中心在該座標系下的 min/max(外擴半個 voxel,讓框包住 voxel 本身)。
2. **長框**:與 GT 版逐字相同的規則——
   - 所有框同時長,每步每個還在長的面外推 1 個 voxel;
   - (a) 完全離開:該面前方、在面截面範圍內的整段柱體,已無「自己那塊 hull」的 occupancy voxel → 停;
     自己那塊 hull = occupancy 26 連通塊中,與**初始框**有交集的塊;
   - (b) 碰到別的框目前範圍 → 該面停;
   - (c) 與別框同一步(且沒被 a、b 停下)的薄片相交 → 兩面都停,相交處的 occupancy 標「邊界」;
   - 步數上限 = 網格最長邊 voxel 數,超過 raise。
3. **給標籤**(每個 occupancy voxel,含內部):恰在 1 個最終框內 → 該實例;≥2 框 → 重疊;邊界 → 邊界;都不在 → 0。
4. **哪些實例要框**:**決定 (a) 全部**。(a) 全部預測實例;(b) 只框 ≥ N voxel 的實例。建議 (a):不需要新門檻,小實例照規則長,碰到大框就停。
5. 輸出:`data/eval/srp_hull_predbboxgrow_v3p9_<g>/<場>/instances.npz`(labels 全 occupancy、build_meta 記初始框、最終框、各面停止原因,格式同 GT 版,可直接用 `gen_viz_objs --bbox` 畫)。

## 3. 怎麼驗證(用既有指標,不自創)

- 對照 `srp_hull_gtbboxgrow_am1`,用 `stack_leak_nosep.label_stats` 四分帳,範圍三種:**全部 occupancy(含內部)**、表面、可見;
  與「長框前」的預測實例(只有表面)同場比。GEX 物體不計。
- 另列:每場被框到的 occupancy voxel 比例、重疊/邊界 voxel 數。
- 先 20 場檢查並附 Webots 指令(`SRP_VIZ_ARGS="<場> 1 srp_hull_predbboxgrow_v3p9_<g> cubes bbox"`)目視,再跑全量。

## 4. 已知差異與風險(待驗證假設)

- GT 初始框來自完整 CAD,一開始就包住物體被遮住的底部/背面;預測初始框只包住看得到、有群號的部分,要靠長框補,可能補不完整,或在相觸物體間先碰到別框而停。
- 預測實例本身若混群(stkb 洩漏約 0.05),框會一起把混到的物體 voxel 框進來。

## 5. 追加(2026-11-27)

- 使用者:「夾取時重疊的 voxel 給上層夾走,不是直接歸給上層」。
- **標籤照 GT 規則**:落在 ≥2 個最終框的 voxel 維持「重疊 N+1」,不歸任何實例。
- 另存 `overlap_members`(uint64,bit i = 該 voxel 在第 i+1 個實例的框內)與 `inst_zc`(各預測實例 voxel 的平均高度)。
- **夾取規則(下游用)**:夾走實例 i → 帶走 labels==i+1 的 voxel,再加上 overlap 中「i 是成員、且 i 的 inst_zc 是成員中最高」的 voxel。
- (曾誤做成「標籤直接歸上層」,已停掉、改回;那一版只跑到 182 場,已被重跑覆蓋。)
- 20 場測試:stkb 重疊 10,834 / 129,871 occupancy voxel(8.3%),occb 0,nb 2(`eval_mk/RESULT_pred_bbox_test20.md`)。
- **修正(2026-11-27)**:網路原本預測給實例的 voxel 一律維持原實例,不受框重疊/邊界影響;長框只決定原本沒群號 voxel 的歸屬,重疊/邊界只會出現在新增的 voxel 上。
  (原先逐字照搬 GT 規則,把原預測 voxel 也改成「重疊」,導致整個實例在 labels 中消失;使用者:「本來就是這樣阿」。)
