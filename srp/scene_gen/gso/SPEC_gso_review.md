# SPEC：194 個 GSO 候選逐一在 Webots 目視、填 CSV 決定用或不用（草稿，待使用者確認；2026-12-09）

使用者 2026-12-09：「我需要一個一個看過那194個物體後再決定 … 做一份csv 透過csv的各物體單一的連結執行webots程式放置該物體在工作空間中心 … 有個欄位給我填要用還是不用」。
★ 全部新檔；不改 gso_candidates_kept.csv、gso_candidates_grouped.csv。

## 1. 拿什麼
- 名單：srp/scene_gen/gso/gso_candidates_kept.csv（194 個；來源見 gso_candidates_kept_meta.json）。
- 模型：Gazebo Fuel `https://fuel.gazebosim.org/1.0/GoogleResearch/models/<name>/tip/files/<path>`，每個只下載
  meshes/model.obj、meshes/model.mtl、materials/textures/texture.png（保持原目錄結構，mtl 才找得到貼圖）。
  總量上限：194 個 Fuel 壓縮檔合計 1,717 MB、最大 17.9 MB（gso_size_table.csv 的 fuel_filesize_mb；含縮圖，實際只下 3 檔會更少）。磁碟剩 91 GB。
- 場景底：同拍攝用 world（worlds/ycb_supervisor_four_view_capture_multi_fast.wbt）的背景、燈光、blank_floor、UR5e（底座 -0.4,0,0）＋Robotiq 2F-140＋D455，Webots R2025a proto。

## 2. 做什麼（新檔）
| 檔 | 內容 |
|---|---|
| srp/scene_gen/gso_fetch.py | 下載 194 個模型的 3 個檔到 data/assets/gso/<name>/（data 不進 git）；已存在且 sha256 同就略過；失敗列出、非 0 結束；寫 data/assets/gso/fetch_meta.json（URL、大小、sha256、時間） |
| srp/scene_gen/gso_view.sh | `gso_view.sh <序號或名稱>`：先檢查沒有 webots 在跑（有就停，不自動關）→ 產生 world 到 data/assets/gso/_view/<name>.wbt → 開 Webots |
| srp/scene_gen/gso_view_world.py | 產生上述 world：手臂停 HOME、無 controller；物體用 CadShape（model.obj）放在工作空間中心 (0.35, 0, 0)，z 平移使模型最低點貼地（從 OBJ 頂點算）、不轉向（模型原座標）；不加 Physics（靜止不會掉）；旁邊 (0.35, 0.25, 0) 放一個 YCB 005_tomato_soup_can 當尺寸參考；Viewpoint 對準工作空間中心 |
| srp/scene_gen/gso/gso_review.csv | 每列一物：idx, name, description, group, d1_m, d2_m, d3_m, fuel_page（Fuel 網頁，有官方縮圖）, view_cmd（整行可直接貼到終端機的指令）, use（留空：填 y／n）, note（留空） |

- CSV 用 UTF-8 with BOM，LibreOffice／Excel 開中文不亂碼。
- 「連結」說明：試算表裡的超連結無法直接執行本機程式，所以 view_cmd 欄放一行指令，複製貼到終端機執行；看完關 Webots 再看下一個。

## 3. 先小子集再全量
1. 先下載前 3 個 → 用 gso_view.sh 開第 1 個給你看：確認貼圖有出來、尺寸與方向合理、手臂與參考罐頭有出現。
2. 你說可以，再下載其餘 191 個、產生完整 gso_review.csv。

## 4. 時間（依據）
- 下載：網速未量；先下 3 個時記錄速度，再依總量估全量時間後回報。
- 每次開 Webots：本專案開拍攝 world 到就緒在 e2e 計時為 Webots＋擺場景 17.9 s（含 ROS 啟動）；這裡無 controller，應更短（待驗證）。

## 5. 待驗證假設
- Webots R2025a 的 CadShape 能讀 OBJ＋MTL＋相對路徑貼圖。
- GSO OBJ 的單位是公尺、z 軸朝上（尺寸表只抽查過幾個是公尺）；不是的話第 3 步第 1 個就看得出來。
