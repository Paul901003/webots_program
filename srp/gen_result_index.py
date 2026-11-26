#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""gen_result_index.py — 產 srp/ 底下所有結果檔的索引(srp/RESULT_INDEX.md)。

★ 新檔(2026-10-27)。唯讀:只讀既有 .md 與 git log,**不跑任何評估、不碰 data/eval、不改既有檔**。

兩類:
  A 類(人工撰寫的分析):逐份人工讀過後寫「母體 / 一句話結論」,存在本檔的 SUMMARY dict。
      ⚠ 這兩欄是**人工撰寫的概括**,不是檔案原句;有爭議以原檔為準。
      路徑 / 標題 / 行數 / git 日期 / commit 由腳本當場抓,不寫死。
  B 類(`RESULT_match_eval*`,機器自動產的逐 root 對應式評估):不逐份寫結論,
      改從每份檔的「## 分組彙總」表的 `all` 列**程式化解析**全部 13 欄。

一致性檢查(任一不過就 raise):
  1. SUMMARY 的鍵 == 實際掃到的 A 類檔案集合(多一個或少一個都擋下 → 以後新增 RESULT 檔必須補摘要)
  2. 每份 B 類檔都必須解析出 `all` 列,且欄數 == 13
  3. B 類每列的「找到 + 沒找到 == GT物體」
  4. A + B 的檔案數 == 掃到的總檔案數

用法: ./srp/gen_result_index.py
"""
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRP = REPO / "srp"
OUT = SRP / "RESULT_INDEX.md"

# ── A 類:人工撰寫的「母體 / 一句話結論」(路徑相對 repo 根) ──────────────────
SUMMARY = {
"srp/RESULT_END2END.md": (
 "平衡資料集 4898 場 / 22576 GT 物體",
 "拍攝 → 三維實例分割的步驟 0~8 全流程結果;所有數量/比例/誤差每次從來源重算,十個一致性檢查不過就 raise,並實際執行 test_carve.py。"),
"srp/RESULT_table_notes.md": (
 "表1 舊 367 場 / 表2 舊 364 場",
 "兩張報告用總體表(混群程度、hull 準度)的分母 / 基準 / provenance / 排除項註記。"),
"srp/stage2_instances/ANALYSIS_cooc_ablation.md": (
 "1 場(stack4_scene0020,GT=4)",
 "cooc 三參數(α 幾何權重 / eps 鄰域 / min 成核)27 組合消融:α≥0.6 或 eps≥0.20 時高處方塊被併回,只有 α≤0.4 且 eps=0.10 穩定分得出來。"),
"srp/stage2_instances/ANALYSIS_cooc_eps_permesh.md": (
 "60 場(stack3/4/5),α=0.25 min=20",
 "eps 0.10→0.20:過切從 1.95 降到 0.52 群/場,但漏檢從 0.50 升到 0.98 個/場;instance 語意相似度平均 0.936→0.965。取捨,無免費午餐。"),
"srp/stage2_instances/ANALYSIS_cooc_timing.md": (
 "舊資料集 367 場",
 "voxel_cooccur_split(eps=0.15 α=0.25 min=20)每場平均 1.47 s(0.41~6.27),全 367 場共 539 s。"),
"srp/stage2_instances/ANALYSIS_donut_vs_orig_purity.md": (
 "舊資料集 303 場",
 "⚠ **grep 全 repo 找不到產生腳本、無法重建** → 依 provenance 規則不採用其數字(混群 27% vs 31%)。要混群程度請用 srp/RESULT_table_cluster_mixing.csv。"),
"srp/stage2_instances/ANALYSIS_semgroup_vs_voxelgroup.md": (
 "舊資料集 367 場 × 5 個 α",
 "扣掉夾爪/手臂群後物體語意群平均 11.4 個/場;voxel 群隨 α 1.0→0.0 從 4.0 增到 6.6,語意/voxel 比值 2.82×→1.73×。"),
"srp/stage2_instances/experiments/donut_zbuffer_20260830/RESULT_clean_measure.md": (
 "303 多物場 / 1285 相鄰群對(相疊 on 僅 50 對)",
 "把母體按 GT 拆四類後,「相疊 on vs 同物過切」的乾淨 AUC:平面階梯 median 0.780、z 重疊 0.771 —— **舊的 0.908/0.972 是混母體灌出來的,作廢**。"),
"srp/stage2_instances/experiments/donut_zbuffer_20260830/RESULT_FINAL_merge_decision.md": (
 "303 多物場 / 1285 對(相疊 on 僅 50 對)",
 "⚠ **主結論「連通相觸純幾何 65~72% 天花板」不可當免深度分離的天花板引用**:端到端 stkb 全量 1562 場 / 2562 on 對上,GNN 在過切/物體 0.075 時沒分開率 7.1%(= 92.9% 分開,見 RESULT_merge_ladder5_full.md)。⚠ 兩者母體不同(本檔 n=50 on 對 / 舊 303 場)、訊號範圍不同(本檔限純幾何)→ 被推翻的是「免深度到此為止」的外推,不是純幾何訊號本身的上限。仍有效:3D 連通閘門(現行管線的合併候選邊就是 conn3d)、母體按 GT 拆四類再量 AUC 的方法論、各訊號在其自身母體上的 AUC 數值。"),
"srp/stage2_instances/experiments/donut_zbuffer_20260830/RESULT_veto_merge.md": (
 "303 多物場",
 "負結果:veto 組合(空間不連通 / z 分離 / 深度牆)clean 86% < crossing 90%、split 13% > 5%,敗因是深度牆把箱面自遮擋的同物對擋住。"),
"srp/stage2_instances/RESULT_avgdis_scale.md": (
 "nb/occb/stkb 各前 50 場 / 各 150 GT 物體",
 "s_pred/s_gt 中位 0.978~1.005 → MapAnything 式 avg_dis 正規化在本資料近乎 no-op,做了反而會遮蓋「殼系統性膨脹」這個真實誤差。"),
"srp/stage2_instances/RESULT_c1_pooled_merge.md": (
 "4604 場 / 21095 GT 物體(沒分開率分母 = stkb 的 1995 on 對)",
 "混合訓練(三類 4669 場)vs 只用 stkb 293 場:可比操作點沒分開率低 3.0~3.4pt;occb/nb 找到率已飽和,過切/物體降 19.5~64.7%。"),
"srp/stage2_instances/RESULT_diag_donut_oversplit.md": (
 "294 場 / 3528 視角 / 64448 kept 遮罩",
 "67.00% 的 kept 遮罩是子遮罩、父遮罩被挖掉面積中位 74.7%;過切群的來源遮罩 89.8% 是子遮罩(1.47× 富集)。⚠ 這是關聯不是因果,要 A/B 才能確立。"),
"srp/stage2_instances/RESULT_divB_span_thr_old303.md": (
 "舊資料集 303 場 / 1090 GT 物體",
 "SPAN_THR 0.60→0.99 在舊資料集同樣 **0 新增漏檢**(9 個 θ 全部),但舊資料集已飽和(θ=0.50 時找到率 99.8%)→ 看不出效益,維持 0.60。"),
"srp/stage2_instances/RESULT_divB_span_thr_stkb1562.md": (
 "stkb 全量 1562 場 / 7564 GT 物體",
 "SPAN_THR=0.99 在全量同樣 0 新增漏檢(三母體 19431 個 (場,θ) 組合、0 場變差);定案 SP=0.99 + θ=0.60 = 找到率 95.4% / 過切 0.122 / 沒分開 13.6%。"),
"srp/stage2_instances/RESULT_divB_span_thr_sweep.md": (
 "stkb 294 場 / 1481 GT 物體 / 567 on 對",
 "SPAN_THR 0.60→0.99 是**曲線整條左下移**(三條共用同一 θ=0 起點),不是操作點移動;SP0.99 θ0.60 對 SP0.60 θ0.40 三軸同時勝(+5.0pt / −34% / −13.0pt)。"),
"srp/stage2_instances/RESULT_divB_theta_sweep_3views_v2.md": (
 "stkb 294 場 × 三組視角(base / el30 / el20)",
 "el30 vs el20 是唯一單變因比較,**互有勝負、差距小** → 「矮堆疊物分不開是因低仰角影像不足」不成立;NK 兩組勝 base 但有三個混淆變因,不可歸因仰角。"),
"srp/stage2_instances/RESULT_donut_ab.md": (
 "stkb 294 場 / 1481 GT 物體 / 567 on 對",
 "donut 關掉:過切/物體 0.901→0.153(降 83.1%)但找到率 98.2%→79.2%、沒分開率 4.6%→54.3% → **donut 是必要的**;瓶頸 100% 在 div 合併那一步。"),
"srp/stage2_instances/RESULT_feat_ablation_neighbor.md": (
 "26920 對 / 4376 場(正 23244 / 負 3676)",
 "11 特徵 OOF AUC 0.9752;加 8 個手工鄰域特徵 → 0.9827(+0.0075,bootstrap 區間不含 0);逐一移除顯著的只有 span_frac/covis/div_min/div_max/cont_med/nvox_max 六個。"),
"srp/stage2_instances/RESULT_gbm_scenecv.md": (
 "29091 對 / 4669 場",
 "GBM 11 欄、與 GNN 完全相同的 5-fold 切分:OOF AUC **0.973725**。"),
"srp/stage2_instances/RESULT_gbm_scenecv19.md": (
 "29091 對 / 4669 場",
 "GBM 19 欄(11 單對 + 8 鄰域)、與 GNN 完全相同的 5-fold 切分:OOF AUC **0.981598**。"),
"srp/stage2_instances/RESULT_geom3d.md": (
 "4604 場 / 21095 GT 物體(沒分開率分母 = stkb 1995 on 對)",
 "逐物體三維 precision/recall/F@τ 與 RMSE:GBM 機率>0.70 的 F@5mm 0.6867 最高、真實→預測 RMSE 7.192mm 最低;不合併雖找到率 99.7% 但 RMSE 11.358mm、過切 1.021。"),
"srp/stage2_instances/RESULT_hull_vote_reassign_eval.md": (
 "舊資料集 303 場(⚠ 作廢)",
 "⚠ **檔首自標作廢**(2026-09-16 使用者指正):用錯指標、各線用自己 hull 當宇宙跨胖瘦不可比。僅保留為錯誤示範,不可據此比較。"),
"srp/stage2_instances/RESULT_leak_nosep_tables.md": (
 "303 多物場 / stack 29 on 對",
 "定案指標(per-object 洩漏% / 沒分開率 / 受污染 inst 純度)的 12 方法 2×2×3 完整格(胖瘦 hull × 中心/footprint 投票 × 三種 reassign);判準看 leak%,`separated` 不是判準。"),
"srp/stage2_instances/RESULT_merge_ladder5.md": (
 "stkb held-out 1268 場(排除 common294)",
 "合併決策五法(不合併 / 手工門檻 / GBM 11 欄 / GBM 19 欄 / GNN voxel 點雲):可比操作點上 GNN 沒分開率比 GBM 低 2.3~4.9pt,且找到率同時較高。"),
"srp/stage2_instances/RESULT_merge_ladder5_full.md": (
 "stkb 全量 1562 場 / 7564 GT 物體 / 2562 on 對",
 "同五法但不排除 common294:排序不變、三條曲線各降約 0.2pt(過切 0.075 時 12.0% / 10.7% / 7.1%)。⚠ 方法 2 的門檻是看著那 294 場挑的 → **不是完全對等的比較**。"),
"srp/stage2_instances/RESULT_merge_object_level.md": (
 "舊資料集 303 場 / 1052 GT 物體 / 29 on 對",
 "合併方案兩軸評估:divB θ=0.6 的重建 found@0.7 = 0.900 與 span3d 打平,堆疊分離 0.62 是 span3d(0.24)的 2.6 倍 → 法向多樣性 div 把取捨前緣整條推外。"),
"srp/stage2_instances/RESULT_methods_compare.md": (
 "4604 場 / 21095 GT 物體(沒分開率分母 = stkb 1995 on 對)",
 "三法全資料對照:① 不合併 99.7% / 過切 1.021 / 沒分開 3.4%;② 手工規則 98.7% / 0.131 / 13.8%;③ GBM 98.8% / 0.112 / 12.3%。GBM 在三軸都不輸手工規則。"),
"srp/stage2_instances/RESULT_nb19.md": (
 "4604 場 / 21095 GT 物體(沒分開率分母 = stkb 1995 on 對)",
 "19 欄 vs 11 欄端到端:可比操作點沒分開率降 0.9~2.0pt、occb/nb 過切降 5~17%。另補上先前在 gbm_pair_score_pooled19.py 檔首宣告過但沒實作的 bootstrap 檢查。"),
"srp/stage2_instances/RESULT_occb_gbm_vs_handrule.md": (
 "occb 1640 場 / 8299 候選邊(GEX 排除 0)",
 "GBM **只在 stkb 293 場訓練** → occb 是跨場景類型測試;完整列出 GBM 各機率門檻與手工規則的對應式評估。"),
"srp/stage2_instances/RESULT_pair_learnability_stageA.md": (
 "stkb 294 場的候選邊",
 "「該不該合併」值不值得訓練模型:四個執行前訂好的判準全過(貝氏誤差下界 2.88% < 15%、GBM 提升 +0.068~0.075 ≥ 0.05);配對 AUC span_frac 0.9007 → 11 特徵 0.9740。"),
"srp/stage2_instances/RESULT_pair_learnability_stageB.md": (
 "stkb 294 場 / 1481 GT 物體 / 567 on 對",
 "配對層級 AUC 確實兌現成端到端:GBM prob>0.70 無守衛 = 96.0% / 0.076 / 10.4%,壓過手調最佳 SP0.99 θ0.60,且旋鈕從 2 個變 1 個。"),
"srp/stage2_instances/RESULT_pair_learnability_final.md": (
 "測試集 1268 場 / 6083 GT 物體 / 1995 on 對",
 "彙總 stageA+B 的完整報告:實用過切區間(0.05~0.11)GBM 沒分開率比手工規則少 9~29pt 且 mIoU 最高;「追求最低沒分開率」是退化目標(不合併就有 3.4%)。"),
"srp/stage2_instances/RESULT_pooled_gbm.md": (
 "29091 對 / 4669 場(2026-10-10 版)",
 "混合訓練 11 欄四個加權變體(V0 無權重 / V1 balanced / V2 每場等權 / V3 相乘)的**配對層級** AUC。⚠ 只到配對層級,未兌現端到端。"),
"srp/stage2_instances/RESULT_pooled_gbm_full.md": (
 "29091 對 / 4669 場(2026-10-11 版)",
 "同上 11 欄四變體配對層級 AUC 的重跑版。⚠ 只到配對層級,未兌現端到端。"),
"srp/stage2_instances/RESULT_pooled19_gbm.md": (
 "29091 對 / 4669 場(2026-10-10 版)",
 "19 欄(11 單對 + 8 鄰域)四個加權變體的**配對層級** AUC。⚠ 只到配對層級,端到端見 RESULT_nb19.md。"),
"srp/stage2_instances/RESULT_pooled19_gbm_full.md": (
 "29091 對 / 4669 場(2026-10-11 版)",
 "同上 19 欄四變體配對層級 AUC 的重跑版。⚠ 只到配對層級。"),
"srp/stage2_instances/RESULT_sampling_convergence.md": (
 "nb/occb/stkb 各前 50 場",
 "GT mesh 採樣定案 50000 點:precision 隨點數**單調上升**是系統性偏差(25k→200k 共 0.0020,約為三方法差距 0.0137 的 15%),方向對所有方法一致 → 排序不受影響。"),
"srp/stage2_instances/RESULT_surface.md": (
 "4604 場 / 21095 GT 物體",
 "表面評估:幾何用 Tanks&Temples 雙向最近鄰(已核過官方原文)、實例用最近鄰標籤傳遞,全部表面 vs 可見表面兩版,並附參照值。⚠ 參照值是實測值不是上界,不可稱天花板。"),
"srp/stage2_instances/RESULT_three_groups_final.md": (
 "stkb 1268 場 / occb 1640 場 / nb 1696 場",
 "三種場景類型的最終指標:GBM 分類器 vs 手工規則,逐組列出並附對層級(合併決策本身的難度)。"),
"srp/stage4_probe/RESULT_arm_leak.md": (
 "12 場(nb3/occb3/stkb3 各 scene0001~0004)× 12 視角 = 144 視角 / 2208 kept 遮罩",
 "FK 手臂剪影漏掉的夾爪三層影響:① SAM 層 **24.41%** 的 kept 遮罩主要是漏掉的夾爪;② hull 層換修正剪影重雕只差 **−0.36%**(12 場有 8 場完全沒變);③ 實例層 88 個實例**沒有一個 >20%**。⚠ 可見夾爪偵測器是本檔自製的診斷工具,不是管線的一部分。"),
"srp/stage4_probe/RESULT_bench_gnn_infer.md": (
 "30 場 × 每場重複 3 次取中位,cuda",
 "GNN **推論**耗時:模型載入 123 ms(一次性)、樣本建置 340 ms/場、前向 2.8 ms/場 → 瓶頸 99.2% 在樣本建置,不是網路。訓練 1705 s 另見 train_meta_lr3e4.json。"),
"srp/stage4_probe/RESULT_bench_pipeline_nb3_scene0379.md": (
 "**1 場**(nb3_scene0379),不是抽樣中位",
 "單場後處理各階段牆鐘時間(含直譯器啟動與模型載入):合計 49.00 s,其中 Stage2 語意分群 23.36 s 佔 47.7%。不含拍攝。"),
"srp/stage5_gnn/RESULT_diag_sweep_gnn2.md": (
 "29091 對 / 4669 場;fold 0 訓練 3361 場 / 驗證 374 場,測試場完全未使用",
 "12 組超參 × fold 0 × 100 epoch 篩選:**G3(lr 3e-4, batch 16)最低驗證 loss 0.0621 @ep30**,是唯一掉出 baseline 區間外的設定;LayerNorm(0.0911)與 dropout 0.1(0.0895)最差。"),
"srp/stage5_gnn/RESULT_g3_s1.md": (
 "同 diag_sweep_gnn2 母體,fold 0,seed 1",
 "G3 設定的 seed 重複之一(確認 G3 的優勢不是單一 seed 的運氣)。"),
"srp/stage5_gnn/RESULT_g3_s2.md": (
 "同 diag_sweep_gnn2 母體,fold 0,seed 2",
 "G3 設定的 seed 重複之二;三個 seed 與 baseline 兩 seed 的區間不重疊。"),
"srp/stage5_gnn/RESULT_seednoise_s0.md": (
 "同 diag_sweep_gnn2 母體,fold 0,seed 0",
 "baseline 設定的 seed 雜訊量測之一(用來定「多大的差才算真的差」)。"),
"srp/stage5_gnn/RESULT_seednoise_s1.md": (
 "同 diag_sweep_gnn2 母體,fold 0,seed 1",
 "baseline 設定的 seed 雜訊量測之二;兩 seed 給出 baseline 的驗證 loss 區間。"),
}

STAGE = {"srp": "總覽", "stage1_hull": "Stage1 hull", "stage2_instances": "Stage2 實例",
         "stage3_graph": "Stage3 關係", "stage4_probe": "Stage4 診斷", "stage5_gnn": "Stage5 GNN"}
B_COLS = ["組", "場數", "GT物體", "找到", "沒找到", "找到率", "過切群數",
          "過切/物體", "inst數", "代表群mIoU", "on對", "沒分開", "沒分開率"]


def git_date(p):
    r = subprocess.run(["git", "log", "-1", "--format=%ad|%h", "--date=short", "--", str(p)],
                       cwd=REPO, capture_output=True, text=True)
    s = r.stdout.strip()
    return tuple(s.split("|")) if "|" in s else ("未commit", "—")


def stage_of(rel):
    parts = rel.split("/")
    return STAGE.get(parts[1], parts[1]) if len(parts) > 2 else STAGE["srp"]


def parse_b(path):
    """從 `## 分組彙總` 表抓 `| all |` 列,回 (root, 版本, 13 欄)。"""
    txt = path.read_text(encoding="utf-8")
    first = txt.split("\n", 1)[0]
    m = re.search(r":\s*(\S+)\s*$", first)
    if not m:
        raise SystemExit(f"[FAIL] {path}:標題抓不到 root —— {first!r}")
    root = m.group(1)
    ver = "v2" if "match_eval_v2" in path.name else "v1"
    rows = [ln for ln in txt.splitlines() if ln.strip().startswith("| all |")]
    if len(rows) != 1:
        raise SystemExit(f"[FAIL] {path}:找到 {len(rows)} 個 `| all |` 列,期望 1")
    cells = [c.strip() for c in rows[0].strip().strip("|").split("|")]
    if len(cells) != len(B_COLS):
        raise SystemExit(f"[FAIL] {path}:all 列 {len(cells)} 欄,期望 {len(B_COLS)}")
    g, fo, nf = int(cells[2]), int(cells[3]), int(cells[4])
    if fo + nf != g:
        raise SystemExit(f"[FAIL] {path}:找到 {fo} + 沒找到 {nf} != GT物體 {g}")
    return root, ver, cells


def main():
    # ★ 排除 OUT 自己:它也叫 RESULT_*.md,第二次執行會掃到自己(已踩過)
    allf = sorted(p for p in SRP.rglob("*.md")
                  if p.name.startswith(("RESULT_", "ANALYSIS_")) and p != OUT)
    bfs = [p for p in allf if p.name.startswith("RESULT_match_eval")]
    afs = [p for p in allf if p not in bfs]

    keys = {str(p.relative_to(REPO)) for p in afs}
    miss, extra = keys - set(SUMMARY), set(SUMMARY) - keys
    if miss or extra:
        raise SystemExit(f"[FAIL] SUMMARY 與實際檔案不符\n  缺摘要({len(miss)}): "
                         f"{sorted(miss)}\n  多餘({len(extra)}): {sorted(extra)}")
    if len(afs) + len(bfs) != len(allf):
        raise SystemExit("[FAIL] A+B 檔數不等於總檔數")

    L = [f"# srp/ 結果檔索引(共 {len(allf)} 份)", "",
         "產生腳本:`srp/gen_result_index.py`(唯讀,不跑任何評估、不改既有檔)。",
         "",
         f"- **A 類 {len(afs)} 份**:人工撰寫的分析。`母體` 與 `一句話結論` 兩欄是**我逐份讀過後人工撰寫的概括,不是檔案原句**;有爭議以原檔為準。其餘欄位由腳本當場從檔案與 `git log` 抓。",
         f"- **B 類 {len(bfs)} 份**:`RESULT_match_eval*`,機器自動產的逐 root 對應式評估。全部欄位由腳本從每份檔的「## 分組彙總」表的 `all` 列解析,**沒有人工撰寫的欄位**。",
         "",
         "⚠ 各份的母體、hull root、資料集都不同,**跨份比較前必須逐項核對基準**。",
         "", "---", "", f"## A 類 —— 人工撰寫的分析({len(afs)} 份)", "",
         "| 階段 | 檔案 | 行數 | 最後 commit | hash | 母體 | 一句話結論(人工撰寫) |",
         "|---|---|---|---|---|---|---|"]
    for p in afs:
        rel = str(p.relative_to(REPO))
        d, h = git_date(p)
        pop, con = SUMMARY[rel]
        L.append(f"| {stage_of(rel)} | `{rel}` | {sum(1 for _ in p.open(encoding='utf-8'))} "
                 f"| {d} | `{h}` | {pop} | {con} |")

    L += ["", "---", "", f"## B 類 —— 逐 root 對應式評估({len(bfs)} 份,機器自動產)", "",
          "全部欄位解析自各檔「## 分組彙總」表的 `all` 列。共同基準(各檔檔首自述):"
          "hull=`srp_hull_mv2_v12_am1`、GT=`labels/<場>/actual`(modal)、12 視角 A-3、"
          "**不設 IoU 下限**、**排除 GEX**(skillet_lid / windex_bottle / colored_wood_blocks / dice)。",
          "`沒分開率` 的分母是 GT 堆疊 `on` 對,**只有 stack/stkb 母體有**;`on對`=0 的列該欄為 `–`。",
          "",
          "| root | 版本 | " + " | ".join(B_COLS[1:]) + " | 最後 commit | 檔案 |",
          "|---|---|" + "---|" * (len(B_COLS) - 1) + "---|---|"]
    brows = []
    for p in bfs:
        root, ver, c = parse_b(p)
        d, _ = git_date(p)
        brows.append((root, ver, c, d, str(p.relative_to(REPO))))
    brows.sort(key=lambda r: (r[1], r[0]))
    for root, ver, c, d, rel in brows:
        L.append(f"| `{root}` | {ver} | " + " | ".join(c[1:]) + f" | {d} | `{rel}` |")
    L.append("")

    OUT.write_text("\n".join(L), encoding="utf-8")
    print(f"[存檔] {OUT}")
    print(f"  A 類 {len(afs)} 份 / B 類 {len(bfs)} 份 / 合計 {len(allf)} 份")
    print("✓ 一致性檢查全過(SUMMARY 鍵吻合、每份 B 類都解析出 13 欄 all 列、找到+沒找到==GT)")


if __name__ == "__main__":
    main()
