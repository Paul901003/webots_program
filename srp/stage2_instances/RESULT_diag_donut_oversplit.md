# 診斷:semcluster 的過切是否來自 donut(父遮罩含子遮罩被挖洞)

- 產生時間:2026-10-02 02:41   git HEAD:`11a89aa`
- 程式:`srp/stage2_instances/diag_donut_oversplit.py`(唯讀,不產 root、不跑 CLIP)
- 群分類(代表群/過切群)的程式碼**逐行複製自 `match_eval_v2.py:69-131`**,不自己重寫。
- 原始輸出:`diag_donut_oversplit_base.log`;逐場:`diag_donut_oversplit_base_perscene.csv`

## 四問稽核

- **分母**:步驟 1 分母 = **64448** 個 kept 遮罩(294 場 × 12 視角 = 3528 視角);
  步驟 2 分母 = 各類群的**來源遮罩出現次數**(rep 20329、extra 8686),群數 rep **1455** / extra **1335**。
- **基準**:遮罩取得與過濾完全沿用 semcluster 設定(`MK.kept_object_masks` → `DROP_ARM=1`/`ARM_DROP_THR=0.5`
  → `donut_masks(NEST_THR=0.8)`),參數取自 `srp_hull_semcluster_reNNfpSd_am1_stkb` 的 `build_meta`。
- **provenance**:instances=`srp_hull_semcluster_reNNfpSd_am1_stkb`(`donut: true`, `nest_thr: 0.8`,
  `feat: recomputed_clip_donut`, `sem_thr: 0.4`, `n_views: 12`, `min_vox: 50`);hull=`srp_hull_mv2_v12_am1`;
  遮罩=`mobilesamv2_fast`;手臂剪影=`srp_arm_masks`;場景=`srp/nk_lowel/scenes_common294.txt`。
- **量了什麼**:(1) 巢狀遮罩頻率與父遮罩被挖掉面積比;(2) 代表群 vs 過切群的來源遮罩種類組成。
- **排除項**:GEX 在 stkb 母體為 **0 個** → 無任何排除。
- **一致性驗證**:本診斷算出 rep=**1455**、extra=**1335**,與 `match_eval_v2` 對同一 root 的
  找到=**1455**、過切群=**1335** 完全相符。

==============================================================================
## 步驟 1:donut 實際發生頻率(inst_root=srp_hull_semcluster_reNNfpSd_am1_stkb, SAM_ROOT=mobilesamv2_fast, NEST_THR=0.8, DROP_ARM=True/0.5)
場數=294  視角數(場×視角)=3528  kept 遮罩總數=64448
  子遮罩(被挖出去的)      :  43178  (67.00%)
  父遮罩(被挖洞的)        :  15085  (23.41%)
  未受影響                :   6185  ( 9.60%)
  每視角 kept 遮罩數: 平均 18.27  中位 18  min 5  max 51
  每視角子遮罩數    : 平均 12.24  中位 11  有≥1個子遮罩的視角佔比 100.0%
  父遮罩被挖掉面積比: 平均 64.1%  中位 74.7%  p90 99.3%  max 100.0%  (n=25455)

==============================================================================
## 步驟 2:代表群 vs 過切群 的來源遮罩組成
| 群分類 | 群數 | 來源遮罩數 | 子遮罩 | 被挖洞父遮罩 | 未受影響 | 查不到 |
|---|---|---|---|---|---|---|
| rep | 1455 | 20329 | 12398 (61.0%) | 5365 (26.4%) | 2566 (12.6%) | 0 (0.0%) |
| extra | 1335 | 8686 | 7800 (89.8%) | 776 (8.9%) | 110 (1.3%) | 0 (0.0%) |
| gex | 0 | 0 | — | — | — | — |

[存檔] diag_donut_oversplit_base_perscene.csv


## 判讀

**巢狀遮罩是常態,不是少數**:67.00% 的 kept 遮罩是子遮罩,**100% 的視角都至少有 1 個子遮罩**,
父遮罩被挖掉面積**中位 74.7%、p90 99.3%** → 父遮罩常只剩一圈細環,CLIP 特徵是在那圈環上算的。

**過切群顯著富集於子遮罩**:

| 來源遮罩種類 | 代表群佔比 | 過切群佔比 | 富集倍率 |
|---|---|---|---|
| 子遮罩 | 61.0% | **89.8%** | **1.47×** |
| 被挖洞父遮罩 | 26.4% | 8.9% | 0.34× |
| 未受影響 | 12.6% | 1.3% | 0.10× |

## ⚠ 這是關聯,不是因果(待驗證)

子遮罩**不管有沒有 donut 都存在**(SAM 本來就獨立輸出)。donut 改的是投票歸屬:
`voxel_sem_cluster_reassign_soliddrop.py:136-139` 是 `for mi, m in enumerate(ms): if m[y,x]: ...; break`,
**第一個覆蓋該像素的遮罩贏**,而 `enumerate` 順序 = `sorted(masks/*.png)` 檔名順序(與面積無關)。
- 無 donut:父遮罩仍覆蓋子區域,誰先出現誰贏 → 子遮罩的 cluster **可能拿不到 voxel** → 不產生過切群
- 有 donut:父遮罩不再覆蓋 → 子遮罩的 cluster **必定**拿到那塊 voxel → 若與父環不同 cluster 就是過切

要確立因果必須做 donut 關掉的 A/B(步驟 3)。`mobilesamv2_fast` 每個 view 已有
`clip_mean_feats.npy`(非 donut 的整張遮罩 CLIP),**base 的 A/B 不需重算 CLIP**;
NK 兩組只有 `clip_donut_feats.npy`,要做得重算,成本高。
