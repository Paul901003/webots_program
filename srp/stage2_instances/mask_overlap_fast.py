"""mask_overlap_fast.py — 遮罩兩兩重疊像素數的快速算法(「多格編號」)與等價的挖洞函式。

★ 新檔(2026-12-17)。程式碼逐字複製自 arm worktree:
  /home/cho/webots_program_arm/llm_label/experiments/e2e_single_session_20261209/wrap/fast_patches_v2.py
  (arm worktree 分支 arm-ros2-capture commit a81849c,本機未 push;robotic_arm session 12-16 寫;方法比較見同目錄 RESULT_mask_overlap_methods_20261216.md)。使用者 12-17 選「B:複製進 repo、驗證相同才用」。
多格編號:只處理至少屬於一張遮罩的像素,每個像素依遮罩順序記下它屬於哪幾張(第 k 格 = 它所屬的第 k 張),
  每個像素把自己的編號兩兩配對、該對計數 +1 → 每對遮罩的重疊像素數(整數,與逐像素 AND 再加總完全相同)。
donut_masks_slots:= voxel_sem_cluster_donut.donut_masks,只把 (masks[i]&masks[j]).sum() 換成上面的重疊數;判定式、門檻、挖洞順序照抄。
本 repo 的等價驗證:srp/stage5_gnn/diag_premask_same_sem.py --verify(逐視角比對挖洞輸出與逐邊特徵)。
"""
import numpy as np


def overlap_counts(masks):
    """回傳 n×n int64：[i,j]＝遮罩 i、j 同時為真的像素數；對角線＝各遮罩面積。"""
    n = len(masks)
    if n == 0:
        return np.zeros((0, 0), np.int64)
    P = masks[0].size
    hit = [np.flatnonzero(m.reshape(-1)) for m in masks]
    I = np.zeros((n, n), np.int64); I[np.diag_indices(n)] = [len(p) for p in hit]
    allp = np.concatenate(hit)
    if len(allp) == 0:
        return I
    K = int(np.bincount(allp, minlength=P).max())
    if K < 2:
        return I
    cnt = np.zeros(P, np.int32); S = np.full((K, P), -1, np.int64)
    for i, p in enumerate(hit):            # 依遮罩編號由小到大填格 → 同一像素第 a 格編號 < 第 b 格（a<b）
        S[cnt[p], p] = i; cnt[p] += 1
    S = S[:, cnt >= 2]                     # 只屬於 1 張的像素沒有配對
    U = np.zeros(n * n, np.int64)
    for a in range(K):
        for b in range(a + 1, K):
            v = S[b] >= 0                  # 有第 b 格就一定有第 a 格
            U += np.bincount(S[a][v] * n + S[b][v], minlength=n * n)
    U = U.reshape(n, n)
    return I + U + U.T


def donut_masks_slots(masks, thr):
    n = len(masks)
    areas = [int(m.sum()) for m in masks]
    out = [m.copy() for m in masks]
    if n == 0:
        return out
    inter = overlap_counts(masks)
    for i in range(n):
        for j in range(n):
            if i == j or areas[j] == 0:
                continue
            if areas[i] > areas[j] and inter[i, j] / areas[j] >= thr:
                out[i] = out[i] & (~masks[j])
    return out
