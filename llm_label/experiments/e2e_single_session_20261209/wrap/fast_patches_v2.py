"""fast_patches_v2.py — 遮罩兩兩重疊像素數改用「多格編號」算（★ 新檔 2026-12-16，比較見 RESULT_mask_overlap_methods_20261216.md；fast_patches.py 不改）。
多格編號：只處理至少屬於一張遮罩的像素，每個像素依遮罩順序記下它屬於哪幾張（第 k 格＝它所屬的第 k 張，編號由小到大），
每個像素把自己的編號兩兩配對、該對計數 +1 → 得到每對遮罩的重疊像素數（整數，與逐像素 AND 再加總完全相同）。
donut_masks_slots：＝voxel_sem_cluster_donut.donut_masks，只把 (masks[i]&masks[j]).sum() 換成上面的重疊數；判定式、門檻、挖洞順序照抄原檔。"""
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
