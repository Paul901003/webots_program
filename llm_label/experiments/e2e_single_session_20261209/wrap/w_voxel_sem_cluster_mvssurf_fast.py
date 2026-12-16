#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_voxel_sem_cluster_mvssurf_fast.py — ＝w_voxel_sem_cluster_mvssurf.py，只加兩處計算加速、結果不變（★ 新檔 2026-12-16，SPEC_R8c_home_return.md §7.13；原包裝與 srp 原檔不動）：
  (1) donut_masks 的兩兩交集改位元打包一次算（原：每對 (masks[i]&masks[j]).sum()，r8_20261216_060210 計 4.10 s）；
  (2) kept_object_masks 同視角只讀一次（原：donut_feats 再讀一次且結果未用，共 2.49 s）。驗證：輸出與原包裝逐一比對（見 SPEC）。
原說明：w_voxel_sem_cluster_mvssurf.py — 包裝 srp/stage2_instances/voxel_sem_cluster_mvssurf.py（原檔不改）。★ 新檔（2026-12-09，SPEC_stage2_perception.md）。
env 路徑全指向 E2E_RUN/data；原檔寫死的 REPO/data/eval（修正殼、MVS 深度）與 OUT_ROOT 改成 E2E_RUN/data/eval。
設定照舊產物 build_meta：MASK_ERODE=2、sem_thr 0.4、n_views 12、其餘預設。
與原檔 main 的差別：原檔 hull 缺會 [skip]、例外只印 [err] 繼續；這裡直接呼叫 process，並斷言輸出存在（fail loud）。
CLIP 甜甜圈特徵快取 clip_donut_feats.npy 寫在 E2E_RUN 的 mobilesamv2_fast 下（不碰舊快取）。用法：<場...>"""
import os, sys
from pathlib import Path
RUN = Path(os.environ["E2E_RUN"]).resolve(); EV = RUN / "data" / "eval"
os.environ.update(CAPTURES_ROOT=str(RUN / "data" / "captures_fast"), SAM_ROOT=str(EV / "mobilesamv2_fast"),
                  HULL_ROOT=str(EV / "srp_hull_mv2_v12_am1"), ARM_MASK_ROOT=str(EV / "srp_arm_masks"),
                  MVSSURF_ROOT="srp_hull_mvssurf_r640f16_am1", MASK_ERODE="2")
for k in ("FORCE", "FORCE_FEAT", "MIN_VOX", "NEST_THR", "DROP_ARM", "ARM_DROP_THR", "DEBIAS", "VOTE", "OUT_ROOT"):
    if k in os.environ: raise SystemExit(f"不接受外部 env {k}（照舊產物設定）")
sys.path.insert(0, "/home/cho/webots_program/srp/stage2_instances")
import voxel_sem_cluster_mvssurf as M   # noqa: E402
M.REPO = RUN; M.OUT_ROOT = EV / "srp_hull_semclusterMVSSe2_r640f16_am1_nb"

# ── fast：兩處只改計算方式、不改結果（SPEC_R8c_home_return.md §7.13）──
import numpy as np   # noqa: E402
_MK = M.MK; _orig_kept = _MK.kept_object_masks; _KCACHE = {}


def _kept_once(view_dir, max_frac=0.5, border_frac=0.2):
    """同一視角同參數只讀一次遮罩檔（原流程 semantic_cluster 與 donut_feats 各讀一次，後者結果 all_km 未使用）。回傳同一 list（呼叫端不就地修改）。"""
    k = (str(Path(view_dir).resolve()), max_frac, border_frac)
    if k not in _KCACHE:
        _KCACHE[k] = _orig_kept(view_dir, max_frac, border_frac)
    return _KCACHE[k]


def _donut_masks_fast(masks, thr=M.NEST_THR):
    """＝voxel_sem_cluster_donut.donut_masks，交集像素數改為位元打包後一次算（整數完全相同），判定式與挖洞順序照抄原檔。"""
    n = len(masks)
    areas = [int(m.sum()) for m in masks]
    out = [m.copy() for m in masks]
    if n == 0:
        return out
    Pk = np.stack([np.packbits(m.reshape(-1)) for m in masks])
    for i in range(n):
        inter = np.bitwise_count(Pk[i] & Pk).sum(axis=1, dtype=np.int64)
        for j in range(n):
            if i == j or areas[j] == 0:
                continue
            if areas[i] > areas[j] and inter[j] / areas[j] >= thr:
                out[i] = out[i] & (~masks[j])
    return out


_MK.kept_object_masks = _kept_once; M.donut_masks = _donut_masks_fast
assert M.MASK_ERODE == 2.0 and M.MIN_VOX == 50 and M.NEST_THR == 0.8 and M.DROP_ARM and M.DEBIAS
for sc in sys.argv[1:]:
    g = sc.split("_")[0].rstrip("0123456789")
    M.OUT_ROOT = EV / f"srp_hull_semclusterMVSSe2_r640f16_am1_{g}"
    if (M.OUT_ROOT / sc).exists(): raise FileExistsError(M.OUT_ROOT / sc)
    M.process(sc, 12, 0.4); _KCACHE.clear()
    if not (M.OUT_ROOT / sc / "instances.npz").is_file(): raise SystemExit(f"{sc} 沒有輸出")
