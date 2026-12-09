#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""w_voxel_sem_cluster_mvssurf.py — 包裝 srp/stage2_instances/voxel_sem_cluster_mvssurf.py（原檔不改）。★ 新檔（2026-12-09，SPEC_stage2_perception.md）。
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
assert M.MASK_ERODE == 2.0 and M.MIN_VOX == 50 and M.NEST_THR == 0.8 and M.DROP_ARM and M.DEBIAS
for sc in sys.argv[1:]:
    g = sc.split("_")[0].rstrip("0123456789")
    M.OUT_ROOT = EV / f"srp_hull_semclusterMVSSe2_r640f16_am1_{g}"
    if (M.OUT_ROOT / sc).exists(): raise FileExistsError(M.OUT_ROOT / sc)
    M.process(sc, 12, 0.4)
    if not (M.OUT_ROOT / sc / "instances.npz").is_file(): raise SystemExit(f"{sc} 沒有輸出")
