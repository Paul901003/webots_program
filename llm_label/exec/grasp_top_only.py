"""grasp_top_only.py — 夾取只留正上方 θ 90°（SPEC_grasp_top_only.md；使用者 2026-11-23「是」）。★ 新檔；舊檔不改。
grasp_lazy_approach.grasp_lazy_approach 呼叫 GG.candidates（GG＝grasp_gen），角度在呼叫時讀模組全域 grasp_gen.THETAS → 設成 (90.0,)。
patch() 斷言：GLA 用的 GG 就是 grasp_gen；原值是 (90, 75, 60, 45)；設定後對測試方塊產生的候選 theta 全為 90 且有 2 軸。
"""
import numpy as np


def patch():
    import grasp_gen as GG
    import grasp_lazy_approach as GLA
    if GLA.GG is not GG:
        raise RuntimeError("grasp_lazy_approach 的 GG 不是 grasp_gen")
    if tuple(GG.THETAS) != (90.0, 75.0, 60.0, 45.0):
        raise RuntimeError(f"THETAS 原值不符：{GG.THETAS}")
    GG.THETAS = (90.0,)
    import trimesh
    m = trimesh.creation.box((0.06, 0.04, 0.05)); m.apply_translation([0.35, 0.0, 0.025])
    cs = [c for c in GG.candidates(m, m.centroid)[0] if "skipped" not in c]
    if not cs or any(c["theta"] != 90.0 for c in cs) or sorted({c["axis"] for c in cs}) != ["long", "short"]:
        raise RuntimeError(f"θ90 候選檢查不過：{[(c['axis'], c['theta']) for c in cs]}")
    if any(abs(float(np.dot(c["u"], [0, 0, -1.0])) - 1.0) > 1e-9 for c in cs):
        raise RuntimeError("θ90 候選的 u 不是正下方")
