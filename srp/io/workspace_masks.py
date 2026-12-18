#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""workspace_masks.py — 遮罩去除規則(只有工作空間外),純幾何,不用深度、沒有門檻。

★ 新檔(2026-12-17,使用者定:取代 masks.kept_object_masks 的面積/碰邊界規則與 ≥50% 手臂整張丟)。
規則:工作空間外接框 8 角投影到該視角、取凸包填滿 = 工作空間遮罩;SAM 遮罩與它完全沒交集 → 去除。其餘全部保留。
  ✗ 已棄用「桌面外」(桌面 4 角投影,與它沒交集就去除):stkb3 前 20 場 240 視角,去除 222 張中 32 張 ≥50% 是 GT 物體
    (低仰角時高物體上半部在畫面上襯著背景、位在桌面地平線以上)。使用者 12-17 選只用工作空間。region_masks 仍回桌面遮罩供檢視。
幾何來源:
  工作空間 AABB = srp/stage1_hull/run_scene.py:44-46(BOX_MIN/BOX_MAX,世界座標 m)。
  桌面 = protos/blank_floor.proto:4-6(2×2×0.1 m 板,中心原點,上表面 z=0;拍攝 world 檔 ycb_supervisor_four_view_capture_multi.wbt、
         ycb_multicam_capture.wbt 皆未覆寫,run_capture_dataset.sh:46-47)。實機需另量桌子尺寸位置。
手臂:這裡不處理;投票時手臂剪影內像素不用(稽核 1.4),hull 前景照 run_scene 扣手臂剪影。
NEAR = 1e-3 m 只是避免除以 0 的數值保護(相機前方截斷面),不是判定門檻。
"""
import sys
from pathlib import Path
import numpy as np, cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import camera as cam   # noqa: E402

BOX_MIN = np.array([0.0, -0.35, 0.0]); BOX_MAX = np.array([0.7, 0.35, 0.35])
TABLE_XY = (-1.0, 1.0); TABLE_Z = 0.0
NEAR = 1e-3


def _proj(Xc, K):
    return np.stack([K[0, 0] * Xc[:, 0] / Xc[:, 2] + K[0, 2], K[1, 1] * Xc[:, 1] / Xc[:, 2] + K[1, 2]], 1)


def _clip_near(poly):
    """Sutherland–Hodgman:相機座標多邊形以 z ≥ NEAR 截斷。"""
    out = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        ia, ib = a[2] >= NEAR, b[2] >= NEAR
        if ia: out.append(a)
        if ia != ib:
            t = (NEAR - a[2]) / (b[2] - a[2]); out.append(a + t * (b - a))
    return np.array(out)


def region_masks(pose_path, W, H):
    """回 (工作空間遮罩, 桌面遮罩),bool (H,W)。"""
    C, Rb = cam.load_pose(pose_path); R, t = cam.pose_to_w2c(C, Rb); K = cam.intrinsics(W, H)
    corners = np.array([[x, y, z] for x in (BOX_MIN[0], BOX_MAX[0]) for y in (BOX_MIN[1], BOX_MAX[1]) for z in (BOX_MIN[2], BOX_MAX[2])])
    Xc = corners @ R.T + t
    if (Xc[:, 2] < NEAR).any(): raise ValueError(f"{pose_path}: 工作空間角點在相機後方,需改用截斷")
    ws = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(ws, cv2.convexHull(np.round(_proj(Xc, K)).astype(np.int32)), 1)
    lo, hi = TABLE_XY
    tc = np.array([[lo, lo, TABLE_Z], [hi, lo, TABLE_Z], [hi, hi, TABLE_Z], [lo, hi, TABLE_Z]]) @ R.T + t
    tc = _clip_near(tc)
    tb = np.zeros((H, W), np.uint8)
    if len(tc) >= 3:
        cv2.fillPoly(tb, [np.round(_proj(tc, K)).astype(np.int32)], 1)
    return ws.astype(bool), tb.astype(bool)


def filter_masks(view_dir, pose_path):
    """回 (保留 [(mask, name)], 去除 [(name, 原因)]);讀 view_dir/masks/mask_*.png 全部遮罩。"""
    ms = []
    for mp in sorted((Path(view_dir) / "masks").glob("mask_*.png")):
        m = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
        if m is None: raise ValueError(f"讀不到 {mp}")
        b = m > 127
        if b.any(): ms.append((b, mp.name))
    if not ms: return [], []
    H, W = ms[0][0].shape
    ws, tb = region_masks(pose_path, W, H)
    keep, drop = [], []
    for b, n in ms:
        (keep.append((b, n)) if (b & ws).any() else drop.append((n, "工作空間外")))
    return keep, drop
