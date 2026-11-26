#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_mvs_points_per_voxel.py — 每個 hull 表面 voxel、每個視角實際落進幾個 MVS 點;真實表面 vs 鬼影的分布。

★ 新檔(2026-11-25,使用者要求)。唯讀;寫 srp/stage4_probe/RESULT_mvs_points_per_voxel.md。
點的產生與 mvs_confirm_hull.py 完全相同:物體遮罩(kept_object_masks 聯集 − 手臂剪影)內每個像素依
  mvsanywhere/<場>/r1280_dr 的估計深度反投影一點,floor 落到 voxel(只算落點,不含鄰居)。
GT 實體(只用於評估):eval_mesh.solid_mesh_occ(use_cache=False);真實 = 表面 voxel 在 GT 實體內,鬼影 = 不在。
報告:
  (1) 有點落進的 (voxel, 視角) 配對:每配對點數的分位數,真實 vs 鬼影;
  (2) 每個表面 voxel:有點的視角數、全部視角點數合計、單一視角最多點數 的分位數,真實 vs 鬼影;
  (3) 規則「≥k 點的視角數 ≥2」在 k = 1, 2, 5, 10, 20 下的 真實被標記比例 / 鬼影被誤標記比例(k=1 即現行 mvsconfirm0)。
用法:./diag_mvs_points_per_voxel.py <場> [...]
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
EVAL = REPO / "data" / "eval"
sys.path.insert(0, str(REPO / "srp" / "io")); sys.path.insert(0, str(REPO / "srp" / "stage2_instances"))
import camera as cam          # noqa: E402
import masks as MK            # noqa: E402
import eval_mesh as EM        # noqa: E402

HULL = "srp_hull_mv2_v12_am1"
KS = (1, 2, 5, 10, 20)


def scene_counts(sc):
    hz = np.load(EVAL / HULL / sc / "hull.npz")
    occ = hz["occupancy"].astype(bool); surf = hz["surface"].astype(bool) & occ
    gm = hz["grid_min"].astype(float); vs = float(hz["voxel_size"]); shape = np.array(occ.shape)
    sidx = np.full(occ.shape, -1, np.int64); vox = np.array(np.nonzero(surf)).T; sidx[tuple(vox.T)] = np.arange(len(vox))
    mdir = EVAL / "mvsanywhere" / sc / "r1280_dr"; meta = json.loads((mdir / "meta.json").read_text(encoding="utf-8"))
    sdir = REPO / "data" / "captures_fast" / f"multi_{sc.split('_')[0]}" / sc
    cnt = np.zeros((len(vox), len(meta["views"])), np.int32)
    for vi, v in enumerate(meta["views"]):
        d = np.load(mdir / f"depth_{v}.npy"); H, W = d.shape
        fg = np.zeros((H, W), bool)
        for b, _ in MK.kept_object_masks(EVAL / "mobilesamv2_fast" / sc / v):
            fg |= b
        ap = EVAL / "srp_arm_masks" / sc / f"{v}_arm.png"
        if ap.is_file():
            fg &= ~(cv2.imread(str(ap), 0) > 127)
        ok = fg & np.isfinite(d) & (d > 0)
        C, Rb = cam.load_pose(sdir / f"{v}_pose.json"); Rw, t = cam.pose_to_w2c(C, Rb); K = cam.intrinsics(W, H)
        vv, uu = np.nonzero(ok); z = d[vv, uu]
        Xc = np.stack([(uu + 0.5 - K[0, 2]) / K[0, 0] * z, (vv + 0.5 - K[1, 2]) / K[1, 1] * z, z], 1)
        ix = np.floor(((Xc - t) @ Rw - gm) / vs).astype(int)
        inb = np.all((ix >= 0) & (ix < shape), 1); ix = ix[inb]
        s = sidx[tuple(ix.T)]; s = s[s >= 0]
        cnt[:, vi] = np.bincount(s, minlength=len(vox))
    g = EM.solid_mesh_occ(sc, gm, vs, occ.shape, use_cache=False); gs = np.zeros_like(occ)
    for m in g.values():
        gs |= m
    return cnt, gs[tuple(vox.T)]


def pct(a, ps=(10, 25, 50, 75, 90)):
    return " | ".join(f"{np.percentile(a, p):.0f}" for p in ps) if len(a) else " | ".join("—" for _ in ps)


def main():
    scenes = sys.argv[1:]
    C, T = [], []
    for sc in scenes:
        c, t = scene_counts(sc); C.append(c); T.append(t)
    C = np.concatenate(C); T = np.concatenate(T)
    L = ["# 每個 hull 表面 voxel、每個視角落進幾個 MVS 點:真實 vs 鬼影\n",
         f"- 產生:`srp/stage4_probe/diag_mvs_points_per_voxel.py`,{datetime.now().isoformat(timespec='seconds')};{len(scenes)} 場:{scenes[0]} ~ {scenes[-1]}。",
         "- 點 = 物體遮罩內每像素依 MVSAnywhere 估計深度(1280×720、深度範圍 = hull bbox)反投影,只算落點 voxel(同 mvs_confirm_hull.py --neigh 0)。",
         f"- 表面 voxel {len(T)} 個:真實(GT 實體內){int(T.sum())}、鬼影 {int((~T).sum())}(GT 實體取樣未固定種子,邊界可能差 1–2 個)。\n",
         "## 1. 有點落進的 (voxel, 視角) 配對,每配對點數\n",
         "| 類別 | 配對數 | p10 | p25 | 中位 | p75 | p90 |", "|---|---|---|---|---|---|---|"]
    for name, m in (("真實", T), ("鬼影", ~T)):
        x = C[m]; x = x[x > 0]
        L.append(f"| {name} | {len(x)} | {pct(x)} |")
    L += ["\n## 2. 每個表面 voxel\n",
          "| 類別 | 量 | p10 | p25 | 中位 | p75 | p90 |", "|---|---|---|---|---|---|---|"]
    for name, m in (("真實", T), ("鬼影", ~T)):
        L.append(f"| {name} | 有點的視角數 | {pct((C[m] > 0).sum(1))} |")
        L.append(f"| {name} | 12 視角點數合計 | {pct(C[m].sum(1))} |")
        L.append(f"| {name} | 單一視角最多點數 | {pct(C[m].max(1))} |")
    L += ["\n## 3. 規則「≥k 點的視角數 ≥ 2」\n",
          "| k(每視角至少幾點) | 標記數 | 真實表面被標記比例(越高越好) | 鬼影被誤標記比例(越低越好) | 標記中真實的比例 |",
          "|---|---|---|---|---|"]
    for k in KS:
        mk = (C >= k).sum(1) >= 2
        L.append(f"| {k} | {int(mk.sum())} | {mk[T].mean():.3f} | {mk[~T].mean():.3f} | {T[mk].mean():.3f} |")
    L.append("\n- k=1 即現行 `srp_hull_mvsconfirm0_am1` 的規則。這張表只是同一份點數資料換門檻讀出,不是逐格搜尋參數;要不要換門檻由使用者決定。")
    (HERE / "RESULT_mvs_points_per_voxel.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
