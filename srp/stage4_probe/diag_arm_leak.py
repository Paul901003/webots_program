#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_arm_leak.py — 量「FK 手臂剪影沒蓋到的夾爪像素」在下游造成什麼。

★ 新檔(2026-10-12)。診斷用,**不碰任何既有 root**,不改任何管線程式碼。

背景(實測):FK 剪影(`data/eval/srp_arm_masks`)只蓋到影像裡實際可見夾爪的約 35%
  (3 場 × 12 視角:可見夾爪 549474 px / 交集 192510 px)。本檔量它的後果。

⚠ **可見夾爪偵測器是本檔為了診斷臨時寫的,不是管線的一部分**:
  灰階 < DARK_THR 的 8-連通元件,取 bbox 觸及最下排且面積 > MIN_AREA 者。
  依賴「夾爪是黑的(實測灰階中位 10)、桌面是灰的(191)」,只在這份模擬資料成立。

三層:
  ① SAM 層:每張 kept 遮罩落在漏掉區 U 的比例 > 0.5 → 判定「這張遮罩主要是漏掉的夾爪」
  ② hull 層:產修正剪影 arm_fixed = FK ∪ G,用 ARM_MASK_ROOT 重雕 hull(參數與正式完全相同,
     唯一變因是剪影),比 occupancy 體素數
  ③ 實例層:現行 instances 的每個實例投影到 12 視角,算它落在 U 的比例

用法: ./srp/stage4_probe/diag_arm_leak.py [--stage 1|2|3|all] [--n 4]
輸出: data/eval/srp_arm_masks_fixed/、data/eval/srp_hull_armfix_diag/、
      srp/stage4_probe/RESULT_arm_leak.md
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "srp" / "io"))
import camera as CAM            # noqa: E402
import masks as MK              # noqa: E402
import viewpoints as VP         # noqa: E402

CAP = REPO / "data" / "captures_fast"
ARM = REPO / "data" / "eval" / "srp_arm_masks"
ARMFIX = REPO / "data" / "eval" / "srp_arm_masks_fixed"
SAM = REPO / "data" / "eval" / "mobilesamv2_fast"
HULL = REPO / "data" / "eval" / "srp_hull_mv2_v12_am1"
HULLFIX = REPO / "data" / "eval" / "srp_hull_armfix_diag"
SEM = {g: REPO / "data" / "eval" / f"srp_hull_semcluster_reNNfpSd_am1_{g}" for g in ("nb", "occb", "stkb")}
DARK_THR, MIN_AREA = 60, 500
VIEWS = sorted(VP.selected_view_names(12))


def scenes(n):
    out = []
    for g in ("nb", "occb", "stkb"):
        for i in range(1, n + 1):
            s = f"{g}3_scene{i:04d}"
            if (CAP / f"multi_{g}3" / s).is_dir():
                out.append((g, s))
    return out


def gripper_mask(img):
    """可見夾爪:暗連通元件中 bbox 觸及最下排且夠大者。★ 診斷用自製偵測器。"""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H = g.shape[0]
    n, lab, st, _ = cv2.connectedComponentsWithStats((g < DARK_THR).astype(np.uint8), 8)
    out = np.zeros(g.shape, bool)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if a > MIN_AREA and y + h >= H:
            out |= (lab == i)
    return out


def per_view(g, sc, v):
    img = cv2.imread(str(CAP / f"multi_{g}3" / sc / f"{v}.png"))
    fk = cv2.imread(str(ARM / sc / f"{v}_arm.png"), 0) > 127
    if img is None or fk is None:
        raise SystemExit(f"[FAIL] 缺 {sc}/{v}")
    G = gripper_mask(img)
    return img, fk, G, (G & ~fk)


def stage1(scs, L):
    L += ["## ① SAM 層:漏掉的夾爪有沒有變成遮罩\n",
          f"**判定**:kept 遮罩 m 滿足 `|m ∩ U| / |m| > 0.5` → 「主要是漏掉的夾爪」。"
          f"U = 可見夾爪 − FK 剪影。分母 = 該視角 `kept_object_masks` 的遮罩數。\n",
          "| 場景 | 視角數 | kept 遮罩 | 夾爪遮罩(>0.5) | 比例 | 這些遮罩的像素合計 |",
          "|---|---|---|---|---|---|"]
    T = [0, 0, 0, 0]
    for g, sc in scs:
        nv = nk = nd = npx = 0
        for v in VIEWS:
            _, fk, G, U = per_view(g, sc, v)
            nv += 1
            for m, name in MK.kept_object_masks(SAM / sc / v):
                nk += 1
                a = int(m.sum())
                if a and (m & U).sum() / a > 0.5:
                    nd += 1; npx += a
        L.append(f"| {sc} | {nv} | {nk} | **{nd}** | {100*nd/max(nk,1):.2f}% | {npx} |")
        T[0] += nv; T[1] += nk; T[2] += nd; T[3] += npx
    L.append(f"| **合計** | {T[0]} | {T[1]} | **{T[2]}** | **{100*T[2]/max(T[1],1):.2f}%** | {T[3]} |")
    L.append("")
    return T


def stage2_build(scs, L):
    """產修正剪影 arm_fixed = FK ∪ G。"""
    n = 0
    for g, sc in scs:
        d = ARMFIX / sc; d.mkdir(parents=True, exist_ok=True)
        for v in VIEWS:
            _, fk, G, _ = per_view(g, sc, v)
            cv2.imwrite(str(d / f"{v}_arm.png"), ((fk | G).astype(np.uint8)) * 255)
            n += 1
    L += [f"修正剪影 `arm_fixed = FK ∪ 可見夾爪` 已產 {n} 張 → `data/eval/srp_arm_masks_fixed/`\n"]
    return n


def stage2_cmp(scs, L):
    L += ["## ② hull 層:前景多算了夾爪,hull 多出多少體素\n",
          "**重雕**:`run_scene.py --num-views 12 --allow-miss 1`,`SAM_ROOT`/`CAPTURES_ROOT` 與正式相同,"
          "**唯一變因是 `ARM_MASK_ROOT`**(正式 `srp_arm_masks` → 診斷 `srp_arm_masks_fixed`)。\n",
          "| 場景 | 正式 hull 體素 | 修正後體素 | 差 | 變化 |", "|---|---|---|---|---|"]
    tot = [0, 0]
    for g, sc in scs:
        a = np.load(HULL / sc / "hull.npz")["occupancy"]
        b = np.load(HULLFIX / sc / "hull.npz")["occupancy"]
        na, nb = int(a.sum()), int(b.sum())
        tot[0] += na; tot[1] += nb
        L.append(f"| {sc} | {na} | {nb} | {nb-na:+d} | {100*(nb-na)/max(na,1):+.2f}% |")
    L.append(f"| **合計** | {tot[0]} | {tot[1]} | {tot[1]-tot[0]:+d} | "
             f"**{100*(tot[1]-tot[0])/max(tot[0],1):+.2f}%** |")
    L.append("")
    return tot


def stage3(scs, L):
    L += ["## ③ 實例層:有沒有實例是夾爪\n",
          "**作法**:現行 `instances.npz` 的每個實例,其表面體素投影到 12 視角,"
          "算落在 U(漏掉的夾爪)的像素比例。分母 = 該實例所有視角的投影像素總數。\n",
          "| 場景 | 實例數 | 最高落在 U 的比例 | 該實例體素 | >20% 的實例數 |", "|---|---|---|---|---|"]
    for g, sc in scs:
        f = SEM[g] / sc / "instances.npz"
        if not f.is_file():
            L.append(f"| {sc} | — | — | — | (無 instances) |"); continue
        z = np.load(f); lab = z["labels"]; gm = z["grid_min"]; vs = float(z["voxel_size"])
        Us = {v: per_view(g, sc, v)[3] for v in VIEWS}
        ids = sorted(set(np.unique(lab)) - {0})
        best = (0.0, None, 0); n20 = 0
        for i in ids:
            idx = np.argwhere(lab == i)
            P = gm + (idx + 0.5) * vs
            hit = tot = 0
            for v in VIEWS:
                pj = json.loads((CAP / f"multi_{g}3" / sc / f"{v}_pose.json").read_text())
                C, Rb = CAM.load_pose(CAP / f"multi_{g}3" / sc / f"{v}_pose.json")
                Rw, t = CAM.pose_to_w2c(C, Rb)
                K = CAM.intrinsics(1280, 720)
                X = P @ Rw.T + t
                ok = X[:, 2] > 1e-6
                uv = (X[ok] @ K.T); uv = uv[:, :2] / uv[:, 2:3]
                u = np.round(uv[:, 0]).astype(int); w_ = np.round(uv[:, 1]).astype(int)
                inb = (u >= 0) & (u < 1280) & (w_ >= 0) & (w_ < 720)
                tot += int(inb.sum()); hit += int(Us[v][w_[inb], u[inb]].sum())
            r = hit / max(tot, 1)
            if r > 0.2: n20 += 1
            if r > best[0]: best = (r, int(i), len(idx))
        L.append(f"| {sc} | {len(ids)} | **{100*best[0]:.1f}%**(inst {best[1]}) | {best[2]} | {n20} |")
    L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all")
    ap.add_argument("--n", type=int, default=4)
    a = ap.parse_args()
    scs = scenes(a.n)
    L = ["# FK 手臂剪影漏掉的夾爪:下游影響\n",
         f"產生腳本:`srp/stage4_probe/diag_arm_leak.py`  場景 {len(scs)} 場"
         f"({'、'.join(s for _, s in scs)})\n",
         f"⚠ **可見夾爪偵測器是本檔自製的診斷工具**(灰階 < {DARK_THR} 的連通元件、"
         f"bbox 觸下緣、面積 > {MIN_AREA}),**不是管線的一部分**,只在「夾爪黑/桌面灰」的模擬資料成立。\n"]
    if a.stage in ("1", "all"):
        stage1(scs, L)
    if a.stage in ("2build", "all"):
        stage2_build(scs, L)
    if a.stage in ("2cmp", "all"):
        stage2_cmp(scs, L)
    if a.stage in ("3", "all"):
        stage3(scs, L)
    print("\n".join(L))
    if a.stage != "all":
        print("[註] 只有 --stage all 會寫檔(避免分段寫入造成重複標題);本次只印不存。")
        return
    out = REPO / "srp" / "stage4_probe" / "RESULT_arm_leak.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[存檔] {out}")


if __name__ == "__main__":
    main()
