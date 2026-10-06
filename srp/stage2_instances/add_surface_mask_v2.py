#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""add_surface_mask_v2.py — v2 = add_surface_mask.py 的【壓縮 + 原子寫入】版。

★ 新檔,原 add_surface_mask.py 不動。surface 的定義、計算方式完全相同
  (occupied 且非「6 面鄰居全滿」),已驗證兩版輸出逐 key 完全一致。

v1 的兩個問題(2026-10-04 實測):
  1. 用 np.savez(**不壓縮**)→ 同一個 hull.npz 從 10.7 KB 膨脹到 4023.4 KB(276 倍)。
     nb+occb 的 3336 個檔會吃掉 12.80 GB;改 savez_compressed 只要 0.05 GB。
     stkb 已被 v1 膨脹成 5.99 GB(1562 × 4 MB),本檔可用來重壓回收。
  2. 直接覆寫同一路徑,非原子 → 中途當掉/磁碟滿/Ctrl-C 會留半截檔,hull 得重雕(GPU 工作)。

v2 的寫法:
  np.savez_compressed(path.tmp) → np.load 驗證(可讀、key 齊全、surface 內容相符)
  → os.replace(tmp, path)(POSIX 原子 rename,同檔案系統)
  中途失敗則原檔完好,只留 .tmp。

讀取端【完全不用改】:np.load() 自動處理壓縮。實測讀取最壞每次多 1 ms。

fail-loud:
  - 缺 occupancy → raise
  - surface 佔 occupancy 比例不在 1%~99% → raise(異常形狀)
  - 寫出後驗證失敗 → raise 並刪掉 .tmp,不動原檔

用法: ./add_surface_mask_v2.py [scene|group|(空=該 root 全部)] [--root srp_hull_mv2_v12_am1]
                               [--recompress-only]  只重壓已有 surface 的檔,不重算
"""
import argparse
import glob
import os
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_erosion, generate_binary_structure

REPO = Path(__file__).resolve().parents[2]
_ST6 = generate_binary_structure(3, 1)   # 6-鄰居(只面相鄰,不含對角)


def surface_of(occ):
    """occ(bool 3D)→ 表面 voxel bool:occupied 且非「6 面鄰居全滿」。與 v1 相同。"""
    occ = occ.astype(bool)
    return occ & ~binary_erosion(occ, structure=_ST6)


def add(npz_path, recompress_only=False):
    """回 (occupied, surface, 原大小, 新大小)。原子寫入 + 壓縮。"""
    p = Path(npz_path)
    old_size = p.stat().st_size
    z = dict(np.load(p))
    if "occupancy" not in z:
        raise KeyError(f"{p}: 缺 occupancy,不是合法的 hull.npz")
    occ = z["occupancy"].astype(bool)
    if recompress_only:
        if "surface" not in z:
            raise KeyError(f"{p}: --recompress-only 但沒有 surface")
        surf = z["surface"].astype(bool)
    else:
        surf = surface_of(occ)
        z["surface"] = surf.astype(np.uint8)
    no, ns = int(occ.sum()), int(surf.sum())
    if no == 0:
        raise ValueError(f"{p}: occupancy 全空")
    frac = ns / no
    if not (0.01 <= frac <= 0.99):
        raise ValueError(f"{p}: surface/occupancy = {frac:.4f} 不在 1%~99%,形狀異常")
    # ★ np.savez_compressed 會自動補 .npz,所以暫存檔名必須已經以 .npz 結尾,
    #   否則會寫到 hull.npz.tmp.npz(2026-10-04 實測踩到,fail-loud 擋下、原檔未損)
    tmp = p.with_name(p.stem + ".tmp.npz")      # hull.npz → hull.tmp.npz
    try:
        np.savez_compressed(tmp, **z)
        # ★ 驗證暫存檔:可讀、key 齊全、surface 與剛算的相同
        zz = np.load(tmp)
        missing = set(z) - set(zz.files)
        if missing:
            raise ValueError(f"{tmp}: 寫出後缺 key {missing}")
        if not np.array_equal(zz["surface"].astype(bool), surf):
            raise ValueError(f"{tmp}: 寫出後 surface 與計算值不符")
        if not np.array_equal(zz["occupancy"].astype(bool), occ):
            raise ValueError(f"{tmp}: 寫出後 occupancy 被改動")
        new_size = tmp.stat().st_size
        os.replace(tmp, p)          # POSIX 原子 rename
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return no, ns, old_size, new_size


def resolve(base, targets):
    if not targets:
        return sorted(glob.glob(str(base / "*_scene*/hull.npz")))
    out = []
    for t in targets:
        if "scene" in t:
            out.append(str(base / t / "hull.npz"))
        else:
            out += sorted(glob.glob(str(base / f"{t}_scene*/hull.npz")))
    return sorted(set(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--root", default="srp_hull_mv2_v12_am1")
    ap.add_argument("--recompress-only", action="store_true",
                    help="只重壓已有 surface 的檔(不重算 surface)")
    ap.add_argument("--skip-existing", action="store_true",
                    help="已有 surface 的檔跳過(不重算也不重壓)")
    a = ap.parse_args()
    base = REPO / "data" / "eval" / a.root
    paths = resolve(base, a.targets)
    if not paths:
        raise SystemExit(f"[空] {base} 底下沒有符合的 hull.npz(targets={a.targets})")
    print(f"root={a.root}  待處理 {len(paths)} 個 hull.npz"
          f"{'  (僅重壓)' if a.recompress_only else ''}", flush=True)
    n = 0; skipped = 0; so = sn = 0
    for i, p in enumerate(paths, 1):
        if not Path(p).is_file():
            raise FileNotFoundError(p)          # fail loud,不靜默跳過
        if a.skip_existing and "surface" in np.load(p).files:
            skipped += 1; continue
        no, ns, os_, nsz = add(p, a.recompress_only)
        n += 1; so += os_; sn += nsz
        if len(paths) <= 3:
            print(f"  {Path(p).parent.name}: occupied {no} → surface {ns} "
                  f"({ns/max(no,1)*100:.0f}%)  {os_/1024:.1f} KB → {nsz/1024:.1f} KB")
        if i % 200 == 0:
            print(f"  [{i}/{len(paths)}] 已處理 {n},跳過 {skipped},"
                  f"大小 {so/1048576:.0f} MB → {sn/1048576:.0f} MB", flush=True)
    print(f"\n完成:處理 {n} 個、跳過 {skipped} 個")
    if n:
        print(f"總大小 {so/1048576:.1f} MB → {sn/1048576:.1f} MB "
              f"(省 {(so-sn)/1048576:.1f} MB,{so/max(sn,1):.1f} 倍)")
    # 殘留 .tmp 檢查
    leftover = sorted(glob.glob(str(base / "*_scene*/hull.tmp.npz")))
    if leftover:
        raise RuntimeError(f"有 {len(leftover)} 個殘留 .tmp,例:{leftover[:3]}")
    print("無殘留 .tmp ✓")


if __name__ == "__main__":
    main()
