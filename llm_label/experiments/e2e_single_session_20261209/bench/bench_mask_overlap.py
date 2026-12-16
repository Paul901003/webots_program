#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""bench_mask_overlap.py — 四種「遮罩兩兩重疊像素數」做法的正確性與計時比較（RESULT_mask_overlap_methods_20261216.md）。★ 新檔 2026-12-16。
拿什麼：<run>/data/eval/mobilesamv2_fast/<場>/view_*（srp/io/masks.kept_object_masks，同管線）、<run>/data/captures_fast 照片。
做什麼：每視角四種做法各算一次（計時含各自前處理），比對每對重疊數與原版相同（全 n×n），再畫兩張圖、寫 JSON（含 build_meta）。
用法：bench_mask_overlap.py <run 目錄> <場> <輸出前綴>"""
import json, os, sys, time, glob, platform
from datetime import datetime
from pathlib import Path
import numpy as np, cv2, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import ListedColormap
sys.path.insert(0, "/home/cho/webots_program/srp/io"); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "wrap"))
import masks as MK, fast_patches_v2 as F2   # noqa: E402
RUN, SC, OUT = Path(sys.argv[1]).resolve(), sys.argv[2], Path(sys.argv[3]).resolve()
VD = RUN / "data" / "eval" / "mobilesamv2_fast" / SC
V = sorted(p.name for p in VD.glob("view_*")); D = {v: [m for m, _ in MK.kept_object_masks(VD / v)] for v in V}


def m_orig(ms):      # 原版：只算管線實際算的配對（i 比 j 大，同 donut_masks 的短路條件），每對逐像素 AND 再加總
    n = len(ms); a = [int(m.sum()) for m in ms]; I = np.zeros((n, n), np.int64)
    for i in range(n):
        for j in range(n):
            if i != j and a[j] and a[i] > a[j]: I[i, j] = (ms[i] & ms[j]).sum()
    return I


def ref_full(ms):    # 正確性參考：全 n×n 逐像素 AND（不計時）
    n = len(ms); return np.array([[int((ms[i] & ms[j]).sum()) for j in range(n)] for i in range(n)], np.int64)


def m_bits(ms):      # bit 壓縮（fast_patches.donut_masks_fast 的算法）
    Pk = np.stack([np.packbits(m.reshape(-1)) for m in ms]); return np.stack([np.bitwise_count(Pk[i] & Pk).sum(1, dtype=np.int64) for i in range(len(ms))])


def m_matmul(ms):    # 矩陣乘法（float32；計數 ≤ 921600 < 2^24 可精確表示）
    M = np.stack([m.reshape(-1) for m in ms]).astype(np.float32); return np.rint(M @ M.T).astype(np.int64)


def m_slots(ms):     # 多格編號（fast_patches_v2.overlap_counts，正式流程用）
    return F2.overlap_counts(ms)


F = [(m_orig, "原版：每對逐像素 AND", "#257de0"), (m_bits, "bit 壓縮", "#f47230"), (m_matmul, "矩陣乘法", "#00b894"), (m_slots, "多格編號（正式流程）", "#f2a600")]
rows = []
for v in V:
    ms = D[v]; R = {}; r = dict(view=v, n_masks=len(ms))
    cov = np.sum(ms, axis=0); r.update(px_any=int((cov > 0).sum()), px_multi=int((cov >= 2).sum()), max_overlap=int(cov.max()))
    for f, _, _ in F:
        t = time.perf_counter(); R[f.__name__] = f(ms); r[f"ms_{f.__name__}"] = round((time.perf_counter() - t) * 1000, 2)
    ref = ref_full(ms); a = [int(m.sum()) for m in ms]; n = len(ms)
    use = np.array([[i != j and a[j] > 0 and a[i] > a[j] for j in range(n)] for i in range(n)], bool).reshape(n, n)
    r["same_m_orig_used_pairs"] = bool(np.array_equal(R["m_orig"][use], ref[use]))
    for f, _, _ in F[1:]:
        r[f"same_{f.__name__}"] = bool(np.array_equal(R[f.__name__], ref))   # 其餘三種算全 n×n，與參考逐格比
    rows.append(r); print(r, flush=True)
tot = {f.__name__: round(sum(r[f"ms_{f.__name__}"] for r in rows) / 1000, 3) for f, _, _ in F}
meta = dict(script=str(Path(__file__).resolve()), run=str(RUN), scene=SC, built=datetime.now().isoformat(timespec="seconds"), host=platform.node(),
            cpu_count=os.cpu_count(), numpy=np.__version__, masks="srp/io/masks.kept_object_masks（max_frac 0.5、border_frac 0.2，同管線）",
            timing="time.perf_counter，每視角每做法 1 次，含各自前處理（壓縮／攤平／建編號格）；原版只算管線實際算的配對（i 比 j 大）",
            correctness="bit／矩陣／多格與全 n×n 逐像素參考逐格比；原版在其實際算的配對上比")
OUT.parent.mkdir(parents=True, exist_ok=True)
(OUT.with_suffix(".json")).write_text(json.dumps(dict(build_meta=meta, total_s=tot, views=rows), ensure_ascii=False, indent=1))
fm.fontManager.addfont("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10, "axes.edgecolor": "#9c9c9c"})
# 圖 1：重疊程度與編號圖的資訊遺失（遮罩最多的視角）
v = max(V, key=lambda x: len(D[x])); ms = D[v]; n = len(ms); a = [int(m.sum()) for m in ms]
img = cv2.cvtColor(cv2.imread(str(next(RUN.glob(f"data/captures_fast/*/{SC}/{v}.png")))), cv2.COLOR_BGR2RGB)
cov = np.sum(ms, axis=0); lab = np.full(ms[0].shape, -1, np.int32)
for i, m in enumerate(ms): lab[(lab < 0) & m] = i
I = F2.overlap_counts(ms)
cand = [(I[i, j] / a[j], a[j], i, j) for i in range(n) for j in range(n) if i != j and a[i] > a[j] and I[i, j] / a[j] >= 0.8 and (lab == j).sum() < 0.05 * a[j]]
_, _, i, j = max(cand)
ys, xs = np.nonzero(ms[i] | ms[j]); y0, y1, x0, x1 = max(ys.min() - 40, 0), ys.max() + 40, max(xs.min() - 40, 0), xs.max() + 40
fig, ax = plt.subplots(1, 3, figsize=(13, 4.3), dpi=110)
ax[0].imshow(img); ax[0].set_title(f"照片（{SC} {v}）", fontsize=10)
seq = ListedColormap(["#b6d5f8", "#6aabf1", "#2370cd", "#0e3d7e", "#0e3d7e", "#0e3d7e"][:max(int(cov.max()), 1)])
ax[1].imshow(img, alpha=0.25); im = ax[1].imshow(np.ma.masked_equal(cov, 0), cmap=seq, vmin=0.5, vmax=cov.max() + 0.5)
cb = fig.colorbar(im, ax=ax[1], ticks=range(1, int(cov.max()) + 1), fraction=0.035); cb.set_label("此像素屬於幾張遮罩")
ax[1].set_title(f"每個像素同時屬於幾張遮罩（共 {n} 張）\n有遮罩 {int((cov>0).sum()):,} 像素，其中 ≥2 張 {int((cov>=2).sum()):,}（{(cov>=2).sum()/(cov>0).sum():.0%}）", fontsize=10)
rgb = np.ones((*ms[0].shape, 3)); rgb[ms[i]] = [0.94, 0.45, 0.19]; rgb[ms[j]] = [0.15, 0.49, 0.88]; rgb[ms[i] & ms[j]] = [0.05, 0.24, 0.5]
ax[2].imshow(img[y0:y1, x0:x1], alpha=0.35); ax[2].imshow(rgb[y0:y1, x0:x1], alpha=0.75)
ax[2].set_title(f"一對遮罩：橘＝大遮罩 #{i}（{a[i]:,} 像素）\n藍＝小遮罩 #{j}（{a[j]:,} 像素），深藍＝重疊 {int(I[i,j]):,}（{I[i,j]/a[j]:.0%}）\n單一編號圖上 #{j} 只剩 {int((lab==j).sum())} 像素 → 重疊資訊遺失", fontsize=9.5)
for x in ax: x.set_xticks([]); x.set_yticks([])
fig.tight_layout(); fig.savefig(f"{OUT}_overlap.png"); plt.close(fig)
# 圖 2：時間 vs 遮罩數
o = np.argsort([r["n_masks"] for r in rows]); fig, ax = plt.subplots(figsize=(7.5, 4.6), dpi=110)
for f, name, c in F:
    x = np.array([rows[k]["n_masks"] for k in o]); y = np.array([rows[k][f"ms_{f.__name__}"] for k in o])
    ax.plot(x, y, "-o", color=c, lw=2, ms=6, mec="white", mew=1.5)
    ax.annotate(f"{name}  12 張合計 {tot[f.__name__]:.2f} s", (x[-1], y[-1]), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9, color="#333")
same = all(r[f"same_{f.__name__}"] for r in rows for f, _, _ in F[1:]) and all(r["same_m_orig_used_pairs"] for r in rows)
ax.set_yscale("log"); ax.set_xlabel("該照片的遮罩數（張）"); ax.set_ylabel("求出所有配對重疊像素數的時間（ms，對數刻度）")
ax.set_title(f"{SC} 的 {len(V)} 張照片：四種做法的時間 vs 遮罩數（結果與原版相同：{same}）", fontsize=10)
ax.grid(True, color="#e6e6e6", lw=0.8); ax.spines[["top", "right"]].set_visible(False); ax.set_xlim(min(r["n_masks"] for r in rows) - 5, max(r["n_masks"] for r in rows) + 55)
fig.tight_layout(); fig.savefig(f"{OUT}_timing.png"); plt.close(fig)
print("合計秒數", tot, "全部相同", same)
