#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""mask_coverage.py — 前景聯集覆蓋率:GT 物體看得到的部分,有幾成落在 Stage1 hull 吃的前景裡。

★ 新檔(2026-10-27)。唯讀:只讀遮罩 PNG / 手臂剪影 / GT,不載任何模型、不產 data/eval/srp_* root、不改既有檔。

為什麼量這個(而不是 sam_recall_fast.py 的 recall@0.5):
  Stage1 hull 把每個視角的 kept 遮罩**聯集**成一張前景、減掉手臂剪影後雕殼(run_scene.py:50-93)。
  個別遮罩怎麼切不影響 hull,只有聯集有影響;GT 物體落在前景外的像素 → 那塊體素被雕掉、下游救不回。
  sam_recall_fast.py 量的是「原始全部遮罩中有沒有單張與 GT IoU≥0.5」,沒過 kept、沒減手臂,不是 pipeline 吃的東西。

定義(無門檻、無判定):
  對每個 (場景, 視角, YCB 物體):
    coverage = |GT_modal ∩ FG| / |GT_modal|
  FG = run_scene.view_foreground(視角目錄)(kept_object_masks 預設參數的聯集)再 & ~手臂剪影,
       **直接 import run_scene 的兩個函式**,與 Stage1 同一張前景。
  GT_modal = LABELS/<場景>/actual/annotations.json,排除 supercategory=="robot"(ur5e)。
  完全看不到(0 像素)的物體 generate_labels.py 本來就不產標註 → 不在分母。

輸入(皆為完整路徑,可用 env 覆寫):
  SAM_ROOT      預設 data/eval/mobilesamv2_fast
  ARM_MASK_ROOT 預設 data/eval/srp_arm_masks(run_scene 的預設值,本檔不改)
  CAPTURES_ROOT 預設 data/captures_fast(只在一致性檢查呼叫 run_scene.load_scene 時用)

用法:
  ./mask_coverage.py --pilot 20     先跑 20 場(分層抽樣,seed 0),輸出 pilot CSV + 終端表
  ./mask_coverage.py --all          全量 4898 場,輸出 RESULT_mask_coverage.md + CSV
輸出檔已存在就 raise,不覆蓋。
"""
import argparse
import ast
import csv
import datetime as dt
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
# ★ 必須在 import run_scene 之前設好:run_scene 在 import 時讀 env(其 SAM_ROOT 預設是舊的 sam_only)
os.environ.setdefault("SAM_ROOT", str(REPO / "data" / "eval" / "mobilesamv2_fast"))
os.environ.setdefault("CAPTURES_ROOT", str(REPO / "data" / "captures_fast"))
sys.path.insert(0, str(REPO / "srp" / "io"))
sys.path.insert(0, str(REPO / "srp" / "stage1_hull"))
import run_scene as RS                    # noqa: E402  view_foreground / load_arm_mask / load_scene
import viewpoints as VP                   # noqa: E402
from labels import LABELS                 # noqa: E402
from pycocotools import mask as mask_utils  # noqa: E402

SAM = Path(os.environ["SAM_ROOT"])
OUTD = REPO / "data" / "eval" / "_diag" / "mask_coverage"
RES = Path(__file__).resolve().parent / "RESULT_mask_coverage.md"
GROUPS = ("nb", "occb", "stkb")
NOBJ = (3, 4, 5, 6)
EXPECT = {"nb": 1696, "occb": 1640, "stkb": 1562}
N_CHECK = 20                              # 與 run_scene.load_scene 逐像素比對的場數


def global_exclude():
    """從 controllers/ycb_supervisor/config.py 以 ast 讀 GLOBAL_EXCLUDE(不 import controller 設定檔)。"""
    src = (REPO / "controllers" / "ycb_supervisor" / "config.py").read_text(encoding="utf-8")
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == "GLOBAL_EXCLUDE" for t in node.targets):
            return set(ast.literal_eval(node.value))
    raise SystemExit("[FAIL] config.py 找不到 GLOBAL_EXCLUDE")


def all_scenes():
    out = []
    for g in GROUPS:
        sc = [p.name for k in NOBJ for p in sorted(SAM.glob(f"{g}{k}_scene*")) if p.is_dir()]
        if len(sc) != EXPECT[g]:
            raise SystemExit(f"[FAIL] {g} 場數 {len(sc)} != {EXPECT[g]}")
        out += sc
    return out


def pilot_scenes(n):
    """分層抽樣:三組 × 物體數 3~6 = 12 層,每層至少 1 場,剩下的依序補;seed 0。"""
    rng = np.random.default_rng(0)
    strata = [[p.name for p in sorted(SAM.glob(f"{g}{k}_scene*"))] for g in GROUPS for k in NOBJ]
    pick = [s[int(rng.integers(len(s)))] for s in strata]
    i = 0
    while len(pick) < n:
        s = strata[i % len(strata)]
        c = s[int(rng.integers(len(s)))]
        if c not in pick:
            pick.append(c)
        i += 1
    return sorted(pick[:n])


def gt_modal(scene):
    """{view_name: [(obj_name, bool_mask)]},排除 supercategory=='robot'。"""
    d = json.loads((LABELS / scene / "actual" / "annotations.json").read_text())
    cat = {c["id"]: c for c in d["categories"]}
    vname = {im["id"]: Path(im["file_name"]).stem for im in d["images"]}
    out = defaultdict(list)
    for a in d["annotations"]:
        c = cat[a["category_id"]]
        if c.get("supercategory") == "robot":
            continue
        out[vname[a["image_id"]]].append((c["name"], mask_utils.decode(a["segmentation"]).astype(bool)))
    return out


def foreground(scene, view):
    """與 run_scene.load_scene 逐行相同的前景:view_foreground → 若手臂剪影同尺寸則 & ~arm。
    回 (fg 或 None, 狀態字串)。None = Stage1 會跳過該視角(無 kept 遮罩 或 減手臂後全空)。"""
    fg = RS.view_foreground(SAM / scene / view)
    if fg is None:
        return None, "no_kept"
    arm = RS.load_arm_mask(scene, view)
    if arm is None:
        raise SystemExit(f"[FAIL] 缺手臂剪影 {scene}/{view}(不靜默跳過)")
    if arm.shape != fg.shape:
        raise SystemExit(f"[FAIL] 手臂剪影尺寸 {arm.shape} != 前景 {fg.shape}:{scene}/{view}")
    fg = fg & ~arm
    if not fg.any():
        return None, "empty_after_arm"
    return fg, "ok"


def process(scene, want, gex):
    gt = gt_modal(scene)
    if set(gt) != want:
        raise SystemExit(f"[FAIL] {scene}:GT 視角集合 {sorted(gt)} != A-3 12 視角")
    rows, skipped, nex = [], [], 0
    for v in sorted(want):
        if not gt[v]:
            raise SystemExit(f"[FAIL] {scene}/{v}:沒有任何 YCB 標註")
        fg, st = foreground(scene, v)
        if fg is None:
            skipped.append((v, st))
        for name, m in gt[v]:
            if name in gex:
                nex += 1
                continue
            a = int(m.sum())
            cov = 0.0 if fg is None else int((m & fg).sum()) / a
            rows.append((scene, v, name, a, cov, st))
    return rows, skipped, nex


def consistency_check(scenes):
    """把本檔的前景與 run_scene.load_scene(num_views=12) 回傳的前景逐像素比對。"""
    for sc in scenes:
        masks, _, _, names = RS.load_scene(sc, num_views=12)
        for m, v in zip(masks, names):
            mine, _ = foreground(sc, v)
            if mine is None or mine.shape != m.shape or not np.array_equal(mine, m):
                raise SystemExit(f"[FAIL] 前景與 run_scene.load_scene 不一致:{sc}/{v}")
    return len(scenes)


def stats(cov):
    c = np.asarray(cov)
    return dict(n=len(c), min=c.min(), p1=np.percentile(c, 1), p5=np.percentile(c, 5),
                p25=np.percentile(c, 25), med=np.median(c), mean=c.mean(),
                lt05=int((c < 0.5).sum()), eq0=int((c == 0).sum()))


def table(rows, by):
    """by: 'group' 或 'group_n'。回 markdown 列。"""
    bucket = defaultdict(list)
    for sc, v, name, a, cov, st in rows:
        g = sc.split("_")[0]
        key = g.rstrip("3456") if by == "group" else g
        bucket[key].append(cov)
    order = ([g for g in GROUPS] if by == "group"
             else [f"{g}{k}" for g in GROUPS for k in NOBJ])
    L = ["| 組 | 物-視角數 | min | p1 | p5 | p25 | 中位 | 平均 | <0.5 個數 | <0.5 比例 | ==0 個數 | ==0 比例 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in order + ["**總計**"]:
        c = [x for kk in order for x in bucket[kk]] if k == "**總計**" else bucket[k]
        if not c:
            continue
        s = stats(c)
        L.append(f"| {k} | {s['n']} | {s['min']:.4f} | {s['p1']:.4f} | {s['p5']:.4f} | {s['p25']:.4f} | "
                 f"{s['med']:.4f} | {s['mean']:.4f} | {s['lt05']} | {s['lt05']/s['n']:.4%} | "
                 f"{s['eq0']} | {s['eq0']/s['n']:.4%} |")
    return L


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", type=int)
    g.add_argument("--all", action="store_true")
    a = ap.parse_args()

    want = set(VP.selected_view_names(12))
    if len(want) != 12:
        raise SystemExit(f"[FAIL] selected_view_names(12) 回 {len(want)} 個")
    gex = global_exclude()
    full = all_scenes()                                   # 同時斷言三組場數
    scenes = full if a.all else pilot_scenes(a.pilot)
    tag = "all" if a.all else f"pilot{a.pilot}"
    OUTD.mkdir(parents=True, exist_ok=True)
    csv_p = OUTD / f"coverage_perobjview_{tag}.csv"
    if csv_p.exists() or (a.all and RES.exists()):
        raise SystemExit(f"[FAIL] 輸出已存在,不覆蓋:{csv_p if csv_p.exists() else RES}")

    t0 = time.time()
    rows, skipped, nex, per = [], [], 0, []
    for i, sc in enumerate(scenes):
        ts = time.time()
        r, sk, ne = process(sc, want, gex)
        rows += r; nex += ne; skipped += [(sc, v, st) for v, st in sk]
        per.append(time.time() - ts)
        if a.all and (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(scenes)}  {time.time()-t0:.0f}s", flush=True)
    t_main = time.time() - t0

    rng = np.random.default_rng(0)
    chk = sorted(rng.choice(scenes, size=min(N_CHECK, len(scenes)), replace=False).tolist())
    n_chk = consistency_check(chk)

    if nex != 0:
        raise SystemExit(f"[FAIL] GLOBAL_EXCLUDE 實際排除 {nex} 筆 != 0(平衡資料集生成時應已排掉)")
    if len({(r[0]) for r in rows}) != len(scenes):
        raise SystemExit("[FAIL] 有場景沒有產出任何列")

    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["scene", "view", "object", "gt_modal_px", "coverage", "fg_status"])
        for r in rows:
            w.writerow([r[0], r[1], r[2], r[3], f"{r[4]:.6f}", r[5]])

    head = rev = ""
    try:
        rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                             capture_output=True, text=True).stdout.strip()
    except Exception:
        pass
    L = [f"# 前景聯集覆蓋率({'全量' if a.all else '試跑'} {len(scenes)} 場)", "",
         f"產生腳本:`srp/stage4_probe/mask_coverage.py --{'all' if a.all else f'pilot {a.pilot}'}`  "
         f"時間:{dt.datetime.now().isoformat(timespec='seconds')}  git HEAD:`{rev}`", "",
         "## 四問稽核", "",
         f"- **分母**:(場景, 視角, YCB 物體) 三元組 **{len(rows)}** 個(場景 {len(scenes)} × 12 視角);"
         "完全看不到的物體 GT 本來就沒有標註,不在分母。",
         f"- **基準**:遮罩 `{SAM.relative_to(REPO)}`、手臂剪影 `{RS.ARM_MASK_ROOT.relative_to(REPO)}`、"
         "A-3 12 視角、`kept_object_masks(max_frac=0.5, border_frac=0.2)` 預設值;"
         "前景 = `run_scene.view_foreground` 聯集 & ~手臂剪影(直接 import,與 Stage1 同一張)。",
         "- **provenance**:GT = `LABELS/<場>/actual/annotations.json`(modal),排除 `supercategory==robot`。",
         "- **量了什麼**:coverage = |GT modal ∩ 前景| / |GT modal|,無門檻、無判定。"
         "**只量 GT 可見部分有沒有被前景蓋到,不量前景多蓋了多少**(多蓋 = hull 過估,另案)。",
         f"- **排除項**:`GLOBAL_EXCLUDE` 實際排除 **{nex}** 筆(斷言 == 0)。",
         "", "## 一致性斷言(全數通過,否則 raise)", "",
         f"- 三組場數 nb {EXPECT['nb']} / occb {EXPECT['occb']} / stkb {EXPECT['stkb']}(掃 `{SAM.name}` 目錄)",
         "- 每場 GT 視角集合 == `selected_view_names(12)`;每視角 ≥1 個 YCB 標註",
         "- 每視角手臂剪影存在且與前景同尺寸(缺檔或尺寸不符即 raise)",
         f"- 抽 {n_chk} 場(seed 0)把本檔前景與 `run_scene.load_scene(num_views=12)` 回傳的前景**逐像素比對**,全部相同",
         "", f"## Stage1 會跳過的視角(前景為空):{len(skipped)} 個", "",
         "這些視角在 Stage1 不參與雕殼;其上的物體 coverage 記為 0,`fg_status` 欄標出原因。", ""]
    if skipped:
        L += ["| 場景 | 視角 | 原因 |", "|---|---|---|"] + [f"| {s} | {v} | {st} |" for s, v, st in skipped]
    L += ["", "## 依組別", ""] + table(rows, "group")
    L += ["", "## 依組別 × 物體數", ""] + table(rows, "group_n")
    pa = np.asarray(per)
    L += ["", "## 耗時", "",
          f"- 主迴圈 {t_main:.1f} s / {len(scenes)} 場;每場 中位 {np.median(pa):.2f} s、p95 {np.percentile(pa, 95):.2f} s、max {pa.max():.2f} s",
          (f"- 全量實測:{t_main/60:.1f} 分鐘" if a.all else
           f"- 若全量 4898 場以中位估:約 {np.median(pa)*4898/60:.0f} 分鐘(**估計,未實測**)"), ""]
    txt = "\n".join(L)
    if a.all:
        RES.write_text(txt, encoding="utf-8")
        print(f"[存檔] {RES}")
    print(txt)
    print(f"[存檔] {csv_p}")


if __name__ == "__main__":
    main()
