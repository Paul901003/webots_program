#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""split_pooled_prob.py — C1 前置:把混合訓練的 OOF 機率拆成三組,欄名改成 merge 腳本吃的 `prob`。

★ 新檔(2026-10-10)。不改任何既有檔案。純粹欄位改名 + 按組切分,沒有任何計算。

為什麼需要:
  - `merge_gbm_guard.load_prob()`(:56-62)讀的欄位名是 **`prob`**,
    而 `pair_score_gbm_pooled.csv` 為了並列四個變體,欄位叫 `prob_V0`…`prob_V3`。
  - `merge_gbm_guard` 的 `BASE_ROOT` 是**單一** env,三組的 semcluster root 不同
    (`..._am1_{stkb,occb,nb}`)→ 必須逐組跑,所以機率檔也要逐組切。

拿什麼:srp/stage2_instances/pair_score_gbm_pooled.csv
        欄位 scene,group,gid_x,gid_y,same_obj,prob_V0,prob_V1,prob_V2,prob_V3
做什麼:按 `group` 欄切三份,把 `--variant`(預設 V0)那一欄改名成 `prob` 寫出。
一致性檢查(不過就 raise):
  - 三份輸出的列數相加必須等於輸入列數
  - 每一列的 group 必須與場景名前綴一致
  - 機率必須落在 [0,1]
  - 每組輸出的場景集合必須是該組場景清單的子集(清單檔存在時才查)
輸出:<prefix>_{stkb,occb,nb}.csv  欄位 scene,gid_x,gid_y,same_obj,prob
      另寫 <prefix>.meta.json 記 variant/列數/場數/來源
      prefix 預設 pair_score_pooled(= 原行為);--out-prefix 可改,供 19 欄版等變體用,
      避免覆寫既有檔(加這個參數時以預設值重跑並逐行 diff,確認原行為未變)
用法:./split_pooled_prob.py [--variant V0] [--src pair_score_gbm_pooled.csv]
                             [--out-prefix pair_score_pooled]
"""
import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
LISTS = {"stkb": REPO / "srp/nk_lowel/scenes_stkb1562.txt",
         "occb": REPO / "srp/nk_lowel/scenes_occb.txt",
         "nb":   REPO / "srp/nk_lowel/scenes_nb.txt"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="V0", choices=["V0", "V1", "V2", "V3"])
    ap.add_argument("--src", default="pair_score_gbm_pooled.csv")
    ap.add_argument("--out-prefix", default="pair_score_pooled")
    a = ap.parse_args()
    col = f"prob_{a.variant}"

    R = list(csv.DictReader(open(HERE / a.src)))
    if not R or col not in R[0]:
        raise SystemExit(f"[FAIL] {a.src} 缺欄 {col}")
    byg = defaultdict(list)
    for r in R:
        g = r["group"]
        if not r["scene"].startswith(g):
            raise SystemExit(f"[FAIL] {r['scene']} 的 group 欄是 {g},與場景名前綴不符")
        p = float(r[col])
        if not (0.0 <= p <= 1.0):
            raise SystemExit(f"[FAIL] {r['scene']} ({r['gid_x']},{r['gid_y']}) 機率 {p} 不在 [0,1]")
        byg[g].append((r["scene"], r["gid_x"], r["gid_y"], r["same_obj"], p))

    tot = 0
    meta = {"script": "split_pooled_prob.py", "when": datetime.now().isoformat(timespec="seconds"),
            "src": a.src, "variant": a.variant, "src_col": col, "n_src_rows": len(R), "groups": {}}
    for g in ("stkb", "occb", "nb"):
        rows = byg.get(g, [])
        if not rows:
            raise SystemExit(f"[FAIL] {g} 組 0 列")
        scs = sorted({x[0] for x in rows})
        lp = LISTS[g]
        if lp.is_file():
            allow = {l.strip() for l in open(lp) if l.strip()}
            extra = [s for s in scs if s not in allow]
            if extra:
                raise SystemExit(f"[FAIL] {g}: {len(extra)} 場不在 {lp.name},例:{extra[:3]}")
        out = HERE / f"{a.out_prefix}_{g}.csv"
        with open(out, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["scene", "gid_x", "gid_y", "same_obj", "prob"])
            for sc, x, y, yy, p in rows:
                w.writerow([sc, x, y, yy, f"{p:.6f}"])
        tot += len(rows)
        meta["groups"][g] = {"file": out.name, "n_pairs": len(rows), "n_scenes": len(scs),
                             "n_pos": sum(1 for r_ in rows if r_[3] == "1"),
                             "n_neg": sum(1 for r_ in rows if r_[3] == "0")}
        print(f"  [{g}] {len(rows)} 對 / {len(scs)} 場 → {out.name}")
    if tot != len(R):
        raise SystemExit(f"[FAIL] 三份合計 {tot} 列,輸入 {len(R)} 列")
    (HERE / f"{a.out_prefix}.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"✓ 三份合計 {tot} == 輸入 {len(R)}  變體={a.variant}")


if __name__ == "__main__":
    main()
