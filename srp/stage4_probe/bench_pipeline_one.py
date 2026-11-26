#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""bench_pipeline_one.py — 單一場景、後處理各階段的牆鐘耗時。唯讀來源,寫到 bench_* 新 root。

★ 新檔(2026-10-12)。**不碰任何既有產物**:每個階段都導到 bench 專用的輸出 root。

量的是「把這支腳本跑一次」的牆鐘時間 → **含直譯器啟動與模型載入**(SAM / CLIP)。
這是「真的跑一次要多久」,不是純運算時間;模型載入那部分對單場是高估、對整批是攤掉的。
不含拍攝(拍攝每場 25.0 s,來自 4886 個相鄰 captured_at 差值)。

用法: ./srp/stage4_probe/bench_pipeline_one.py [scene] [--keep]
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
E = REPO / "data" / "eval"
PYW = "/home/cho/.pyenv/versions/webots_visual_hull/bin/python3"
PYG = "/home/cho/.pyenv/versions/grounded_sam/bin/python3"
PY3 = "/home/cho/.pyenv/versions/3.10.10/bin/python3"
CAPF = str(REPO / "data" / "captures_fast")
B_ARM, B_SAM, B_HULL, B_SEM = "bench_arm", "bench_sam", "bench_hull", "bench_sem"


def run(name, cmd, env):
    e = dict(os.environ); e.update(env)
    t = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, env=e, cwd=str(REPO))
    dt = time.perf_counter() - t
    out = (r.stdout or "") + (r.stderr or "")
    ok = r.returncode == 0 and not any(k in out for k in ("[err]", "[fail]", "Traceback"))
    tail = (r.stdout or "").strip().splitlines()
    print(f"  [{'ok' if ok else 'FAIL'}] {name:28s} {dt:8.2f} s   {tail[-1][:90] if tail else ''}",
          flush=True)
    if not ok:
        print("     stderr:", (r.stderr or "")[-600:], flush=True)
    return name, dt, ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene", nargs="?", default="nb3_scene0379")
    ap.add_argument("--keep", action="store_true", help="保留 bench_* 輸出(預設跑完刪掉)")
    a = ap.parse_args()
    sc = a.scene
    grp = "stkb" if sc.startswith("stkb") else ("occb" if sc.startswith("occb") else "nb")
    for r in (B_ARM, B_SAM, B_HULL, B_SEM):
        shutil.rmtree(E / r / sc, ignore_errors=True)
    print(f"場景 {sc}(組 {grp});輸出導到 bench_* root,不碰既有產物\n")

    rows = []
    rows.append(run("① FK 手臂剪影", [PY3, "srp/stage1_hull/arm_silhouette.py", sc],
                    {"CAPTURES_ROOT": CAPF, "ARM_MASK_ROOT": str(E / B_ARM), "FORCE": "1"}))
    rows.append(run("② MobileSAMv2 遮罩", [PYG, "mobilesamv2/mobilesamv2_seg.py", sc],
                    {"CAPTURES_ROOT": CAPF, "SAM_OUT_ROOT": str(E / B_SAM), "FORCE": "1"}))
    rows.append(run("③ CLIP 特徵預存", [PYW, "srp/stage2_instances/precompute_clip_mean.py", sc,
                                        "--n-views", "12"],
                    {"CAPTURES_ROOT": CAPF, "SAM_ROOT": str(E / B_SAM),
                     "HULL_ROOT": str(E / "srp_hull_mv2_v12_am1"), "FORCE": "1"}))
    rows.append(run("④ Stage1 hull 雕殼", [PYW, "srp/stage1_hull/run_scene.py", sc,
                                           "--num-views", "12", "--allow-miss", "1",
                                           "--root", B_HULL],
                    {"CAPTURES_ROOT": CAPF, "SAM_ROOT": str(E / B_SAM),
                     "ARM_MASK_ROOT": str(E / B_ARM)}))
    rows.append(run("⑤ 補 surface 遮罩", [PYW, "srp/stage2_instances/add_surface_mask.py", sc,
                                            "--root", B_HULL], {}))
    rows.append(run("⑥ Stage2 語意分群",
                    [PYW, "srp/stage2_instances/voxel_sem_cluster_reassign_soliddrop.py", sc,
                     "--n-views", "12", "--sem-thr", "0.40"],
                    {"CAPTURES_ROOT": CAPF, "SAM_ROOT": str(E / B_SAM),
                     "HULL_ROOT": str(E / B_HULL), "ARM_MASK_ROOT": str(E / B_ARM),
                     "OUT_ROOT": B_SEM, "DROP_ARM": "1"}))
    rows.append(run("⑦ 合併(GNN p0.90)",
                    [PYW, "srp/stage2_instances/merge_gbm_guard.py", sc],
                    {"CAPTURES_ROOT": CAPF, "SAM_ROOT": str(E / B_SAM),
                     "BASE_ROOT": B_SEM, "HULL_ROOT_NAME": B_HULL, "MV2_ROOT": B_SAM,
                     "PAIR_SCORE": f"pair_score_GNL3_{grp}.csv", "PROB_THR": "0.9",
                     "THETAS": "1.01", "OUT_SUFFIX": "_BENCH"}))

    tot = sum(d for _, d, ok in rows if ok)
    L = [f"# 單場後處理各階段耗時 — `{sc}`\n",
         f"腳本:`srp/stage4_probe/bench_pipeline_one.py`  場景 **{sc}**(1 場,**不是**抽樣中位)\n",
         "牆鐘時間,**含直譯器啟動與模型載入**(SAM / CLIP)→ 對單場是高估,整批跑會攤掉。\n",
         "輸出全部導到 `bench_*` root,**不碰既有產物**。不含拍攝。\n",
         "| 階段 | 秒 | 占比 |", "|---|---|---|"]
    for n, d, ok in rows:
        L.append(f"| {n} | {'**%.2f**' % d if ok else '(失敗)'} | {100*d/tot:.1f}% |" if ok
                 else f"| {n} | (失敗) | — |")
    L.append(f"| **合計** | **{tot:.2f}** | 100% |")
    out = REPO / "srp" / "stage4_probe" / f"RESULT_bench_pipeline_{sc}.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n" + "\n".join(L))
    print(f"[存檔] {out}")
    if not a.keep:
        for r in (B_ARM, B_SAM, B_HULL, B_SEM):
            shutil.rmtree(E / r / sc, ignore_errors=True)
        shutil.rmtree(E / f"srp_hull_divB_t101_BENCH" / sc, ignore_errors=True)
        print("(bench_* 輸出已清掉;加 --keep 可保留)")


if __name__ == "__main__":
    main()
