#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""drop_small_groups.py — 語意分群 A 的 < MIN_VOX voxel 群全部丟掉(label 歸 0),其餘不動;並產出排除場景清單。

★ 新檔(2026-12-17,使用者選 B「全部丟掉」;取代 11-26 的 keepsmall「小塊自成一群不丟」)。不改原分群 root。
為何等於重跑:voxel_sem_cluster_mvssurf.py 中大塊(≥MIN_VOX)各自成群,小塊只併進同語意群的大群,併不進才自成一群;
  所以現有輸出裡 n_vox < MIN_VOX 的群恰是「沒被併的小塊」,把它們歸 0 = 把 keepsmall 換成「丟掉」的結果。
  (大群 ≥ MIN_VOX 且只會變大,檢查:每場 label 計數與 instances.json n_vox 一致,否則 raise。)
群號不重編(保留原 id,方便對照);small_mask 原樣保留;instances.json 只留 ≥ MIN_VOX 的群。
排除場景:場內任一 GT 物體在丟掉後沒有「以它為主物體且 ≥ MIN_VOX」的群(判定同 eval_mk/stage_records.py found 定義,
  讀 data/eval/srp_stage_records_mvssurf/A_grouping{,_groups}.csv)→ 不進後續訓練/驗證。
用法: ./drop_small_groups.py [--scenes-out srp/stage5_gnn/scenes_mk_drop50.txt]   (FORCE=1 重做已存在場景)
輸入: data/eval/srp_hull_semclusterMVSSe2_r640f16_am1_{g}/<scene>/instances.{npz,json}、srp/stage5_gnn/scenes_mk_4350.txt
輸出: data/eval/srp_hull_semclusterMVSSe2_r640f16_am1_drop50_{g}/<scene>/instances.{npz,json}(build_meta)
"""
import argparse, csv, json, os, datetime as _dt
from collections import defaultdict
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]; EV = REPO / "data" / "eval"
SRC = "srp_hull_semclusterMVSSe2_r640f16_am1_{g}"; DST = "srp_hull_semclusterMVSSe2_r640f16_am1_drop50_{g}"
MIN_VOX = 50; GROUPS = ("stkb", "occb", "nb")
REC = EV / "srp_stage_records_mvssurf"


def do_scene(g, sc, when):
    sd = EV / SRC.format(g=g) / sc; od = EV / DST.format(g=g) / sc
    if (od / "instances.npz").is_file() and os.environ.get("FORCE") != "1": return None
    z = np.load(sd / "instances.npz"); J = json.loads((sd / "instances.json").read_text())
    lab = z["labels"].copy(); ids, cnt = np.unique(lab[lab > 0], return_counts=True); vc = dict(zip(ids.tolist(), cnt.tolist()))
    jn = {int(r["instance"]): int(r["n_vox"]) for r in J["instances"]}
    if vc != jn: raise ValueError(f"{sc}: labels 計數與 instances.json n_vox 不一致")
    drop = [i for i, n in vc.items() if n < MIN_VOX]
    lab[np.isin(lab, drop)] = 0
    keep = [r for r in J["instances"] if int(r["n_vox"]) >= MIN_VOX]
    meta = dict(script="srp/stage2_instances/drop_small_groups.py", when=when, src=SRC.format(g=g), min_vox=MIN_VOX,
                rule="n_vox < min_vox 的群 label 歸 0(取代 keepsmall);群號不重編", n_before=len(vc), n_dropped=len(drop),
                n_after=len(keep), vox_dropped=int(sum(vc[i] for i in drop)), src_build_meta=str(z["build_meta"]))
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / "instances.npz", labels=lab, grid_min=z["grid_min"], voxel_size=z["voxel_size"],
                        small_mask=z["small_mask"], build_meta=json.dumps(meta, ensure_ascii=False))
    J2 = dict(J); J2["instances"] = keep; J2["n_instances"] = len(keep); J2["build_meta"] = meta
    (od / "instances.json").write_text(json.dumps(J2, ensure_ascii=False))
    return len(vc), len(drop), len(keep)


def excluded_scenes():
    ok = set()
    for r in csv.DictReader(open(REC / "A_grouping_groups.csv")):
        if r["main_obj"] != "" and int(r["n_real"]) > 0 and int(r["n_vox"]) >= MIN_VOX: ok.add((r["scene"], int(r["main_obj"])))
    bad = defaultdict(list)
    for r in csv.DictReader(open(REC / "A_grouping.csv")):
        if (r["scene"], int(r["obj_id"])) not in ok: bad[r["scene"]].append(r["obj_name"])
    return bad


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--scenes-out", default=str(REPO / "srp/stage5_gnn/scenes_mk_drop50.txt"))
    ap.add_argument("scenes", nargs="*"); a = ap.parse_args()
    base = open(REPO / "srp/stage5_gnn/scenes_mk_4350.txt").read().split()
    sc = a.scenes or base; when = _dt.datetime.now().isoformat(timespec="seconds")
    tot = defaultdict(lambda: [0, 0, 0])
    for s in sc:
        g = s.split("_")[0].rstrip("0123456789")
        if g not in GROUPS: raise ValueError(s)
        r = do_scene(g, s, when)
        if r: tot[g] = [x + y for x, y in zip(tot[g], r)]
    for g, v in tot.items(): print(g, "群", v[0], "丟", v[1], "留", v[2])
    if not a.scenes:
        bad = excluded_scenes(); keep = [s for s in base if s not in bad]
        if Path(a.scenes_out).exists(): raise FileExistsError(a.scenes_out)
        Path(a.scenes_out).write_text("\n".join(keep) + "\n")
        ex = Path(a.scenes_out).with_name(Path(a.scenes_out).stem + "_excluded.tsv")
        ex.write_text("scene\t缺群物體\n" + "".join(f"{s}\t{','.join(bad[s])}\n" for s in base if s in bad))
        print("場景", len(base), "排除", len(base) - len(keep), "留", len(keep), "→", a.scenes_out, ex.name)


if __name__ == "__main__":
    main()
