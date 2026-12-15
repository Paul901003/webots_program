#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""eval_sg_pred_v2.py — 與 eval_sg_pred.py 相同的評估，只多一步：排除 EXCLUDED_SCENES.json 列的場景（使用者 2026-11-17 確認）。
輸入／判定／指標：完全沿用 eval_sg_pred.run_scene 與 summarize（直接呼叫，不改寫該模組）；GT 預設 llm_label_sg_gt_v2、預測預設 llm_label_sg_pred_gnl390_v6a。
排除：EXCLUDED_SCENES.json 的 scenes；--all 時自動略過；明列場景含排除場景則 raise。排除清單與理由寫進 build_meta。
輸出：本目錄 eval_sg_pred_runs/<out>.jsonl（每場一行，已存在 raise）＋ <out>_summary.json。
用法：eval_sg_pred_v2.py --out NAME [--pred-root R] [--gt-root G] (<scene ...> | --all)
"""
import argparse
import datetime
import gc
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sg_pred_common as C        # noqa: E402
import eval_sg_pred as E          # noqa: E402

EXCL_FILE = HERE / "EXCLUDED_SCENES.json"


def load_excluded():
    """{scene: 理由 dict}；後續出題／篩題也讀這個函式。"""
    return json.loads(EXCL_FILE.read_text())["scenes"]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True)
    ap.add_argument("--pred-root", default="llm_label_sg_pred_gnl390_v6a"); ap.add_argument("--gt-root", default="llm_label_sg_gt_v2")
    ap.add_argument("scenes", nargs="*"); ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    od = HERE / "eval_sg_pred_runs"; od.mkdir(exist_ok=True)
    out, outs = od / f"{a.out}.jsonl", od / f"{a.out}_summary.json"
    if out.exists() or outs.exists():
        raise FileExistsError(out)
    excl = load_excluded()
    allsc = C.scenes()
    if set(excl) - set(allsc):
        raise ValueError(f"排除清單場景不在平衡資料集：{set(excl) - set(allsc)}")
    if a.all:
        scs = sorted(s for s in allsc if s not in excl)
    else:
        scs = a.scenes
        if set(scs) & set(excl):
            raise ValueError(f"明列場景含排除場景：{set(scs) & set(excl)}")
    if not scs or set(scs) - set(allsc):
        raise ValueError(f"場景不在平衡資料集或為空：{set(scs) - set(allsc)}")
    meta = dict(script="llm_label/experiments/task_design_20261115/eval_sg_pred_v2.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
                pred_root=a.pred_root, gt_root=a.gt_root, gt_on="斷言＝放置紀錄", objmap="objmap_v2（match_eval_v2.scene_stats）",
                n=len(scs), n_dataset=len(allsc), excluded={k: v["reason"] for k, v in excl.items()})
    rows = []
    with out.open("w") as f:
        f.write(json.dumps(dict(build_meta=meta), ensure_ascii=False) + "\n")
        for i, sc in enumerate(scs):
            r = E.run_scene(sc, allsc[sc], a.pred_root, a.gt_root); rows.append(r); gc.collect()
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); f.flush()
            if (i + 1) % 200 == 0 or i + 1 == len(scs):
                print(f"[{i + 1}/{len(scs)}] {sc}", flush=True)
        f.write(json.dumps(dict(done=True, n=len(scs))) + "\n")
    outs.write_text(json.dumps(dict(build_meta=meta, groups=E.summarize(rows)), indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
