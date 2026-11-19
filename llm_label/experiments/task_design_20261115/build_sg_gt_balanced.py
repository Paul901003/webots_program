#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_sg_gt_balanced.py — §16.3：平衡資料集 4898 場的 GT 場景圖（TASK_SPEC.md §16.3，使用者 2026-11-17 確認）。
計算＝llm_label/build_sg_stkb_world.run_scene 原封不動（只把模組常數 OUT_ROOT 改成本檔輸出目錄），同 build_sg_formal.py 的包法。
寫完補 build_meta.wrapper／out_root。
一致性斷言：場景若已在 llm_label_sg_stkb_world 或 llm_label_sg_formal_world（G-G 組用的），nodes 名稱順序、on、front_back、left_right 必須逐格相同，否則 raise。
輸出：data/eval/llm_label_sg_gt_balanced_world/<scene>/scene_graph.json（已存在則 raise，由 run_scene 檢查）。
用法：build_sg_gt_balanced.py <scene ...> | --all
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(HERE))
import build_sg_stkb_world as B   # noqa: E402
import sg_pred_common as C        # noqa: E402

OUT_ROOT = "llm_label_sg_gt_balanced_world"
B.OUT_ROOT = OUT_ROOT
OLD = ["llm_label_sg_stkb_world", "llm_label_sg_formal_world"]


def main(argv):
    allsc = C.scenes()
    scs = sorted(allsc) if argv == ["--all"] else argv
    bad = [s for s in scs if s not in allsc]
    if bad:
        raise ValueError(f"不在平衡資料集 4898 場：{bad}")
    for sc in scs:
        t0 = time.perf_counter()
        r = B.run_scene(sc)
        p = C.EVAL / OUT_ROOT / sc / "scene_graph.json"
        d = json.loads(p.read_text())
        d["build_meta"]["wrapper"] = "llm_label/experiments/task_design_20261115/build_sg_gt_balanced.py"
        d["build_meta"]["out_root"] = f"data/eval/{OUT_ROOT}"
        p.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        cmp = "none"
        for o in OLD:
            q = C.EVAL / o / sc / "scene_graph.json"
            if q.is_file():
                e = json.loads(q.read_text())
                for k in ("on", "front_back", "left_right"):
                    if e[k] != d[k]:
                        raise RuntimeError(f"{sc}: {k} 與 {o} 不同")
                if [n["name"] for n in e["nodes"]] != [n["name"] for n in d["nodes"]]:
                    raise RuntimeError(f"{sc}: 節點與 {o} 不同")
                cmp = o
        print(f"{sc}: nodes={len(r['nodes'])} on={sum(map(sum, r['on']))} same_as={cmp} t={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
