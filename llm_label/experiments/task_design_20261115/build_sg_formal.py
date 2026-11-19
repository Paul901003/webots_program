#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_sg_formal.py — 正式出題 G-G 組 nb、occb 的 GT 場景圖（TASK_SPEC.md §13 步驟 1，使用者 2026-11-16 確認）。
計算＝llm_label/build_sg_stkb_world.run_scene 原封不動（import 後只把模組常數 OUT_ROOT 改成本檔的輸出目錄）。
run_scene 寫出的 build_meta.script 是 build_sg_stkb_world.py（寫死）；本檔寫完後在同一檔補 build_meta.wrapper／out_root，其他欄位不動。
stkb 不重建，沿用 data/eval/llm_label_sg_stkb_world（1562 場，已建）。
場景只收 formal_pool.scene_pool 的 nb、occb 場景；傳入池外場景就 raise。
輸出：data/eval/llm_label_sg_formal_world/<scene>/scene_graph.json（已存在則 raise，由 run_scene 檢查）。
用法：build_sg_formal.py <scene ...>  或  build_sg_formal.py --all
"""
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label"))
sys.path.insert(0, str(HERE))
import build_sg_stkb_world as B   # noqa: E402
import formal_pool as F           # noqa: E402

OUT_ROOT = "llm_label_sg_formal_world"
B.OUT_ROOT = OUT_ROOT


def main(argv):
    pool = [s for g in ("nb", "occb") for v in F.scene_pool(g).values() for s in v]
    scs = pool if argv == ["--all"] else argv
    bad = [s for s in scs if s not in set(pool)]
    if bad:
        raise ValueError(f"不在 nb/occb 場景池：{bad}")
    for sc in scs:
        t0 = time.perf_counter()
        r = B.run_scene(sc)
        p = REPO / "data" / "eval" / OUT_ROOT / sc / "scene_graph.json"
        d = json.loads(p.read_text())
        if d["scene"] != sc:
            raise RuntimeError(p)
        d["build_meta"]["wrapper"] = "llm_label/experiments/task_design_20261115/build_sg_formal.py"
        d["build_meta"]["out_root"] = f"data/eval/{OUT_ROOT}"
        p.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        print(f"{sc}: nodes={len(r['nodes'])} on={sum(map(sum, r['on']))} t={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
