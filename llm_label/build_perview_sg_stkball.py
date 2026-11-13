#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""build_perview_sg_stkball.py — 全部 stkb 場景（1562）建 LLM 用每視角場景圖（使用者 2026-11-10「好」：分層抽題母體改為全部 stkb）。
計算完全沿用 build_perview_sg.run_scene（不改該檔），只把輸出根目錄改為 data/eval/llm_label_sg_perview_stkball/，
不覆蓋既有 llm_label_sg_perview（58 個 stkb 場景）。build_meta.script 仍記 build_perview_sg.py，另加 wrapper 欄位。
用法：llm_label/build_perview_sg_stkball.py <scene ...>   （已存在的場景 raise，不覆蓋）
2026-11-10：stkb3_scene0071 觸發 build_perview_sg 的「相機→中點水平距離 < 1 cm，方向無定義」ValueError 而中止全量建置。
  只對這一種錯誤：記到 data/eval/llm_label_sg_perview_stkball/_undefined_direction.jsonl、不產該場輸出、繼續下一場
  （規則不變；如何處理這些場景待使用者決定）。其他任何錯誤照樣 raise。
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_perview_sg as BP                 # noqa: E402

BP.OUT_ROOT = "llm_label_sg_perview_stkball"

if __name__ == "__main__":
    import json
    for sc in sys.argv[1:]:
        t0 = time.perf_counter()
        try:
            r = BP.run_scene(sc)
        except ValueError as e:
            if "方向無定義" not in str(e):
                raise
            with open(BP.REPO / "data" / "eval" / BP.OUT_ROOT / "_undefined_direction.jsonl", "a") as f:
                f.write(json.dumps(dict(scene=sc, error=str(e)), ensure_ascii=False) + "\n")
            print(f"{sc}: 方向無定義，略過並記錄", flush=True)
            continue
        p = BP.REPO / "data" / "eval" / BP.OUT_ROOT / sc / "scene_graph.json"
        d = json.loads(p.read_text()); d["build_meta"]["wrapper"] = "llm_label/build_perview_sg_stkball.py"
        p.write_text(json.dumps(d, indent=1, ensure_ascii=False))
        print(f"{sc}: nodes={len(r['nodes'])} on={sum(map(sum, r['on']))} t={time.perf_counter() - t0:.1f}s", flush=True)
