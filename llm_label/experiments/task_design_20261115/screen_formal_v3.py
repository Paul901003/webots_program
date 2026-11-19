#!/home/cho/.pyenv/versions/llava/bin/python3
"""screen_formal_v3.py — 補篩：篩題結果改用 screen_results_v3（含重檢覆寫），只篩沒篩過的 key（使用者 2026-11-19「好」）。★ 新檔。
＝screen_formal_v2.main（判定流程、候選順序、--k／--max、輸出格式一字不差），唯二差別：
  (1) 既有結果＝screen_results_v3.results（v2 結果＋rescreen 覆寫＋screen_runs_v3）；(2) 輸出目錄＝screen_runs_v3/。
  輸出檔另補 build_meta.wrapper／overrides 兩欄（screen_formal_v2.main 寫出後讀回加上）。
必須經 run_with_move_group.sh 執行（新開 move_group、跑完關掉）。
用法：run_with_move_group.sh <log 前綴> ./screen_formal_v3.py --cells "nb|both_clear|N4" --k 20 --out v3run01.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import screen_formal_v2 as S2        # noqa: E402
import screen_results_v3 as R3       # noqa: E402

S2.prev_results = R3.results
S2.RUNS = R3.RUNS_V3

if __name__ == "__main__":
    out = None
    for i, x in enumerate(sys.argv):
        if x == "--out":
            out = R3.RUNS_V3 / sys.argv[i + 1]
    if out is None:
        raise SystemExit("缺 --out")
    try:
        S2.main()
    finally:
        if out.exists():
            d = json.loads(out.read_text())
            d["build_meta"]["wrapper"] = "llm_label/experiments/task_design_20261115/screen_formal_v3.py"
            d["build_meta"]["overrides"] = {k: dict(fail_kind=r["fail_kind"], source=f"rescreen_runs/{R3.RESCREEN.name}") for k, r in R3.overrides().items()}
            out.write_text(json.dumps(d, ensure_ascii=False))
