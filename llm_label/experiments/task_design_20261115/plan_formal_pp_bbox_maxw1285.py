#!/home/cho/.pyenv/versions/llava/bin/python3
"""plan_formal_pp_bbox_maxw1285.py — SPEC_maxw_1285_pp_range0p2.md（使用者 2026-12-08「好」）。★ 新檔；plan_formal_pp_bbox.py 不改。
＝plan_formal_pp_bbox.py 的 main 原樣（prompt、範例、6 輪、回饋、目標判定、檢查器、greedy 一字不改），只差：
  1. ORACLE＝exec/grasp_oracle_pp_bbox_rangemax_maxw1285.py（rangemax ＋ MAX_W 0.1285）。
  2. --keys k1,k2,…（key 前 10 碼）：只跑這些題。做法：main 讀題目檔後、斷言 244 之後才篩——以記憶體內的題目檔副本，
     把非選中題的 cell 改成 "__skip__"，再以 --cells＝選中題的 cell 呼叫 main（選中題內容不變）。
  3. 跑完在每題輸出的 build_meta 加 entry／spec_maxw／max_w／src_record（原 build_meta 欄位不動；main 內寫死的 script/spec 指原規劃程式）。
必須經 run_with_move_group_range.sh（LLM_RRTC_RANGE=0.2）執行。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import plan_formal_pp_bbox as P   # noqa: E402

P.ORACLE = P.REPO / "llm_label" / "exec" / "grasp_oracle_pp_bbox_rangemax_maxw1285.py"
SRC = P.EV / "llm_label_plan_formal_pp_bbox_mpdp005_range0p2"


class _Tasks:
    def __init__(self, path, keys):
        self.path, self.keys = path, keys

    def read_text(self):
        T = json.loads(self.path.read_text())
        hit = [t for t in T["tasks"] if t["key"][:10] in self.keys]
        if len(hit) != len(self.keys):
            raise RuntimeError(f"key 找不到：{self.keys - {t['key'][:10] for t in hit}}")
        for t in T["tasks"]:
            if t["key"][:10] not in self.keys:
                t["cell"] = "__skip__"
        return json.dumps(T)

    def relative_to(self, x):
        return self.path.relative_to(x)


if __name__ == "__main__":
    i = sys.argv.index("--keys"); keys = set(sys.argv[i + 1].split(",")); del sys.argv[i:i + 2]
    T0 = json.loads(P.TASKS.read_text())
    sel = [t for t in T0["tasks"] if t["key"][:10] in keys]
    cells = sorted({t["cell"] for t in sel})
    P.TASKS = _Tasks(P.TASKS, keys)
    out = sys.argv[sys.argv.index("--out-root") + 1]
    sys.argv += ["--cells", ",".join(cells)]
    P.main()
    for t in sel:
        f = P.EV / out / t["scene"] / f"{t['key'][:16]}.json"
        j = json.loads(f.read_text())
        if "maxw" in json.dumps(j["build_meta"].get("entry", "")):
            continue
        j["build_meta"].update(entry="llm_label/experiments/task_design_20261115/plan_formal_pp_bbox_maxw1285.py",
                               spec_maxw="llm_label/experiments/task_design_20261115/SPEC_maxw_1285_pp_range0p2.md", max_w=0.1285,
                               src_record=str((SRC / t["scene"] / f.name).relative_to(P.REPO)))
        f.write_text(json.dumps(j, indent=1, ensure_ascii=False))
        print("build_meta 補記", f.relative_to(P.REPO))
