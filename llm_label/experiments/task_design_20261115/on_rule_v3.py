#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""on_rule_v3.py — on 規則 v3（TASK_SPEC.md §16.9，使用者 2026-11-17「加」）。on_rule_v2.py 不改。
規則：X 在 Y 上 ⟺ (1) X 質心 z > Y 質心 z；(2) xy 投影交集格數 > 0；(3) 接觸：X 膨脹一格（6 鄰接結構元素）後與 Y 有交集
  （＝有體素共面相鄰或重疊）。(1)(2) 用 on_rule_v2.on_v2；GT／預測兩端流程、輸出格式同 on_rule_v2（只換規則）。
記憶體（2026-11-17 實測）：不手動 gc 時 trimesh 物件的循環參照回收不及，每場 RSS 約增 60–80 MB（前次全量 v2 長到 18.9 GB 觸發 OOM）；
  每場後 gc.collect() 則穩定在 ~0.6–0.7 GB。故包一層 run_gt／run_pred 在每場後 gc.collect()（不影響計算結果）。
輸出：本目錄 on_v2_runs/<out>.jsonl（已存在 raise）。用法：on_rule_v3.py --mode gt|pred --out NAME (<scene ...> | --all)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import binary_dilation

sys.path.insert(0, str(Path(__file__).resolve().parent))
import on_rule_v2 as V            # noqa: E402

ST6 = np.zeros((3, 3, 3), bool); ST6[1, 1, :] = ST6[1, :, 1] = ST6[:, 1, 1] = True
_v2 = V.on_v2


def on_v3(occs, gm, vs):
    return [(x, y, ov) for x, y, ov in _v2(occs, gm, vs) if (binary_dilation(occs[x], ST6) & occs[y]).any()]


V.on_v2 = on_v3                   # run_gt / run_pred 以模組全域名呼叫 on_v2
import gc                         # noqa: E402
_rg, _rp = V.run_gt, V.run_pred


def _gc_wrap(f):
    def g(*a, **k):
        r = f(*a, **k); gc.collect(); return r
    return g


V.run_gt, V.run_pred = _gc_wrap(_rg), _gc_wrap(_rp)
_meta_rule = "質心 z 較高 且 xy 投影交集格數 > 0 且 6 鄰接接觸或重疊（on_rule_v3）"

if __name__ == "__main__":
    import json
    _dumps = json.dumps

    def dumps(o, **k):            # build_meta 改記 v3 規則與腳本名
        if isinstance(o, dict) and "build_meta" in o:
            o = dict(o); o["build_meta"] = dict(o["build_meta"], script="llm_label/experiments/task_design_20261115/on_rule_v3.py", rule=_meta_rule)
        return _dumps(o, **k)
    V.json.dumps = dumps
    V.main()
