#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""on_rule_v4.py — on 規則 v4（使用者 2026-11-17 確認）。on_rule_v2.py、on_rule_v3.py 不改。
緣由：v3 GT 端全量 4898 場多判 33 條（nb 4、occb 29），使用者目視「都只是相鄰物體質心高度不同」：
  v3 的 6 鄰接接觸含側面接觸，加上投影交集只要 1 格即成立。
規則：X 在 Y 上 ⟺ (1) X 質心 z > Y 質心 z；(2) xy 投影交集格數 > 0（沿用 on_rule_v2.on_v2）；
  (3) 垂直接觸：存在 X 的體素 (i,j,k) 其正下方 (i,j,k-1) 是 Y 的體素。不加任何公分／格數門檻。
記憶體：同 v3，每場後 gc.collect()（不影響結果）。輸出格式、流程同 on_rule_v2（只換規則）。
輸出：本目錄 on_v2_runs/<out>.jsonl（已存在 raise）。用法：on_rule_v4.py --mode gt|pred --out NAME (<scene ...> | --all)
"""
import gc
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import on_rule_v2 as V            # noqa: E402

_v2 = V.on_v2


def vcontact(a, b):
    """a 有體素正下方一格是 b 的體素（a、b 為 (X,Y,Z) bool 陣列）。"""
    return bool((a[:, :, 1:] & b[:, :, :-1]).any())


def on_v4(occs, gm, vs):
    return [(x, y, ov) for x, y, ov in _v2(occs, gm, vs) if vcontact(occs[x], occs[y])]


V.on_v2 = on_v4                   # run_gt / run_pred 以模組全域名呼叫 on_v2
_rg, _rp = V.run_gt, V.run_pred


def _gc_wrap(f):
    def g(*a, **k):
        r = f(*a, **k); gc.collect(); return r
    return g


V.run_gt, V.run_pred = _gc_wrap(_rg), _gc_wrap(_rp)
_meta_rule = "質心 z 較高 且 xy 投影交集格數 > 0 且 X 有體素正下方一格為 Y 體素（on_rule_v4）"

if __name__ == "__main__":
    import json
    _dumps = json.dumps

    def dumps(o, **k):            # build_meta 改記 v4 規則與腳本名
        if isinstance(o, dict) and "build_meta" in o:
            o = dict(o); o["build_meta"] = dict(o["build_meta"], script="llm_label/experiments/task_design_20261115/on_rule_v4.py", rule=_meta_rule)
        return _dumps(o, **k)
    V.json.dumps = dumps
    V.main()
