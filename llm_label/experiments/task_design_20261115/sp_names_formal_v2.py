"""sp_names_formal_v2.py — 規劃 prompt 的場景圖文字改用 GT 場景圖 v2 方向（使用者 2026-11-17 確認）。sp_names_formal.py 不改。
sg_text_v2(sg_v2, idl)：輸出格式與 sp_names_formal.sg_text 一字不差（{"nodes": [{"id", "state"}]}，separators 相同），
  state 順序同 plan_llava_g17.sg_json：ontop_of(各 b 依編號) → under(各 z 依編號) → 方向（依 j 編號，每個 j 先前後再左右）。
  差別只有方向來源：v2 的 front_back／left_right 矩陣（sg_dir_sv：只在桌面層物體之間、每對只給一個方向、無門檻），
  不再用 plan_llava_g17.dir_states（3 cm 死區）。id 規則（ids、named_nodes）與檢查（sp_check）直接沿用 sp_names_formal。
parse_states(text)：把 sg_text_v2 的文字解析回 {id: [state 字串]}，供一致性檢查用（只讀文字）。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(HERE))
import sp_names as SN                         # noqa: E402
import describe_v2 as D                       # noqa: E402
from sp_names_formal import ids, named_nodes, sp_check  # noqa: E402,F401  （沿用，不改）

DIR_ORDER = (("front_back", 1, "in_front_of"), ("front_back", 2, "behind"), ("left_right", 1, "left_of"), ("left_right", 2, "right_of"))


def states_ordered(sg):
    """{k: [O 編號狀態字串]}，順序同 plan_llava_g17.sg_json。"""
    D.check_sg(sg)
    N = len(sg["nodes"]); on = sg["on"]; out = {}
    for i in range(N):
        s = [f"ontop_of(O{b})" for b in range(N) if on[i][b]] + [f"under(O{z})" for z in range(N) if on[z][i]]
        for j in range(N):
            if j != i:
                s += [f"{r}(O{j})" for m, v, r in DIR_ORDER if sg[m][i][j] == v]
        out[i] = s
    return out


def sg_text_v2(sg, idl):
    S = states_ordered(sg)
    if len(idl) != len(S):
        raise RuntimeError(f"{sg['scene']}: id 數 {len(idl)} != 節點數 {len(S)}")
    nodes = [{"id": idl[k], "state": [SN.o2n(s, idl) for s in S[k]]} for k in range(len(idl))]
    return json.dumps({"nodes": nodes}, separators=(", ", ": "))


def parse_states(text):
    return {n["id"]: list(n["state"]) for n in json.loads(text)["nodes"]}
