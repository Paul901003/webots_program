"""sg_pred_common.py — §16 共用：平衡資料集 4898 場的場景清單與 GNL390 實例目錄（TASK_SPEC.md §16.1，使用者 2026-11-17 確認）。
每場恰在一個實例目錄，否則 raise。stkb 的 GNL390X＝294 場開發集（srp/nk_lowel/scenes_common294.txt），結果分開列。
"""
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EVAL = REPO / "data" / "eval"
INST_ROOTS = {"stkb": "srp_hull_divB_t101_GNL390", "stkbX": "srp_hull_divB_t101_GNL390X",
              "nb": "srp_hull_divB_t101_nbGNL390", "occb": "srp_hull_divB_t101_occbGNL390"}
HULL_ROOT = "srp_hull_mv2_v12_am1"
EXPECT = {"stkb": 1268, "stkbX": 294, "nb": 1696, "occb": 1640}


def scenes():
    """回傳 {scene: subset}，subset ∈ INST_ROOTS 的鍵。"""
    out = {}
    for sub, r in INST_ROOTS.items():
        s = sorted(p.name for p in (EVAL / r).iterdir() if p.is_dir())
        if len(s) != EXPECT[sub]:
            raise RuntimeError(f"{r}: {len(s)} 場 != {EXPECT[sub]}")
        for x in s:
            if x in out:
                raise RuntimeError(f"{x} 同時在 {out[x]} 與 {sub}")
            if not x.startswith(sub.rstrip("X")):
                raise RuntimeError(f"{x} 前綴與 {sub} 不符")
            out[x] = sub
    return out


def ncount(sc):
    """物體數（場景名前綴數字，例 stkb4_scene0001 → 4）。"""
    return int(sc.split("_")[0].lstrip("abcdefghijklmnopqrstuvwxyz"))
