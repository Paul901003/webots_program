"""sg_pred_common_c4.py — 同 sg_pred_common.py（不改），實例目錄換成新 GNN（pbn_lr1e4：plateau＋lr1e-4＋precise BN＋BCE）的 OOF 實例（使用者 2026-11-19「好」）。★ 新檔。
實例：srp_hull_divB_t101_{c4pbnlr1e490（stkb 1562）, occbc4pbnlr1e490（1640）, nbc4pbnlr1e490（1694）}，p=0.9、θ=1.01、oof。
  stkb 全量在同一目錄；依 srp/nk_lowel/scenes_common294.txt 分成 stkb（評估集 1268）與 stkbX（開發集 294），結果分開列（同 §16.1）。
  nb 少 2 場＝EXCLUDED_SCENES.json（nb6_scene0111、nb6_scene0056）；斷言兩者相同。
每場恰屬一個子集，否則 raise。介面同 sg_pred_common（REPO、EVAL、INST_ROOTS、HULL_ROOT、scenes()、ncount()），另加 PAIR_SCORE（meta 斷言用）。
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EVAL = REPO / "data" / "eval"
INST_ROOTS = {"stkb": "srp_hull_divB_t101_c4pbnlr1e490", "stkbX": "srp_hull_divB_t101_c4pbnlr1e490",
              "nb": "srp_hull_divB_t101_nbc4pbnlr1e490", "occb": "srp_hull_divB_t101_occbc4pbnlr1e490"}
PAIR_SCORE = {"stkb": "pair_score_c4pbnlr1e4_stkb.csv", "stkbX": "pair_score_c4pbnlr1e4_stkb.csv",
              "nb": "pair_score_c4pbnlr1e4_nb.csv", "occb": "pair_score_c4pbnlr1e4_occb.csv"}
HULL_ROOT = "srp_hull_mv2_v12_am1"
EXPECT = {"stkb": 1268, "stkbX": 294, "nb": 1694, "occb": 1640}
DEV294 = REPO / "srp" / "nk_lowel" / "scenes_common294.txt"
EXCL = Path(__file__).resolve().parent / "EXCLUDED_SCENES.json"


def scenes():
    """回傳 {scene: subset}，subset ∈ {stkb, stkbX, nb, occb}。"""
    dev = set(DEV294.read_text().split())
    if len(dev) != 294:
        raise RuntimeError("scenes_common294.txt 不是 294 場")
    out = {}
    for g, r in (("stkb", INST_ROOTS["stkb"]), ("nb", INST_ROOTS["nb"]), ("occb", INST_ROOTS["occb"])):
        for x in sorted(p.name for p in (EVAL / r).iterdir() if p.is_dir()):
            if not x.startswith(g):
                raise RuntimeError(f"{x} 前綴與 {g} 不符")
            sub = ("stkbX" if x in dev else "stkb") if g == "stkb" else g
            if x in out:
                raise RuntimeError(f"{x} 重複")
            out[x] = sub
    for sub, n in EXPECT.items():
        m = sum(v == sub for v in out.values())
        if m != n:
            raise RuntimeError(f"{sub}: {m} 場 != {n}")
    if dev - {s for s, v in out.items() if v == "stkbX"}:
        raise RuntimeError("開發集有場景不在 stkb 實例目錄")
    nb_all = {f"nb{n}_scene{i:04d}" for n in range(3, 7) for i in range(1, 425)}
    missing = nb_all - {s for s, v in out.items() if v == "nb"}
    if missing != set(json.loads(EXCL.read_text())["scenes"]):
        raise RuntimeError(f"nb 缺的場景 {sorted(missing)} ≠ EXCLUDED_SCENES")
    return out


def ncount(sc):
    """物體數（場景名前綴數字，例 stkb4_scene0001 → 4）。"""
    return int(sc.split("_")[0].lstrip("abcdefghijklmnopqrstuvwxyz"))
