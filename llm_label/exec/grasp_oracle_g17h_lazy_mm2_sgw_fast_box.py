#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h_lazy_mm2_sgw_fast_box.py — 同 grasp_oracle_g17h_lazy_mm2_sgw_fast（規則、場景圖、排序、IK 完全相同），
只把 MoveIt 客戶端換成 faithful_v4_box.Server（場景物體＝直立方塊，RRT 全放大 3 cm、直線段 ctx 物體原尺寸；規格見 faithful_v4_box.py；
使用者 2026-11-14）。原 oracle 不改。
ctx 設定（入口包裝，不改各函式內容）：
  G17.grasp(S, Gr, x, present, sg, ...)：ctx＝{O_x}＋支撐物 {O_z : z∈present, sg["on"][x][z]}（同 grasp_g17h_lazy／grasp_g17f 的 supports）。
  G17.place：ctx＝{O_x}＋B。B 由呼叫來源決定：grasp_oracle_g17c.main 放到物體 j 時先呼叫 G17.dd_on(m2, sg2, x, j) → B＝O_j；
    放到桌上走 grasp_oracle_g17c.place_slot → 無 B。兩者都沒設定就呼叫 place → raise。
固定資料一律在啟動時載入、不計入請求時間（使用者 2026-11-14「要就每次重載要就一開始載的時間不算」→ 採啟動時載入）：
  場景：環境變數 ORACLE_PRELOAD（逗號分隔場景名）在 READY 前全部 GG3.load_scene；之後 GG3.load_scene 只查表，未預載 → raise。
  夾爪幾何（grasp_g17f.hand：夾爪碰撞網格、HandMesh、PadFaces）：G17.Gripper 建立後立即建好。
每次 grasp/place 回傳加 plan_attempts（faithful_v4_box 的 RRT 嘗試紀錄：ok、error_code、MoveIt planning_time、wall 秒）。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_mm2_sgw_fast as OF  # noqa: E402  (import 即套用 fast 版全部替換)
import faithful_v2 as F2                           # noqa: E402
import faithful_v4_box as F4                       # noqa: E402
import grasp_oracle_g17c as O17c                   # noqa: E402
import grasp_g17 as G17                            # noqa: E402
import grasp_g17f as Ff                            # noqa: E402
import grasp_gen_v3 as GG3                         # noqa: E402
import os                                          # noqa: E402

if O17c.F2 is not F2 or OF.OM.OS.O.O17c is not O17c:
    raise RuntimeError("oracle 模組鏈不符")
F2.Server = F4.Server

_grasp0, _place0, _dd_on0, _slot0 = G17.grasp, G17.place, G17.dd_on, O17c.place_slot
_DEST = {}


_PRE = {sc: GG3.load_scene(sc) for sc in filter(None, os.environ.get("ORACLE_PRELOAD", "").split(","))}
if not _PRE:
    raise RuntimeError("ORACLE_PRELOAD 未設定（固定資料須在啟動時載入）")


def load_scene_pre(sc):
    if sc not in _PRE:
        raise RuntimeError(f"{sc} 未預載（ORACLE_PRELOAD）")
    return _PRE[sc]


_Gripper0 = G17.Gripper


def gripper_pre(S):
    Gr = _Gripper0(S); Ff.hand(S, Gr); return Gr


def grasp_box(S, Gr, x, present, sg, *a, **k):
    S.ctx = {f"O{x}"} | {f"O{z}" for z in present if sg["on"][x][z]}
    S.plan_log = []
    try:
        r = _grasp0(S, Gr, x, present, sg, *a, **k)
        r["plan_attempts"] = S.plan_log
        return r
    finally:
        S.ctx = set()


def dd_on_box(m2, sg2, x, j):
    _DEST.clear(); _DEST.update(src="dd_on", x=x, b=f"O{j}")
    return _dd_on0(m2, sg2, x, j)


def place_slot_box(S, x, *a, **k):
    _DEST.clear(); _DEST.update(src="slot", x=x, b=None); S.plan_log = []
    try:
        r = _slot0(S, x, *a, **k)
        r["plan_attempts"] = list(S.plan_log)
        return r
    finally:
        _DEST.clear()


def place_box(S, x, *a, **k):
    if _DEST.get("x") != x:
        raise RuntimeError(f"place O{x} 的放置目標未設定：{_DEST}")
    S.ctx = {f"O{x}"} | ({_DEST["b"]} if _DEST["b"] else set())
    if _DEST.get("src") == "dd_on":             # 放到物體：一個請求一次 place；放桌上：place_slot 內多次 place 累計
        S.plan_log = []
    try:
        r = _place0(S, x, *a, **k)
        r["plan_attempts"] = list(S.plan_log)
        return r
    finally:
        S.ctx = set()
        if _DEST.get("src") == "dd_on":
            _DEST.clear()


G17.grasp, G17.place, G17.dd_on, O17c.place_slot = grasp_box, place_box, dd_on_box, place_slot_box
GG3.load_scene, G17.Gripper = load_scene_pre, gripper_pre
if O17c.GG3 is not GG3 or O17c.G17 is not G17:
    raise RuntimeError("grasp_oracle_g17c 的 GG3/G17 不是同一模組")

if __name__ == "__main__":
    O17c.main()
