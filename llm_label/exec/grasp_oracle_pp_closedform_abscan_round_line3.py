#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line3.py — ＝grasp_oracle_pp_closedform_abscan_round_line2.py（q_c cartesian 一次＋同一組路徑點在 0.7 檢查），
唯一差別：0.7 檢查時，ACM 暫時多允許「夾著的物體 vs 場景其他物體（O*）」，檢查完還原（使用者 2026-11-21「處理好來」）。★ 新檔；line2 不改。
目的（使用者已確認）：0.7 檢查只是為了「手指可能合得比 q_c 深」——同一條路徑、手指合深時會不會撞。
原因（closedform/timing/gg_line2_liftdiag/log/cartdiag_*.json）：line2 剩下的 8 次「q_c 抬起成功、0.7 第 1 點碰撞」，接觸全是物體對物體
  （夾著的目標物 vs 原本貼著的鄰近物體，深 0–0.6 mm；起點深 3.8–5.2 mm）；同一點在 q_c 用 S.check 也是同樣接觸、同樣 invalid——
  與手指角度無關，是 MoveIt cartesian（q_c 通過）與 GetStateValidity（invalid）兩種檢查對同一狀態判定不同（為什麼不同：待驗證，未讀 MoveIt 原始碼）。
  物體對物體的接觸與手指角度無關，已由 q_c 的 cartesian 判定（同原本規則）；0.7 檢查只加判「手指合深」會帶來的碰撞（夾爪、手臂 vs 物體／桌面等）。
作法：S.last_acm（faithful_v4_box 記的目前 ACM extra）＋[(held, Oz) for held in S.attached for Oz in S.world 中 O 開頭且 ≠ held] → S.acm → S.check → S.acm(原 extra)。
  夾著的物體須恰 1 個（否則 raise）。回傳格式同 line2。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line2 as L2   # noqa: E402

LA = L2.LA
G17, FMAX = LA.G17, LA.FMAX


def cart_line3(S, T, start_q, fc, waypoints):
    r1 = G17._rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=start_q, finger=fc), link="tool0", waypoints=waypoints, eef_step=0.01)
    if not r1["ok"]:
        return r1, None
    Q = r1["points"][1:]
    if not len(Q):
        raise RuntimeError("cartesian 路徑只有起點")
    if len(S.attached) != 1 or S.last_acm is None:
        raise RuntimeError(f"夾著的物體數 {len(S.attached)}≠1 或 ACM 未設定")
    held = next(iter(S.attached)); prev = [list(p) for p in S.last_acm]
    S.acm(prev + [[held, o] for o in sorted(S.world) if o.startswith("O") and o != held])
    try:
        res = S.check([dict(q=list(map(float, q)), finger=float(FMAX)) for q in Q])
    finally:
        S.acm(prev)
    bad = [i for i, r in enumerate(res) if not r["valid"]]
    r2 = dict(ok=not bad, fraction=(bad[0] / len(Q)) if bad else 1.0, n_states=len(Q),
              bad_index=bad[0] if bad else None, contacts=res[bad[0]]["contacts"][:6] if bad else None)
    return r1, r2


LA._cart2 = cart_line3
if LA.place2.__globals__["_cart2"] is not cart_line3:
    raise RuntimeError("替換失敗")

if __name__ == "__main__":
    sys.stdin = LA.OFF._Stdin(sys.stdin)
    LA.OFF.O17c.main()
