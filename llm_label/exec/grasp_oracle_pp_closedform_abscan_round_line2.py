#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line2.py — ＝grasp_oracle_pp_closedform_abscan_round_line1.py，唯一差別：手指 0.7 檢查的狀態
＝q_c cartesian 回傳的路徑點（不含起點），不再內插補點（使用者 2026-11-21「處理好來」）。★ 新檔；line1 不改。
原因（closedform/timing/gg_liftdiag_fail18/log/cartdiag_*.json，87 次拿取抬起）：line1 在 0.7 先內插補點才檢查，q_c 那次 MoveIt 只檢查 cartesian
  每 1 cm 的點；14 次「q_c 抬起成功、0.7 第 1 個補點碰撞」的接觸全是物體對物體（夾著的目標物 vs 原本貼著的鄰近物體，深 3.2–5.2 mm），
  與手指角度無關——是兩個角度檢查的點不同，不是手指合深會撞。改成兩角度檢查同一組狀態（＝MoveIt cartesian 在 q_c 檢查的點）。
回傳格式同 line1（r2：ok、fraction＝第一個 invalid 的 index ÷ 狀態數、n_states、bad_index、contacts）。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round_line1 as L1   # noqa: E402

LA = L1.LA
G17, FMAX = LA.G17, LA.FMAX


def cart_line2(S, T, start_q, fc, waypoints):
    r1 = G17._rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=start_q, finger=fc), link="tool0", waypoints=waypoints, eef_step=0.01)
    if not r1["ok"]:
        return r1, None
    Q = r1["points"][1:]
    if not len(Q):
        raise RuntimeError("cartesian 路徑只有起點")
    res = S.check([dict(q=list(map(float, q)), finger=float(FMAX)) for q in Q])
    bad = [i for i, r in enumerate(res) if not r["valid"]]
    r2 = dict(ok=not bad, fraction=(bad[0] / len(Q)) if bad else 1.0, n_states=len(Q),
              bad_index=bad[0] if bad else None, contacts=res[bad[0]]["contacts"][:6] if bad else None)
    return r1, r2


LA._cart2 = cart_line2
if LA.place2.__globals__["_cart2"] is not cart_line2:
    raise RuntimeError("替換失敗")

if __name__ == "__main__":
    sys.stdin = LA.OFF._Stdin(sys.stdin)
    LA.OFF.O17c.main()
