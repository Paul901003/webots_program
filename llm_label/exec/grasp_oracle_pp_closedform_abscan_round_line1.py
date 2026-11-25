#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round_line1.py — ＝grasp_oracle_pp_closedform_abscan_round.py，唯一差別：
抬起（規格 SPEC_grasp_lazy_approach §3 #8）與直線下放（#13）改成「只規劃一次、同一條路徑在 0.7 檢查」（使用者 2026-11-21「好」）。★ 新檔；
grasp_oracle_pp_lazyapproach.py 不改（替換其模組全域 _cart2）。
目的：手臂實際要執行的那一條直線路徑，在手指 q_c 到 0.7 之間都不撞（規劃時不知道真實物體形狀，手指最少停 q_c、最多合到 0.7）。
原做法：q_c、0.7 各規劃一次 cartesian，兩條關節點須一致（差 >1e-6° raise）。前提「規劃結果固定」不成立：nb4_scene0091 放置下放起點
  手臂伸直（數值 IK 退回解），同一請求重送 5 次，0.7 有 1 次手肘反向（差 81.8°）、q_c 5 次間差 0.0003°
  （closedform/timing/cartdiag_0091/log/cart2diag_*.json）。
新做法（比照 §3 #12 RRT 搬運段：q_c 規劃、同一路徑 0.7 重檢）：
  1. 手指 q_c 規劃一次 cartesian（同原第一次，MoveIt 規劃時檢查 q_c 碰撞，須 fraction 1）；這條即執行路徑（呼叫端用第一個回傳值）。
  2. 同一條路徑相鄰點線性內插到「關節角變化加總 ≤ LLM_LVSF×22π＝0.0249 rad」（LA._densify，同 #12），去掉起點（原 0.7 cartesian
     亦不檢查起點狀態——待驗證假設，沿用原範圍），手指 0.7 逐一 S.check。S.check 與 cartesian 同為 faithful_v4_box "line" 場景、同一 ACM
     （faithful_v4_box.CMD_MODE；呼叫當下場景與 ACM 不變）。
  3. 回傳第二值 r2＝dict(ok＝全部 valid, fraction＝第一個 invalid 的 index ÷ 檢查狀態數（全 valid＝1.0）, n_states, bad_index, contacts)；
     呼叫端原本的 up2/dn2 判斷（not ok → no_path / cartesian_lift_max、cartesian_lower_max）不變。
  不再規劃第二次、不再比較兩條路徑。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan_round as OR_   # noqa: E402

LA = OR_.OA_.OB_.OC.LA
G17, FMAX = LA.G17, LA.FMAX
_cart0 = LA._cart2


def cart_line1(S, T, start_q, fc, waypoints):
    r1 = G17._rpc(S, T, "cartesian", cmd="cartesian", start=dict(q=start_q, finger=fc), link="tool0", waypoints=waypoints, eef_step=0.01)
    if not r1["ok"]:
        return r1, None
    Q = LA._densify(r1["points"])[1:]
    if not len(Q):
        raise RuntimeError("cartesian 路徑只有起點")
    res = S.check([dict(q=list(map(float, q)), finger=float(FMAX)) for q in Q])
    bad = [i for i, r in enumerate(res) if not r["valid"]]
    r2 = dict(ok=not bad, fraction=(bad[0] / len(Q)) if bad else 1.0, n_states=len(Q),
              bad_index=bad[0] if bad else None, contacts=res[bad[0]]["contacts"][:6] if bad else None)
    return r1, r2


LA._cart2 = cart_line1
if LA.place2.__globals__["_cart2"] is not cart_line1 or LA._densify.__module__ != LA.__name__:
    raise RuntimeError("替換失敗")

if __name__ == "__main__":
    sys.stdin = LA.OFF._Stdin(sys.stdin)
    LA.OFF.O17c.main()
