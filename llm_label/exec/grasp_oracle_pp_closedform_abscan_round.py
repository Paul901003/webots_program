#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_pp_closedform_abscan_round.py — ＝grasp_oracle_pp_closedform_abscan.py（A、B 逐格，E、G 快速版），唯一差別：
夾法排序用的面積 area_at 輸出四捨五入到 1e-9 m²（0.001 mm²）（使用者 2026-11-20「四捨五入…沒問題就跑全部」）。★ 新檔；grasp_lazy_approach.py 不改。
原因（規格 §16 已驗證）：grasp_lazy_approach.py 排序鍵 (-area, i, -sign) 直接比浮點面積；兩片指墊都完整壓在截面內時面積皆 0.0021 m²，
  但浮點尾數雜訊（例 0.0021000000000000007）先於 i、sign 決定順序。四捨五入後同面積者固定照 i、sign 排。
作法：替換模組全域 GLA.area_at（grasp_lazy_approach 內以全域名呼叫），排序與 chosen["area"] 都用四捨五入後的值。"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_pp_closedform_abscan as OA_    # noqa: E402  (A_MODE/B_MODE="scan")

CFA = OA_.CFA
GLA = CFA.GLA
AREA_DEC = 9
_area0 = GLA.area_at


def area_round(*a, **k):
    return round(_area0(*a, **k), AREA_DEC)


GLA.area_at = area_round
if CFA.A_MODE != "scan" or CFA.B_MODE != "scan" or CFA.E_MODE != "fast" or CFA.G_MODE != "fast" or _area0.__module__ != GLA.__name__:
    raise RuntimeError("設定不符")

if __name__ == "__main__":
    sys.stdin = OA_.OB_.OC.LA.OFF._Stdin(sys.stdin)
    OA_.OB_.OC.LA.OFF.O17c.main()
