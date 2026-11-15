#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_oracle_g17h_lazy_mm2_sgw_fast_box3.py — 同 grasp_oracle_g17h_lazy_mm2_sgw_fast_box2（規則、結果應完全相同），
只改「跨題保留的 FK 記錄」，讓每題時間與題目順序無關（使用者 2026-11-14 確認）。原檔不改。
問題（讀程式碼）：以下三個字典在 oracle 啟動後一直保留，同場景後面的題目會重用前面題目算過的值 → 每題時間與順序有關：
  grasp_g17.Gripper._pads（key＝finger 角 round 5：指墊相對 tool0，1 次 FK）
  grasp_g17.Gripper._fc  （key＝寬度 round 5：合爪角，F.close_angle）
  grasp_g17f.Hand._c     （key＝finger 角 round 6：夾爪各 link 相對 tool0，1 次 FK）
處理：
  固定資料（夾爪本身性質、與場景無關）＝啟動時算好、不計入每題時間（同場景/夾爪網格的規則）：
    finger＝np.arange(0, FINGER_MAX, CLOSE_STEP)（＝grasp_g17f.fgrid 的格點，同一 arange 運算式）的 Gripper.pads_tool0 與 Hand.rel；
    另 PadFaces 建表時（0.001 格點）已填入的 _pads。啟動後三個字典當下的 key 記為固定 key。
  其餘（由寬度算出的合爪角 fc 及其衍生的 finger 角，如 fgrid 終點、開爪序列 fc−k·CLOSE_STEP）：每題開始時清掉。
  每題開始＝客戶端送 {"cmd":"reset"}（本檔攔截，不交給 grasp_oracle_g17c.main；回 {"ok":true, removed:{...}, fixed:{...}}）。
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_oracle_g17h_lazy_mm2_sgw_fast_box2 as OB2  # noqa: E402  (import 即套用 box2 版全部替換)
import faithful as F                                     # noqa: E402
import grasp_g17 as G17                                  # noqa: E402
import grasp_g17f as Ff                                  # noqa: E402
import grasp_oracle_g17c as O17c                         # noqa: E402

_gripper_b = G17.Gripper
_ST = {}


def gripper_fixed(S):
    if _ST:
        raise RuntimeError("Gripper 建立兩次")
    Gr = _gripper_b(S)                                   # box 版：已建好 Ff.hand（含 PadFaces）
    H = Ff.hand(S, Gr)
    for f in np.arange(0.0, F.FINGER_MAX, G17.CLOSE_STEP):
        Gr.pads_tool0(float(f)); H.rel(float(f))
    _ST.update(Gr=Gr, H=H, fixed=dict(pads=set(Gr._pads), fc=set(Gr._fc), hand=set(H._c)))
    return Gr


def reset():
    if not _ST:
        raise RuntimeError("reset 在 Gripper 建立前")
    Gr, H, fx = _ST["Gr"], _ST["H"], _ST["fixed"]
    rm = {}
    for name, d in (("pads", Gr._pads), ("fc", Gr._fc), ("hand", H._c)):
        ks = [k for k in d if k not in fx[name]]
        for k in ks:
            del d[k]
        if set(d) != fx[name]:
            raise RuntimeError(f"{name} 清除後 key 不等於固定 key")
        rm[name] = len(ks)
    return dict(ok=True, removed=rm, fixed={k: len(v) for k, v in fx.items()})


class _Stdin:
    def __init__(self, src):
        self.src = src

    def __iter__(self):
        for line in self.src:
            s = line.strip()
            if s and json.loads(s).get("cmd") == "reset":
                print(json.dumps(reset()), flush=True); continue
            yield line


G17.Gripper = gripper_fixed

if __name__ == "__main__":
    sys.stdin = _Stdin(sys.stdin)
    O17c.main()
