#!/usr/bin/python3
"""phys_hold_trace.py — 同步版只改一個變因：在夾取步加指定停頓（使用者 2026-11-15「好」）。⚠ 題目設計不夠嚴謹，暫時驗證。
沿用 phys_slip_trace.py（同步版 plan_exec_phys_sync.py＋逐步記錄，兩檔都不改），另加三個停頓（模擬秒；同步版 wait＝模擬前進、手臂保持最後指令）：
  --hold-descend s：第一次合爪指令送出前（＝下探到底後）先等 s；對應不同步版下探段比路徑長約 0.48 s。
  --hold-close s ：合爪指令完成後、開始判斷有沒有夾到前先等 s；對應不同步版合爪段長約 0.58 s。
  --hold-lift s  ：合爪後下一段手臂動作（抬起）完成後再等 s；對應不同步版抬起段長約 0.51 s。
只作用在第一次合爪（本題只有一次 pick）。停頓值記進 --rec 檔 meta。
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def pop(flag):
    if flag not in sys.argv:
        return 0.0
    i = sys.argv.index(flag); v = float(sys.argv[i + 1]); del sys.argv[i:i + 2]; return v


H = dict(descend=pop("--hold-descend"), close=pop("--hold-close"), lift=pop("--hold-lift"))
if "--nosync" in sys.argv:
    raise SystemExit("只用同步版")
import phys_slip_trace as ST  # noqa: E402  （import 時已套用同步版與記錄）

PE, GP = ST.PE, ST.PS.GP
S = dict(closed=0, lift_pending=False, applied=[])
_run0, _det0, _seg0 = GP.N.run, GP.N.detect_grip, GP.N.arm_seg


def _t(nd):
    return round(nd.js.header.stamp.sec + nd.js.header.stamp.nanosec * 1e-9, 3)


def run(self, ac, names, pts, times):
    if ac is self.grip and pts[0][0] == GP.CLOSE_POS:
        S["closed"] += 1
        if S["closed"] == 1 and H["descend"] > 0:
            S["applied"].append(["descend", _t(self)]); self.wait(H["descend"])
    return _run0(self, ac, names, pts, times)


def detect_grip(self):
    if S["closed"] == 1:
        if H["close"] > 0:
            S["applied"].append(["close", _t(self)]); self.wait(H["close"])
        S["lift_pending"] = True
    return _det0(self)


def arm_seg(self, seg, scale):
    e = _seg0(self, seg, scale)
    if S["lift_pending"]:
        S["lift_pending"] = False
        if H["lift"] > 0:
            S["applied"].append(["lift", _t(self)]); self.wait(H["lift"])
    return e


GP.N.run, GP.N.detect_grip, GP.N.arm_seg = run, detect_grip, arm_seg
if __name__ == "__main__":
    import json
    try:
        PE.main()
    finally:
        R = ST.REC
        Path(ST.rp).write_text(json.dumps(dict(meta=dict(nosync=False, holds=H, applied=S["applied"], n_close=S["closed"],
                                                         n_sup=None if R["sup"] is None else len(R["sup"]), n_effort=len(R["effort"]), n_js=len(R["js"])), **R)))
