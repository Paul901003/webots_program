#!/usr/bin/env python3
"""real_r5_board_center_v2.py — v2（12-10）：f1210h 未過自訂門檻（四法差 1.146 mm）但使用者「同意」手動採用（real_calib_accept.py）→
  允許「未通過但 current.json accepted_manually 指向這次」：加 --accepted-current <current.json>，其 X_from 檔名須與 --hist 相同、且有 accepted_manually。v1 不動。
原說明：real_r5_board_center.py — R5：場景中心＝板子現在的位置（使用者 2026-12-10 選 2）。離線、手臂不動。★ 新檔。
讀一次完整標定的 history json（real_calib_auto_v2 full 產）：其 shots（角點、關節）、X_methods（TSAI/PARK/HORAUD/DANIILIDIS）、內參檔。
板子中心＝9×6 內角點格的中心（objp 的 ((9−1)/2, (6−1)/2)·square）＝10×7 方格區的中心。各張：fk(q)·X·PnP·center → DH base 座標。
報：中心（各方法×各張平均）、d＝水平距離、ψ＝atan2(y,x)；一致性：四法中心彼此最大差、H 張與平均差（> TOL_MM raise）、各張散布。
可行性：d 是否在 --d-lo/--d-hi（預設 r 0.58 的共同 d 區間 [0.7029, 0.7273]，runs/r5/radius_fixed_58.json）；不在則報徑向要移多少。
  pan：--plan 的所有 pan 加 (ψ−135°) 後，檢查是否存在整數圈 k 使全部落在 ±360°。
輸出 --out json（已存在 raise）。用法：python3 real_r5_board_center.py --hist runs/calib/history/full_<時間>.json --out runs/r5/board_center_<session>.json
"""
import argparse, datetime, hashlib, json, math, sys
from pathlib import Path
import cv2
import numpy as np
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import types
sys.modules.setdefault("real_jog_urscript_v2", types.ModuleType("real_jog_urscript_v2"))  # 只用 fk，不連手臂
import real_calib_auto_v2 as CA  # noqa: E402
TOL_MM = 2.0
R58 = HERE / "runs" / "r5" / "radius_fixed_58.json"
PLAN = HERE / "runs" / "r5" / "planned_paths_real_r058.json"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--hist", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--accepted-current", default=None); ap.add_argument("--intr", default=None, help="預設＝該次標定 build_meta 記的內參"); a = ap.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    Hh = json.loads(Path(a.hist).read_text())
    if not Hh.get("passed"):
        if not a.accepted_current:
            raise RuntimeError(f"這次標定沒通過品質門檻：{Hh.get('fails')}（若已手動採用，給 --accepted-current）")
        C = json.loads(Path(a.accepted_current).read_text())
        if Path(C.get("X_from", "")).name != Path(a.hist).name or "accepted_manually" not in C:
            raise RuntimeError("--accepted-current 不是手動採用這次標定的 current.json")
    a.intr = a.intr or Hh["build_meta"]["intr"]; ctx = CA.Ctx(a.intr)
    ctr_b = np.array([(CA.PATTERN[0] - 1) / 2 * ctx.sq, (CA.PATTERN[1] - 1) / 2 * ctx.sq, 0, 1])
    shots = []
    for s in Hh["shots"]:
        j = json.loads(Path(s["json"]).read_text())
        if j.get("found"):
            shots.append(dict(tag=s["tag"], q=np.array(j["q_rad"]), c=np.array(j["corners_px"], np.float32).reshape(-1, 1, 2)))
    if not shots or shots[0]["tag"] != "H":
        raise RuntimeError("第一張可用照片不是 H")
    per = {}
    for name, Xl in Hh["X_methods"].items():
        X = np.array(Xl); per[name] = np.array([(CA.fk(s["q"]) @ X @ ctx.pnp(s["c"])[0] @ ctr_b)[:3] for s in shots])
    mean_m = {k: v.mean(0) for k, v in per.items()}
    agree = max(np.linalg.norm(mean_m[x] - mean_m[y]) for x in mean_m for y in mean_m) * 1000
    P = per["PARK"]; c = P.mean(0); h_dev = float(np.linalg.norm(P[0] - c) * 1000); spread = (P.std(0) * 1000).round(2).tolist()
    d = float(np.hypot(c[0], c[1])); psi = math.degrees(math.atan2(c[1], c[0])) % 360
    lo, hi = json.loads(R58.read_text())["summary"]["d_window"]
    pl = json.loads(PLAN.read_text()); pans = np.degrees([w["positions"][0] for sg in pl["paths"] for w in sg["waypoints"]]) + (psi - 135.0)
    ks = [k for k in range(-2, 3) if (pans + 360 * k).min() >= -360 and (pans + 360 * k).max() <= 360]
    res = dict(center_base_m=c.round(4).tolist(), d_m=round(d, 4), psi_deg=round(psi, 2), d_ok=lo <= d <= hi, d_window=[lo, hi],
               move_radial_cm=0.0 if lo <= d <= hi else round(((lo + hi) / 2 - d) * 100, 1),
               methods_agree_mm=round(float(agree), 2), H_vs_mean_mm=round(h_dev, 2), per_shot_std_mm=spread, n_shots=len(shots),
               pan_range_deg=[round(float(pans.min()), 1), round(float(pans.max()), 1)], pan_k_ok=ks,
               build_meta=dict(script="llm_label/real_robot/real_r5_board_center_v2.py", hist=a.hist, hist_sha=hashlib.sha256(Path(a.hist).read_bytes()).hexdigest()[:16],
                               intr=a.intr, built=datetime.datetime.now().isoformat(timespec="seconds"), tol_mm=TOL_MM, argv=sys.argv))
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "build_meta"}, ensure_ascii=False))
    if agree > TOL_MM or h_dev > TOL_MM:
        raise RuntimeError(f"一致性不過：四法差 {agree:.2f} mm、H 與平均差 {h_dev:.2f} mm（門檻 {TOL_MM}）")


if __name__ == "__main__":
    main()
