#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""phys_repro_compare.py — 比對 phys_repro_0245/ 各條件各次的逐步記錄與結果（使用者 2026-11-15「好」）。⚠ 題目設計不夠嚴謹，暫時驗證。
同步條件：用 phys_repro_trace 的 MARK 切出每次（MARK 後到下一個 MARK 前＝該次 home＋整題；最後一段是收尾 home，丟掉）。
  逐步記錄只在送指令／等待時記一筆（非每模擬步），各次筆數不同無法逐筆對齊 → 只記筆數與經過的模擬時間（時序是否相同）。
  另比「里程碑」：每步結束時全部物體位置、手指角、最終全部物體位置，與第 0 次的最大差（poses 已四捨五入到 1e-5 m）。
不同步條件（C3）：無逐步記錄，只比 plan_exec_phys 輸出的每步結束位姿、手指角、最終位姿。
結果欄：completed、stop、lift_dz（pick 步被夾物上升 m）、最終 A（O5）位置。輸出 phys_repro_0245/compare.json＋stdout。"""
import json
import sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent / "phys_repro_0245"


def runs_sync(tag_files):
    out = []
    for f in tag_files:
        L = json.loads(f.read_text())["log"]
        seg, cur = [], None
        for e in L:
            if isinstance(e, list) and e and e[0] == "MARK":
                if cur is not None:
                    seg.append(cur)
                cur = []
            elif cur is not None:
                cur.append(e)
        out += seg                                  # 最後一個 MARK 之後是收尾 home，迴圈結束時不加入
    return out


def vec(e):
    names, pos = e[1], e[2]; poses = e[4]
    j = [pos[names.index(n)] for n in sorted(names)] if names else []
    o = [c for k in sorted(poses) for c in poses[k][0]]
    return np.array(j, float), np.array(o, float)


def cmp_sync(rs):
    """逐步記錄只在每次送指令／等待時記一筆（不是每個模擬步），各次筆數不同就無法逐筆對齊；
    這裡只記每次的筆數與這次從 home 開始到結束經過的模擬時間（兩者不同 ⇔ 時序不同）。"""
    return [dict(run=i, n_entries=len(r), sim_dur_s=round(r[-1][0] - r[0][0], 4)) for i, r in enumerate(rs)]


def cmp_milestone(oc):
    """以第 0 次為基準：每步結束時全部物體位置、手指角、最終全部物體位置的最大差。"""
    def flat(o):
        v = [c for st in o["step_poses"] for k in sorted(st) for c in st[k]] + [c for f in o["fingers"] for c in (f or [])]
        return np.array(v + [c for k in sorted(o["final_all"]) for c in o["final_all"][k]], float)
    b = flat(oc[0]); return [float(np.max(np.abs(flat(o) - b))) if len(flat(o)) == len(b) else None for o in oc]


def outcome(f):
    rows = json.loads(f.read_text())["rows"]; out = []
    for r in rows:
        st = r["steps"]
        out.append(dict(completed=r["completed"], stop=r["stop"], lift_dz=[s.get("lift_dz") for s in st],
                        fingers=[s.get("fingers") for s in st], final_A=r["final"][r["A"]]["pos"],
                        step_poses=[{k: v["pos"] for k, v in s["poses"].items()} for s in st], final_all={k: v["pos"] for k, v in r["final"].items()}))
    return out


def main():
    rep = {}
    for c in ("C0", "C1", "C2", "C3", "C4"):
        if c in ("C0", "C2"):
            fs = [D / f"{c}.json"]; tr = [D / f"{c}_trace.json"]
        else:
            fs = sorted(D.glob(f"{c}_[0-9].json")); tr = sorted(D.glob(f"{c}_[0-9]_trace.json"))
        if not fs or not fs[0].exists():
            continue
        oc = [o for f in fs for o in outcome(f)]
        rec = dict(n=len(oc), outcomes=[dict(completed=o["completed"], stop=o["stop"], lift_dz=o["lift_dz"], final_A=o["final_A"]) for o in oc])
        fa = np.array([o["final_A"] for o in oc]); rec["final_A_spread_m"] = float(np.max(fa.max(0) - fa.min(0)))
        rec["milestone_maxdiff_vs_run0_m"] = cmp_milestone(oc)
        if tr and tr[0].exists():
            rs = runs_sync(tr)
            if len(rs) != len(oc):
                raise RuntimeError(f"{c}：切出 {len(rs)} 段 != 結果 {len(oc)}")
            rec["timing"] = cmp_sync(rs)
        rep[c] = rec
        print(c, "n", len(oc), "完成", [o["completed"] for o in oc], "stop", [o["stop"] for o in oc],
              "lift_dz", [o["lift_dz"] for o in oc], "最終A位置最大差 mm", round(rec["final_A_spread_m"] * 1000, 3))
        print("   各次 vs 第0次：每步結束＋最終 全物體位置／手指角 最大差", rec["milestone_maxdiff_vs_run0_m"])
        if "timing" in rec:
            print("   各次 記錄筆數", [t["n_entries"] for t in rec["timing"]], "經過模擬時間 s", [t["sim_dur_s"] for t in rec["timing"]])
    (D / "compare.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
