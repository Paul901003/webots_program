#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""g17e_lost_diag.py — 診斷 g17c 可行 → g17e 不可行的 83 題（使用者 2026-11-09 確認；特別注意是不是 bbox 取法造成）。
不改任何既有檔案／輸出；只讀 g17c、g17e 篩題輸出，新輸出寫 data/eval/llm_label_g17e_lost_diag/（已存在則 raise）。

phase replay：每題參考解用 plan_check_g17e（oracle g17e）重跑一次、再用 plan_check_g17c（oracle g17c）重跑一次，
  存每次 oracle 呼叫的完整回應（含每個候選、每個 IK 解的關卡；去掉 traj）→ replay.json。
phase geom：對 g17e 第一個失敗的 pick，用該步請求的 moved/on 重建目標網格，逐候選重算 g17e plan_pose（bbox 規則），並另算：
  real_area＝同一個合爪指墊面（plan_pose 的 s、上抬 delta）與「真實網格」過質心、垂直 a 截面的重疊面積（bbox 版是 area）；
  dc_hull／dc_mesh＝凸包／原始網格沿 u 的入口點到質心距離（bbox 版是 dc）；bbox 入口比真實表面多出 dc − dc_mesh。
  → geom.json。用法：ROS_DOMAIN_ID=59 llm_label/experiments/g17_t2_pilot_20261108/g17e_lost_diag.py {replay|geom}
"""
import datetime
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label")); sys.path.insert(0, str(REPO / "llm_label" / "exec"))
OUT = REPO / "data" / "eval" / "llm_label_g17e_lost_diag"
SG_ROOT = REPO / "data" / "eval" / "llm_label_sg_perview"
FC = REPO / "data" / "eval" / "llm_label_tasks_t2_g17c_feasible" / "tasks.json"
FE = REPO / "data" / "eval" / "llm_label_tasks_t2_g17e_feasible" / "tasks.json"


def lost():
    c, e = json.loads(FC.read_text()), json.loads(FE.read_text())
    key = lambda t: (t["scene"], t["a"], t["b"])
    cf = {key(t) for t in c["tasks"]}
    L = [t for t in e["excluded"] if key(t) in cf]
    if len(L) != 83:
        raise RuntimeError(f"lost 題數 {len(L)} ≠ 83")
    return L


def strip(log):
    out = []
    for L in log:
        d = {k: v for k, v in L.items() if k != "traj"}
        if isinstance(d.get("chosen"), dict):
            d["chosen"] = {k: v for k, v in d["chosen"].items() if k != "traj"}
        out.append(d)
    return out


def replay():
    OUT.mkdir(parents=True, exist_ok=False)
    tasks = lost()
    res = {f"{t['scene']}|{t['a']}|{t['b']}": dict(scene=t["scene"], a=t["a"], b=t["b"], condition=t["condition"],
                                                    ref_plan=t["ref_plan"], e_ref_check_saved=t["ref_check"]) for t in tasks}
    import plan_check_g17c as PCc
    import plan_check_g17e as PCe
    t0 = time.perf_counter()
    for tag, PC in (("e", PCe), ("c", PCc)):
        proc = PC.OracleProc()
        try:
            home = proc.ask(cmd="home")["q"]
            for i, t in enumerate(tasks):
                k = f"{t['scene']}|{t['a']}|{t['b']}"
                sg, s0 = PC.load(SG_ROOT / t["scene"] / "scene_graph.json", home)
                o = PC.Oracle(proc, t["scene"], len(sg["nodes"]))
                ck = PC.check(t["ref_plan"], sg, s0, (t["a"], t["b"]), o)
                res[k][tag] = dict(feasible=ck["feasible"], fail_step=ck["fail_step"], feedback=ck["feedback"], log=strip(o.log))
                print(f"[{tag} {i + 1}/{len(tasks)}] {k} feasible={ck['feasible']} {ck['feedback']}", flush=True)
        finally:
            proc.close()
    # 一致性：g17e 重跑結果須與篩題輸出相同（不同表示有非決定性，記下不靜默）
    mism = [k for k, r in res.items() if r["e"]["feedback"] != r["e_ref_check_saved"]["feedback"]]
    mismc = [k for k, r in res.items() if not r["c"]["feasible"]]
    meta = dict(script=str(Path(__file__).relative_to(REPO)), built=datetime.datetime.now().isoformat(timespec="seconds"),
                src_c=str(FC.relative_to(REPO)), src_e=str(FE.relative_to(REPO)), n=len(tasks),
                e_feedback_mismatch=mism, c_not_feasible_on_replay=mismc, t_total=round(time.perf_counter() - t0, 1))
    (OUT / "replay.json").write_text(json.dumps(dict(build_meta=meta, tasks=res), ensure_ascii=False, indent=1))
    print(json.dumps(meta, ensure_ascii=False, indent=1))


def real_section(mesh, c, a, h0):
    """原始網格過 c、垂直 a 的截面 → (h0, z) 座標（相對 c）的 shapely 多邊形（奇偶規則處理內外圈）。"""
    from shapely.geometry import Polygon
    sec = mesh.section(plane_origin=c, plane_normal=a)
    if sec is None:
        return Polygon()
    polys = []
    for ent in sec.discrete:
        P = np.asarray(ent)
        if len(P) < 3:
            continue
        q = np.c_[(P - c) @ h0, P[:, 2] - c[2]]
        pg = Polygon(q).buffer(0)
        if pg.area > 0:
            polys.append(pg)
    out = Polygon()
    for pg in sorted(polys, key=lambda p: -p.area):
        out = out.symmetric_difference(pg)
    return out


def geom():
    import faithful as F
    import faithful_v2 as F2
    import grasp_g17 as G17
    import grasp_g17e as E
    import grasp_gen_v3 as GG3
    import grasp_oracle_g11 as O11
    R = json.loads((OUT / "replay.json").read_text())
    S = F2.Server(); Gr = G17.Gripper(S)
    out = {}
    try:
        for k, r in R["tasks"].items():
            fs = r["e"]["fail_step"]
            L = r["e"]["log"][fs] if fs is not None and fs < len(r["e"]["log"]) else None
            if L is None or L["cmd"] != "grasp":
                continue
            sg, meshes, _ = GG3.load_scene(r["scene"])
            moved = {int(a): v for a, v in L["moved"].items()}; on = {(int(a), int(b)) for a, b in L["on"]}
            sg2, m2 = O11.apply(sg, meshes, moved, on)
            x = int(L["target"]); mesh = m2[x]; c = np.array(sg2["nodes"][x]["centroid_m"])
            supports = [z for z in L["present"] if sg2["on"][x][z]]
            floor = max([0.0] + [float(m2[z].vertices[:, 2].max()) for z in supports])
            cands, _ = G17.GG.candidates(mesh, c)
            bb = E.BBox(mesh)
            ext = bb.hi - bb.lo
            vol_ratio = float(mesh.volume / np.prod(ext)) if mesh.is_volume else None
            rows = []
            for cd in cands:
                if "skipped" in cd:
                    rows.append(dict(axis=cd["axis"], skipped=cd["skipped"], width=cd["width"])); continue
                u, a = np.asarray(cd["u"], float), np.asarray(cd["a"], float)
                P = E.plan_pose(Gr, bb, mesh, cd, c, floor)
                w = np.cross(u, a); w /= np.linalg.norm(w)
                h0, rect = bb.section(c, a)
                sec = real_section(mesh, c, a, h0)
                pad = E.pad_poly(u, w, h0, P["s"] - P["dc"], P["delta"])
                try:
                    dch = float((c - G17.D.entry_point(mesh.convex_hull, c, u)) @ u)
                except ValueError:
                    dch = None
                try:
                    dcm = float((c - G17.D.entry_point(mesh, c, u)) @ u)
                except ValueError:
                    dcm = None
                rows.append(dict(axis=cd["axis"], theta=cd["theta"], h_sign=cd["h_sign"], width=cd["width"], plan_gate=P["gate"],
                                 dc_bbox=P["dc"], dc_hull=dch, dc_mesh=dcm, L=P["L"], s=P["s"], delta=P["delta"], fc_bbox=P["fc_bbox"],
                                 area_bbox=P["area"], area_max=P["area_max"], real_area=float(pad.intersection(sec).area),
                                 sec_area=float(sec.area), rect_area=float(rect.area)))
            out[k] = dict(scene=r["scene"], target=x, n_supports=len(supports), bbox_ext=ext.tolist(), vol_ratio=vol_ratio,
                          name=sg2["nodes"][x].get("name"), cands=rows)
            print(k, x, sg2["nodes"][x].get("name"), len(rows), flush=True)
    finally:
        S.close()
    (OUT / "geom.json").write_text(json.dumps(dict(build_meta=dict(script=str(Path(__file__).relative_to(REPO)),
                                                                   built=datetime.datetime.now().isoformat(timespec="seconds"),
                                                                   src=str((OUT / "replay.json").relative_to(REPO))), tasks=out),
                                              ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"replay": replay, "geom": geom}[sys.argv[1]]()
