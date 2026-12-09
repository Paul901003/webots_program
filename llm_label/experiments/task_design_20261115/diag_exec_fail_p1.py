#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_exec_fail_p1.py — SPEC_diag_exec_fail_pp_range0p2.md §2 第一步（使用者 2026-12-08「好」）。★ 新檔，只讀，不寫 data root。
P-P（mpdp005，range 0.2）最後結果為 geo／geo_place／lift_fail／做完但 A 不在 B 上的題：逐題逐動作列紀錄數值。
- 結果分類＝summarize_range0p2.stage；節點↔GT＝eval_sg_pred_bbox.mesh_objmap（rep／frag／ghost_only）。
- 上游都對＝名詞全對（names.json correct）且最後計畫用到的節點都是 rep 且 goal_pred 換 GT＝題目 (A, B)。
- 物體尺寸＝controllers/ycb_supervisor/ycb_geometries.json（物體座標系 center、size）；世界座標＝pos＋R·center。
- pick：手臂接觸點（紀錄 link 名為 '?'）做主方向（SVD）→ 沿主方向的跨距、目標物中心投影是否落在兩端之間、目標物沿該方向的寬度；
  手臂接觸到的物體＝場景接觸點與手臂接觸點座標相同（差 < 1e-4 m）的物體。物體姿態取該步之前（上一步結束或 init）。
- 做完但 A 不在 B 上：成功規則（phys_llm_v5c_report）＝completed 且 A–B 有接觸點且 A 中心高於 B 中心；另算 A 底對 B 頂高度差、A 中心是否在 B 水平外框內、
  A 最後一次 place 結束時 vs 最終位移、B 相對 init 位移、A 有沒有被抬起（lift_dz ≥ 0.05）。
輸出：logs/diag_exec_fail/p1.json、RESULT_diag_exec_fail_p1.md（已存在 raise）。
"""
import datetime
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import summarize_range0p2 as SR        # noqa: E402
import build_sg_pred_bbox as B         # noqa: E402
import eval_sg_pred_bbox as EB         # noqa: E402

TAG = "occmalisBCEmpdp005p9_drop50"
EV = B.EVAL
GEO = json.loads((HERE.parents[2] / "controllers" / "ycb_supervisor" / "ycb_geometries.json").read_text())
LIFT_OK = 0.05
OUTJ = HERE / "logs" / "diag_exec_fail" / "p1.json"
RES = HERE / "RESULT_diag_exec_fail_p1.md"
FAILS = ["規劃失敗：geo", "規劃失敗：geo_place", "物理：沒做完（lift_fail）", "物理：做完但 A 不在 B 上"]


def geom(obj, pose):
    if obj not in GEO:
        raise KeyError(f"ycb_geometries 沒有 {obj}")
    R = np.array(pose["rot"], float).reshape(3, 3); g = GEO[obj]
    c = np.array(pose["pos"], float) + R @ np.array([g["center"][k] for k in "xyz"])
    return c, R, np.array([g["size"][k] for k in "xyz"])


def half_along(R, size, d):
    return float(sum(abs(R[:, k] @ d) * size[k] / 2 for k in range(3)))


def nodemap(sc):
    om = EB.mesh_objmap(B.inst_path(TAG, sc).parent.parent.name, B.HULL_ROOT, sc)
    psg = json.loads((EV / f"llm_label_pp_sg_bbox_{TAG}" / sc / "scene_graph.json").read_text())
    m = {}
    for n in psg["nodes"]:
        if n["label"] != n["id"] + 1:
            raise RuntimeError(f"{sc}: 節點 id/label 不對應")
        o = om["inst"][n["label"]]; m[n["id"]] = (o["obj"], o["role"])
    return m


def upstream(t, nm, names):
    items = names.get(t["key"])
    if items is None:
        raise RuntimeError(f"{t['key'][:10]} 沒有 names.json 紀錄")
    names_ok = all(x["correct"] for x in items)
    used = set()
    for st in t["rounds"][-1]["plan"] or []:
        for f in ("target", "destination"):
            v = st.get(f)
            if v is not None and v != "table":
                if v not in t["ids"]:
                    raise RuntimeError(f"{t['key'][:10]} 計畫物體 {v} 不在 ids")
                used.add(t["ids"].index(v))
    roles = {i: nm[i][1] for i in used}
    gp = t.get("goal_pred")
    goal_ok = bool(gp) and None not in gp and all(nm[i][1] == "rep" for i in gp) and (nm[gp[0]][0], nm[gp[1]][0]) == (t["name_a"], t["name_b"])
    return dict(names_ok=names_ok, names_wrong=[f"{x['noun']}→{x['node_obj']}({x['node_role']})" for x in items if not x["correct"]],
                plan_nodes={str(i): f"{nm[i][0]}({nm[i][1]})" for i in sorted(used)}, plan_all_rep=all(r == "rep" for r in roles.values()),
                goal_ok=goal_ok, upstream_ok=names_ok and all(r == "rep" for r in roles.values()) and goal_ok)


def pick_info(row, si, nm):
    s = row["steps"][si]
    k = int(re.match(r"pp:pick\(O(\d+)\)", s["action"]).group(1))
    obj, role = nm[k]
    prev = row["init"] if si == 0 else row["steps"][si - 1]["poses"]
    rp = np.array([p[:3] for p in (s["contacts"] or {}).get("robot", [])], float).reshape(-1, 3)
    touched = sorted({o for o, pts in (s["contacts"] or {}).get("scene", {}).items()
                      if any(np.abs(np.array(p[:3]) - q).max() < 1e-4 for p in pts for q in rp)})
    d = dict(scene=row["scene"], key=row["key"][:10], step=si, action=s["action"], node=k, target=obj, role=role,
             lift_dz_cm=round(100 * (s.get("lift_dz") or 0), 2), lifted_obj=s.get("lifted_obj"), n_robot_pts=len(rp), touched=touched,
             fingers_closed=s.get("fingers_closed"), close_planned=None if s.get("close_finger_planned") is None else round(s["close_finger_planned"], 4),
             collision=row["collision"].get(obj) if obj else None, span_cm=None, width_cm=None, center_between=None)
    if obj and len(rp) >= 2:
        c, R, size = geom(obj, prev[obj])
        u = np.linalg.svd(rp - rp.mean(0))[2][0]
        pr = rp @ u; pc = float(c @ u)
        d.update(span_cm=round(100 * float(pr.max() - pr.min()), 2), width_cm=round(200 * half_along(R, size, u), 2),
                 center_between=bool(pr.min() <= pc <= pr.max()))
    return d


def place_info(row):
    A, Bo = row["A"], row["B"]
    cA, RA, sA = geom(A, row["final"][A]); cB, RB, sB = geom(Bo, row["final"][Bo])
    z = np.array([0, 0, 1.0])
    dz = (cA[2] - half_along(RA, sA, z)) - (cB[2] + half_along(RB, sB, z))
    inx = abs(cA[0] - cB[0]) <= half_along(RB, sB, np.array([1.0, 0, 0])) and abs(cA[1] - cB[1]) <= half_along(RB, sB, np.array([0, 1.0, 0]))
    last = None
    for s in row["steps"]:
        if s["action"].startswith("pp:place") and s.get("poses") and A in s["poses"]:
            last = s
    lifted = any(s.get("lifted_obj") == A and (s.get("lift_dz") or 0) >= LIFT_OK for s in row["steps"])
    after = None if last is None else round(100 * float(np.linalg.norm(np.array(row["final"][A]["pos"]) - np.array(last["poses"][A]["pos"]))), 2)
    bmove = round(100 * float(np.linalg.norm(np.array(row["final"][Bo]["pos"]) - np.array(row["init"][Bo]["pos"]))), 2)
    return dict(A=A, B=Bo, picked=row["picked"], A_lifted=lifted, dz_bottomA_topB_cm=round(100 * dz, 2), A_center_in_B_xy=bool(inx),
                A_move_after_last_place_cm=after, B_move_from_init_cm=bmove)


def main():
    if RES.exists() or OUTJ.exists():
        raise FileExistsError(RES if RES.exists() else OUTJ)
    pn = SR.load("llm_label_plan_formal_pp_bbox_mpdp005_range0p2")
    S = set(SR.S4350.read_text().split())
    K = {k for k, t in SR.load("llm_label_plan_formal_gg_v5b").items() if t["scene"] in S}
    if len(K) != 244 or set(pn) != K:
        raise RuntimeError("題目不是同 244 題")
    phrows = {r["key"]: r for r in json.loads((SR.RUNS / "pp_mpdp005_range0p2_full_r0.json").read_text())["rows"]}
    ph = SR.phys("pp_mpdp005_range0p2_full_r0_report.json")
    names = {}
    for f in (EV / f"llm_label_clipnames_bbox_{TAG}").glob("*/names.json"):
        for x in json.loads(f.read_text())["tasks"]:
            names[x["key"]] = x["items"]
    st = {k: SR.stage(pn[k], ph) for k in K}
    tasks, picks_fail, picks_ok = [], [], []
    nmc = {}
    for k in sorted(K, key=lambda k: (pn[k]["scene"], k)):
        t = pn[k]; sc = t["scene"]
        nm = nmc.setdefault(sc, nodemap(sc))
        if k in phrows:
            for si, s in enumerate(phrows[k]["steps"]):
                if s["action"].startswith("pp:pick"):
                    p = pick_info(phrows[k], si, nm)
                    (picks_ok if p["lift_dz_cm"] >= 100 * LIFT_OK else picks_fail).append(dict(p, outcome=st[k]))
        if st[k] not in FAILS:
            continue
        r = dict(key=k[:10], scene=sc, type=t["type"], A=t["name_a"], B=t["name_b"], outcome=st[k], **upstream(t, nm, names))
        if st[k].startswith("規劃失敗"):
            c = t["rounds"][-1]["check_o"]; fs = c["fail_step"]; plan = t["rounds"][-1]["plan"]
            a = plan[fs] if fs is not None and fs < len(plan) else None
            node = lambda v: None if v in (None, "table") else f"{v}={nm[t['ids'].index(v)][0]}({nm[t['ids'].index(v)][1]})"
            r.update(fail_step=fs, fail_action=None if a is None else a["action"], fail_target=None if a is None else node(a.get("target")),
                     fail_dest=None if a is None else (a.get("destination") if a.get("destination") == "table" else node(a.get("destination"))),
                     feedback=c["feedback"])
        elif st[k] == "物理：做完但 A 不在 B 上":
            rep = ph[k]; r.update(contact_ab=rep["contact_ab"], a_above_b=rep["a_above_b"], **place_info(phrows[k]))
        tasks.append(r)
    for p in picks_fail:
        if p["outcome"] != "物理：沒做完（lift_fail）":
            raise RuntimeError(f"沒抬起的 pick 不在 lift_fail 題：{p['key']} {p['outcome']}")
    OUTJ.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(script="llm_label/experiments/task_design_20261115/diag_exec_fail_p1.py", spec="SPEC_diag_exec_fail_pp_range0p2.md",
                built=datetime.datetime.now().isoformat(timespec="seconds"), plan_root="llm_label_plan_formal_pp_bbox_mpdp005_range0p2",
                phys="phys_llm_v5c_runs/pp_mpdp005_range0p2_full_r0(.json/_report.json)", objmap="eval_sg_pred_bbox.mesh_objmap", lift_ok_m=LIFT_OK)
    OUTJ.write_text(json.dumps(dict(build_meta=meta, tasks=tasks, picks_fail=picks_fail, picks_ok=picks_ok), indent=1, ensure_ascii=False))
    write_md(tasks, picks_fail, picks_ok, meta)


def tf(v):
    return "—" if v is None else ("是" if v is True else "否" if v is False else str(v))


def write_md(tasks, pf, po, meta):
    L = [f"# RESULT：P-P（mpdp005，range 0.2）執行失敗三類，第一步只讀紀錄（{datetime.date.today()}）", "",
         f"規格：SPEC_diag_exec_fail_pp_range0p2.md。程式：diag_exec_fail_p1.py（{meta['built']}）；明細 logs/diag_exec_fail/p1.json。",
         "- 對象＝最後結果 geo／geo_place／lift_fail／做完但 A 不在 B 上 的全部題（分類＝summarize_range0p2.stage）。物理各 1 輪。",
         "- 上游都對＝名詞全對＋計畫只用 rep 節點＋goal_pred 換 GT＝(A, B)。只寫紀錄數值，原因未驗證。", "",
         "## 1. 題數", "", "| 結果 | 題數 | 上游都對 | 名詞有錯 | 計畫用到非 rep 節點 | 目標判定錯 |", "|---|---|---|---|---|---|"]
    for o in FAILS:
        x = [t for t in tasks if t["outcome"] == o]
        L.append(f"| {o} | {len(x)} | {sum(t['upstream_ok'] for t in x)} | {sum(not t['names_ok'] for t in x)} | "
                 f"{sum(not t['plan_all_rep'] for t in x)} | {sum(not t['goal_ok'] for t in x)} |")
    x = tasks
    L.append(f"| 合計 | {len(x)} | {sum(t['upstream_ok'] for t in x)} | {sum(not t['names_ok'] for t in x)} | {sum(not t['plan_all_rep'] for t in x)} | {sum(not t['goal_ok'] for t in x)} |")
    L += ["", "## 2. 路徑找不到解（geo／geo_place）逐題", "",
          "| 場 | key | 結果 | 上游都對 | 名詞錯 | 失敗步 | 動作 | 目標節點 | 目的地 | 回饋 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for t in tasks:
        if t["outcome"].startswith("規劃失敗"):
            L.append(f"| {t['scene']} | {t['key']} | {t['outcome'][5:]} | {tf(t['upstream_ok'])} | {'；'.join(t['names_wrong']) or '—'} | {tf(t['fail_step'])} | "
                     f"{tf(t['fail_action'])} | {tf(t['fail_target'])} | {tf(t['fail_dest'])} | {t['feedback']} |")
    hdr = "| 場 | key | 步 | 目標 GT（角色） | 碰撞模型 | 抬升 cm | 抬最高的物體 | 手臂接觸點數 | 手臂碰到的物體 | 接觸跨距 cm | 物體沿該向寬 cm | 物體中心在兩端之間 | 手指閉合 | 計畫閉合 |"
    L += ["", "## 3. 沒抬起的 pick（lift_dz < 5 cm）逐次", "", hdr, "|" + "---|" * 14]
    for p in pf:
        L.append(f"| {p['scene']} | {p['key']} | {p['step']} | {p['target']}（{p['role']}） | {tf(p['collision'])} | {p['lift_dz_cm']} | {p['lifted_obj']} | "
                 f"{p['n_robot_pts']} | {', '.join(p['touched']) or '無'} | {tf(p['span_cm'])} | {tf(p['width_cm'])} | {tf(p['center_between'])} | "
                 f"{tf(p['fingers_closed'])} | {tf(p['close_planned'])} |")
    L += ["", "## 4. 沒抬起 vs 抬起的 pick：欄位分布對照", "", "| 欄位 | 沒抬起（n） | 抬起（n） |", "|---|---|---|"]

    def dist(ps, f):
        return "、".join(f"{a}:{b}" for a, b in sorted(Counter(tf(f(p)) for p in ps).items()))
    for nmf, f in [("目標角色", lambda p: p["role"]), ("碰撞模型", lambda p: p["collision"]), ("手臂接觸點 0／1／≥2", lambda p: min(p["n_robot_pts"], 2)),
                   ("只碰到目標", lambda p: p["touched"] == [p["target"]] if p["target"] else False),
                   ("物體中心在兩端之間", lambda p: p["center_between"])]:
        L.append(f"| {nmf} | {dist(pf, f)}（{len(pf)}） | {dist(po, f)}（{len(po)}） |")
    L += ["", "## 5. 做完但 A 不在 B 上 逐題", "",
          "| 場 | key | 上游都對 | 名詞錯 | A | B | 實際夾的 | A 抬起過 | A–B 接觸 | A 中心高於 B | A 底−B 頂 cm | A 中心在 B 水平外框內 | 最後 place 後 A 位移 cm | B 位移 cm |",
          "|" + "---|" * 14]
    for t in tasks:
        if t["outcome"] == "物理：做完但 A 不在 B 上":
            L.append(f"| {t['scene']} | {t['key']} | {tf(t['upstream_ok'])} | {'；'.join(t['names_wrong']) or '—'} | {t['A']} | {t['B']} | {', '.join(t['picked'])} | "
                     f"{tf(t['A_lifted'])} | {t['contact_ab']} | {tf(t['a_above_b'])} | {t['dz_bottomA_topB_cm']} | {tf(t['A_center_in_B_xy'])} | "
                     f"{tf(t['A_move_after_last_place_cm'])} | {t['B_move_from_init_cm']} |")
    L += ["", "## 6. lift_fail 逐題（上游）", "", "| 場 | key | 上游都對 | 名詞錯 | 計畫節點 |", "|---|---|---|---|---|"]
    for t in tasks:
        if t["outcome"] == "物理：沒做完（lift_fail）":
            L.append(f"| {t['scene']} | {t['key']} | {tf(t['upstream_ok'])} | {'；'.join(t['names_wrong']) or '—'} | {', '.join(f'O{a}={b}' for a, b in t['plan_nodes'].items())} |")
    RES.write_text("\n".join(L) + "\n")
    print(f"寫入 {RES.name}；題 {len(tasks)}；沒抬起 pick {len(pf)}；抬起 pick {len(po)}")


if __name__ == "__main__":
    main()
