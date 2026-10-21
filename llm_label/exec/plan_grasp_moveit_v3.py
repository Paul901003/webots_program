#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_grasp_moveit_v3.py — 用 MoveIt 規劃 grasp_gen_v3 選中候選的夾取路徑，場景忠實呈現（同 grasp_gen_v3 的場景規則）

使用者 2026-10-21 確認（規格三）；與 plan_grasp_moveit.py（不改）的差別：
  物體 = GT 網格（非 AABB）；下探時目標**在**場景；抬起時目標附著於 tool0、finger = 合爪角。
  home → 預備點：/plan_kinematic_path，目標關節 = q_prep；場景全部物體；finger 0；ACM 基準 + table↔各物體。
  下探：/compute_cartesian_path，從 q_prep，tool0 平移 (夾取點 − 預備點)（姿態不變），eef_step 0.01；場景同上（含目標）、finger 0。
  抬起：從下探終點，tool0 回預備點位姿；目標從 world 移除、附著於 tool0（網格以下探終點的 MoveIt FK 轉到 tool0 座標），
    finger = grasp_gen_v3 的 close_finger，touch_links = 夾爪全部連桿；ACM 另允許 目標↔table、目標↔支撐物（on）。
  合爪過程本身不在此規劃（grasp_gen_v3 已在夾取點檢查；本程式下探終點 vs grasp_gen_v3 的夾取關節差會印出並記錄）。
  一致性：cartesian fraction = 1；結束時場景恢復為空（移除全部 O*）、ACM 基準。
輸入：data/eval/llm_label_geo_stkb3/<scene>/grasp_cands_<tag>.json
輸出：同目錄 plan_<Oi>_<tag>.json（已存在則 raise；欄位同 plan_grasp_moveit.py，可直接給 export_plan_traj.py）
用法：ROS_DOMAIN_ID=58 llm_label/exec/plan_grasp_moveit_v3.py stkb3_scene0001 --tag v3_faithful_c1 --objects O1 O2
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen as GG                         # noqa: E402

S1, C = GG.S1, GG.C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--objects", nargs="+", required=True)
    a = ap.parse_args()
    root = GG.OUT_ROOT / a.scene
    cand_file = root / f"grasp_cands_{a.tag}.json"
    cand = json.loads(cand_file.read_text())
    sg, _ = GG.PCP.load_sg(S1.SG_ROOT / a.scene / "scene_graph.json")
    meshes, names = F.scene_meshes(a.scene)
    N = len(names); ids = [f"O{i}" for i in range(N)]
    objs_all = {i: F.obj_msg(f"O{i}", meshes[i], C.BASE) for i in range(N)}
    mv = GG.moveit_info(); mv.pop("allow_table_objects", None)
    print("MoveIt:", mv, flush=True)
    S = F.Server()
    try:
        for oid in a.objects:
            out = root / f"plan_{oid}_{a.tag}.json"
            if out.exists():
                raise FileExistsError(f"{out} 已存在，不覆蓋")
            x = int(oid[1:]); ch = cand["objects"][oid]["chosen"]
            if ch is None:
                print(f"{oid}：grasp_gen_v3 無選中候選，跳過", flush=True); continue
            supports = [z for z in range(N) if sg["on"][x][z]]
            fc = ch["close_finger"]; q_prep = ch["q_prep"]
            g, p_pre = np.array(ch["grasp_point"]), np.array(ch["prep"])
            w = S.scene(list(objs_all.values()), ids); S.acm()
            pj = S.rpc(cmd="plan_joint", start=dict(q=S1.HOME_DEG, finger=0.0), goal_deg=q_prep, planning_time=10, attempts=10)
            t0 = S.fk(q_prep, 0.0, ["tool0"])["tool0"]; quat = t0[3:]
            t_g = list(np.array(t0[:3]) + (g - p_pre)) + quat
            rec = dict(scene=a.scene, target=oid, name=names[x], chosen_from=cand_file.name, close_finger=fc,
                       supports=[f"O{z}" for z in supports], scene_world=w, to_prep=pj, tool0_prep=t0, tool0_grasp=t_g)
            print(f"{oid} home→預備點 ok={pj['ok']} code={pj['error_code']} 點數={len(pj['points'])}", flush=True)
            if pj["ok"]:
                dn = S.rpc(cmd="cartesian", start=dict(q=q_prep, finger=0.0), link="tool0", waypoints=[t_g], eef_step=0.01)
                rec["descend"] = dn
                print(f"{oid} 下探 ok={dn['ok']} fraction={dn['fraction']:.3f} 點數={len(dn['points'])}", flush=True)
                if dn["ok"]:
                    q_g = dn["points"][-1]
                    diff = float(np.max(np.abs(np.array(q_g) - np.array(ch["descend_qs"][-1]))))
                    att = F.attached(S, oid, meshes[x], C.BASE, q_g, fc)
                    S.scene([], [oid]); S.acm([(oid, "table_link")] + [(oid, f"O{z}") for z in supports])
                    up = S.rpc(cmd="cartesian", start=dict(q=q_g, finger=fc, attached=[att]), link="tool0", waypoints=[t0],
                               eef_step=0.01)
                    rec.update(lift=up, descend_end_vs_grasp_gen_max_deg=diff,
                               lift_acm_extra=[[oid, "table_link"]] + [[oid, f"O{z}"] for z in supports])
                    print(f"{oid} 下探終點 vs grasp_gen_v3 最大差={diff:.3f}°；抬起(附著) ok={up['ok']} "
                          f"fraction={up['fraction']:.3f} 點數={len(up['points'])}", flush=True)
            S.scene([], ids); S.acm()
            rec["ok"] = bool(pj["ok"] and rec.get("descend", {}).get("ok") and rec.get("lift", {}).get("ok"))
            rec["build_meta"] = dict(script="llm_label/exec/plan_grasp_moveit_v3.py", server="llm_label/exec/moveit_faithful_server.py",
                                     built=datetime.datetime.now().isoformat(timespec="seconds"), moveit=mv,
                                     objects="GT 網格（Bullet 轉凸包）；下探含目標；抬起目標附著 tool0",
                                     acm="基準 + table↔各物體；抬起另允許 目標↔table、目標↔支撐物；附著 touch_links=夾爪全部連桿",
                                     plan_joint=dict(planning_time=10, attempts=10, goal_tol_rad=0.001, vel_acc_scale=0.2),
                                     cartesian=dict(link="tool0", eef_step=0.01, jump_threshold=0.0, avoid_collisions=True),
                                     limits="合爪過程未在此規劃（grasp_gen_v3 已檢查）；附著位置為理想夾取位置，非 Webots 實測")
            out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
            print(f"寫入 {out}；整體 ok={rec['ok']}", flush=True)
    finally:
        S.close()


if __name__ == "__main__":
    main()
