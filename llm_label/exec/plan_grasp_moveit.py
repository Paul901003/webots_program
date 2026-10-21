#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""plan_grasp_moveit.py — 用 MoveIt 規劃 grasp_gen 選中候選的完整夾取路徑（home → 預備點 → 直線下探 → 直線抬起）

使用者 2026-10-21 確認的規格：
  home → 預備點：/plan_kinematic_path，目標關節 = grasp_gen 選中的 q_prep（保持其「相機朝上」的 IK 解）；
    場景 = 全部物體 AABB（含目標，移動途中也不能撞目標）＋ table_link ↔ 物體允許接觸。
  下探：/compute_cartesian_path，從 q_prep 出發，tool0 平移 (夾取點 − 預備點)（姿態不變），eef_step 0.01；
    場景 = 移除目標（同 grasp_gen：夾爪 ↔ 目標未檢查，限制）。
  抬起：/compute_cartesian_path，從下探終點出發，tool0 回到預備點位姿；場景同下探（手上物體未附著，限制）。
  一致性檢查：cartesian fraction = 1；下探終點關節 vs grasp_gen descend_qs[-1] 的最大差（印出）。
  MoveIt 呼叫由 llm_label/exec/moveit_plan_worker.py（python3.12 子行程，繼承 ROS_DOMAIN_ID）執行。
輸入：data/eval/llm_label_geo_stkb3/<scene>/grasp_cands_<tag>.json
輸出：同目錄 plan_<Oi>_<tag>.json（已存在則 raise）
用法：ROS_DOMAIN_ID=58 llm_label/exec/plan_grasp_moveit.py stkb3_scene0001 --tag v2_bullet_acm --objects O2
"""
import argparse
import datetime
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_gen as GG                        # noqa: E402

S1, C, B = GG.S1, GG.C, GG.B
WORKER = Path(__file__).resolve().parent / "moveit_plan_worker.py"


def worker(steps):
    r = subprocess.run(["/usr/bin/python3.12", str(WORKER)], input=json.dumps(dict(steps=steps)),
                       capture_output=True, text=True, timeout=600)
    line = [l for l in r.stdout.splitlines() if l.startswith("{")]
    if r.returncode != 0 or not line:
        raise RuntimeError(f"worker 失敗：rc={r.returncode} stderr={r.stderr[-800:]}")
    d = json.loads(line[-1])
    if "error" in d:
        raise RuntimeError(d["error"])
    return d["results"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--objects", nargs="+", required=True)
    a = ap.parse_args()
    root = GG.OUT_ROOT / a.scene
    cand = json.loads((root / f"grasp_cands_{a.tag}.json").read_text())
    sg, _ = S1.PCP.load_sg(S1.SG_ROOT / a.scene / "scene_graph.json")
    names = [n["name"] for n in sg["nodes"]]; N = len(names)
    ann = json.loads((S1.label_dir(a.scene) / "actual" / "annotations.json").read_text())
    objs = {o["name"]: o for o in ann["images"][0]["objects"]}
    boxes = {}
    for i, nm in enumerate(names):
        m = S1.EM.load_mesh(nm); o = objs[nm]
        R = S1.EM.aa_to_mat(o.get("rotation_axis_angle", [0, 1, 0, 0])[:3], o.get("rotation_axis_angle", [0, 1, 0, 0])[3])
        v = (m.vertices - S1.EM.ycb_center(nm)) @ R.T + np.asarray(o["position_m"], float)
        lo, hi = v.min(0), v.max(0)
        boxes[f"O{i}"] = dict(id=f"O{i}", size=(hi - lo).tolist(), position=((lo + hi) / 2 - C.BASE).tolist())
    all_ids = [f"O{i}" for i in range(N)]
    mv = GG.moveit_info()
    mv.pop("allow_table_objects", None)          # 該欄是 validity server 的環境變數；本程式的 ACM 由 worker 設定（見 build_meta.acm）
    print("MoveIt:", mv, flush=True)
    for oid in a.objects:
        out = root / f"plan_{oid}_{a.tag}.json"
        if out.exists():
            raise FileExistsError(f"{out} 已存在，不覆蓋")
        ch = cand["objects"][oid]["chosen"]
        if ch is None:
            print(f"{oid}：grasp_gen 無選中候選，跳過"); continue
        q_prep = ch["q_prep"]; g = np.array(ch["grasp_point"]); p_pre = np.array(ch["prep"])
        r1 = worker([dict(op="scene", objects=list(boxes.values()), remove=all_ids, allow_table=True),
                     dict(op="plan_joint", start_deg=S1.HOME_DEG, goal_deg=q_prep, planning_time=10, attempts=10),
                     dict(op="fk", joint_deg=q_prep, link="tool0")])
        sc1, pj, fk = r1
        print(f"{oid} 場景(含目標)={sc1['world']} ok={sc1['ok']}；home→預備點 ok={pj['ok']} code={pj['error_code']} "
              f"點數={len(pj['points'])}", flush=True)
        rec = dict(scene=a.scene, target=oid, name=names[int(oid[1:])], chosen_from=f"grasp_cands_{a.tag}.json",
                   to_prep=pj, scene_to_prep=sc1)
        if pj["ok"] and fk["ok"]:
            t0 = np.array(fk["pose"][:3]); quat = fk["pose"][3:]
            t_g = t0 + (g - p_pre)
            r2 = worker([dict(op="scene", objects=[b for k, b in boxes.items() if k != oid], remove=[oid], allow_table=True),
                         dict(op="cartesian", start_deg=q_prep, link="tool0", waypoints=[list(t_g) + quat], eef_step=0.01),
                         dict(op="cartesian", start_from_prev=True, link="tool0", waypoints=[list(t0) + quat], eef_step=0.01)])
            sc2, dn, up = r2
            diff = (float(np.max(np.abs(np.array(dn["points"][-1]) - np.array(ch["descend_qs"][-1])))) if dn["points"] else None)
            print(f"{oid} 場景(無目標)={sc2['world']}；下探 ok={dn['ok']} fraction={dn['fraction']:.3f} 點數={len(dn['points'])} "
                  f"終點 vs grasp_gen 最大差={diff}°；抬起 ok={up['ok']} fraction={up['fraction']:.3f} 點數={len(up['points'])}",
                  flush=True)
            rec.update(descend=dn, lift=up, scene_line=sc2, tool0_prep=fk["pose"], tool0_grasp=list(t_g) + quat,
                       descend_end_vs_grasp_gen_max_deg=diff)
        rec["ok"] = bool(pj["ok"] and rec.get("descend", {}).get("ok") and rec.get("lift", {}).get("ok"))
        rec["build_meta"] = dict(script="llm_label/exec/plan_grasp_moveit.py", worker="llm_label/exec/moveit_plan_worker.py",
                                 built=datetime.datetime.now().isoformat(timespec="seconds"), moveit=mv,
                                 acm="worker scene 步驟 allow_table=True：table_link ↔ 場景物體允許接觸（讀整份 ACM 再改）",
                                 plan_joint=dict(planning_time=10, attempts=10, goal_tol_rad=0.001, vel_acc_scale=0.2),
                                 cartesian=dict(link="tool0", eef_step=0.01, jump_threshold=0.0, avoid_collisions=True),
                                 limits="下探/抬起時目標物不在場景（夾爪↔目標未檢查）；抬起未附著目標物")
        out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
        print(f"寫入 {out}；整體 ok={rec['ok']}", flush=True)


if __name__ == "__main__":
    main()
