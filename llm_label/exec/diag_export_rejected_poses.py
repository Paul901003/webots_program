#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_export_rejected_poses.py — 診斷：重算 grasp_gen 被 MoveIt 拒絕的預備點姿態，匯出成 Webots 姿態檢視檔

用途（2026-10-21）：確認 MoveIt 回報的「手指/夾爪 ↔ 前臂」碰撞在 Webots 是否真的發生（使用者目視）。
做法：對指定的（物體, 夾取軸, θ, h 正負號）候選，用與 grasp_gen.eval_cand 相同的程式（同固定種子 → 同結果）
  重算預備點的 IK 解，逐一以 MoveIt /check_state_validity 取得 valid 與接觸對，只匯出 invalid 的姿態。
  場景物體設定同 grasp_gen（排除目標本身）。
輸出：data/eval/llm_label_geo_stkb3/<scene>/rejected_poses_check.json
  {"poses": [{"name", "joint_deg", "moveit_valid", "moveit_contacts", ...}], build_meta}（已存在則 raise）
  供 controllers/llm_label_pose_viewer 以 POSE_FILE 讀取（該 controller 支援 "poses" 格式）。
需求：planning_bridge_launch 已啟動、shell 已 source ROS2。
用法：llm_label/exec/diag_export_rejected_poses.py stkb3_scene0001
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

import numpy as np
import trimesh

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grasp_gen as GG                        # noqa: E402

S1, C, B = GG.S1, GG.C, GG.B
PICKS = [  # (物體 index, 軸, θ, h 正負號)
    (0, "short", 90.0, 1), (0, "long", 90.0, 1), (1, "long", 75.0, 1), (1, "long", 45.0, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("scene")
    a = ap.parse_args()
    out = GG.OUT_ROOT / a.scene / "rejected_poses_check.json"
    if out.exists():
        raise FileExistsError(f"{out} 已存在，不覆蓋")
    sg, _ = S1.PCP.load_sg(S1.SG_ROOT / a.scene / "scene_graph.json")
    names = [n["name"] for n in sg["nodes"]]; N = len(names)
    ann = json.loads((S1.label_dir(a.scene) / "actual" / "annotations.json").read_text())
    objs = {o["name"]: o for o in ann["images"][0]["objects"]}
    mesh = {}
    for i, nm in enumerate(names):
        m = S1.EM.load_mesh(nm); o = objs[nm]
        R = S1.EM.aa_to_mat(o.get("rotation_axis_angle", [0, 1, 0, 0])[:3], o.get("rotation_axis_angle", [0, 1, 0, 0])[3])
        mesh[i] = trimesh.Trimesh((m.vertices - S1.EM.ycb_center(nm)) @ R.T + np.asarray(o["position_m"], float),
                                  m.faces, process=False)
    V = C.Validity()
    poses = []
    try:
        for x, axis, th, hs in PICKS:
            res = []
            for i in range(N):
                if i == x:
                    continue
                lo, hi = mesh[i].vertices.min(0), mesh[i].vertices.max(0)
                res.append(dict(id=f"O{i}", size=(hi - lo).tolist(), position=((lo + hi) / 2 - C.BASE).tolist()))
            V.scene(res, [f"O{i}" for i in range(N)])
            c = np.array(sg["nodes"][x]["centroid_m"])
            cands, _ = GG.candidates(mesh[x], c)
            cd = [q for q in cands if q.get("axis") == axis and q.get("theta") == th and q.get("h_sign") == hs]
            if len(cd) != 1:
                raise ValueError(f"找不到候選 O{x} {axis} θ={th} h={hs}")
            cd = cd[0]; u, ax = cd["u"], cd["a"]
            e = GG.D.entry_point(mesh[x], c, u)
            g0 = e + min(GG.PAD_HALF, float(np.linalg.norm(c - e))) * u
            dlt = 0.0
            while GG.pad_min_z(g0 + np.array([0, 0, dlt]), u, ax) < GG.TABLE_CLEAR:
                dlt += GG.D_STEP
            g = g0 + np.array([0, 0, dlt]); p_pre = g - B.APPROACH_D * u
            for sgn in (1, -1):
                for qi, q in enumerate(C.ik_all(S1.tcp_frame(p_pre, u, sgn * ax), S1.HOME_DEG)):
                    r = V.check([q])[0]
                    tag = f"O{x}_{axis}_th{int(th)}_h{hs:+d}_k{sgn:+d}_ik{qi}"
                    print(tag, "valid=", r["valid"], r["contacts"][:4], flush=True)
                    if not r["valid"]:
                        poses.append(dict(name=tag, joint_deg=q, moveit_valid=False, moveit_contacts=r["contacts"],
                                          object=names[x], prep_tcp=p_pre.tolist(), approach=u.tolist(),
                                          close_axis=(sgn * ax).tolist()))
    finally:
        V.close()
    out.write_text(json.dumps(dict(scene=a.scene, poses=poses, build_meta=dict(
        script="llm_label/exec/diag_export_rejected_poses.py", built=datetime.datetime.now().isoformat(timespec="seconds"),
        picks=PICKS, source="grasp_gen v2 rules (same seeds)")), indent=1, ensure_ascii=False))
    print(f"寫入 {out}，invalid 姿態 {len(poses)} 個")


if __name__ == "__main__":
    main()
