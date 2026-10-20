#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_fcl_vs_moveit.py — 診斷：用 URDF 碰撞網格 + MoveIt /compute_fk 位姿，以 FCL（trimesh CollisionManager）直接做自碰撞檢查，
扣掉 SRDF disable_collisions 對，與 MoveIt /check_state_validity 結果對照。只印不存。
輸入：urdf_links.json（diag_urdf_links.py 輸出）、fk.json（diag_moveit_fk_all.py 輸出）、moveit.txt（diag_check_validity.py 輸出，可省略）
用法：diag_fcl_vs_moveit.py urdf_links.json fk.json [moveit.txt]
"""
import json, os, re, sys
import numpy as np, trimesh
from scipy.spatial.transform import Rotation as Rot
from trimesh.collision import CollisionManager

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
L = json.load(open(sys.argv[1])); F = json.load(open(sys.argv[2]))
mv = {l.split(" valid=")[0]: l for l in open(sys.argv[3]).read().splitlines()} if len(sys.argv) > 3 else {}
srdf = open(os.path.join(REPO, "ros2_ws/src/ur5e_2f140_planning/config/ur5e_2f140.srdf")).read()
acm = {tuple(sorted(m)) for m in re.findall(r'disable_collisions link1="([^"]+)" link2="([^"]+)"', srdf)}


def pkg(fn):
    p, rest = fn[len("package://"):].split("/", 1)
    for base in ["/opt/ros/jazzy/share", "/home/cho/webots_program/ros2_ws/install/" + p + "/share"]:
        q = os.path.join(base, p, rest)
        if os.path.exists(q):
            return q
    raise FileNotFoundError(fn)


for name, cfg in F.items():
    cm = CollisionManager()
    for ln, cols in L.items():
        v = cfg[ln]; T = np.eye(4); T[:3, :3] = Rot.from_quat(v[3:]).as_matrix(); T[:3, 3] = v[:3]
        for c in cols:
            Tc = np.eye(4); Tc[:3, :3] = Rot.from_euler("xyz", c["rpy"]).as_matrix(); Tc[:3, 3] = c["xyz"]
            g = trimesh.load(pkg(c["attrib"]["filename"]), force="mesh") if c["type"] == "mesh" else \
                trimesh.creation.box([float(x) for x in c["attrib"]["size"].split()])
            cm.add_object(ln, g, T @ Tc)
    _, pairs = cm.in_collision_internal(return_names=True)
    real = sorted({tuple(sorted(p)) for p in pairs} - acm)
    print(f"== {name}\n   FCL: {real or '無'}\n   MoveIt: {mv.get(name, '')[len(name):][:200]}")
