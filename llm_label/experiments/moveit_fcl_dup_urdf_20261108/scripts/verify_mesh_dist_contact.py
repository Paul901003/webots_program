"""獨立檢查：MoveIt FK 連桿位姿 + URDF 碰撞 STL（原始三角網格）→ python-fcl 算網格最短距離／是否相交；對照凸包。只印出。"""
import json, os, subprocess, sys, xml.etree.ElementTree as ET
import numpy as np, trimesh, fcl
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F
from scipy.spatial.transform import Rotation as Rot

URDF = os.environ["CLAUDE_JOB_DIR"] + "/tmp/robot.urdf"
def pkg(fn):
    p, rest = fn[len("package://"):].split("/", 1)
    return subprocess.run(["ros2", "pkg", "prefix", p], capture_output=True, text=True, check=True).stdout.strip() + "/share/" + p + "/" + rest
def T_of(xyz, rpy=None, quat=None):
    T = np.eye(4); T[:3, 3] = xyz
    T[:3, :3] = Rot.from_euler("xyz", rpy).as_matrix() if rpy is not None else Rot.from_quat(quat).as_matrix()
    return T
geo = {}
for l in ET.parse(URDF).getroot().findall("link"):
    for c in l.findall("collision"):
        g = c.find("geometry")[0]; o = c.find("origin")
        To = T_of([float(v) for v in o.get("xyz", "0 0 0").split()], [float(v) for v in o.get("rpy", "0 0 0").split()]) if o is not None else np.eye(4)
        if g.tag == "mesh":
            m = trimesh.load(pkg(g.get("filename")), force="mesh")
            if g.get("scale"): m.apply_scale([float(v) for v in g.get("scale").split()])
        elif g.tag == "box":
            m = trimesh.creation.box([float(v) for v in g.get("size").split()])
        else:
            continue
        geo[l.get("name")] = (m, To)
ARM = ["forearm_link", "wrist_1_link"]
GRIP = [n for n in geo if any(k in n for k in ("finger", "knuckle", "robotiq_140_base"))]
poses = json.loads(open(os.environ["CLAUDE_JOB_DIR"] + "/tmp/poses7.txt").read().split("\n")[1])
poses += [["對照_夾爪壓桌", [-10, -40, 60, -110, -90, 0]], ["對照_應valid", [0, -60, 100, -170, 0, 0]], ["HOME", [0, -90, 90, -90, -90, 0]]]
print("網格範圍檢查（m）：", {n: np.round(geo[n][0].extents, 3).tolist() for n in ARM + ["right_inner_finger"]})
def fobj(m, T, hull=False):
    mm = m.convex_hull if hull else m
    b = fcl.BVHModel(); b.beginModel(len(mm.vertices), len(mm.faces)); b.addSubModel(mm.vertices, mm.faces); b.endModel()
    return fcl.CollisionObject(b, fcl.Transform(T[:3, :3], T[:3, 3]))
S = F.Server()
try:
    for name, q in poses:
        fk = S.fk(q, 0.0, list(geo))
        W = {n: T_of(fk[n][:3], quat=fk[n][3:]) @ geo[n][1] for n in geo}
        rows = []
        for a in ARM:
            for b in GRIP:
                r = []
                for hull in (False, True):
                    o1, o2 = fobj(geo[a][0], W[a], hull), fobj(geo[b][0], W[b], hull)
                    cr = fcl.CollisionResult(); fcl.collide(o1, o2, fcl.CollisionRequest(num_max_contacts=100, enable_contact=True), cr)
                    dr = fcl.DistanceResult(); d = fcl.distance(o1, o2, fcl.DistanceRequest(), dr)
                    r.append((cr.is_collision, d))
                rows.append((a, b, r))
        hit = [(a, b, r) for a, b, r in rows if r[0][0] or r[1][0]]
        mind = min(rows, key=lambda x: x[2][0][1])
        print(f"{name}: 原始網格相交對 {[(a, b) for a, b, r in rows if r[0][0]]}；凸包相交對 {[(a, b) for a, b, r in rows if r[1][0]]}；"
              f"原始網格最短距離 {mind[0]}↔{mind[1]} {mind[2][0][1]*1000:.1f} mm")
        # 桌面（table_link）↔ 指墊：原始
        tb = fobj(geo["table_link"][0], W["table_link"])
        print("    指墊↔桌面 相交:", [n for n in ("left_inner_finger_pad", "right_inner_finger_pad")
                                  if (lambda cr: (fcl.collide(fobj(geo[n][0], W[n]), tb, fcl.CollisionRequest(), cr), cr.is_collision)[1])(fcl.CollisionResult())])
finally:
    S.close()
