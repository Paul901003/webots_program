"""匯出姿態 O0_short_th90_h+1_k+1_ik0 下各連桿：碰撞網格（局部座標）＋世界變換（FK×collision origin），給 C++ libfcl 測試。"""
import os, sys, json, subprocess, numpy as np, trimesh, xml.etree.ElementTree as ET
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F
from scipy.spatial.transform import Rotation as Rot
J = os.environ["CLAUDE_JOB_DIR"]
q = json.loads(open(J + "/tmp/poses7.txt").read().split("\n")[1])[0][1]
def pkg(fn):
    p, rest = fn[len("package://"):].split("/", 1)
    return subprocess.run(["ros2", "pkg", "prefix", p], capture_output=True, text=True, check=True).stdout.strip() + "/share/" + p + "/" + rest
links = ["forearm_link", "wrist_1_link", "right_inner_finger", "right_inner_finger_pad", "right_inner_knuckle", "right_outer_finger"]
S = F.Server()
fk = S.fk(q, 0.0, links); S.close()
for l in ET.parse(J + "/tmp/robot.urdf").getroot().findall("link"):
    if l.get("name") not in links: continue
    c = l.find("collision"); g = c.find("geometry")[0]; o = c.find("origin")
    if g.tag == "mesh":
        m = trimesh.load(pkg(g.get("filename")), force="mesh", process=False)
    else:
        m = trimesh.creation.box([float(v) for v in g.get("size").split()])
    To = np.eye(4)
    if o is not None:
        To[:3, :3] = Rot.from_euler("xyz", [float(v) for v in o.get("rpy", "0 0 0").split()]).as_matrix(); To[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    T = np.eye(4); T[:3, :3] = Rot.from_quat(fk[l.get("name")][3:]).as_matrix(); T[:3, 3] = fk[l.get("name")][:3]; T = T @ To
    with open(f"{J}/tmp/fcltest/{l.get('name')}.txt", "w") as f:
        f.write(f"{'box' if g.tag == 'box' else 'mesh'}\n" + " ".join(f"{x:.17g}" for x in T.ravel()) + "\n")
        if g.tag == "box":
            f.write(g.get("size") + "\n")
        else:
            f.write(f"{len(m.vertices)} {len(m.faces)}\n")
            for v in m.vertices: f.write(" ".join(f"{x:.17g}" for x in v) + "\n")
            for t in m.faces: f.write(" ".join(map(str, t)) + "\n")
    print(l.get("name"), g.tag, len(m.vertices), len(m.faces))
