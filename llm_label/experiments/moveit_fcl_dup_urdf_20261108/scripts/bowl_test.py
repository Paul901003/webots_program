"""實測：HOME 姿態下把碗平移到「指墊中心落在碗內凹處」，比較 python-fcl（原始/凸包）與 MoveIt 判定。只印出。用法：bowl_test.py <domain標籤>"""
import os, sys, json, numpy as np, trimesh, fcl
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F, stage1c_moveit as C
from scipy.spatial.transform import Rotation as Rot
exec(open(os.environ["CLAUDE_JOB_DIR"] + "/tmp/verify_mesh_dist.py").read().split("ARM = ")[0].split("URDF = ")[1].join(["URDF = ", ""]) if False else "")
HOME = [0, -90, 90, -90, -90, 0]
meshes, names = F.scene_meshes("stkb4_scene0003")
bi = [i for i in meshes if "bowl" in names[i]][0]
bowl = meshes[bi].copy(); bowl.apply_translation(-C.BASE)          # 轉到 MoveIt world（手臂底座）
S = F.Server()
try:
    fk = S.fk(HOME, 0.0, [F.PAD_L, F.PAD_R])
    pc = (np.array(fk[F.PAD_L][:3]) + np.array(fk[F.PAD_R][:3])) / 2
    ctr = bowl.bounds.mean(0); cav = np.array([ctr[0], ctr[1], bowl.bounds[1][2] - 0.012])   # 碗口下 12 mm、中心
    bowl.apply_translation(pc - cav)
    # 獨立檢查：所有夾爪連桿 vs 碗（原始 / 凸包）
    import xml.etree.ElementTree as ET, subprocess
    def pkg(fn):
        p, rest = fn[len("package://"):].split("/", 1)
        return subprocess.run(["ros2", "pkg", "prefix", p], capture_output=True, text=True, check=True).stdout.strip() + "/share/" + p + "/" + rest
    links = {}
    for l in ET.parse(os.environ["CLAUDE_JOB_DIR"] + "/tmp/robot.urdf").getroot().findall("link"):
        for c in l.findall("collision"):
            g = c.find("geometry")[0]; o = c.find("origin")
            if g.tag == "mesh": m = trimesh.load(pkg(g.get("filename")), force="mesh")
            elif g.tag == "box": m = trimesh.creation.box([float(v) for v in g.get("size").split()])
            else: continue
            To = np.eye(4)
            if o is not None:
                To[:3, :3] = Rot.from_euler("xyz", [float(v) for v in o.get("rpy", "0 0 0").split()]).as_matrix(); To[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
            links[l.get("name")] = (m, To)
    fk = S.fk(HOME, 0.0, [n for n in links if n != "table_link"])
    def obj(m, T=np.eye(4)):
        b = fcl.BVHModel(); b.beginModel(len(m.vertices), len(m.faces)); b.addSubModel(m.vertices, m.faces); b.endModel()
        return fcl.CollisionObject(b, fcl.Transform(T[:3, :3], T[:3, 3]))
    def hits_of(bm):
        out = []
        for n, (m, To) in links.items():
            if n == "table_link": continue
            T = np.eye(4); T[:3, :3] = Rot.from_quat(fk[n][3:]).as_matrix(); T[:3, 3] = fk[n][:3]; T = T @ To
            cr = fcl.CollisionResult(); fcl.collide(obj(m, T), obj(bm), fcl.CollisionRequest(), cr)
            if cr.is_collision: out.append(n)
        return out
    found = None
    for dz in np.arange(0.0, 0.06, 0.01):
        for dx in np.arange(-0.08, 0.081, 0.01):
            for dy in np.arange(-0.08, 0.081, 0.01):
                b2 = bowl.copy(); b2.apply_translation([dx, dy, dz])
                if not hits_of(b2) and hits_of(b2.convex_hull):
                    found = (dx, dy, dz, b2); break
            if found: break
        if found: break
    if not found:
        print("搜尋範圍內找不到『原始不相交、凸包相交』的位置"); sys.exit(0)
    dx, dy, dz, bowl = found
    print(f"碗平移 ({dx:+.2f},{dy:+.2f},{dz:+.2f}) m：python-fcl 原始網格 {hits_of(bowl) or '無相交'}；凸包 相交 {hits_of(bowl.convex_hull)}")
    w = S.scene([dict(id="BOWL", vertices=bowl.vertices.tolist(), faces=bowl.faces.tolist())], [f"O{i}" for i in range(50)] + ["BOWL"])
    S.acm()
    r = S.check([dict(q=HOME, finger=0.0)])[0]
    print(f"MoveIt（domain {os.environ['ROS_DOMAIN_ID']}）：valid={r['valid']} contacts={r['contacts'][:6]}")
    S.scene([], ["BOWL"]); S.acm()
finally:
    S.close()
