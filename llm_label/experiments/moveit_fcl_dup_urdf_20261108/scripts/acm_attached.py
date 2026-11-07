"""最小重現：HOME，tool0 附著 O0 小方塊（往下伸到桌面以下 5 mm），預設 ACM vs ACM+(O0,table_link)。只印出。"""
import sys, subprocess, numpy as np, trimesh
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F
from scipy.spatial.transform import Rotation as Rot
SP = "/tmp/claude-1000/-home-cho-webots-program-arm/1c1ff201-07ca-4d66-85cf-f80689771562/scratchpad"
HOME = [0, -90, 90, -90, -90, 0]
S = F.Server()
try:
    t = np.array(S.fk(HOME, 0.0, ["tool0"])["tool0"])
    R = Rot.from_quat(t[3:]).as_matrix()
    z_top = t[2] - 0.20                              # 方塊頂離 tool0 20 cm 以下（避開夾爪），底到 z=-0.005
    box = trimesh.creation.box([0.03, 0.03, z_top + 0.005]); box.apply_translation([t[0] + 0.15, t[1], (z_top - 0.005) / 2])
    print("tool0", np.round(t[:3], 3), "方塊 z 範圍", np.round(box.bounds[:, 2], 4))
    v = (box.vertices - t[:3]) @ R
    att = dict(id="O0", link="tool0", vertices=v.tolist(), faces=box.faces.tolist(), touch_links=F.GRIPPER_LINKS)
    S.scene([], [f"O{i}" for i in range(50)])
    for tag, extra in (("預設 ACM", []), ("ACM+(O0,table_link)", [("O0", "table_link")])):
        S.acm(extra)
        r = S.check([dict(q=HOME, finger=0.0, attached=[att])])[0]
        print(f"[{tag}] valid={r['valid']} contacts={r['contacts'][:6]}")
        print(subprocess.run([f"{SP}/read_acm.py", "O0", "table_link"], capture_output=True, text=True).stdout)
    S.acm()
finally:
    S.close()
