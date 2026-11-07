"""(d) 指墊整片包在物體網格裡時，MoveIt FCL 是否偵測。HOME 姿態；網格盒子與左指墊同姿態、同中心。只印出。"""
import sys, numpy as np, trimesh
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F
from scipy.spatial.transform import Rotation as Rot
HOME = [0, -90, 90, -90, -90, 0]
S = F.Server()
try:
    p = S.fk(HOME, 0.0, [F.PAD_L])[F.PAD_L]
    T = np.eye(4); T[:3, :3] = Rot.from_quat(p[3:]).as_matrix(); T[:3, 3] = p[:3]
    for tag, ext in (("略大於指墊（0.034×0.074×0.0115）", [0.034, 0.074, 0.0115]),
                     ("大盒子（0.06×0.12×0.06）", [0.06, 0.12, 0.06]),
                     ("比指墊小、穿過指墊（0.02×0.05×0.02）", [0.02, 0.05, 0.02])):
        b = trimesh.creation.box(ext, transform=T)
        S.scene([dict(id="ENC", vertices=b.vertices.tolist(), faces=b.faces.tolist())], ["ENC"]); S.acm()
        r = S.check([dict(q=HOME, finger=0.0)])[0]
        print(f"{tag}: valid={r['valid']}；與 ENC 接觸的連桿 {sorted({c[0] if c[1] == 'ENC' else c[1] for c in r['contacts'] if 'ENC' in c[:2]})}")
    S.scene([], ["ENC"]); S.acm()
finally:
    S.close()
