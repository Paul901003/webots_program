"""驗證 faithful_acm_verified：O0＝HOME 下 tool0 附著、插入桌面 5 mm 的方塊（同 acm_attached），O1/O2 為場景方塊。
每次：清空→等 1.5 s→加入 O0,O1,O2＋acm()→等 wait→移除 O0＋acm([(O0,table_link)])→check（附著 O0）→立即讀/1.5 s 後讀 ACM。
對照組 faithful.Server（原版）；處理組 VerifiedServer。只印出。"""
import sys, time, numpy as np, trimesh
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/experiments/moveit_fcl_dup_urdf_20261108/scripts")
import faithful as F, faithful_acm_verified as V
from scipy.spatial.transform import Rotation as Rot
HOME = [0, -90, 90, -90, -90, 0]
def bx(i):
    b = trimesh.creation.box([0.03, 0.03, 0.03]); b.apply_translation([0.7 + 0.1 * i, 0.3, 0.015]); return dict(id=f"O{i}", vertices=b.vertices.tolist(), faces=b.faces.tolist())
def run(S, rd, wait, reps):
    t = np.array(S.fk(HOME, 0.0, ["tool0"])["tool0"]); R = Rot.from_quat(t[3:]).as_matrix(); z_top = t[2] - 0.20
    box = trimesh.creation.box([0.03, 0.03, z_top + 0.005]); box.apply_translation([t[0] + 0.15, t[1], (z_top - 0.005) / 2])
    o0 = dict(id="O0", vertices=box.vertices.tolist(), faces=box.faces.tolist())
    att = dict(id="O0", link="tool0", vertices=((box.vertices - t[:3]) @ R).tolist(), faces=box.faces.tolist(), touch_links=F.GRIPPER_LINKS)
    out = []
    for _ in range(reps):
        S.scene([], [f"O{i}" for i in range(50)]); S.acm(); time.sleep(1.5)
        S.scene([o0, bx(1), bx(2)], []); S.acm(); time.sleep(wait)
        S.scene([], ["O0"]); S.acm([("O0", "table_link")])
        v = S.check([dict(q=HOME, finger=0.0, attached=[att])])[0]["valid"]
        def has():
            d = rd(); N = d["names"]
            return "O0" in N and d["enabled"][N.index("O0")][N.index("table_link")] and d["enabled"][N.index("table_link")][N.index("O0")]
        r1 = has(); time.sleep(1.5); r2 = has()
        v2 = S.check([dict(q=HOME, finger=0.0, attached=[att])])[0]["valid"]
        out.append((v, r1, r2, v2))
    return out
for name, cls in (("原版 faithful.Server", None), ("VerifiedServer", V.VerifiedServer)):
    S = cls() if cls else F.Server()
    rdS = S if cls else V.VerifiedServer.__new__(V.VerifiedServer)
    if not cls:   # 對照組也要讀回，借用 reader 子行程
        import subprocess
        rdS.r = subprocess.Popen(["/usr/bin/python3.12", str(V.READER)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1); assert rdS.r.stdout.readline().strip() == "READY"
    try:
        for wait, reps in ((0.0, 12), (0.5, 6)):
            o = run(S, rdS.read_acm, wait, reps)
            n = len(o)
            print(f"{name} 加入後等 {wait} s 移除：n={n}  立即 check valid {sum(x[0] for x in o)}/{n}  立即讀有 O0 {sum(x[1] for x in o)}/{n}  "
                  f"1.5 s 後讀有 O0 {sum(x[2] for x in o)}/{n}  1.5 s 後 check valid {sum(x[3] for x in o)}/{n}", flush=True)
            if cls:
                lg = [r for r in S.acm_log if ("O0", "table_link") in r["extra"]][-n:]
                print(f"   該 ACM 呼叫重試次數 {[r['retries'] for r in lg]}", flush=True)
    finally:
        S.scene([], [f"O{i}" for i in range(50)]); F.Server.acm(S)
        if not cls: rdS.r.stdin.close()
        S.close() if cls else F.Server.close(S)
