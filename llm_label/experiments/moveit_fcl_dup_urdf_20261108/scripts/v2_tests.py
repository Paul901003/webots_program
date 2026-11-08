"""faithful_v2 驗證 T1–T7（規格 2026-11-08）。只印出，不寫檔。
物體：HOME 下 tool0 前方 15 cm 的直立方塊（同 acm_attached），底面 z 依測試設定；O1/O2 為場景小方塊。"""
import sys, time, json, subprocess, numpy as np, trimesh
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec"); sys.path.insert(0, "/home/cho/webots_program_arm/llm_label")
import faithful as F, faithful_v2 as F2
from scipy.spatial.transform import Rotation as Rot
HOME = [0, -90, 90, -90, -90, 0]
READER = "/home/cho/webots_program_arm/llm_label/exec/acm_reader.py"
rd = subprocess.Popen(["/usr/bin/python3.12", READER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
assert rd.stdout.readline().strip() == "READY"
def read_acm():
    rd.stdin.write("g\n"); rd.stdin.flush(); return json.loads(rd.stdout.readline())
def allowed(a, b):
    d = read_acm(); N = d["names"]
    return a in N and b in N and d["enabled"][N.index(a)][N.index(b)] and d["enabled"][N.index(b)][N.index(a)]
def T_of(S, q):
    t = S.fk(q, 0.0, ["tool0"])["tool0"]; T = np.eye(4); T[:3, :3] = Rot.from_quat(t[3:]).as_matrix(); T[:3, 3] = t[:3]; return T
def tower(S, oid, z_bot):
    t = np.array(S.fk(HOME, 0.0, ["tool0"])["tool0"]); z_top = t[2] - 0.20
    b = trimesh.creation.box([0.03, 0.03, z_top - z_bot]); b.apply_translation([t[0] + 0.15, t[1], (z_top + z_bot) / 2])
    return dict(id=oid, vertices=b.vertices.tolist(), faces=b.faces.tolist())
def bx(i):
    b = trimesh.creation.box([0.03, 0.03, 0.03]); b.apply_translation([0.7 + 0.1 * i, 0.3, 0.015]); return dict(id=f"O{i}", vertices=b.vertices.tolist(), faces=b.faces.tolist())
def maxerr(a, b):
    a, b = np.array(a), np.array(b); return float(np.max(np.linalg.norm(a - b, axis=1))) if a.shape == b.shape else float("nan")

S = F2.Server()
try:
    # ---------- T1/T2/T3：之前會出事的時序（加入後立刻 attach），12 次 ----------
    t1, t2, t3, cnt = [], [], [], 0
    for rep in range(12):
        S.clear(); time.sleep(1.5)
        o0 = tower(S, "O0", -0.005)
        S.scene([o0, bx(1), bx(2)], []); S.acm()
        S.attach("O0", HOME, 0.0); S.acm([("O0", "table_link")])
        t_set = time.time()
        a = S.get_attached()["O0"]; Th = T_of(S, HOME)
        vw = (np.c_[np.array(a["vertices"]), np.ones(len(a["vertices"]))] @ Th.T)[:, :3]
        t1.append(maxerr(sorted(map(tuple, np.round(vw, 9))), sorted(map(tuple, np.round(o0["vertices"], 9)))))
        reads = []
        for tt in (0.0, 0.5, 1.5, 3.0):
            while time.time() - t_set < tt: time.sleep(0.01)
            reads.append((allowed("O0", "table_link"), S.check([dict(q=HOME, finger=0.0)])[0]["valid"]))
        t2.append(reads)
        at = S.get_attached(); t3.append("O0" in at and at["O0"]["link"] == "tool0" and "O0" not in S.get_world())
    print(f"T1 attach 後頂點誤差（m）n={len(t1)} 最大 {max(t1):.2e}  各次 {[f'{x:.1e}' for x in t1]}")
    for k, tt in enumerate((0.0, 0.5, 1.5, 3.0)):
        print(f"T2 設 ACM 後 {tt} s：ACM 有 O0↔table_link {sum(r[k][0] for r in t2)}/{len(t2)}，抬起起點 check valid {sum(r[k][1] for r in t2)}/{len(t2)}")
    print(f"T3 3 s 後仍附著在 tool0、場景無 O0：{sum(t3)}/{len(t3)}")
    # ---------- T4：附著物跟著 q；插入桌面 5 mm ----------
    r_no = S.check([dict(q=HOME, finger=0.0)]); S.acm(); r_no = S.check([dict(q=HOME, finger=0.0)])[0]
    S.acm([("O0", "table_link")]); r_yes = S.check([dict(q=HOME, finger=0.0)])[0]
    q_up = list(HOME); q_up[1] = -100.0
    S.acm(); r_up = S.check([dict(q=q_up, finger=0.0)])[0]
    print(f"T4 HOME 不加 ACM：valid={r_no['valid']} {r_no['contacts'][:4]}；加 ACM：valid={r_yes['valid']} {r_yes['contacts'][:4]}；"
          f"shoulder_lift −100°（抬高）不加 ACM：valid={r_up['valid']} {r_up['contacts'][:4]}")
    # ---------- T5：detach 在另一個 q，放回位置 ----------
    q2 = list(HOME); q2[0] = 10.0
    a = S.get_attached()["O0"]; T2 = T_of(S, q2)
    exp = (np.c_[np.array(a["vertices"]), np.ones(len(a["vertices"]))] @ T2.T)[:, :3]
    S.detach("O0", q2, 0.0); w = S.get_world()["O0"]
    print(f"T5 detach（pan 10°）後場景 O0 頂點 vs 預期 最大誤差 {maxerr(sorted(map(tuple, np.round(w, 9))), sorted(map(tuple, np.round(exp, 9)))):.2e} m；"
          f"附著物剩 {list(S.get_attached())}")
    # ---------- T6：0.1 mm 間隙 vs 0 間隙 ----------
    for zb in (0.0001, 0.0):
        S.clear(); o = tower(S, "O3", zb); S.scene([o], []); S.acm(); S.attach("O3", HOME, 0.0); S.acm()
        r = S.check([dict(q=HOME, finger=0.0)])[0]
        print(f"T6 附著物底面 z={zb*1000:.1f} mm、不加 ACM：valid={r['valid']} {r['contacts'][:4]}")
    S.clear()
finally:
    S.clear(); S.close(); rd.stdin.close()

# ---------- T7：沒有附著物時 v2 vs 舊版 ----------
import live_demo as LD, stage1c_moveit as C
P = json.loads(open("/home/cho/webots_program_arm/llm_label/experiments/moveit_fcl_dup_urdf_20261108/scripts/poses7.txt").read().split("\n", 1)[1])
rng = np.random.default_rng(0)
states = [dict(q=q, finger=0.0) for _, q in P] + [dict(q=list(rng.uniform(-180, 180, 6)), finger=float(rng.uniform(0, 0.7))) for _ in range(50)]
out = {}
for name, cls in (("old", F.Server), ("v2", F2.Server)):
    S = cls()
    try:
        R = LD.Runner(S, "stkb3_scene0004", None, None); R.world()
        out[name] = S.check(states)
    finally:
        S.scene([], [f"O{i}" for i in range(50)]); S.acm(); S.close()
same_v = sum(a["valid"] == b["valid"] for a, b in zip(out["old"], out["v2"]))
same_c = sum(sorted(map(tuple, a["contacts"])) == sorted(map(tuple, b["contacts"])) for a, b in zip(out["old"], out["v2"]))
print(f"T7 stkb3_scene0004 場景、{len(states)} 個狀態（poses7 {len(P)} 個＋隨機 50 個）：valid 相同 {same_v}/{len(states)}，接觸清單相同 {same_c}/{len(states)}；"
      f"舊版 invalid {sum(not a['valid'] for a in out['old'])} 個")
