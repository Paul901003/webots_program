"""時序驗證：移除 O0 後等 t 秒再設 ACM(O0,table)，讀回；另測「設 ACM 後等 t 秒再讀」。只印出。"""
import sys, subprocess, time, trimesh
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F
SP = "/tmp/claude-1000/-home-cho-webots-program-arm/1c1ff201-07ca-4d66-85cf-f80689771562/scratchpad"
def rd():
    o = subprocess.run([f"{SP}/read_acm.py", "O0", "table_link"], capture_output=True, text=True).stdout.splitlines()
    return "含O0" if "含 O0 True" in o[0] else "無O0"
def bx(i):
    b = trimesh.creation.box([0.03, 0.03, 0.03]); b.apply_translation([0.7 + 0.1 * i, 0.3, 0.015]); return dict(id=f"O{i}", vertices=b.vertices.tolist(), faces=b.faces.tolist())
S = F.Server()
try:
    for wait in (0.0, 0.05, 0.1, 0.2, 0.5, 1.5):
        res = []
        for rep in range(3):
            S.scene([], [f"O{i}" for i in range(50)]); S.acm(); time.sleep(1.5)
            S.scene([bx(0), bx(1), bx(2)], []); S.acm(); time.sleep(wait)
            S.scene([], ["O0"]); S.acm([("O0", "table_link")])
            r1 = rd(); time.sleep(1.5); r2 = rd()
            res.append(f"{r1}/{r2}")
        print(f"加入後等 {wait:.2f} s 再移除＋設 ACM → 立即讀/1.5 s 後讀：{res}", flush=True)
finally:
    S.scene([], [f"O{i}" for i in range(50)]); S.acm(); S.close()
