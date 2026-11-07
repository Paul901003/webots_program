"""哪個條件讓 acm extra 的 O0 沒寫進 ACM。只印出。"""
import sys, subprocess, numpy as np, trimesh
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F
SP = "/tmp/claude-1000/-home-cho-webots-program-arm/1c1ff201-07ca-4d66-85cf-f80689771562/scratchpad"
def rd():
    o = subprocess.run([f"{SP}/read_acm.py", "O0", "table_link"], capture_output=True, text=True).stdout.splitlines()
    return o[0] + (" | " + o[1] if len(o) > 1 and o[1].startswith("ACM") else "")
def bx(i):
    b = trimesh.creation.box([0.03, 0.03, 0.03]); b.apply_translation([0.7 + 0.1 * i, 0.3, 0.015]); return dict(id=f"O{i}", vertices=b.vertices.tolist(), faces=b.faces.tolist())
S = F.Server()
try:
    cases = [("world 空", [], [("O0", "table_link")]),
             ("world O1", [1], [("O0", "table_link")]),
             ("world O1,O2", [1, 2], [("O0", "table_link")]),
             ("world O2", [2], [("O0", "table_link")]),
             ("world O1,O2；extra (O9,table)", [1, 2], [("O9", "table_link")]),
             ("world O0,O1,O2 → 再移除 O0", "rm", [("O0", "table_link")])]
    for tag, wl, extra in cases:
        if wl == "rm":
            S.scene([bx(0), bx(1), bx(2)], [f"O{i}" for i in range(50)]); S.acm(); w = S.scene([], ["O0"])
        else:
            w = S.scene([bx(i) for i in wl], [f"O{i}" for i in range(50)])
        r = S.rpc(cmd="acm", extra=[list(p) for p in extra])
        print(f"[{tag}] world={w} acm 回覆={r} → {rd()}")
finally:
    S.scene([], [f"O{i}" for i in range(50)]); S.acm(); S.close()
