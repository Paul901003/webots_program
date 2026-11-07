import sys, json, numpy as np, trimesh, os
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
import faithful as F
q = json.loads(open(os.environ["CLAUDE_JOB_DIR"] + "/tmp/poses7.txt").read().split("\n")[1])[0][1]
S = F.Server()
try:
    for p in ([0.84, 0.06, 0.192], [0.839, 0.043, 0.132], [0.844, 0.082, 0.193], [0.383, -0.064, 0.336]):
        s = trimesh.creation.icosphere(subdivisions=2, radius=0.005); s.apply_translation(p)
        S.scene([dict(id="PROBE", vertices=s.vertices.tolist(), faces=s.faces.tolist())], ["PROBE"]); S.acm()
        r = S.check([dict(q=q, finger=0.0)])[0]
        print(p, "valid", r["valid"], "碰到 PROBE 的:", sorted({c[0] if c[1] == "PROBE" else c[1] for c in r["contacts"] if "PROBE" in c[:2]}),
              "其他:", [c for c in r["contacts"] if "PROBE" not in c[:2]][:4])
    S.scene([], ["PROBE"]); S.acm()
finally:
    S.close()
