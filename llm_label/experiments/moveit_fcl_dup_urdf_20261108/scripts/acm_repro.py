"""照 diag_lift 當時順序重建抬起起點：pick(O1)→place(O1)→O0 oracle 夾法→下探終點；印 world/ACM，再 check。只印出。"""
import sys, subprocess, numpy as np
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec"); sys.path.insert(0, "/home/cho/webots_program_arm/llm_label")
import live_demo as LD
import faithful as F, grasp_llm3 as GL, stage1c_moveit as C
SP = "/tmp/claude-1000/-home-cho-webots-program-arm/1c1ff201-07ca-4d66-85cf-f80689771562/scratchpad"
S = F.Server()
try:
    R = LD.Runner(S, "stkb3_scene0004", None, None)
    R.pick(1); R.place_table(1)
    x, oid = 0, "O0"
    sg2, m2 = R.world()
    objs = {i: F.obj_msg(f"O{i}", m2[i], C.BASE) for i in range(R.N)}
    res = GL.grasp(S, x, list(range(R.N)), sg2, m2, objs)
    cand = next(c for c in res["candidates"] if c.get("ok"))
    print("夾法", cand["axis"], cand["theta"], cand["h_sign"], "close", round(cand["close_finger"], 4), "delta", cand["delta"])
    fc, qe = cand["close_finger"], cand["q_grasp"]
    w = S.scene([objs[i] for i in range(R.N)], [f"O{i}" for i in range(50)]); S.acm()
    att = F.attached(S, oid, m2[x], C.BASE, qe, fc)
    w = S.scene([], [oid]); print("移除 O0 後 world:", w)
    S.acm([(oid, "table_link")])
    print(subprocess.run([f"{SP}/read_acm.py", "O0", "table_link"], capture_output=True, text=True).stdout.strip())
    for f in (fc, 0.0):
        r = S.check([dict(q=qe, finger=f, attached=[att])])[0]
        print(f"附著 O0、finger={f:.4f}: valid={r['valid']} contacts={r['contacts'][:8]}")
    r = S.check([dict(q=qe, finger=fc)])[0]
    print(f"不附著、finger={fc:.4f}: valid={r['valid']} contacts={r['contacts'][:8]}")
    zmin = float(m2[x].vertices[:, 2].min()); print("O0 網格最低 z（世界）", round(zmin, 5), "桌面 table_link 頂面 z（底座系）見 URDF")
finally:
    S.scene([], [f"O{i}" for i in range(50)]); S.acm(); S.close()
