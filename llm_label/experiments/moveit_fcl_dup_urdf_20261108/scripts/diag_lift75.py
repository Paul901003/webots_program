"""診斷：θ75 候選在 oracle 抬起停在 fraction 0.909。攔截 grasp_llm3 抬起的 cartesian 請求/回應，在停點與往上 2/5/10 mm 查碰撞接觸。只印出。"""
import sys, numpy as np
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec"); sys.path.insert(0, "/home/cho/webots_program_arm/llm_label")
import live_demo as LD
import faithful as F, grasp_gen as GG, grasp_llm3 as GL, stage1_poses_ik as S1, stage1c_moveit as C

CAP = []
_orig = GL._rpc
def _cap(S, T, key, **kw):
    r = _orig(S, T, key, **kw)
    if kw.get("cmd") == "cartesian" and kw["start"].get("attached"):
        # 在 try_ik 的 finally 還原場景前，就地診斷（此時場景＝目標已移除、ACM＝目標↔桌面）
        ql = r["points"][-1]; st = kw["start"]; tt = kw["waypoints"][0]
        p_now = np.array(S.fk(ql, st["finger"], ["tool0"])["tool0"][:3]); d = np.array(tt[:3]) - p_now; dist = float(np.linalg.norm(d))
        rec = dict(fraction=r["fraction"], n=len(r["points"]), dist_mm=dist * 1000,
                   stop=S.check([dict(q=ql, finger=st["finger"], attached=st["attached"])])[0])
        T0 = S1.G.webots_tool_slot_transform_world(list(np.radians(ql)))
        for step in (0.002, 0.005, 0.01):
            if dist < 1e-6: break
            T2 = T0.copy(); T2[:3, 3] += d / dist * min(step, dist)
            try:
                qs = C.ik_all(T2, ql)
            except ValueError as e:
                rec[f"+{step*1000:.0f}mm"] = None; continue
            rec[f"+{step*1000:.0f}mm"] = None if not qs else (round(float(np.max(np.abs(np.array(qs[0]) - np.array(ql)))), 2),
                                                             S.check([dict(q=qs[0], finger=st["finger"], attached=st["attached"])])[0])
        rec["goal_tool0_z"] = tt[2]; rec["stop_tool0_z"] = float(p_now[2])
        if r["fraction"] < 0.999:
            import subprocess, json as _j
            t_now = S.fk(ql, st["finger"], ["tool0"])["tool0"]
            rec["ik"] = {}
            for step in (0.002, 0.005, 0.01):
                tgt = list(p_now + d / dist * min(step, dist)) + list(t_now[3:])
                o = subprocess.run(["/tmp/claude-1000/-home-cho-webots-program-arm/1c1ff201-07ca-4d66-85cf-f80689771562/scratchpad/ik_probe.py"],
                                   input=_j.dumps(dict(q=ql, finger=st["finger"], target=tgt, attached=st["attached"])), capture_output=True, text=True)
                rec["ik"][f"+{step*1000:.0f}mm"] = o.stdout.strip().splitlines()[-1] if o.stdout.strip() else o.stderr[-300:]
        from scipy.spatial.transform import Rotation as Rot
        def pose(q):
            t = S.fk(q, st["finger"], ["tool0"])["tool0"]; return np.array(t[:3]), Rot.from_quat(t[3:])
        def jac(q, h=1e-3):
            p0, r0 = pose(q); Jm = np.zeros((6, 6))
            for i in range(6):
                q2 = list(q); q2[i] += np.degrees(h); p1, r1 = pose(q2)
                Jm[:3, i] = (p1 - p0) / h; Jm[3:, i] = (r1 * r0.inv()).as_rotvec() / h
            return Jm
        rec["path"] = [(list(np.round(q, 1)), float(np.linalg.svd(jac(q), compute_uv=False)[-1])) for q in r["points"]]
        CAP.append(rec)
    return r
GL._rpc = _cap

S = F.Server()
try:
    R = LD.Runner(S, "stkb3_scene0004", None, None)
    R.pick(1); R.place_table(1)
    x, oid = 0, "O0"
    sg2, m2 = R.cur()
    objs = {i: F.obj_msg(f"O{i}", m2[i], C.BASE) for i in range(R.N)}
    c = np.array(sg2["nodes"][x]["centroid_m"])
    cands0, _ = GG.candidates(m2[x], c)
    cd75 = next(cd for cd in cands0 if "skipped" not in cd and cd["axis"] == "short" and cd["theta"] == 75.0 and cd["h_sign"] == 1)
    CAP.clear()
    for k in range(10):
        S.scene([objs[i] for i in range(R.N)], [f"O{i}" for i in range(50)]); S.acm()
        rr = GL.eval_cand(S, x, oid, cd75, c, m2[x], m2, [], objs, dict(plan_joint=[], cartesian=[]))
        print(f"第{k+1}次 eval_cand θ75 ok", rr["ok"], [(a.get("gate"), a.get("stage"), a.get("fraction")) for a in rr["attempts"]], flush=True)
    for i, rec in enumerate(CAP):
        print(f"抬起#{i+1}: fraction {rec['fraction']:.4f} 點數 {rec['n']} 停點距預備點 {rec['dist_mm']:.1f} mm（tool0 z 停 {rec['stop_tool0_z']:.4f} / 目標 {rec['goal_tool0_z']:.4f}）")
        print(f"   停點 valid={rec['stop']['valid']} 接觸={rec['stop']['contacts'][:6]}")
        for k, v in rec.get("ik", {}).items():
            print(f"   /compute_ik {k}: {v}")
        for k in ("+2mm", "+5mm", "+10mm"):
            if k in rec:
                v = rec[k]
                print(f"   {k}: " + ("無 IK" if v is None else f"關節跳動 {v[0]}°，valid={v[1]['valid']} 接觸={v[1]['contacts'][:6]}"))
finally:
    S.scene([], [f"O{i}" for i in range(50)]); S.acm(); S.close()
