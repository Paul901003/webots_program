"""診斷：live_demo 在 FCL＋nodup 下 pick(O0) 直線抬起 fraction 0.909 失敗。只讀、只印出。
重跑 pick(O1)→place(O1,table)（live_demo.Runner），pick(O0) 照 Runner.pick 逐步做，抬起處攔下：停點/再上 1 cm 的碰撞接觸、與 oracle q_grasp 比較。"""
import sys, numpy as np
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec"); sys.path.insert(0, "/home/cho/webots_program_arm/llm_label")
import live_demo as LD
import faithful as F, grasp_gen as GG, grasp_llm3 as GL, stage1_poses_ik as S1, stage1c_moveit as C

S = F.Server()
try:
    R = LD.Runner(S, "stkb3_scene0004", None, None)
    R.pick(1); R.place_table(1)
    x, oid = 0, "O0"
    sg2, m2 = R.world()
    objs = {i: F.obj_msg(f"O{i}", m2[i], C.BASE) for i in range(R.N)}
    res = GL.grasp(S, x, list(range(R.N)), sg2, m2, objs)
    for c_ in res["candidates"]:
        print("  候選", c_.get("axis"), c_.get("theta"), c_.get("h_sign"), "ok=", c_.get("ok"), "gate=", c_.get("gate"),
              "attempts=", [(a.get("gate"), a.get("stage"), a.get("error_code"), a.get("fraction")) for a in c_.get("attempts", [])][:6])
    cands0, _ = GG.candidates(m2[x], np.array(sg2["nodes"][x]["centroid_m"]))
    cd75 = next(c for c in cands0 if "skipped" not in c and c["axis"] == "short" and c["theta"] == 75.0 and c["h_sign"] == 1)
    for k in range(3):
        S.scene([objs[i] for i in range(R.N)], [f"O{i}" for i in range(50)]); S.acm()
        rr = GL.eval_cand(S, x, oid, cd75, np.array(sg2["nodes"][x]["centroid_m"]), m2[x], m2, [], objs, dict(plan_joint=[], cartesian=[]))
        print(f"  強制 θ75 第{k+1}次 eval_cand ok={rr['ok']} gate={rr['gate']} attempts={[(a.get('gate'), a.get('stage'), a.get('fraction')) for a in rr['attempts']]}")
        if rr["ok"]: cand75 = dict(rr, axis="short", theta=75.0, h_sign=1)
    S.scene([], [f"O{i}" for i in range(50)]); S.acm()
    cand = cand75
    print("oracle 夾法", {k: cand[k] for k in ("axis", "theta", "h_sign", "sign", "close_finger")}, "oracle 抬起點數", cand.get("n_points"))
    g, p_pre, fc = np.array(cand["grasp_point"]), np.array(cand["prep"]), cand["close_finger"]
    supports = [z for z in range(R.N) if (x, z) in R.on]
    print("supports", supports, "on", sorted(R.on), "moved", {k: np.round(v, 3).tolist() for k, v in R.moved.items()})
    R.world()
    pj = S.rpc(cmd="plan_joint", start=dict(q=R.q, finger=0.0), goal_deg=cand["q_prep"], planning_time=GL.PLAN_TIME, attempts=GL.PLAN_ATTEMPTS)
    q_rrt = pj["points"][-1]
    print("RRT ok", pj["ok"], "終點−q_prep 最大差(°)", float(np.max(np.abs(np.array(q_rrt) - np.array(cand["q_prep"])))))
    t0 = S.fk(q_rrt, 0.0, ["tool0"])["tool0"]
    t_g = list(np.array(t0[:3]) + (g - p_pre)) + list(t0[3:])
    dn = S.rpc(cmd="cartesian", start=dict(q=q_rrt, finger=0.0), link="tool0", waypoints=[t_g], eef_step=0.01)
    q_end = dn["points"][-1]
    print("下探 ok", dn["ok"], "fraction", dn["fraction"], "終點−oracle q_grasp 最大差(°)", float(np.max(np.abs(np.array(q_end) - np.array(cand["q_grasp"])))))
    for tag, qe, tt in (("即時", q_end, t0), ("oracle", cand["q_grasp"], S.fk(cand["q_prep"], 0.0, ["tool0"])["tool0"])):
        att = F.attached(S, oid, m2[x], C.BASE, qe, fc)
        S.scene([], [oid]); S.acm([(oid, "table_link")] + [(oid, f"O{z}") for z in supports])
        up = S.rpc(cmd="cartesian", start=dict(q=qe, finger=fc, attached=[att]), link="tool0", waypoints=[tt], eef_step=0.01)
        print(f"[{tag}] 抬起 ok={up['ok']} fraction={up['fraction']:.4f} 點數={len(up['points'])}")
        ql = up["points"][-1]
        st = S.check([dict(q=qe, finger=fc, attached=[att]), dict(q=ql, finger=fc, attached=[att])])
        print(f"   起點 valid={st[0]['valid']} {st[0]['contacts'][:6]}；停點 valid={st[1]['valid']} {st[1]['contacts'][:6]}")
        T = S1.G.webots_tool_slot_transform_world(list(np.radians(ql)))
        p_now = S.fk(ql, fc, ["tool0"])["tool0"][:3]
        d = np.array(tt[:3]) - np.array(p_now); dist = float(np.linalg.norm(d))
        print(f"   停點距目標 {dist*1000:.1f} mm")
        for step in (0.005, 0.01):
            if dist < 1e-6: break
            T2 = T.copy(); T2[:3, 3] += d / dist * min(step, dist)
            qs = C.ik_all(T2, ql)
            if not qs:
                print(f"   再上 {step*1000:.0f} mm：無 IK"); continue
            c = S.check([dict(q=qs[0], finger=fc, attached=[att])])[0]
            print(f"   再上 {step*1000:.0f} mm：關節跳動最大 {float(np.max(np.abs(np.array(qs[0]) - np.array(ql)))):.2f}°，valid={c['valid']} {c['contacts'][:6]}")
        S.scene([objs[x]], []); S.acm()
finally:
    S.scene([], [f"O{i}" for i in range(50)]); S.acm(); S.close()
