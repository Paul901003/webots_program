"""量 ACM 項目何時消失：清空→1.5 s→加入 O0..O2＋acm()→立即移除 O0＋acm([(O0,table)])→每 ~0.05 s 讀一次直到 3 s，記錄 O0 消失的時間。
另記：從「加入」與「設 ACM」起算。只印出。"""
import sys, time, trimesh
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/exec")
sys.path.insert(0, "/home/cho/webots_program_arm/llm_label/experiments/moveit_fcl_dup_urdf_20261108/scripts")
import faithful as F, faithful_acm_verified as V
def bx(i):
    b = trimesh.creation.box([0.03, 0.03, 0.03]); b.apply_translation([0.7 + 0.1 * i, 0.3, 0.015]); return dict(id=f"O{i}", vertices=b.vertices.tolist(), faces=b.faces.tolist())
S = V.VerifiedServer(verbose=False)
try:
    for rep in range(8):
        S.scene([], [f"O{i}" for i in range(50)]); F.Server.acm(S); time.sleep(1.5)
        t_add = time.time(); S.scene([bx(0), bx(1), bx(2)], []); F.Server.acm(S)
        S.scene([], ["O0"]); F.Server.acm(S, [("O0", "table_link")]); t_set = time.time()
        seq = []; t_gone = None
        while time.time() - t_set < 3.0:
            d = S.read_acm(); has = "O0" in d["names"]; seq.append(has)
            if not has and t_gone is None: t_gone = time.time()
            time.sleep(0.05)
        back = any(seq[i] for i in range(len(seq)) if t_gone and i > seq.index(False))
        print(f"#{rep+1} 加入→設ACM {t_set-t_add:.3f} s；O0 消失於設 ACM 後 {('%.3f s' % (t_gone-t_set)) if t_gone else '未消失'}（加入後 {('%.3f s' % (t_gone-t_add)) if t_gone else '-'}）；消失後又出現={back}；讀取次數 {len(seq)}", flush=True)
finally:
    S.scene([], [f"O{i}" for i in range(50)]); F.Server.acm(S); S.close()
