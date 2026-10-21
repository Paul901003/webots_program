#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""diag_faithful_sanity.py — moveit_faithful_server 一致性檢查（規格三，2026-10-21）

檢查：
  (1) 只給 finger_joint 時 mimic 關節是否跟著動：home 姿態 finger 0 / 0.317 的指墊淨寬，對照 Webots 實測 0.1285 / 0.0749
      （URDF 換算 0.1285 / 0.0745，webots_gripper_open_20261021/RESULT.md）。
  (2) 網格場景：加入 stkb3_scene0001 全部物體網格後，world 物體清單 = O0..O{N-1}。
  (3) 附著物體確實參與檢查、ACM extra 生效：O1（糖盒，疊在 O0 上）在 grasp_cands_v2_bullet_acm 選中候選的夾取姿態，
      合爪角下附著到 tool0、從 world 移除：
        a. ACM 不加 extra → 回報接觸中應含 O1（附著物體被檢查）；
        b. ACM 加 (O1, O0)、(O1, table_link) → 含 O1↔O0 的接觸應消失。
      另列 c. 同姿態開爪（finger 0）、O1 在 world（下探終點）的接觸。
輸出：印出 + llm_label/experiments/moveit_faithful_20261021/sanity.json（已存在則 raise）
用法：ROS_DOMAIN_ID=58 llm_label/exec/diag_faithful_sanity.py
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import faithful as F                           # noqa: E402
import grasp_gen as GG                         # noqa: E402

S1, C = GG.S1, GG.C
SCENE = "stkb3_scene0001"
OUT = GG.REPO / "llm_label" / "experiments" / "moveit_faithful_20261021" / "sanity.json"


def main():
    if OUT.exists():
        raise FileExistsError(f"{OUT} 已存在，不覆蓋")
    meshes, names = F.scene_meshes(SCENE)
    N = len(names); rec = {}
    S = F.Server()
    try:
        g0, g1 = F.pad_gap(S, S1.HOME_DEG, 0.0), F.pad_gap(S, S1.HOME_DEG, 0.317)
        rec["gap_home"] = dict(finger0=g0, finger0317=g1, webots=[0.1285, 0.0749])
        print(f"(1) 淨寬 finger 0 = {g0:.4f}、0.317 = {g1:.4f}（Webots 0.1285 / 0.0749）", flush=True)
        ids = [f"O{i}" for i in range(N)]
        w = S.scene([F.obj_msg(f"O{i}", meshes[i], C.BASE) for i in range(N)], ids); S.acm()
        rec["world"] = w; print(f"(2) world = {w}", flush=True)
        if [x for x in w if x.startswith("O")] != ids:
            raise RuntimeError("world 物體清單不符")
        cand = json.loads((GG.OUT_ROOT / SCENE / "grasp_cands_v2_bullet_acm.json").read_text())["objects"]["O1"]["chosen"]
        q = cand["descend_qs"][-1]; a = np.array(cand["close_axis"])
        r_open = S.check([dict(q=q, finger=0.0)])[0]
        print(f"(3c) 開爪、O1 在 world：valid={r_open['valid']} contacts={r_open['contacts']}", flush=True)
        g = np.array(cand["grasp_point"]); u = np.array(cand["approach"])
        z_lo, z_hi = F.pad_z_range(g, u, a, GG.OPEN_HALF, GG.PAD_BOX)
        z_hi = min(z_hi, float(meshes[1].vertices[:, 2].max()))
        width, ws = F.grasp_width(meshes[1], a, z_lo, z_hi)
        fc, gc = F.close_angle(S, q, width)
        print(f"(3) O1 寬 {width:.4f}（截面 {np.round(ws, 4).tolist()}）→ 合爪角 {fc:.4f} rad、淨寬 {gc:.4f}", flush=True)
        att = F.attached(S, "O1", meshes[1], C.BASE, q, fc)
        S.scene([], ["O1"]); S.acm()
        ra = S.check([dict(q=q, finger=fc, attached=[att])])[0]
        print(f"(3a) 附著、ACM 無 extra：valid={ra['valid']} contacts={ra['contacts']}", flush=True)
        S.acm([("O1", "O0"), ("O1", "table_link")])
        rb = S.check([dict(q=q, finger=fc, attached=[att])])[0]
        print(f"(3b) 附著、ACM +(O1,O0),(O1,table)：valid={rb['valid']} contacts={rb['contacts']}", flush=True)
        rec.update(o1_q=q, o1_width=width, o1_width_slices=ws, o1_close=fc, o1_close_gap=gc,
                   c_open_world=r_open, a_attached_no_extra=ra, b_attached_extra=rb)
        # (3d/3e) 糖盒貼放在布丁盒上、表面相貼可能不算穿透 → 3a 無法證明附著物體有被檢查；
        #   改把附著網格沿世界 −z 移 SHIFT（刻意插入 O0）再測：3d 無 extra 應出現 O1↔O0；3e 加 extra 應消失
        import trimesh
        SHIFT = 0.02
        m_sh = trimesh.Trimesh(meshes[1].vertices - np.array([0, 0, SHIFT]), meshes[1].faces, process=False)
        att_sh = F.attached(S, "O1", m_sh, C.BASE, q, fc)
        S.acm(); rd = S.check([dict(q=q, finger=fc, attached=[att_sh])])[0]
        print(f"(3d) 附著且下移 {SHIFT}、ACM 無 extra：valid={rd['valid']} contacts={rd['contacts']}", flush=True)
        S.acm([("O1", "O0"), ("O1", "table_link")]); re_ = S.check([dict(q=q, finger=fc, attached=[att_sh])])[0]
        print(f"(3e) 附著且下移 {SHIFT}、ACM +extra：valid={re_['valid']} contacts={re_['contacts']}", flush=True)
        rec.update(shift=SHIFT, d_shift_no_extra=rd, e_shift_extra=re_)
        if not any("O1" in (c1, c2) and "O0" in (c1, c2) for c1, c2, _ in rd["contacts"]):
            raise RuntimeError("3d 沒有 O1↔O0 接觸：附著物體可能沒有被檢查")
        if any("O1" in (c1, c2) and "O0" in (c1, c2) for c1, c2, _ in re_["contacts"]):
            raise RuntimeError("3e 仍有 O1↔O0 接觸：ACM extra 未生效")
        S.scene([], ids); S.acm()
    finally:
        S.close()
    rec["build_meta"] = dict(script="llm_label/exec/diag_faithful_sanity.py", server="llm_label/exec/moveit_faithful_server.py",
                             moveit=GG.moveit_info(), scene=SCENE)
    rec["build_meta"]["moveit"].pop("allow_table_objects", None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    print(f"寫入 {OUT}")


if __name__ == "__main__":
    main()
