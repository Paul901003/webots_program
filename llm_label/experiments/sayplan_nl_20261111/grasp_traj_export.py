#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""grasp_traj_export.py — 同 graspable_objects.py，另把選中的夾取軌跡（chosen.traj：rrt→cartesian 下探→gripper→cartesian 抬起）存檔，供 grasp_phys_ros2.py 在 Webots 經 ROS2 執行（使用者 2026-11-11「a」）。只算 graspable_objects.json 中幾何可夾的物體。
原說明：graspable_objects.py — 標準夾取測試：59 種物體各自單獨放在工作空間中心，4 個方向，用正式加速版 oracle 檢查可不可夾
（使用者 2026-11-11「幫我把可夾取的物體列出來」「好」：中心一點、0/45/90/135°）。只讀，不改任何資料。
物體：data/scene_plans/{nb,occb,stkb}_scene_plan.json 出現過的全部種類（59）。
擺放：同 exec/faithful.scene_meshes 的寫法：GT 網格 − EM.ycb_center(name)，旋轉後加位置；位置＝WS_CENTER (0.35, 0, 0)，旋轉後整體上抬使網格最低點 z=0（2026-11-11 修正，原版漏抬）
  （exec/grasp_oracle_g12.py 工作空間中心，場景擺放範圍中心）。旋轉＝繞世界 z 軸 yaw ∈ {0, 45, 90, 135}°；yaw 0＝場景生成器實際用的姿態
  （nb＋stkb 3258 場 annotations：59 種物體幾乎全部 rotation 角 0，只有 12 種各 1–2 次非 0）。
場景圖：單一節點 {centroid_m＝網格質心（watertight 用 center_mass，否則頂點平均；正式場景圖為體素中心平均，此處為近似），on＝[[0]]}，present＝[0]。
檢查：exec/grasp_oracle_g17h_lazy_mm2_sgw_fast（解析 IK＋sweep_t 加速；規則同正式 oracle），grasp_g17.grasp，手臂從 HOME_DEG 出發。
輸出：同資料夾 graspable_objects.json（每物體×yaw：graspable、選中的夾法、不可夾時 summary）；stdout 表。需 move_group（ROS_DOMAIN_ID）。
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import trimesh

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "llm_label" / "exec"))
import grasp_oracle_g17h_lazy_mm2_sgw_fast  # noqa: E402,F401
import faithful as F                         # noqa: E402
import faithful_v2 as F2                     # noqa: E402
import grasp_g17 as G17                      # noqa: E402
import grasp_gen as GG                       # noqa: E402
import grasp_oracle_g12 as O12               # noqa: E402

YAWS = (0, 45, 90, 135)
names = sorted({o["name"] for g in ("nb", "occb", "stkb")
                for s in (lambda d: d["scenes"] if isinstance(d, dict) else d)(json.loads((REPO / f"data/scene_plans/{g}_scene_plan.json").read_text()))
                for o in s["objects"]})
if len(names) != 59:
    raise RuntimeError(f"物體種類 {len(names)} != 59")
C = G17.C; pos = np.asarray(O12.WS_CENTER, float)
S = F2.Server(); Gr = G17.Gripper(S); home = list(map(float, G17.S1.HOME_DEG)); out = []
try:
    ok_names = {r["name"] for r in json.loads((Path(__file__).parent / "graspable_objects.json").read_text()) if r["graspable"]}
    for nm in [x for x in names if x in ok_names]:
        m0 = GG.EM.load_mesh(nm); base = np.asarray(m0.vertices, float) - GG.EM.ycb_center(nm)
        for yaw in YAWS:
            th = math.radians(yaw); R = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
            v = base @ R.T; v[:, 2] -= v[:, 2].min()   # 2026-11-11 修正：底面貼桌面（z=0），同正式場景靜置高度；原版中心在 z=0、下半截埋入桌面
            mesh = trimesh.Trimesh(v + pos, m0.faces, process=False)
            c = mesh.center_mass if mesh.is_watertight else mesh.vertices.mean(axis=0)
            sg2 = {"nodes": [{"id": 0, "name": nm, "centroid_m": [float(v) for v in c]}], "on": [[0]]}
            m2 = {0: mesh}; objs = {0: F.obj_msg("O0", mesh, C.BASE)}
            T0 = time.perf_counter(); r = G17.grasp(S, Gr, 0, [0], sg2, m2, objs, home); dt = time.perf_counter() - T0
            ch = r.get("chosen") or {}
            rec = dict(name=nm, yaw=yaw, graspable=bool(r["graspable"]), axis=ch.get("axis"), theta=ch.get("theta"), traj=ch.get("traj"),
                       close_finger=ch.get("close_finger"), q_end=ch.get("q_end"),
                       summary=r.get("summary"), zmin=float(mesh.vertices[:, 2].min()), extent=[float(v) for v in mesh.extents],
                       watertight=bool(mesh.is_watertight), t=dt)
            out.append(rec)
            print(f"{nm:32s} yaw {yaw:3d}  可夾={rec['graspable']}  {ch.get('axis')},{ch.get('theta')}  "
                  f"{'' if rec['graspable'] else json.dumps(r.get('summary'), ensure_ascii=False)[:160]}  ({dt:.1f}s)", flush=True)
finally:
    S.close()
(Path(__file__).with_suffix(".json")).write_text(json.dumps(out, ensure_ascii=False))
print("\n物體 | 可夾方向數/4")
for nm in sorted({r["name"] for r in out}):
    k = [r for r in out if r["name"] == nm]
    print(f"{nm} | {sum(r['graspable'] for r in k)}/4")
