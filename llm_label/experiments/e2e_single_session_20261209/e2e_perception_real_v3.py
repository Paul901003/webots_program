#!/usr/bin/python3
"""e2e_perception_real_v3.py — ★ 新檔（2026-12-14，SPEC_R6 §5 (B)）：＝ e2e_perception_real.py，但步驟 3a 之後全部經 wrap/w_realk.py 執行（camera.intrinsics → 實機 K，<run>/real_K.json）；
用目標程式 shebang 的直譯器跑 w_realk。步驟 3a、4、5、6、7 結束後檢查 log 的「[w_realk] intrinsics 呼叫 N 次」N>0，否則失敗。v1、v2 不動。
原說明：e2e_perception_real.py — ★ 新檔（2026-12-14，SPEC_R6_real_perception.md）：＝ e2e_perception.py 去掉步驟 2（FK 手臂剪影，模擬相機 mount）；
實機剪影由 llm_label/real_robot/real_r6_to_pipeline.py 預先寫好 <run>/data/eval/srp_arm_masks/<場>/（夾爪 SAM 固定遮罩 ∪ 手臂 FK）。其餘步驟、環境變數、--strace 完全相同。e2e_perception.py 不動。
原說明：e2e_perception.py — SPEC_stage2_perception.md（使用者 2026-12-09「好」）：拍好的 12 張 → 最終實例 → 場景圖，一場。★ 新檔。
E2E_RUN 目錄結構同 repo：<run>/data/captures_fast/multi_<組>/<場>/（影像＋位姿）、輸出全寫 <run>/data/eval/<同名 root>。
步驟與舊管線相同、程式不改（寫死路徑者走 wrap/ 包裝檔）；每步記牆鐘秒數到 <run>/perception_meta.json。
--strace：每步用 strace 記錄所有開檔，最後斷言沒有開到 webots_program{,_arm}/data/{eval,captures*,labels}（舊產物、GT）。
scene_manifest.json（手臂剪影要讀）若不存在，從 <視角>_pose.json 產生，只含 actual.viewpoints 的 view／joint_deg／camera（機身位置，見 SENSOR_X）／files，不含物體。
用法：E2E_RUN=<run> e2e_perception.py <場> [--strace]"""
import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WP = Path("/home/cho/webots_program")
PYW = "/home/cho/.pyenv/versions/webots_visual_hull/bin/python3"
WRAP = HERE / "wrap"
W_REALK = str(WRAP / "w_realk.py")
NEED_K = {"3a_hull", "4_mvs", "5_mvs_surface", "6_sem_cluster", "7_graph"}


def realk_cmd(cmd):
    i = 0 if cmd[0].endswith(".py") else 1
    tgt = cmd[i]; interp = open(tgt).readline().strip()
    if not interp.startswith("#!"):
        raise SystemExit(f"{tgt} 沒有 shebang")
    return [interp[2:].strip(), W_REALK, tgt] + cmd[i + 1:]
FORBID = re.compile(r'"/home/cho/webots_program(_arm)?/data/(eval|captures[^/"]*|labels)/')


# 舊 captures_fast 的 scene_manifest.json 記 D455「機身」位置，view_*_pose.json 記「感測器」位置（機身沿視線 x 軸前 5 mm）；
# 舊手臂剪影（arm_silhouette.py 讀 manifest）是用機身位置渲染的。2026-12-09 實測 nb3_scene0094 12 視角：pose − R[:,0]×0.005 與 manifest 差 0.0011 mm。
# 為忠實重現舊管線，manifest 寫機身位置。（舊管線剪影因此偏 5 mm，是既有行為，此處不修。）
SENSOR_X = 0.005


def rot(r, p, y):   # rpy → R（Rz·Ry·Rx，同 rot_mat_to_rpy 的逆）
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def manifest(sdir):
    p = sdir / "scene_manifest.json"
    if p.exists():
        return "已存在"
    vps = []
    for f in sorted(sdir.glob("view_*_pose.json")):
        d = json.loads(f.read_text()); c = d["camera"]
        rpy = [c["rotation_rpy_rad"][k] for k in ("roll", "pitch", "yaw")]
        body = np.array([c["position_m"][k] for k in "xyz"]) - rot(*rpy)[:, 0] * SENSOR_X
        vps.append(dict(view=d["capture_name"], joint_deg=d["joint_deg"], files=dict(rgb=f"{d['capture_name']}.png"),
                        camera=dict(position_m=body.tolist(), rotation_rpy_rad=rpy)))
    if len(vps) != 12:
        raise SystemExit(f"位姿檔 {len(vps)} 個，不是 12")
    p.write_text(json.dumps(dict(scene_id=sdir.name, source="e2e_perception.py 由 view_*_pose.json 產生（無物體資訊）", actual=dict(viewpoints=vps)), indent=1))
    return "由位姿檔產生"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("scene"); ap.add_argument("--strace", action="store_true"); a = ap.parse_args()
    run = Path(os.environ["E2E_RUN"]).resolve(); sc = a.scene; ev = run / "data" / "eval"
    g = sc.split("_")[0]; sdir = run / "data" / "captures_fast" / f"multi_{g}" / sc
    if not sdir.is_dir():
        raise SystemExit(f"沒有 {sdir}")
    if (run / "perception_meta.json").exists():
        raise FileExistsError(run / "perception_meta.json")
    ev.mkdir(parents=True, exist_ok=True); logd = run / "perception_logs"; logd.mkdir(exist_ok=True)
    man = manifest(sdir)
    env = dict(os.environ, E2E_RUN=str(run), CUDACXX="/usr/local/cuda-12.6/bin/nvcc", PYTHONUNBUFFERED="1")
    hull = str(ev / "srp_hull_mv2_v12_am1")
    if len(list((ev / "srp_arm_masks" / sc).glob("view_*_arm.png"))) != 12:
        raise SystemExit(f"實機剪影不是 12 張：{ev / 'srp_arm_masks' / sc}（先跑 real_r6_to_pipeline.py）")
    S = [
        ("1_mobilesamv2", [str(WP / "mobilesamv2/mobilesamv2_seg.py"), sc], dict(CAPTURES_ROOT=str(run / "data/captures_fast"), SAM_OUT_ROOT=str(ev / "mobilesamv2_fast"))),
        ("3a_hull", [str(WP / "srp/stage1_hull/run_scene.py"), sc, "--num-views", "12", "--allow-miss", "1", "--root", hull],
         dict(SAM_ROOT=str(ev / "mobilesamv2_fast"), CAPTURES_ROOT=str(run / "data/captures_fast"), ARM_MASK_ROOT=str(ev / "srp_arm_masks"))),
        ("3b_surface", [PYW, str(WP / "srp/stage2_instances/add_surface_mask.py"), sc, "--root", hull], {}),
        ("4_mvs", [str(WRAP / "w_run_mvsanywhere.py"), sc, "--res", "r640", "--depth-range", "hullbbox", "--no-ply", "--save-f16"], {}),
        ("5_mvs_surface", [str(WRAP / "w_mvs_surface_hull.py"), sc], {}),
        ("6_sem_cluster", [str(WRAP / "w_voxel_sem_cluster_mvssurf.py"), sc], {}),
        ("7_graph", [str(WRAP / "w_build_graph_mvssurf_occ.py"), sc], {}),
        ("8_score", [str(HERE / "e2e_score_edges.py"), sc], {}),
        ("9_merge_bbox", [str(WRAP / "w_merge_bbox.py"), sc], {}),
        ("10_scene_graph", [str(WRAP / "w_build_sg_pred_bbox.py"), sc], {}),
    ]
    if not (run / "real_K.json").is_file():
        raise SystemExit(f"缺 {run / 'real_K.json'}（先跑 real_r6_to_pipeline_v3.py）")
    env["REAL_K_JSON"] = str(run / "real_K.json")
    S = [S[0]] + [(n, realk_cmd(c), e) for n, c, e in S[1:]]
    meta = dict(script="llm_label/experiments/e2e_single_session_20261209/e2e_perception_real_v3.py", spec="SPEC_stage2_perception.md", scene=sc, run=str(run),
                manifest=man, strace=a.strace, started=datetime.now().isoformat(timespec="seconds"), steps=[])
    T0 = time.time()
    for name, cmd, extra in S:
        if a.strace:
            cmd = ["strace", "-f", "-qq", "-e", "trace=open,openat,openat2", "-o", str(logd / f"{name}.strace")] + cmd
        cmd = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=16G", "-p", "MemorySwapMax=0", "--"] + cmd
        t0 = time.time()
        with open(logd / f"{name}.log", "w") as lg:
            r = subprocess.run(cmd, cwd=str(WP), env=dict(env, **extra), stdout=lg, stderr=subprocess.STDOUT)
        dt = round(time.time() - t0, 2)
        st = dict(step=name, sec=dt, returncode=r.returncode)
        if a.strace:
            bad = sorted({m.group(0) for ln in open(logd / f"{name}.strace") for m in [FORBID.search(ln)] if m and "ENOENT" not in ln})
            st["forbidden_opens"] = bad
        meta["steps"].append(st); print(f"[perception] {name} {dt}s rc={r.returncode}" + (f" 禁讀={st['forbidden_opens']}" if a.strace else ""), flush=True)
        if name in NEED_K and r.returncode == 0:
            calls = [int(ln.split("呼叫 ")[1].split(" ")[0]) for ln in open(logd / f"{name}.log") if ln.startswith("[w_realk] intrinsics 呼叫")]
            st["realk_calls"] = calls
            if not calls or calls[-1] == 0:
                meta["failed"] = name + "（沒用到實機 K）"; break
        if r.returncode != 0 or st.get("forbidden_opens"):
            meta["failed"] = name; break
    meta["total_sec"] = round(time.time() - T0, 2); meta["finished"] = datetime.now().isoformat(timespec="seconds")
    (run / "perception_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    if "failed" in meta:
        raise SystemExit(f"失敗於 {meta['failed']}，見 {logd}")
    print(f"[perception] 完成 {meta['total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
