#!/usr/bin/env python3
"""phys_rep5_manifest.py — 341 題 × 5 輪同步重跑（phys_rep5_run.py）的重現清單（使用者 2026-11-15「確保結果可重現」）。
記錄：不在 git 裡的輸入（data/ 與 urdfs/ycb_assets，皆為 symlink 到 /home/cho/webots_program）逐檔 sha256，
      輸出檔 sha256、執行環境版本、git HEAD。輸出 phys_rep5_manifest.json（已存在則 raise，不覆蓋）。
輸入檔清單來源：plan_exec_phys.py 讀的 data 路徑（PLAN_ROOT/<scene>/plans.json、data/labels/stkb/<n>/<scene>/actual/annotations.json、
      data/eval/llm_label_sg_stkb_world/<scene>/scene_graph.json）；物體資產＝這些場景 annotations 出現的物體在 urdfs/ycb_assets 的目錄＋.urdf。
⚠ 題目設計不夠嚴謹，暫時驗證。"""
import hashlib
import json
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
OUT = HERE / "phys_rep5_manifest.json"
if OUT.exists():
    raise RuntimeError(f"{OUT.name} 已存在")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return str(p.relative_to(REPO))


rep = json.loads((HERE / "plan_exec_phys_round_official_sync_r0_report.json").read_text())["rows"]
scenes = sorted({r["scene"] for r in rep})
inputs, objs = {}, set()
for sc in scenes:
    n_ = sc.split("_")[0][len("stkb"):]
    for p in [REPO / "data/eval/llm_label_plan_sp_p1_qwen14b_v3_remote" / sc / "plans.json",
              REPO / "data/labels/stkb" / n_ / sc / "actual/annotations.json",
              REPO / "data/eval/llm_label_sg_stkb_world" / sc / "scene_graph.json"]:
        if not p.is_file():
            raise RuntimeError(f"缺輸入 {p}")
        inputs[rel(p)] = sha(p)
    for o in json.loads((REPO / "data/labels/stkb" / n_ / sc / "actual/annotations.json").read_text())["images"][0]["objects"]:
        objs.add(o["name"] if "name" in o else o["class"])
A = REPO / "urdfs/ycb_assets"
for o in sorted(objs):
    if not (A / o).is_dir() or not (A / f"{o}.urdf").is_file():
        raise RuntimeError(f"缺資產 {o}")
    for p in sorted([A / f"{o}.urdf"] + [q for q in (A / o).rglob("*") if q.is_file()]):
        inputs[rel(p)] = sha(p)
outs = {}
for k in range(5):
    for s in ("", "_report"):
        p = HERE / f"plan_exec_phys_round_official_sync_r{k}{s}.json"; outs[rel(p)] = sha(p)
for p in [HERE / "plan_exec_phys_round_official_report.json", HERE / "recheck_qwen_round_official_full358.json"]:
    outs[rel(p)] = sha(p)
sh = lambda c: subprocess.run(c, shell=True, capture_output=True, text=True).stdout.strip()
env = dict(webots=sh("webots --version"), ros_pkgs=sh("dpkg -l | grep -E 'ros-jazzy-(webots-ros2-driver|moveit-ros-move-group|ros2-control|controller-manager) ' | awk '{print $2\"=\"$3}'").split("\n"),
           python_report=sh("/home/cho/.pyenv/versions/webots_visual_hull/bin/python3 --version"), python_ros=sh("/usr/bin/python3.12 --version"),
           git_head_at_manifest=sh(f"git -C {REPO} rev-parse HEAD"))
OUT.write_text(json.dumps(dict(build_meta=dict(script=Path(__file__).name, n_scenes=len(scenes), n_objects=len(objs), n_input_files=len(inputs)),
                               env=env, inputs=inputs, outputs=outs), indent=1, ensure_ascii=False))
print(f"scenes {len(scenes)} objects {len(objs)} input files {len(inputs)} outputs {len(outs)}")
print(json.dumps(env, ensure_ascii=False, indent=1))
