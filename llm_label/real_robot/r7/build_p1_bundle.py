#!/usr/bin/env python3
"""build_p1_bundle.py — SPEC_R7 §7／§8 P1：本機產生給 3090 的安裝材料。★ 新檔（2026-12-15）。
輸出（r7/p1/，已存在 raise）：
  req_grounded_sam.txt、req_webots_visual_hull.txt、req_mvsa_extra.txt：由 r7_p0_manifest.json 的 pip freeze 產生，
    去掉 pip／setuptools、所有 -e 與 git 安裝（webots_ws 的 ROS 套件、GroundingDINO、mobile_sam、openai CLIP）：
    strace 證實三個 worker 都沒有 import 這些（只開了 .pth 啟動鉤子／egg-info），見 SPEC_R7 §8。
    mvsa_extra＝mvsa 有、webots_visual_hull 沒有的套件（mvsa 本機是 venv＋.pth 指向 webots_visual_hull 的 site-packages）。
  code.tar：絕對路徑（去掉開頭 /）打包——
    (a) 清單中 /home/cho/webots_program、/home/cho/mvsanywhere 下所有實際開過的檔（含權重 MobileSAMv2、mvsanywhere_hero.ckpt、GNN ckpt、視角檔）；
    (b) /home/cho/webots_program/srp 全部 .py（其他分支可能 import）；/home/cho/mvsanywhere 的 .py／.yaml；
    (c) /home/cho/webots_program_arm 程式檔（.py .sh .yaml .xacro .urdf .srdf .rviz .wbt .proto .txt .md，< 2 MB；不含 data、runs、.git）。
    ~/.cache 的公開權重（CLIP、DINOv2、resnet18）不帶，3090 首次執行自動下載，P2 再用 real_r7_p0_check 核 sha256。
  code_sha256.txt：tar 內每檔 sha256（3090 解開後 sha256sum -c）。
"""
import hashlib
import json
import os
import subprocess
import tarfile
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "p1"
M = json.loads((HERE / "r7_p0_manifest.json").read_text())
CODE_EXT = (".py", ".sh", ".yaml", ".xacro", ".urdf", ".srdf", ".rviz", ".wbt", ".proto", ".txt", ".md")


def keep(line):
    l = line.strip()
    if not l or l.startswith("-e ") or " @ " in l:
        return False
    return l.split("==")[0].lower() not in ("pip", "setuptools")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def walk(root, exts, skip=("data", "runs", ".git", "__pycache__")):
    for dp, dn, fn in os.walk(root):
        dn[:] = [d for d in dn if d not in skip]
        for f in fn:
            p = os.path.join(dp, f)
            if f.endswith(exts) and os.path.isfile(p) and not os.path.islink(p) and os.path.getsize(p) < 2_000_000:
                yield p


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    OUT.mkdir()
    E = M["envs"]
    gs = [l for l in E["grounded_sam"]["freeze"] if keep(l)]
    wv = [l for l in E["webots_visual_hull"]["freeze"] if keep(l)]
    mx = sorted(set(l for l in E["mvsa"]["freeze"] if keep(l)) - set(wv))
    for n, L in (("req_grounded_sam.txt", gs), ("req_webots_visual_hull.txt", wv), ("req_mvsa_extra.txt", mx)):
        (OUT / n).write_text("\n".join(L) + "\n")
    files = set()
    for it in M["files"]:
        if it["path"].startswith(("/home/cho/webots_program/", "/home/cho/mvsanywhere/", "/home/cho/webots_program_arm/")):
            files.add(it["path"])
    files |= set(walk("/home/cho/webots_program/srp", (".py",)))
    files |= set(walk("/home/cho/mvsanywhere", (".py", ".yaml")))
    files |= set(walk("/home/cho/webots_program_arm", CODE_EXT))
    files = sorted(files)
    with tarfile.open(OUT / "code.tar", "w") as t:
        for p in files:
            t.add(p, arcname=p.lstrip("/"), recursive=False)
    (OUT / "code_sha256.txt").write_text("".join(f"{sha(p)}  {p}\n" for p in files))
    meta = dict(script="llm_label/real_robot/r7/build_p1_bundle.py", built=datetime.now().isoformat(timespec="seconds"), host=os.uname().nodename,
                manifest_sha256=sha(HERE / "r7_p0_manifest.json"), n_files=len(files), tar_bytes=(OUT / "code.tar").stat().st_size,
                n_req=dict(grounded_sam=len(gs), webots_visual_hull=len(wv), mvsa_extra=len(mx)),
                python=dict(grounded_sam=E["grounded_sam"]["python"], webots_visual_hull=E["webots_visual_hull"]["python"], mvsa=E["mvsa"]["python"]))
    (OUT / "build_meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))
    print(json.dumps(meta, ensure_ascii=False))
    print(subprocess.run(["sha256sum"] + [str(OUT / n) for n in ("code.tar", "code_sha256.txt", "req_grounded_sam.txt", "req_webots_visual_hull.txt", "req_mvsa_extra.txt")], capture_output=True, text=True).stdout)


if __name__ == "__main__":
    main()
