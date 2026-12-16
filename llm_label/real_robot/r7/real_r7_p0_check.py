#!/usr/bin/env python3
"""real_r7_p0_check.py — SPEC_R7 P0：在 3090 上「只讀」比對感知環境與本機清單 r7_p0_manifest.json。★ 新檔（2026-12-15）。
清單來源：本機 r6b_real_s3_strace（同 r6a1 照片、--strace）三個感知 worker 實際開過的檔＋三個 Python 環境的 pip freeze。
做什麼（不寫入、不安裝、不刪任何東西，只寫一份結果 json 到 --out）：
  1. 每個檔：存在？大小？sha256 與本機一致？
  2. 每個環境：python 存在？版本？pip freeze 與本機逐套件比（缺、版本不同、多出）
  3. GPU（nvidia-smi）、git commit（webots_program_arm、webots_program）
用法（3090，系統 python3）：python3 real_r7_p0_check.py --manifest r7_p0_manifest.json --out r7_p0_result_3090.json"""
import argparse
import hashlib
import json
import os
import socket
import subprocess
from datetime import datetime


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        return r.returncode, r.stdout, r.stderr
    except Exception as e:  # 指令不存在也記下來
        return -1, "", repr(e)


def pkgs(lines):
    d = {}
    for l in lines:
        l = l.strip()
        if not l:
            continue
        n, _, v = l.partition("==") if "==" in l else l.partition(" @ ")
        d[n.lower().replace("_", "-")] = l
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if os.path.exists(a.out):
        raise FileExistsError(a.out)
    M = json.load(open(a.manifest))
    R = dict(script="llm_label/real_robot/r7/real_r7_p0_check.py", host=socket.gethostname(), when=datetime.now().isoformat(timespec="seconds"),
             manifest_built=M["build_meta"]["built"], files=[], envs={})
    ok = missing = diff = 0
    for it in M["files"]:
        p = it["path"]; r = dict(path=p, used_by=it["used_by"])
        if not os.path.isfile(p):
            r["status"] = "缺"; missing += 1
        elif os.path.getsize(p) != it["size"] or sha(p) != it["sha256"]:
            r["status"] = "不同"; r["size"] = os.path.getsize(p); diff += 1
        else:
            r["status"] = "一致"; ok += 1
        R["files"].append(r)
    R["files_summary"] = dict(total=len(M["files"]), same=ok, missing=missing, different=diff)
    for e, E in M["envs"].items():
        py = E["root"] + "/bin/python"
        if not os.path.exists(py):
            R["envs"][e] = dict(status="沒有這個環境", path=py); continue
        _, v, _ = run([py, "-V"]); c, fr, err = run([py, "-m", "pip", "freeze", "--all"])
        mine, loc = pkgs(fr.split("\n")), pkgs(E["freeze"]) if isinstance(E["freeze"], list) else {}
        R["envs"][e] = dict(python=v.strip(), python_local=E["python"],
                            missing=sorted(loc[k] for k in loc if k not in mine),
                            version_diff=sorted(f"{loc[k]}  ↔ 3090 {mine[k]}" for k in loc if k in mine and loc[k] != mine[k]),
                            extra_on_3090=sorted(mine[k] for k in mine if k not in loc), pip_rc=c, pip_err=err[-300:])
    R["gpu"] = run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])[1].strip()
    for repo in ("/home/cho/webots_program_arm", "/home/cho/webots_program"):
        R[f"git {repo}"] = run(["git", "-C", repo, "log", "-1", "--format=%h %ci %s"])[1].strip() or "（不是 git 或不存在）"
    json.dump(R, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"主機 {R['host']}；GPU {R['gpu']}")
    print(f"檔案：共 {len(M['files'])}，一致 {ok}、缺 {missing}、不同 {diff}")
    for e, r in R["envs"].items():
        if "status" in r:
            print(f"環境 {e}：{r['status']}（{r['path']}）")
        else:
            print(f"環境 {e}：{r['python']}（本機 {r['python_local']}）；缺 {len(r['missing'])}、版本不同 {len(r['version_diff'])}、3090 多出 {len(r['extra_on_3090'])}")
    for k in R:
        if k.startswith("git "):
            print(k, "：", R[k])
    print(f"→ {a.out}")


if __name__ == "__main__":
    main()
