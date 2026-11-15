#!/usr/bin/python3
"""phys_hold_run.py — 同步版單一變因實驗（使用者 2026-11-15「好」）。⚠ 題目設計不夠嚴謹，暫時驗證。
題目 stkb6_scene0245#0、軌跡 recheck_qwen_round_official_full358.json、--fast --lift-check、每次重新啟動 grasp_webots_rec_launch.py。
組：base（無停頓）、D（下探後 +0.48 s）、C（合爪 +0.58 s）、L（抬起後 +0.51 s）、DCL（三者全加）；每組 2 次。
停頓值＝不同步版失敗 5 次（phys_repro_0245/C3_*）各段長減同步版 C1 段長的約略值。輸出 phys_hold_0245/<組>_<i>{.json,_rec.json,...}；已存在則 raise。
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import phys_repro_run as R  # noqa: E402
import phys_slip_run as SR  # noqa: E402

OUT = HERE / "phys_hold_0245"
R.OUT = OUT
GROUPS = dict(base=[], D=["--hold-descend", "0.48"], C=["--hold-close", "0.58"], L=["--hold-lift", "0.51"],
              DCL=["--hold-descend", "0.48", "--hold-close", "0.58", "--hold-lift", "0.51"])


def run(tag, extra):
    out, rec = OUT / f"{tag}.json", OUT / f"{tag}_rec.json"
    if out.exists() or rec.exists():
        raise RuntimeError(f"{out} 已存在")
    cmd = ["./phys_hold_trace.py", "--fast", "--lift-check", "--traj-src", R.SRC, "--out", str(out.relative_to(HERE)),
           "--tasks", R.TASK, "--rec", str(rec)] + extra
    r = subprocess.run(["bash", "-c", R.PRE + " ".join(cmd)], cwd=HERE, env=R.ENV, capture_output=True, text=True)
    (OUT / f"{tag}_stdout.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"{tag} 失敗：{r.stderr[-800:]}")
    print(tag, [l for l in r.stdout.splitlines() if l.startswith("[")], flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    if subprocess.run(["pgrep", "-x", "webots-bin"], capture_output=True).returncode == 0:
        raise RuntimeError("已有 webots-bin 在跑，先關掉")
    groups = sys.argv[1:] or list(GROUPS)
    for g in groups:
        for i in range(2):
            p = SR._launch(f"{g}_{i}")
            try:
                run(f"{g}_{i}", GROUPS[g])
            finally:
                R.stop(p)


if __name__ == "__main__":
    main()
