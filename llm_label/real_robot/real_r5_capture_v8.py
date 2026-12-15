#!/usr/bin/env python3
"""real_r5_capture_v8.py — ＝ v7 修正：v6.main() 結尾 sys.exit()，v7 之後寫 gripper_open.json 的程式碼從未執行（r5g 實測缺檔）。
v8 攔 SystemExit → 先寫 gripper_open.json 再照原退出碼結束。★ 新檔（2026-12-14）。v6、v7 不動。⚠ 含實驗室 IP：只在本機 commit，不 push。
用法：python3 real_r5_capture_v8.py --session <名> --plan runs/r5/planned_paths_real_f1214b.json
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_gripper_open as GO  # noqa: E402
import real_r5_capture_v6 as V6  # noqa: E402

if __name__ == "__main__":
    sess = sys.argv[sys.argv.index("--session") + 1]
    od = HERE / "runs" / "r5" / sess
    if od.exists():
        raise FileExistsError(od)
    rec = GO.ensure_open(); code = 0
    try:
        V6.main()
    except SystemExit as e:
        code = e.code
    if od.exists():
        (od / "gripper_open.json").write_text(json.dumps(dict(script="real_r5_capture_v8.py", argv=sys.argv, gripper=rec), indent=1, ensure_ascii=False))
        print(f"→ {od / 'gripper_open.json'}")
    sys.exit(code)
