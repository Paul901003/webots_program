#!/usr/bin/env python3
"""real_r5_capture_v7.py — ＝ v6，開跑前先張開夾爪（real_gripper_open.ensure_open）。★ 新檔（2026-12-14，使用者：程式直接寫成夾爪張開）。v6 不動。
張開紀錄寫到 runs/r5/<session>/gripper_open.json（v6 建資料夾，已存在則 v6 自己 raise；--test 不建資料夾 → 只印出）。
用法同 v6：python3 real_r5_capture_v7.py --session r5g --plan runs/r5/planned_paths_real_f1214b.json
⚠ 含實驗室 IP：只在本機 commit，不 push。
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_gripper_open as GO  # noqa: E402
import real_r5_capture_v6 as V6  # noqa: E402

if __name__ == "__main__":
    sess = sys.argv[sys.argv.index("--session") + 1] if "--session" in sys.argv else None
    od = HERE / "runs" / "r5" / sess if sess else None
    if od is not None and od.exists():
        raise FileExistsError(od)
    rec = GO.ensure_open()
    V6.main()
    if od is not None and od.exists():
        (od / "gripper_open.json").write_text(json.dumps(dict(script="real_r5_capture_v7.py", argv=sys.argv, gripper=rec), indent=1, ensure_ascii=False))
