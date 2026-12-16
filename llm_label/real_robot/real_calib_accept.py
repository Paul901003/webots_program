#!/usr/bin/env python3
"""real_calib_accept.py — 手動採用一次「未通過品質門檻」的完整標定，寫進 current.json（使用者 2026-12-10「同意」）。★ 新檔。
背景：f1210h（history/full_20261210_194256.json）只有「四法平移差 1.146 mm > AGREE_MM 1.0」不過；門檻為自訂（r4b 實測 ×3，無文獻）。
  LOO（逐張剔除）：四法差 0.85–1.42 mm、X 變動 ≤ 3.3 mm、桌面 1.43–1.76 cm → 無單張離群。使用者確認支架撞後動過 → 舊 X 不可用。
做法：讀 --hist，檢查 fails 只含 --allow 指定的項目（其餘失敗 raise）、內參檔存在；current.json 先備份成 history/current_before_<時間>.json，
  再寫入與 real_calib_auto_v4 相同欄位，外加 accepted_manually=dict(reason, fails, approved_by="使用者 2026-12-10「同意」")。
用法（3090）：python3 real_calib_accept.py --hist runs/calib/history/full_20261210_194256.json --allow 四法不一致
"""
import argparse, datetime, json, shutil, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; CALIB = HERE / "runs" / "calib"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--hist", required=True); ap.add_argument("--allow", required=True); a = ap.parse_args()
    hp = Path(a.hist); H = json.loads(hp.read_text())
    if H.get("passed"):
        raise RuntimeError("這次已通過，不需手動採用")
    bad = [f for f in H["fails"] if not f.startswith(a.allow)]
    if bad or not H["fails"]:
        raise RuntimeError(f"有不允許的失敗項：{bad or '（fails 為空）'}")
    I = json.loads(Path(H["build_meta"]["intr"]).read_text())
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    new = dict(X_flange_cam=H["X_flange_cam"], intr_path=H["build_meta"]["intr"], K=I["K"], dist=np.ravel(I["dist"]).tolist(), square_m=I["square_m"],
               table=H["table"], X_from=str(hp.resolve()), table_from=str(hp.resolve()), updated=H["build_meta"]["built"],
               accepted_manually=dict(fails=H["fails"], allow=a.allow, accepted_at=stamp, approved_by="使用者 2026-12-10「同意」",
                                      reason="門檻自訂；LOO 無離群（四法差 0.85–1.42 mm、X 變動 ≤3.3 mm）；支架撞後動過，舊 X 不可用",
                                      script="llm_label/real_robot/real_calib_accept.py"))
    cur = CALIB / "current.json"
    if cur.exists():
        bk = CALIB / "history" / f"current_before_{stamp}.json"
        if bk.exists():
            raise FileExistsError(bk)
        shutil.copy(cur, bk); print(f"備份 {bk}")
    cur.write_text(json.dumps(new, indent=1, ensure_ascii=False))
    print(f"→ 已更新 {cur}：X 平移 {np.round(np.array(new['X_flange_cam'])[:3, 3], 4).tolist()} m、桌面 z {new['table']['table_z_m'] * 100:.2f} cm")


if __name__ == "__main__":
    main()
