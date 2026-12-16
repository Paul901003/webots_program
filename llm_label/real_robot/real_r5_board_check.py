#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""real_r5_board_check.py — R5-5(iii)：r5g 桌上棋盤板，檢查 FK＋X 算出的 12 個相機位姿是否互相一致。★ 新檔（2026-12-14，使用者「好」）。
板子位置未知（r5f 後重新擺），所以不拿標定時的板位當真值；改用標定程式本身的品質檢查（real_calib_auto_v6.solve/board_poses）：
  每張：偵測 9×6 內角點（v6.detect）→ 角點順序用顏色規則（real_intr_from_calib_shots：角 0 外側格亮、角 53 外側格暗）統一 → solvePnP（K、dist＝拍照 metadata）
  → 板子在 base：fk(q)·X·T_cam_board。
指標（皆沿用標定已用的定義）：
  (1) 板子位置 std（mm，每軸）、各張板子旋轉與第 1 張最大差（°）＝ v6 board_pos_std_mm／board_rot_maxdev_deg；
  (2) 各張 PnP 重投影（px）＝ v6 reproj_px；
  (3) 跨視角重投影：所有張板位平均（位置平均、旋轉取 SVD 正交化平均）當共同板位 → 經各張 fk(q)·X 投影回該張 → 與偵測角點的像素距離（中位／最大）。
      這是「把板子角點 3D 位置投影到 12 張、和偵測角點比」（使用者同意的做法）；3D 位置用 12 張共同估計，不是外部量測。
原始影像（含畸變）＋K、dist，與標定一致。輸出 --out json（已存在 raise）。
"""
import argparse, datetime, glob, hashlib, json, math, socket, sys
from pathlib import Path
import numpy as np
import cv2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import real_calib_auto_v6 as C6  # noqa: E402
from real_intr_from_calib_shots import outer_val, MIN_CONTRAST, SQ  # noqa: E402


def rpy(r):
    cr, sr, cp, sp, cy, sy = math.cos(r[0]), math.sin(r[0]), math.cos(r[1]), math.sin(r[1]), math.cos(r[2]), math.sin(r[2])
    return np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]]) @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--session", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    sd, out = Path(a.session), Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    objp = np.zeros((54, 3), np.float64); objp[:, :2] = np.mgrid[0:9, 0:6].T.reshape(-1, 2) * SQ
    views, skipped = [], []
    for f in sorted(glob.glob(str(sd / "view_*.json"))):
        J = json.loads(Path(f).read_text()); bm = J["build_meta"]; img = cv2.imread(str(sd / J["image"]))
        c, how = C6.detect(img)
        if c is None:
            skipped.append(dict(view=J["view"], reason="偵測不到 9×6 角點")); continue
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(float); cc = c.reshape(6, 9, 2)
        v0 = outer_val(g, cc, 0, 0, cc[0, 0] - cc[0, 1], cc[0, 0] - cc[1, 0]); v53 = outer_val(g, cc, 5, 8, cc[5, 8] - cc[5, 7], cc[5, 8] - cc[4, 8])
        if abs(v0 - v53) < MIN_CONTRAST:
            raise RuntimeError(f"{J['view']}：亮暗差 {v0:.0f}/{v53:.0f} 太小，無法判斷角點順序")
        flip = v0 < v53; c = np.ascontiguousarray(c[::-1]) if flip else c
        K, D = np.array(bm["K"], float), np.array(bm["dist"], float)
        ok, rv, tv = cv2.solvePnP(objp, c, K, D)
        if not ok:
            raise RuntimeError(f"{J['view']} solvePnP 失敗")
        pr, _ = cv2.projectPoints(objp, rv, tv, K, D); e = float(np.median(np.linalg.norm(pr.reshape(-1, 2) - c.reshape(-1, 2), axis=1)))
        Tc = np.eye(4); Tc[:3, :3] = cv2.Rodrigues(rv)[0]; Tc[:3, 3] = tv.ravel()
        X = np.eye(4); X[:3, :3] = rpy(bm["X_rpy"]); X[:3, 3] = bm["X_t"]
        Tbc = C6.fk(np.array(J["q_rad"])) @ X
        views.append(dict(view=J["view"], detector=how, flipped=bool(flip), v0=round(v0, 1), v53=round(v53, 1), pnp_px=round(e, 3),
                          Tbc=Tbc, Tboard=Tbc @ Tc, K=K, D=D, c=c.reshape(-1, 2)))
    if len(views) < 2:
        raise RuntimeError(f"可用張數 {len(views)}")
    P = np.array([v["Tboard"][:3, 3] for v in views]); std = P.std(0) * 1000
    rotdev = max(C6.rot_deg(views[0]["Tboard"][:3, :3], v["Tboard"][:3, :3]) for v in views)
    u, _, vt = np.linalg.svd(sum(v["Tboard"][:3, :3] for v in views)); Tm = np.eye(4); Tm[:3, :3] = u @ vt; Tm[:3, 3] = P.mean(0)
    Pb = (Tm @ np.c_[objp, np.ones(54)].T)[:3].T
    for v in views:
        Tcb = np.linalg.inv(v["Tbc"]); pc = (Tcb[:3, :3] @ Pb.T).T + Tcb[:3, 3]
        pr, _ = cv2.projectPoints(pc, np.zeros(3), np.zeros(3), v["K"], v["D"]); d = np.linalg.norm(pr.reshape(-1, 2) - v["c"], axis=1)
        v["cross_med_px"], v["cross_max_px"] = round(float(np.median(d)), 2), round(float(d.max()), 2)
        v["board_dev_mm"] = np.round((v["Tboard"][:3, 3] - Tm[:3, 3]) * 1000, 2).tolist()
    rows = [{k: v[k] for k in ("view", "detector", "flipped", "v0", "v53", "pnp_px", "cross_med_px", "cross_max_px", "board_dev_mm")} for v in views]
    rec = dict(script="llm_label/real_robot/real_r5_board_check.py", built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
               session=str(sd), n_views=len(views), skipped=skipped, square_m=SQ,
               board_pos_std_mm=np.round(std, 2).tolist(), board_rot_maxdev_deg=round(rotdev, 3), board_mean_base_m=np.round(Tm[:3, 3], 5).tolist(),
               pnp_median_px=round(float(np.median([v["pnp_px"] for v in views])), 3),
               cross_median_of_median_px=round(float(np.median([v["cross_med_px"] for v in views])), 2), cross_max_px=max(v["cross_max_px"] for v in views),
               per_view=rows, spec="SPEC_R5_empty_table.md §11b R5-5(iii)", argv=sys.argv,
               inputs={Path(f).name: hashlib.sha256(Path(f).read_bytes()).hexdigest()[:16] for f in sorted(glob.glob(str(sd / "view_*.json")))})
    out.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    for r in rows:
        print(r)
    print({k: rec[k] for k in ("n_views", "skipped", "board_pos_std_mm", "board_rot_maxdev_deg", "pnp_median_px", "cross_median_of_median_px", "cross_max_px")})


if __name__ == "__main__":
    main()
