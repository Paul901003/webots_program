#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""samgraph_multiscale_probe.py — 實驗前分析:點 prompt 的三種尺度遮罩,各自算兩實例的重疊分數,看同/不同物體分佈。

★ 新檔(2026-12-17,使用者同意「好」)。唯讀;取點、可見區域、模型完全沿用 samgraph_prompt_edge_probe.py(import,不改它)。
與原探測唯一差別:不用 SAM-Graph 的 select_mask 挑一張,而是三種尺度(decoder multimask 輸出序 0/1/2)都留,
  每個視角:分數_k = 兩實例「同為尺度 k」的遮罩 A_k、B_k 的 |A∩B| / min(|A|,|B|)(k = 0,1,2)。
另存每張遮罩的面積與 iou_pred(檢查輸出序是否照面積、信心分佈)。
標籤:分群 A 各實例主物體(srp_stage_records_mvssurf/A_grouping_groups.csv,meshowner 真值);也存 e_y。
範圍:samgraph_prompt_edge_stkb 已有的場景(stkb3 前 20 場)。
輸出:data/eval/samgraph_multiscale_stkb/<scene>.npz + 彙總印出。
"""
import csv, json, sys, importlib.util, datetime as _dt
from pathlib import Path
import numpy as np, cv2, torch

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("probe", REPO / "srp/stage5_gnn/samgraph_prompt_edge_probe.py")
P = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(P)
OUT = P.EV / "samgraph_multiscale_stkb"


def run(sc, pred):
    g = np.load(P.EV / P.GRAPH_ROOT / f"{sc}.npz")
    nz = np.load(P.EV / P.INST_ROOT / sc / "instances.npz")
    labels, gm, vs = nz["labels"], nz["grid_min"], float(nz["voxel_size"])
    gid = g["n_gid"]; es, ed = g["e_src"], g["e_dst"]; E = len(es)
    views = sorted(P.VP.selected_view_names(P.N_VIEWS))
    if len(views) != P.N_VIEWS: raise ValueError(f"{sc}: 視角數 {len(views)}")
    S = np.full((E, P.N_VIEWS, 3), np.nan, np.float32)
    area = np.zeros((len(gid), P.N_VIEWS, 3), np.int32); iou = np.full((len(gid), P.N_VIEWS, 3), np.nan, np.float32)
    g2n = {int(x): n for n, x in enumerate(gid)}
    for vi, vn in enumerate(views):
        ap = P.EV / P.ARM_ROOT / sc / f"{vn}_arm.png"
        arm = (cv2.imread(str(ap), 0) > 127) if ap.is_file() else None
        im, H0, W0, _, _ = P.visible_regions(sc, vn, labels, gm, vs, arm)
        sx, sy = W0 / im.shape[1], H0 / im.shape[0]
        present = [int(i) for i in np.unique(im[im > 0])]
        if not present: continue
        rgb = cv2.cvtColor(cv2.imread(str(P.CAP / f"multi_{sc.split('_')[0]}" / sc / f"{vn}.png")), cv2.COLOR_BGR2RGB)
        pred.set_image(rgb)
        pts = np.array([[((x + .5) * sx, (y + .5) * sy) for x, y in P.sample_points(im == i)] for i in present], np.float32)
        tp = torch.as_tensor(pred.transform.apply_coords(pts, (H0, W0)), device="cuda")
        with torch.no_grad():
            M, I, _ = pred.predict_torch(tp, torch.ones(tp.shape[:2], dtype=torch.int, device="cuda"), multimask_output=True)
        M = M.cpu().numpy(); I = I.cpu().numpy(); idx = {i: k for k, i in enumerate(present)}
        for i in present:
            n = g2n[i]; area[n, vi] = M[idx[i]].reshape(3, -1).sum(1); iou[n, vi] = I[idx[i]]
        for e in range(E):
            a, b = int(gid[es[e]]), int(gid[ed[e]])
            if a not in idx or b not in idx: continue
            for k in range(3):
                A, B = M[idx[a], k], M[idx[b], k]; it = float((A & B).sum())
                S[e, vi, k] = it / max(min(A.sum(), B.sum()), 1)
    OUT.mkdir(parents=True, exist_ok=True)
    meta = dict(script="srp/stage5_gnn/samgraph_multiscale_probe.py", when=_dt.datetime.now().isoformat(timespec="seconds"),
                scene=sc, base="samgraph_prompt_edge_probe.py 的取點/可見區域/模型", score="|A_k∩B_k|/min(|A_k|,|B_k|),k=multimask 輸出序")
    np.savez_compressed(OUT / f"{sc}.npz", e_src=es, e_dst=ed, e_y=g["e_y"], n_gid=gid, score=S, area=area, iou=iou,
                        build_meta=json.dumps(meta, ensure_ascii=False))
    print(sc, "done", flush=True)


def summarize(scs):
    G = {}
    for r in csv.DictReader(open(P.EV / "srp_stage_records_mvssurf" / "A_grouping_groups.csv")):
        if r["scene"] in scs: G[(r["scene"], int(r["gid"]))] = r
    rows = []; A = []; Ii = []
    for sc in scs:
        z = np.load(OUT / f"{sc}.npz"); gid = z["n_gid"]
        ar = z["area"]; m = (ar > 0).all(2); A.append(ar[m]); Ii.append(z["iou"][m])
        for e in range(len(z["e_src"])):
            a, b = int(gid[z["e_src"][e]]), int(gid[z["e_dst"][e]])
            ra, rb = G.get((sc, a)), G.get((sc, b))
            if ra is None or rb is None or ra["n_real"] in ("", "0") or rb["n_real"] in ("", "0"): continue
            s = z["score"][e]; ok = ~np.isnan(s[:, 0])
            if not ok.any(): continue
            rows.append((ra["main_obj"] == rb["main_obj"], np.nanmean(s[ok], 0), int(ok.sum())))
    A = np.concatenate(A); Ii = np.concatenate(Ii)
    print(f"\n遮罩數(實例×視角)={len(A)};面積 尺度0<1<2 的比例 {np.mean((A[:,0] < A[:,1]) & (A[:,1] < A[:,2])):.3f};"
          f" 0≤1≤2 {np.mean((A[:,0] <= A[:,1]) & (A[:,1] <= A[:,2])):.3f}")
    print("iou_pred 中位數 尺度0/1/2:", np.round(np.median(Ii, 0), 3).tolist())
    for nm, flag in (("同物體", True), ("不同物體", False)):
        X = np.array([r[1] for r in rows if r[0] == flag])
        print(f"\n{nm} 相鄰大塊對 {len(X)} 對(各對=可算視角的平均分數)")
        for k in range(3):
            x = X[:, k]
            print(f"  尺度{k}: 平均 {x.mean():.3f}  ≥0.5 {int((x >= .5).sum())}/{len(x)}  ≥0.9 {int((x >= .9).sum())}/{len(x)}  ≤0.1 {int((x <= .1).sum())}/{len(x)}")
    return rows


if __name__ == "__main__":
    scs = sorted(p.stem for p in (P.EV / "samgraph_prompt_edge_stkb").glob("*.npz"))
    if sys.argv[1:] != ["--summary"]:
        pred = P.build_model("cuda")
        for sc in scs: run(sc, pred)
    summarize(scs)
