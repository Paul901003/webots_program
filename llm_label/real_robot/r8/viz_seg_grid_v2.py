#!/usr/bin/env python3
"""viz_seg_grid_v2.py — ＝viz_seg_grid.py，加 --pre（★ 新檔 2026-12-16，SPEC_R8c_home_return.md §7.12；v1 不動）：
  --pre：不讀規劃紀錄（規劃還沒做完）；下半格標實例編號 #k（k＝實例序號，與 RViz 第 1 階段相同），不標 PICK／PLACE；
         先等 instances.json、scene_graph.json 都能完整讀取（每 0.2 s 查、最多 --wait 秒），感知步驟 11 一完成就能畫。
  不加 --pre：與 v1 相同（標 LLM 看到的 id 與 PICK／PLACE）。
原說明：viz_seg_grid.py — R8 影像分割顯示（SPEC_R8_task_menu_viz.md §4.1）。★ 新檔（2026-12-15）。只讀 run、只寫 <run>/viz/。
上半 12 格：MobileSAM 全部遮罩（mobilesamv2_fast/<場>/<視角>/masks/mask_*.png，每遮罩一色）疊原圖。
下半 12 格：最終實例（srp_instmasks_<TAG>_nb/<場>/instances.json：實例 k 在各視角記下的遮罩檔聯集，每實例一色）疊原圖，
  標 LLM 看到的 id（規劃紀錄 ids[k−1]；實例 k ↔ 預測場景圖節點 k−1：pp_sg 節點 label＝k）；規劃選中的「要搬」「放到」兩實例加白框與 PICK／PLACE 字樣。
  要搬／放到＝goal_pred（有解時）否則最後一輪計畫的第一個 pick.target 與 place.destination（標「依計畫」）。
輸出：--out 或 <run>/viz/seg_grid.png（已存在 raise）；--show 另開視窗（cv2.imshow，關視窗或被結束即退出）。
用法：python3 viz_seg_grid.py <run> [--show]   （主機 python3：numpy、cv2）"""
import argparse, colorsys, json, sys, time
from pathlib import Path
import cv2
import numpy as np

TAG = "occmalisBCEmpdp005p9_drop50"
W, H = 320, 180


def palette(n, s=0.85, v=0.95, off=0.0):
    return [tuple(int(255 * c) for c in colorsys.hsv_to_rgb((off + i * 0.618034) % 1, s, v))[::-1] for i in range(n)]


def put(img, txt, org, scale=0.45, col=(255, 255, 255)):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("run"); ap.add_argument("--show", action="store_true"); ap.add_argument("--pre", action="store_true"); ap.add_argument("--wait", type=float, default=600); ap.add_argument("--out", help="輸出 PNG（預設 <run>/viz/seg_grid.png；3090 上 run 由容器 root 寫入，主機改寫到 runs/r8/<名>/）"); a = ap.parse_args()
    run = Path(a.run).resolve(); t0 = time.time()
    while True:   # v2：run 目錄與 session_meta.json 可能還沒建好或正在寫
        try:
            M = json.loads((run / "session_meta.json").read_text()); sc = M["scene"]; break
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            if time.time() - t0 > a.wait:
                raise TimeoutError(f"{a.wait} s 內沒有可讀的 {run / 'session_meta.json'}")
            time.sleep(0.2)
    g = sc.split("_")[0]
    ev = run / "data" / "eval"; cap = run / "data" / "captures_fast" / f"multi_{g}" / sc
    out = Path(a.out).resolve() if a.out else run / "viz" / "seg_grid.png"
    if out.exists():
        raise FileExistsError(out)
    fi, fs = ev / f"srp_instmasks_{TAG}_nb" / sc / "instances.json", ev / f"llm_label_pp_sg_bbox_{TAG}" / sc / "scene_graph.json"
    while True:
        try:
            inst = json.loads(fi.read_text())["instances"]; psg = json.loads(fs.read_text()); break
        except (FileNotFoundError, json.JSONDecodeError, KeyError):
            if time.time() - t0 > a.wait:
                raise TimeoutError(f"{a.wait} s 內沒有可讀的 {fi} / {fs}")
            time.sleep(0.2)
    if a.pre:
        rec = None; ids = [f"#{k + 1}" for k in range(len(inst))]
    else:
        rec = json.loads((ev / "llm_label_plan_formal_pp_bbox_e2e" / sc / f"{M['key'][:16]}.json").read_text())["task"]; ids = rec["ids"]
    if [n["label"] for n in psg["nodes"]] != [i["instance"] for i in inst] or len(ids) != len(inst):
        raise RuntimeError(f"實例／節點／ids 對不上：{[n['label'] for n in psg['nodes']]} {[i['instance'] for i in inst]} {len(ids)}")
    if rec is None:
        pick = place = None; how = "pre-plan"
    elif rec.get("goal_pred"):
        pick, place = rec["goal_pred"]; how = "goal_pred"
    else:
        fp = rec["final_plan"] or []
        tg = next((s.get("target") for s in fp if s.get("action") == "pick"), None); ds = next((s.get("destination") for s in fp if s.get("action") == "place"), None)
        pick = ids.index(tg) if tg in ids else None; place = ids.index(ds) if ds in ids else None; how = "goal unresolved: from plan"
    views = sorted(p.stem for p in cap.glob("view_*.png"))
    if len(views) != 12:
        raise RuntimeError(f"視角 {len(views)}")
    pc = palette(len(inst))
    top, bot = [], []
    for v in views:
        img = cv2.imread(str(cap / f"{v}.png")); h0, w0 = img.shape[:2]
        md = ev / "mobilesamv2_fast" / sc / v / "masks"
        lay = img.copy(); ms = sorted(md.glob("mask_*.png")); sp = palette(len(ms), 0.7, 0.9, 0.31)
        for c, m in zip(sp, ms):
            mk = cv2.imread(str(m), cv2.IMREAD_GRAYSCALE) > 0; lay[mk] = c
        t = cv2.resize(cv2.addWeighted(img, 0.45, lay, 0.55, 0), (W, H)); put(t, f"{v}  SAM {len(ms)}", (5, 15)); top.append(t)
        lay = img.copy(); boxes = []
        for k, it in enumerate(inst):
            mk = np.zeros((h0, w0), bool)
            for f in it["masks"].get(v, []):
                mk |= cv2.imread(str(md / f), cv2.IMREAD_GRAYSCALE) > 0
            if mk.any():
                lay[mk] = pc[k]; ys, xs = np.nonzero(mk); boxes.append((k, xs.min(), ys.min(), xs.max(), ys.max(), xs.mean(), ys.mean()))
        t = cv2.resize(cv2.addWeighted(img, 0.4, lay, 0.6, 0), (W, H)); s = W / w0
        for k, x0, y0, x1, y1, cx, cy in boxes:
            tag = " PICK" if k == pick else (" PLACE" if k == place else "")
            if tag:
                cv2.rectangle(t, (int(x0 * s), int(y0 * s)), (int(x1 * s), int(y1 * s)), (255, 255, 255), 2)
            put(t, ids[k] + tag, (int(cx * s) - 20, int(cy * s)), 0.4, pc[k])
        put(t, v, (5, 15)); bot.append(t)
    grid = lambda L: np.vstack([np.hstack(L[r * 4:(r + 1) * 4]) for r in range(3)])
    hdr = np.zeros((70, 4 * W, 3), np.uint8)
    put(hdr, f"{M['instruction']}", (8, 22), 0.55)
    if rec is None:
        put(hdr, "planning... (instance numbers #k; names / PICK / PLACE appear after planning)", (8, 44), 0.42)
        put(hdr, "top: SAM masks / bottom: 3D instances reprojected", (8, 64), 0.42)
    else:
        put(hdr, f"plan: {json.dumps(rec['final_plan'])[:150]}", (8, 44), 0.42)
        put(hdr, f"pick={ids[pick] if pick is not None else None}  place={ids[place] if place is not None else None}  ({how})  "
                 f"executable={rec['executable']}  rounds={rec['n_rounds']}   top: SAM masks / bottom: 3D instances reprojected", (8, 64), 0.42)
    fig = np.vstack([hdr, grid(top), np.full((6, 4 * W, 3), 255, np.uint8), grid(bot)])
    out.parent.mkdir(parents=True, exist_ok=True); cv2.imwrite(str(out), fig); print("→", out, fig.shape, flush=True)
    if a.show:
        cv2.namedWindow("R8 segmentation", cv2.WINDOW_NORMAL); cv2.imshow("R8 segmentation", fig)
        while cv2.getWindowProperty("R8 segmentation", cv2.WND_PROP_VISIBLE) >= 1:
            if cv2.waitKey(200) == 27:
                break


if __name__ == "__main__":
    sys.exit(main())
