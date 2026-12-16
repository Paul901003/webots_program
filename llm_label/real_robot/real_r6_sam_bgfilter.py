#!/home/cho/.pyenv/versions/webots_visual_hull/bin/python3
"""real_r6_sam_bgfilter.py — R6a：實機重取樣影像上的 SAM 背景過濾（SPEC_R6 §4；使用者 12-14 選 (A)）。★ 新檔。管線程式不改。
問題（R6a-0 實測）：實機影像重取樣到模擬針孔後外圈是黑邊；srp/io/masks.py kept_object_masks 的「碰影像邊界且 > 20%」判不到被黑邊包住的桌面 → 整片桌面當前景。
做法＝同一條規則（masks.py：面積 > MAX_FRAC×畫面 → 背景；碰邊界（BORDER px 內）且 > BORDER_FRAC×畫面 → 背景），只把
  「影像邊界」換成「有影像區（valid）的邊界」（valid 內、離無影像區 ≤ BORDER px 的像素帶，加上 valid 碰到的影像邊界），
  「畫面」換成「有影像區面積」；遮罩在有影像區內的面積為 0（全在黑邊）→ 丟掉。門檻數值照 masks.py 預設（0.5、0.2、BORDER 2）。
輸出：--out-root/<場>/<視角>/masks/ 只放保留的遮罩（檔名不變）＋ meta.txt、overlay.png 複製；<out-root>/<場>_bgfilter.json 記每塊遮罩的判定（放場景目錄外，免得被當成視角）（保留／丟及原因）。
另保留原規則（整張影像、含黑邊像素）：任一規則判背景就丟（R6a-0b 實測 el45_az135 mask_001：黑邊 109,349 px＋桌面斑點 103,339 px（有影像區 17.9%），新規則不丟、原規則丟）。\n→ 下游 kept_object_masks 再跑原規則不會多丟。
用法：./real_r6_sam_bgfilter.py --raw-root <run>/data/eval/mobilesamv2_raw --valid-root <run>/data/eval/real_valid --out-root <run>/data/eval/mobilesamv2_fast --scene nb1_scene9001
"""
import argparse, datetime, json, shutil, socket, sys
from pathlib import Path
import numpy as np
import cv2

sys.path.insert(0, "/home/cho/webots_program/srp/io")
import masks as MK  # noqa: E402

MAX_FRAC, BORDER_FRAC, BORDER = 0.5, 0.2, MK.BORDER   # ＝ kept_object_masks 預設


def main():
    ap = argparse.ArgumentParser()
    for k in ("--raw-root", "--valid-root", "--out-root", "--scene"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(); sc = a.scene
    raw, out = Path(a.raw_root) / sc, Path(a.out_root) / sc
    if out.exists() or (out.parent / f"{sc}_bgfilter.json").exists():
        raise FileExistsError(out)
    views = sorted(p for p in raw.iterdir() if p.is_dir())
    if len(views) != 12:
        raise RuntimeError(f"{raw} 有 {len(views)} 個視角（應 12）")
    rec = dict(script="llm_label/real_robot/real_r6_sam_bgfilter.py", built=datetime.datetime.now().isoformat(timespec="seconds"), host=socket.gethostname(),
               rule=dict(max_frac=MAX_FRAC, border_frac=BORDER_FRAC, border_px=BORDER, source="/home/cho/webots_program/srp/io/masks.py kept_object_masks"),
               raw_root=str(a.raw_root), valid_root=str(a.valid_root), argv=sys.argv, views={})
    for vd in views:
        v = cv2.imread(str(Path(a.valid_root) / sc / f"{vd.name}_valid.png"), 0)
        if v is None:
            raise FileNotFoundError(f"{vd.name} 缺 valid")
        valid = v > 127; H, W = valid.shape; area_v = int(valid.sum())
        inner = cv2.erode(valid.astype(np.uint8), np.ones((2 * BORDER + 1, 2 * BORDER + 1), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        band = valid & ~inner   # 有影像區邊界帶（含碰影像邊界者，erode 以 0 填外圍）
        od = out / vd.name / "masks"; od.mkdir(parents=True); rows = []
        for mp in sorted((vd / "masks").glob("mask_*.png")):
            b = cv2.imread(str(mp), 0) > 127; a_in = int((b & valid).sum())
            if a_in == 0:
                why = "全在黑邊"
            elif a_in > MAX_FRAC * area_v:
                why = f"面積 {a_in / area_v:.3f} > {MAX_FRAC}×有影像區"
            elif (b & band).any() and a_in > BORDER_FRAC * area_v:
                why = f"碰有影像區邊界且面積 {a_in / area_v:.3f} > {BORDER_FRAC}"
            elif b.sum() > MAX_FRAC * H * W or (MK.touches_border(b) and b.sum() > BORDER_FRAC * H * W):
                why = "原 masks.py 規則（整張影像）即判背景"
            else:
                why = None
            if why is None:
                shutil.copy2(mp, od / mp.name)
            rows.append(dict(mask=mp.name, area_in_valid=a_in, kept=why is None, reason=why))
        for extra in ("meta.txt", "overlay.png"):
            if (vd / extra).exists():
                shutil.copy2(vd / extra, out / vd.name / extra)
        nk = sum(r["kept"] for r in rows)
        rec["views"][vd.name] = dict(n_raw=len(rows), n_kept=nk, valid_px=area_v, masks=rows)
        print(f"   {vd.name}：SAM {len(rows)} 塊 → 保留 {nk}（丟：全在黑邊 {sum(1 for r in rows if r['reason'] == '全在黑邊')}、其餘背景 {sum(1 for r in rows if r['reason'] and r['reason'] != '全在黑邊')}）", flush=True)
    (out.parent / f"{sc}_bgfilter.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False)); print(f"→ {out}")


if __name__ == "__main__":
    main()
